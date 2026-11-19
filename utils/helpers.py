import sys
from pathlib import Path

src_path = str(Path(".").resolve())
if src_path not in sys.path:
    sys.path.append(src_path)

import cv2
import numpy as np
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
from utils.pose_opt import PnP_ransac
from functools import partial
from skimage.transform import resize
from utils.trimesh_renderer import trimesh_renderer
from scipy.spatial.transform import Rotation as ScipyRotation

"""
some helper functions
"""
def projection_world_to_image(obj_kpts3d, R, t, K):
    kpts_3d = (R @ obj_kpts3d.T).T + t      # from world to camera
    kpts_2d = (K @ kpts_3d.T).T             # from camera to image
    return kpts_2d[:,:2] / kpts_2d[:,[2]]   # perspective projection

def pose_estimation_for_each_object(K, image_kpts, objs, confidences, kpts3d):
    """iterate over all objects in image and their estimated 6D poses"""
    R_list, t_list = [], []
    for i in range(len(objs)):
        kpts3d_obj = kpts3d[str(objs[i])]
        kpts = image_kpts[i]
        kpts_h = np.hstack([kpts, np.ones([len(kpts), 1])]).astype(np.double)
        conf = confidences[i]
        
        R_, t_ = PnP_ransac(K, kpts_h, kpts3d_obj, conf)
        R_list.append(R_)
        t_list.append(t_)
    return R_list, t_list

def reprojection_error(gt_kpts, est_kpts, return_individual=False):
    """Euclidean distance averaged over number of keypoints"""
    distances = [np.sqrt(np.sum((gt-pred)**2)) for gt, pred in zip(gt_kpts, est_kpts)]
    if return_individual:
        return distances
    else:
        return np.mean(distances)

def rotation_angle(R1, R2, degrees=False):
    """Compute angle between two rotation matrices R1 and R2"""
    """Use Scipy as it is numerically more stable"""
    scipy_R1 = ScipyRotation.from_matrix(R1)
    scipy_R2 = ScipyRotation.from_matrix(R2)
    scipy_R_rel = scipy_R1.inv() * scipy_R2
    angle = scipy_R_rel.magnitude()
    if degrees:
        angle = np.degrees(angle)
    return angle

def draw_keypoints_in_image(image, image_keypoints, radius=1, thickness=2, colors=None):
    image = np.array(image).astype(np.uint8)
    if colors is None:
        colors = [(230, 25, 75)] * len(image_keypoints)
    for (x, y), color in zip(image_keypoints, colors):
        image = cv2.circle(image, (int(x), int(y)), radius, color, thickness)
    return Image.fromarray(image)
        
def draw_bounding_boxes_in_image(image, boxes, thickness=2, color=(0, 0, 255)):
    image = np.array(image).astype(np.uint8)
    if not any(isinstance(i, list) for i in boxes):
        boxes = [boxes]
    for x, y, w, h in boxes:
        image = cv2.rectangle(image, (x, y), (x+w, y+h), color, thickness)
    return Image.fromarray(image)

def draw_3D_bounding_box_in_image(cvIm, bbox_2d_corners, color=(0, 255, 0), thickness=1):
    x = np.uint32(bbox_2d_corners[:, 0])
    y = np.uint32(bbox_2d_corners[:, 1])
    bbox_lines = [0, 1, 0, 2, 0, 4, 5, 1, 5, 4, 6, 2, 6, 4, 3, 2, 3, 1, 7, 3, 7, 5, 7, 6]
    for i in range(12):
        id1 = bbox_lines[2*i]
        id2 = bbox_lines[2*i+1]
        cvIm = cv2.line(cvIm, (x[id1],y[id1]), (x[id2],y[id2]), color, thickness, lineType=cv2.LINE_AA)
    return cvIm

def put_text_to_bounding_boxes(image, boxes, texts):
    image = np.array(image).astype(np.uint8)
    for (x, y, _, _), text in zip(boxes, texts):
        image = cv2.putText(image, text, (x, y-5), cv2.FONT_ITALIC, 0.4, (36,255,12), 1)
    return Image.fromarray(image)

def store_activations(activations_dict, blu, bla, blub, output):
    activations_dict[blu] = output.detach()

def register_activation_hooks(model, layer_name):
    """register forward hooks in specified layers"""
    activations_dict = {}
    for name, module in model.named_modules():
        if layer_name in name:
            module.register_forward_hook(partial(store_activations, activations_dict, name))
    return activations_dict

def get_gt_data(sample, eval_labels=[1, 5, 6, 8, 9, 10, 11, 12], visibility_threshold=0.1):
    if not isinstance(eval_labels, (list, tuple)):
        eval_labels = [eval_labels]
    return [
        (sample['boxes'][i], sample['labels'][i], sample['Rs'][i], sample['ts'][i])
        for i, (label, visible_fract) in enumerate(zip(sample['labels'], sample['visib_fracts']))
        if label in eval_labels and visible_fract > visibility_threshold
    ]

def visualize_one(mesh, R, t, K, image=None, image_size=(480, 640),
                  brightness_factor=.5, axis_scale=50, color=(0, 255, 0)):
    if image is not None:
        enhancer = ImageEnhance.Brightness(image)
        bg = enhancer.enhance(brightness_factor)
    else:
        bg = np.zeros(image_size + (3,), dtype=np.uint8)
    renderer = trimesh_renderer(img_w=image_size[1], img_h=image_size[0])
    out = renderer.render_one(R, t, K, mesh.copy(), image=bg.copy())

    # draw contours
    vertices = projection_world_to_image(mesh.vertices, R, t, K).astype(int)
    mask = cv2.cvtColor(np.zeros_like(bg), cv2.COLOR_RGB2GRAY)
    mask[vertices[:, 1], vertices[:, 0]] = 255
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_SIMPLE)
    out = cv2.drawContours(np.uint8(out), contours, -1, color, 4, cv2.LINE_AA)

    # draw 3D axis
    if image is not None:        
        center_mass_point = mesh.center_mass
        unit_vectors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        axis_end_points = center_mass_point + unit_vectors * axis_scale
        points = np.vstack((center_mass_point, axis_end_points))
        points = projection_world_to_image(points, R, t, K).astype(int)
        points = {'center': points[0], 'axis_end_points': points[1:]}
        for i, axis_end_point in enumerate(points['axis_end_points']):
            color = [0,0,0]; color[i] = 255
            out = cv2.arrowedLine(out, points['center'], axis_end_point, color=color, thickness=2)

    return out

def img_tensor_to_pil(img_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    img_np = img_tensor.permute(1, 2, 0).cpu().numpy()
    if mean is not None and std is not None:
        img_np = img_np * std + mean
    img_np = (img_np * 255).astype(np.uint8)
    img_np = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_np)


def get_collage(img_tensors, nrow=8):
    grid = vutils.make_grid(img_tensors, nrow=nrow, padding=2, normalize=False)
    return img_tensor_to_pil(grid)


def get_heatmap_image(numpy_array, mask=None, color_steps=8, resize_shape=None, limit=None):
    color_map = plt.get_cmap('RdBu_r', color_steps)
    if limit is not None:
        vmin, vmax = limit[0], limit[1]
        tmp_array = np.copy(numpy_array)
        tmp_array = np.clip(tmp_array, vmin, vmax)
        tmp_array = np.vstack([tmp_array, np.ones((1, tmp_array.shape[1])) * vmin])
        tmp_array = np.vstack([tmp_array, np.ones((1, tmp_array.shape[1])) * vmax])
        img_array = color_map(tmp_array)
        img_array = img_array[:-2, ...]
    else:
        img_array = color_map(numpy_array)
    if mask is not None:
        img_array[mask, :3] = 0
    if resize_shape is not None:
        img_array = resize(image=img_array,
                           output_shape=resize_shape, 
                           mode='edge',
                           preserve_range=True,
                           order=0)
    return Image.fromarray((img_array[..., :3] * 255).astype(np.uint8))
