import os
import cv2
import json
import torch
import argparse
import time
import numpy as np

from torchvision import transforms
from easydict import EasyDict as edict

from models import StackedHourglass
from datasets.linemod_dataset import LinemodOccluded
from utils.pose_opt import PnP_ransac
from utils.pytorch3d_renderer import Pytorch3dRenderer
from utils.trimesh_renderer import trimesh_renderer
from utils.helpers import projection_world_to_image, reprojection_error, rotation_angle
from utils.transforms import ToTensor, Normalize, AffineCrop, heatmaps_to_locs, get_view_kpts
from utils.silhouette import silhouette_from_sam, one_directional_chamfer_distance, coverage_ratio


#——————————————————————————————————————————#
# Keypoint Prediction & 6D Pose Estimation #
#——————————————————————————————————————————#

def predict_2D_keypoints_per_object(image, box, model, obj_kptid, transform):
    device = next(model.parameters()).device

    # preprocess input
    input_crop = {'image': image, 'bb': box}
    input_crop = transform(input_crop)

    # predict keypoints
    with torch.no_grad():
        batch = input_crop['image'][None].to(device)
        output = model(batch)
        output = output[-1].cpu()

    # extract keypoints
    kpt_start, kpt_end = obj_kptid
    heatmaps_pred = output[[0], kpt_start:kpt_end, :, :]

    kpts_pred, confs = heatmaps_to_locs(heatmaps_pred, return_vals=True)
    confs = confs[0]
    kpts_pred = kpts_pred[0]

    crop_kpts = kpts_pred * (256/64)
    view_kpts = get_view_kpts(box, crop_kpts)
    view_kpts = view_kpts.numpy() # final 2D keypoints prediction
    return view_kpts, confs.numpy()


def create_keypoints_dataset_per_scene(args):
    
    # unpack arguments
    kpts3d = args.kpts3d
    obj2kptid = args.obj2kptid
    device = args.device
    dataset = args.dataset
    checkpoint_path = args.checkpoint_path
    split = args.split
    scene = args.scene
    
    # initate keypoint detector
    state_dict = torch.load(checkpoint_path, map_location=device)['stacked_hg']
    n_kpts = sum(len(kpts3d[k]) for k in obj2kptid.keys()) # 76
    detector = StackedHourglass(out_channels=n_kpts).to(device).eval()
    detector.load_state_dict(state_dict)

    # initate renderer
    if args.device == 'mps':
        renderer = trimesh_renderer(img_w=640, img_h=480)
    else:
        renderer = Pytorch3dRenderer(img_size=(480, 640), mesh_scale=0.001, device=device)

    # input transformation
    transform_list = []
    transform_list.append(AffineCrop(out_size=256, scale_factor=0, rotation_factor=0, dialation=0.25))
    transform_list.append(ToTensor())
    transform_list.append(Normalize())
    transform = transforms.Compose(transform_list)

    # keys of data to store
    per_object_keys = [
        'scene_indices',
        'kpts_2d_pred',
        'kpts_2d_repr',
        'kpts_2d_pred_render',
        'kpts_2d_pred_dist_mask',
        'kpts_2d_gt',
        'Rvecs_pred',
        'Rvecs_gt',
        'tvecs_pred',
        'tvecs_gt',
        'confidences_pred',
        'confidences_pred_render',
        'reprojection_errors',
        'rotation_errors',
        'silhouette_chamfer',
        'silhouette_coverage',
    ]

    # initialize dictionary
    keypoints_dataset = {
        obj_id: {key: [] for key in per_object_keys}
        for obj_id in obj2kptid.keys()
    }

    # iterate over all images of the selected scene
    times = []
    last_iter_time = time.time()
    for idx in dataset.__filter_by_scene__(scene_id=scene):
        sample = dataset[idx]

        # collect data
        im = sample['im']
        K = sample['K']
        objects = sample['labels']
        boxes = sample['boxes']
        Rs = sample['Rs']
        ts = sample['ts']

        # iterate over all objects in the image
        for obj, box, R, t in zip(objects, boxes, Rs, ts):

            # skip objects without keypoint annotations
            if obj not in obj2kptid:
                continue

            # 2D keypoints prediction
            kpts_2d_pred, confidences_pred = predict_2D_keypoints_per_object(
                im, box, detector, obj2kptid[obj], transform
            )

            # 2D keypoints reprojection from 3D keypoints and pose estimate using PnP
            kpts_h = np.hstack([kpts_2d_pred, np.ones([len(kpts_2d_pred), 1])]).astype(np.double)
            R_, t_ = PnP_ransac(K, kpts_h, kpts3d[obj], confidences_pred, conf_thresh=0.1)
            kpts_2d_repr = projection_world_to_image(kpts3d[obj], R_, t_, K)

            # 2D ground truth keypoints
            kpts_2d_gt = projection_world_to_image(kpts3d[obj], R, t, K)

            # reprojection and rotation error
            reproj_error = reprojection_error(kpts_2d_gt, kpts_2d_repr)
            rotation_error = rotation_angle(R, R_, degrees=True)

            # handle symmetric LineMod objects
            if dataset.label2name[obj] in ['glue', 'eggbox']:
                R_z_180 = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
                rotation_angle_z_180 = rotation_angle(R, R_ @ R_z_180, degrees=True)
                if rotation_angle_z_180 < rotation_error:
                    R_ = R_ @ R_z_180
                    rotation_error = rotation_angle_z_180

            # render object predicted pose and ground truth pose
            pred_render, _, pred_mask = renderer.render_one(R_, t_, K, dataset.mesh_collection[obj])

            # 2D keypoints inside rendered object mask
            dist_in = cv2.distanceTransform(pred_mask.astype(np.uint8), cv2.DIST_L2, 5)
            dist_out = cv2.distanceTransform(1 - pred_mask.astype(np.uint8), cv2.DIST_L2, 5)
            signed_dist_map = dist_in - dist_out
            h, w = pred_mask.shape
            kpts_xy = np.rint(kpts_2d_pred).astype(int)
            kpts_xy[:, 0] = np.clip(kpts_xy[:, 0], 0, w - 1)
            kpts_xy[:, 1] = np.clip(kpts_xy[:, 1], 0, h - 1)
            signed_dist_to_boundary = signed_dist_map[kpts_xy[:, 1], kpts_xy[:, 0]]
            
            # 2D keypoints prediction on rendered image
            pred_box = cv2.boundingRect(pred_mask.astype(np.uint8))
            kpts_2d_pred_render, confidences_render = predict_2D_keypoints_per_object(
                pred_render, pred_box, detector, obj2kptid[obj], transform
            )

            # silhouette masks similarity metrics
            silhouette_mask = silhouette_from_sam(im, box)
            chamfer = one_directional_chamfer_distance(silhouette_mask, pred_mask)
            coverage = coverage_ratio(silhouette_mask, pred_mask, epsilon=2.0)

            iter_elapsed_time = time.time() - last_iter_time
            last_iter_time = time.time()
            times.append(iter_elapsed_time)

            print(f"idx {idx:4d} object {obj:3d}: "
                f"reprojection_error = {reproj_error:8.4f}, "
                f"rotation_error = {rotation_error:8.4f}, "
                f"silhouette_chamfer = {chamfer:8.4f}, "
                f"silhouette_coverage = {coverage:8.4f}, "
                f"iteration_time = {times[-1]:8.4f}s")

            # store keypoints data
            keypoints_dataset[obj]['scene_indices'].append(idx)
            keypoints_dataset[obj]['kpts_2d_pred'].append(kpts_2d_pred.tolist())
            keypoints_dataset[obj]['kpts_2d_repr'].append(kpts_2d_repr.tolist())
            keypoints_dataset[obj]['kpts_2d_pred_render'].append(kpts_2d_pred_render.tolist())
            keypoints_dataset[obj]['kpts_2d_pred_dist_mask'].append(signed_dist_to_boundary.tolist())
            keypoints_dataset[obj]['kpts_2d_gt'].append(kpts_2d_gt.tolist())
            keypoints_dataset[obj]['Rvecs_pred'].append(np.squeeze(cv2.Rodrigues(R_)[0]).tolist())
            keypoints_dataset[obj]['Rvecs_gt'].append(np.squeeze(cv2.Rodrigues(R)[0]).tolist())
            keypoints_dataset[obj]['tvecs_pred'].append(t_.tolist())
            keypoints_dataset[obj]['tvecs_gt'].append(t.tolist())
            keypoints_dataset[obj]['confidences_pred'].append(confidences_pred.tolist())
            keypoints_dataset[obj]['confidences_pred_render'].append(confidences_render.tolist())
            keypoints_dataset[obj]['reprojection_errors'].append(reproj_error)
            keypoints_dataset[obj]['rotation_errors'].append(rotation_error)
            keypoints_dataset[obj]['silhouette_chamfer'].append(chamfer)
            keypoints_dataset[obj]['silhouette_coverage'].append(coverage)

    # create directory if it does not exist
    save_dir = f'data/keypoints_datasets/{split}'
    os.makedirs(save_dir, exist_ok=True)

    # save keypoints dataset
    save_path = os.path.join(save_dir, f'keypoints_dataset_scene_{scene}.json')
    with open(save_path, 'w') as outfile:
        json.dump(keypoints_dataset, outfile, indent=4)
    print(f"Keypoints dataset saved to {save_path}")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description='Meta Pose Classification')
    parser.add_argument('--split', type=str, default='test', help='Dataset split')
    parser.add_argument('--scene', type=int, default=2, help='Scene ID')
    parser.add_argument('--device', type=str, default='cpu', help='Device')
    args = edict(vars(parser.parse_args()))

    lmo_dataset = LinemodOccluded(
        root_dir='data/lmo',
        # split='train_pbr',
        # split='train',
        # split='test',
        # split='test_bop',
        split=args.split,
        use_trimesh=args.device == 'mps',  # use trimesh renderer if mps
    )
    print(lmo_dataset)
    print(f"Using device: {args.device}")

    with open('datasets/kpts3d.json', 'r') as infile:
        kpts3d = json.load(infile)['lmo']
        kpts3d = {int(k): np.array(v) for k, v in kpts3d.items()}

    kpts_checkpoint_path = 'data/kpts_checkpoints/{}.pt'.format('lmo')
    obj2kptid = {1: (0, 9), 5: (9, 17), 6: (17, 27), 8: (27, 38), 9: (38, 47), 10: (47, 56), 11: (56, 66), 12: (66, 76)}

    # args.device = device
    args.dataset = lmo_dataset
    args.checkpoint_path = kpts_checkpoint_path
    object.__setattr__(args, 'kpts3d', kpts3d)
    object.__setattr__(args, 'obj2kptid', obj2kptid)

    create_keypoints_dataset_per_scene(args)
