# Code from here: https://github.com/yufu-wang/6D_Pose/blob/main/train/transforms.py
#  and from here: https://github.com/sailor-z/Unseen_Object_Pose/blob/main/core/dataset.py

from __future__ import division
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

class ToTensor:
    def __init__(self, downsample_mask=False):
        self.tt = transforms.ToTensor()
        self.downsample_mask = downsample_mask

    def __call__(self, sample):
        if 'image' in sample:
            sample['image'] = self.tt(sample['image'])
        if 'mask' in sample:
            if self.downsample_mask:
                sample['mask'] = self.tt(sample['mask'].resize((64,64), Image.ANTIALIAS))
            else:
                sample['mask'] = self.tt(sample['mask'])
        if 'in_mask' in sample:
            sample['in_mask'] = self.tt(sample['in_mask'])
        if 'keypoint_heatmaps' in sample:
            sample['keypoint_heatmaps'] =\
                torch.from_numpy(sample['keypoint_heatmaps'].astype(np.float32).transpose(2,0,1))
            sample['keypoint_locs'] =\
                torch.from_numpy(sample['keypoint_locs'].astype(np.float32))
            sample['visible_keypoints'] =\
                torch.from_numpy(sample['visible_keypoints'].astype(np.float32))
        if 'bb' in sample:
            if type(sample['bb']) == list or type(sample['bb']) == tuple:
                sample['bb'] = torch.tensor(sample['bb'])
            else:
                sample['bb'] = torch.from_numpy(sample['bb'])
        if 'keypoints' in sample:
            sample['keypoints'] = torch.from_numpy(sample['keypoints'].astype(np.float32))

        # COCO related terms
        if 'boxes' in sample:
            if type(sample['boxes']) == list:
                sample['boxes'] = torch.tensor(sample['boxes']).float()
            else:
                sample['boxes'] = torch.from_numpy(sample['boxes']).float()
        if 'labels' in sample:
            sample['labels'] = torch.tensor(sample['labels']).long()
        if 'image_id' in sample:
            sample['image_id'] = torch.tensor(sample['image_id']).long()
        if 'area' in sample:
            sample['area'] = torch.tensor(sample['area'])
        if 'iscrowd' in sample:
            sample['iscrowd'] = torch.tensor(sample['iscrowd']).byte()
        return sample

class Normalize:
    def __call__(self, sample):
        sample['image'] = 2*(sample['image']-0.5)
        if 'in_mask' in sample:
            sample['in_mask'] = 2*(sample['in_mask']-0.5)
        return sample

class AffineCrop():
    def __init__(self, out_size=256, scale_factor=0.10, rotation_factor=45, dialation=0.25):
        self.out_size = out_size
        self.sf = scale_factor
        self.rf = rotation_factor
        self.df = dialation

        self.dst = self.init_dst()

    def __call__(self, sample):
        img = sample['image']
        bbox = sample['bb']

        transform = self.crop_augment(bbox)
        new_img = cv2.warpAffine(np.array(img), transform, 
                (self.out_size, self.out_size), flags=cv2.INTER_LINEAR)
        sample['image'] = Image.fromarray(new_img)
        
        if 'keypoints' in sample:
            keypoints = sample['keypoints'].copy()
            vis = keypoints[:,2]>1e-6
            keypoints[vis, :2] = keypoints[vis, :2] @ transform[:,:2].T + transform[:,2] 
            sample['keypoints'] = keypoints

        return sample


    def init_dst(self):
        dst_s = self.out_size
        dst_c = np.array([dst_s*0.5, dst_s*0.5])

        dst_dir1 = np.array([0, dst_s * -0.5], np.float32)
        dst_dir2 = np.array([dst_s * -0.5, 0], np.float32)

        # three points for affine transform
        dst = np.zeros((3, 2), dtype=np.float32)
        dst[0, :] = dst_c
        dst[1, :] = dst_c + dst_dir1
        dst[2, :] = dst_c + dst_dir2

        return np.float32(dst)


    def crop_augment(self, bbox):

        c = np.array([bbox[0] + bbox[2]*0.5,
                      bbox[1] + bbox[3]*0.5])
        s = np.maximum(bbox[2], bbox[3]) * (1 + self.df)


        rand_s = s * np.clip(np.random.randn() * self.sf+1, 
                             1-self.sf, 1+self.sf)
        rand_r = np.clip(np.random.randn() * self.rf, 
                         -self.rf*2, self.rf*2) if np.random.random() <= 0.5 else 0
        rand_r = np.pi * rand_r / 180
        R = np.array([[np.cos(rand_r), -np.sin(rand_r)],
                      [np.sin(rand_r),  np.cos(rand_r)]])

        src_s = rand_s
        src_c = c
        src_dir1 = R @ np.array([0, src_s * -0.5])
        src_dir2 = R @ np.array([src_s * -0.5, 0])

        # three points for affine transform
        src = np.zeros((3, 2), dtype=np.float32)
        src[0, :] = src_c
        src[1, :] = src_c + src_dir1
        src[2, :] = src_c + src_dir2
      
        transform = cv2.getAffineTransform(np.float32(src), self.dst)

        return transform


def heatmaps_to_locs(heatmaps, thresh=0.1, return_vals=False):
    vals, uv = torch.max(heatmaps.view(heatmaps.shape[0], 
                                    heatmaps.shape[1], 
                                    heatmaps.shape[2]*heatmaps.shape[3]), 2)
    
    uv *= (vals > thresh).type(torch.long) 
    rows = uv / heatmaps.shape[3]
    cols = uv % heatmaps.shape[3]

    locs = torch.stack([cols, rows], 2).cpu().type(torch.float)
    vals[vals<thresh] = 0
    if return_vals:
        return locs, vals
    else:
        return locs


def get_view_kpts(bbox, crop_kpts, crop_size=256, crop_dialation=0.25):
    if type(bbox) is not torch.Tensor:
        bbox = torch.tensor(bbox)
        
    x,y,w,h = bbox
    center = torch.tensor([x+w/2, y+h/2])
    scale = torch.max(w,h) * (1+crop_dialation)
    rescale = scale /crop_size
    ul = center - scale/2
    
    if crop_kpts.shape[1] == 2:
        view_kpts = crop_kpts * rescale + torch.tensor([ul[0],ul[1]])
    elif crop_kpts.shape[1] == 3:
        view_kpts = crop_kpts * rescale + torch.tensor([ul[0],ul[1],0])
    
    return view_kpts


def resize_pad(im, dim):
    _, h, w = im.shape
    im = transforms.functional.resize(im, int(dim * min(w, h) / max(w, h)))
    left = int(np.ceil((dim - im.shape[2]) / 2))
    right = int(np.floor((dim - im.shape[2]) / 2))
    top = int(np.ceil((dim - im.shape[1]) / 2))
    bottom = int(np.floor((dim - im.shape[1]) / 2))
    im = transforms.functional.pad(im, (left, top, right, bottom))
    return im

def crop(img, bbx):
    if len(img.shape) < 4:
        crop_img = img[int(bbx[1]):int(bbx[3]), int(bbx[0]):int(bbx[2])]
    else:
        crop_img = [img[i, int(bbx[i, 1]):int(bbx[i, 3]), int(bbx[i, 0]):int(bbx[i, 2])] for i in range(img.shape[0])]
    return crop_img


def resize_pad_numpy(img, dim, pad_value=0):
    """
    Resize an image to fit inside a dim x dim square while preserving
    aspect ratio, then pad to make it exactly dim x dim.

    Args:
        img (np.ndarray): Input image of shape (H, W, C)
        dim (int): Target size
        pad_value (int or tuple): Padding value (default: 0 = black)

    Returns:
        np.ndarray: Output image of shape (dim, dim, C)
    """
    h, w, c = img.shape

    # Scale so that the longer side becomes dim
    scale = dim / max(h, w)
    new_h = int(round(h * scale))
    new_w = int(round(w * scale))

    # Resize
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Compute padding
    pad_h = dim - new_h
    pad_w = dim - new_w

    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    # Pad (cv2 expects BGR but padding is agnostic)
    padded = cv2.copyMakeBorder(
        resized,
        top, bottom, left, right,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_value
    )

    return padded
    