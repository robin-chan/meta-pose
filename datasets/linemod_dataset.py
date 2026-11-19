import os
import json
import trimesh
import numpy as np

from PIL import Image
from glob import glob
from pytorch3d.io import IO
from collections import namedtuple
from torch.utils.data import Dataset

class LinemodOccluded(Dataset):
    
    LinemodOccludedClass = namedtuple("LinemodClass", ['name', 'label', 'eval', 'color'])
    info = [
        LinemodOccludedClass("ape",          1,  True, (255, 255, 25)),
        LinemodOccludedClass("benchwise",    2, False, (0, 0, 0)),
        LinemodOccludedClass("bowl",         3, False, (0, 0, 0)),
        LinemodOccludedClass("camera",       4, False, (0, 0, 0)),
        LinemodOccludedClass("can",          5,  True, (0, 130, 200)),
        LinemodOccludedClass("cat",          6,  True, (245, 130, 48)),
        LinemodOccludedClass("cup",          7, False, (0, 0, 0)),
        LinemodOccludedClass("driller",      8,  True, (145, 30, 180)),
        LinemodOccludedClass("duck",         9,  True, (70, 240, 240)),
        LinemodOccludedClass("eggbox",      10,  True, (240, 50, 230)),
        LinemodOccludedClass("glue",        11,  True, (210, 245, 60)),
        LinemodOccludedClass("holepuncher", 12,  True, (250, 190, 212)),
        LinemodOccludedClass("iron",        13, False, (0, 0, 0)),
        LinemodOccludedClass("lamp",        14, False, (0, 0, 0)),
        LinemodOccludedClass("phone",       15, False, (0, 0, 0)),
    ]

    label2color = {item.label: item.color for item in info}
    label2name = {item.label: item.name for item in info}
    eval_labels = [item.label for item in info if item.eval]
    eval_label2idx = {label: idx for idx, label in enumerate(eval_labels)}

    def __init__(self, root_dir, split='test',
                 keypoints_3D_models_path='kpts3d.json', 
                 return_mode='image-wise', 
                 use_trimesh=False):
        self.root_dir = root_dir
        self.split = split
        self.return_mode = return_mode
        self.db = self.gather_data()
        file_dir = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(file_dir, keypoints_3D_models_path), 'r') as infile:
            self.keypoints_3d_models = json.load(infile)['lmo']
        self.name = 'lmo'
        self.load_rendered_models(use_trimesh=use_trimesh)

    def gather_data(self):
        """
        gather data per image from all LinemodOccluded files
        returns dictionary consisting of lists in which each item is associated with one image
        description of dictionary keys:
        * 'scenes': scene in which the input image is captured
        * 'rgb_paths': absolute path to input image
        * 'image_ids': identifier of the image in the scene
        * 'K': camera intrinsics corresponding to input image
        * 'Rs': entries of rotation matrices for the objects in the input image
        * 'ts': entries of translation vectors for the objects in the input image
        * 'boxes': bounding box coordinates in XYWH format for the objects in the input image
        * 'labels': semantic identifier for the objects in the input image
        * 'visib_fracts': fraction of visible pixels of the objects within the image
        """
        data_keys = {'scenes', 'rgb_paths', 'image_ids', 'K', 'Rs', 'ts', 'boxes', 'labels', 'visib_fracts'}
        data = {key: [] for key in data_keys}
        data_dir = os.path.join(self.root_dir, self.split)
        filetype = '.jpg' if self.split == 'train_pbr' else '.png'
        
        # loop over all scenes
        for scene_dir in sorted(glob(data_dir + '/*')):
            rgb_dir = os.path.join(scene_dir, 'rgb')
            scene_id = int(os.path.basename(scene_dir))
            with open(os.path.join(scene_dir, 'scene_camera.json')) as f:
                scene_camera = json.load(f)
            with open(os.path.join(scene_dir, 'scene_gt.json')) as f:
                scene_gt = json.load(f)
            with open(os.path.join(scene_dir, 'scene_gt_info.json')) as f:
                scene_gt_info = json.load(f)

            # load data for each image in the scene
            scene_rgb_paths = sorted(glob(rgb_dir + f'/*{filetype}'))
            scene_image_ids = [int(os.path.basename(item).split('.')[0]) for item in scene_rgb_paths]
            scenes = [scene_id] * len(scene_rgb_paths)
            scene_camera_intrinsics = [scene_camera[str(i)]['cam_K'] for i in scene_image_ids]
            scene_rotations, scene_translations, scene_labels = [], [], []
            scene_bounding_boxes, scene_visible_fracts = [], []
            for i in scene_image_ids:
                image_rotations, image_translations, image_labels = [], [], []
                image_bounding_boxes, image_visible_fracts = [], []
                for gt_pose, gt_meta in zip(scene_gt[str(i)], scene_gt_info[str(i)]):
                    if not -1 in gt_meta['bbox_obj']:
                        image_rotations.append(gt_pose['cam_R_m2c'])
                        image_translations.append(gt_pose['cam_t_m2c'])
                        image_labels.append(gt_pose['obj_id'])
                        image_bounding_boxes.append(gt_meta['bbox_obj'])
                        image_visible_fracts.append(gt_meta['visib_fract'])
                scene_rotations.append(image_rotations)
                scene_translations.append(image_translations)
                scene_labels.append(image_labels)
                scene_bounding_boxes.append(image_bounding_boxes)
                scene_visible_fracts.append(image_visible_fracts)

            # store loaded data
            data['scenes'].extend(scenes)
            data['rgb_paths'].extend(scene_rgb_paths)
            data['image_ids'].extend(scene_image_ids)
            data['K'].extend(scene_camera_intrinsics)
            data['Rs'].extend(scene_rotations)
            data['ts'].extend(scene_translations)
            data['labels'].extend(scene_labels)
            data['boxes'].extend(scene_bounding_boxes)
            data['visib_fracts'].extend(scene_visible_fracts)
            
        return data

    def load_rendered_models(self, use_trimesh=False):
        """load meshes of CAD models of the Linemod objects"""
        obj_dir = os.path.join(self.root_dir, 'models')
        objfiles = sorted(glob(obj_dir + '/*.ply'))
        objids = [int(file.split('_')[-1].split('.')[0]) for file in objfiles]

        # load meshes of CAD models
        self.mesh_collection = {}
        if use_trimesh:
            for objid, objfile in zip(objids, objfiles):
                self.mesh_collection[objid] = trimesh.load(objfile)
        else:
            for objid, objfile in zip(objids, objfiles):
                self.mesh_collection[objid] = IO().load_mesh(objfile)

    def __repr__(self):
        sep = '=============================\n'
        line1 = f'LineMod Occluded {self.split} data\n'
        line2 = f'loaded from: {self.root_dir}\n'
        line3 = f'number of images: {len(self.db["rgb_paths"])}\n'
        return sep + line1 + line2 + line3 + sep

    def __len__(self):
        return len(self.db['rgb_paths'])

    def __getitem__(self, idx):
        
        # one item per image
        if self.return_mode == 'image-wise':
            im_path = self.db['rgb_paths'][idx]
            rgb_image = Image.open(im_path).convert('RGB')
            K = np.array(self.db['K'][idx]).reshape(3,3)
            Rs = [np.array(R).reshape(3,3) for R in self.db['Rs'][idx]]
            ts = [np.array(t) for t in self.db['ts'][idx]]
            labels = self.db['labels'][idx]
            boxes = self.db['boxes'][idx]
            visible_fract = self.db['visib_fracts'][idx]
            scene_id = self.db['scenes'][idx]
            image_id = self.db['image_ids'][idx]
            return {'im_path': im_path, 'im': rgb_image, 'K': K, 'Rs': Rs, 'ts': ts, 
                    'labels': labels, 'boxes': boxes, 'visib_fracts': visible_fract,
                    'scene_id': scene_id, 'image_id': image_id}
        
        # TODO: one item per object
        elif self.return_mode == 'object-wise':
            pass
    
    def __check__(self):
        all_good = True
        l = len(self.db['rgb_paths'])
        print('Quick dataset check\n===================') 
        for k, v in self.db.items():
            print(f'length {k:<13}: {len(v)}')
            if len(v) != l:
                all_good = False
                print(f'Problem with key {k}')
        if all_good:
            print('Seems all good.\n')

    def __find_idx__(self, scene_id, image_id):
        for index, (run_scene, run_image) in enumerate(zip(self.db['scenes'], self.db['image_ids'])):
            if run_scene == scene_id and run_image == image_id:
                return index
        return None

    def __get_class_color__(self, label):
        return self.label2color[label]
    
    def __filter_by_scene__(self, scene_id):
        indices = [i for i, scene in enumerate(self.db['scenes']) if scene == scene_id]
        return indices
    
    def __filter_by_object__(self, object_label):
        indices = [i for i, labels in enumerate(self.db['labels']) if object_label in labels]
        return indices