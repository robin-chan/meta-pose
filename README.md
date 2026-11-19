# Meta Pose: Detecting Pose Estimation Failures via Keypoint Self-Consistency


Keypoint-based pose estimators predict 2D keypoints independently and then recover the pose with PnP, so nothing forces the keypoints to describe a rigid object. Meta Pose checks this self-consistency with hand-crafted geometric features and a logistic-regression classifier that flags pose estimation failures (rotation error θ > τ). No retraining of the pose estimator is needed, only a small calibration set.

## Setup

```bash
conda create -n meta-pose python=3.10 pytorch=2.1.2 torchvision=0.16.2 pytorch-cuda=11.8 -c pytorch -c nvidia
conda activate meta-pose
conda install pytorch3d=0.7.5 -c conda-forge
pip install opencv-python==4.12.0.88 trimesh==4.11.0 pyrender scikit-image==0.25.2 matplotlib==3.10.8 \
            scikit-learn scipy easydict git+https://github.com/facebookresearch/segment-anything.git
```

If you hit numpy conflicts between PyTorch3D and OpenCV, try `pip install numpy==1.26.4`.

## Data

Place everything under `data/` (a symlink works):

```
data/
├── lmo/                         # LMO in BOP format, incl. models/
├── kpts_checkpoints/lmo.pt      # Stacked Hourglass keypoint detector weights
├── detect_checkpoints/          # object detector weights (optional, not used by the pipeline)
└── segmentation_checkpoints/sam_vit_b_01ec64.pth   # SAM ViT-B checkpoint
```

- LMO dataset: [BOP datasets](https://bop.felk.cvut.cz/datasets/)
- Keypoint detection checkpoints: [Google Drive](https://drive.google.com/drive/folders/1i9Y5lFm3jc2t8qtxoB-qQJEDLc0urZao?usp=sharing)
- SAM ViT-B: [sam_vit_b_01ec64.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)


## Usage

Run all commands from the repository root.

**1. Run the pose estimator and extract features.** For every annotated object this predicts keypoints, estimates the pose with PnP-RANSAC, renders it, re-detects keypoints on the render, and segments the object with SAM (prompted by the box). It writes `data/keypoints_datasets/<split>/keypoints_dataset_scene_<scene>.json`.

```bash
python keypoints_prediction.py --split test --scene 2 --device cuda:0
```

`--device cpu`/`cuda` uses the PyTorch3D renderer, and `--device mps` uses pyrender/trimesh. Reported results were produced with PyTorch3D. MPS gives slightly different features.

**2. Train and evaluate the failure classifier.** Each object is evaluated separately with reverse 5-fold cross-validation: train on one fold (20%) and test on the other four (80%). `--error` sets the failure threshold τ in degrees.

```bash
python meta_pose_ablation.py --error 5 --variant render-free full  # Meta Pose and Meta Pose–Full
python meta_pose_ablation.py --error 5 --single                    # feature ablation (also --leave_one_out, --exhaustive, --combos)
```

## Acknowledgements

The keypoint detection model and pose estimation pipeline are from [kschmeckpeper/keypoint-detection](https://github.com/kschmeckpeper/keypoint-detection). The network code in `models/` is taken from [yufu-wang/6D_Pose](https://github.com/yufu-wang/6D_Pose).

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{chan2027detecting,
  title     = {Detecting Pose Estimation Failures via Keypoint Self-Consistency},
  author    = {Chan, Robin},
  booktitle = {Proceedings of the International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027},
  note      = {To appear},
  eprint    = {2608.03516},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url       = {https://arxiv.org/abs/2608.03516}
}
```
