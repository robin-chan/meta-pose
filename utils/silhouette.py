"""
mask_utils.py

Utilities for obtaining an observed object silhouette via SAM (guided by a
predicted bounding box) and comparing it against a rendered silhouette using
occlusion-robust, one-directional distance metrics (Chamfer distance and
coverage ratio).

Typical usage
-------------
    from mask_utils import silhouette_from_sam, one_directional_chamfer_distance, coverage_ratio

    observed_mask = silhouette_from_sam(crop_image, box_xywh)
    chamfer = one_directional_chamfer_distance(observed_mask, render_mask)
    coverage = coverage_ratio(observed_mask, render_mask, epsilon=2.0)
"""

import numpy as np
import cv2
import torch
from PIL import Image
from scipy.spatial.distance import cdist
from segment_anything import sam_model_registry, SamPredictor

__all__ = [
    "silhouette_from_sam",
    "one_directional_chamfer_distance",
    "coverage_ratio",
]

# ---------------------------------------------------------------------------
# SAM model setup (lazy-loaded on first call to silhouette_from_sam)
# ---------------------------------------------------------------------------


_DEFAULT_DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
_DEFAULT_SAM_CHECKPOINT = "data/segmentation_checkpoints/sam_vit_b_01ec64.pth"
_DEFAULT_MODEL_TYPE = "vit_b"

_predictor = None          # cached SamPredictor instance
_predictor_key = None      # (checkpoint, device, model_type) the cache was built with


def _get_predictor(checkpoint=None, device=None, model_type=None):
    """
    Load the SAM model and wrap it in a SamPredictor, once, and reuse it on
    subsequent calls as long as checkpoint/device/model_type don't change.
    If any of them differ from the cached instance, the model is reloaded.

    Parameters
    ----------
    checkpoint : str, optional
        Path to the SAM checkpoint. Defaults to _DEFAULT_SAM_CHECKPOINT.
    device : str, optional
        Torch device string (e.g. "mps", "cuda", "cpu"). Defaults to
        _DEFAULT_DEVICE (mps if available, else cpu).
    model_type : str, optional
        SAM model registry key (e.g. "vit_b", "vit_l", "vit_h").
        Defaults to _DEFAULT_MODEL_TYPE.
    """
    global _predictor, _predictor_key

    checkpoint = checkpoint or _DEFAULT_SAM_CHECKPOINT
    device = device or _DEFAULT_DEVICE
    model_type = model_type or _DEFAULT_MODEL_TYPE
    key = (checkpoint, device, model_type)

    if _predictor is None or _predictor_key != key:
        sam = sam_model_registry[model_type](checkpoint=checkpoint).to(device=device)
        _predictor = SamPredictor(sam)
        _predictor_key = key

    return _predictor


def silhouette_from_sam(pil_image, box_xywh, checkpoint=None, device=None, model_type=None):
    """
    Segment the object inside `box_xywh` using SAM, box-prompted.

    Parameters
    ----------
    pil_image : PIL.Image
        Image (or crop) containing the object.
    box_xywh : sequence of 4 numbers
        Bounding box as (x, y, w, h).
    checkpoint : str, optional
        Path to a SAM checkpoint, overriding the default. Passing a
        different checkpoint/device/model_type than the currently cached
        predictor triggers a reload.
    device : str, optional
        Torch device string (e.g. "mps", "cuda", "cpu"), overriding the default.
    model_type : str, optional
        SAM model registry key (e.g. "vit_b", "vit_l", "vit_h"), overriding the default.

    Returns
    -------
    np.ndarray
        (H, W) uint8 binary mask, 1 = object, 0 = background.
    """
    predictor = _get_predictor(checkpoint=checkpoint, device=device, model_type=model_type)
    img = np.array(pil_image.convert("RGB"))
    predictor.set_image(img)

    x, y, w, h = box_xywh
    box_xyxy = np.array([x, y, x + w, y + h])

    mask, score, _ = predictor.predict(box=box_xyxy, multimask_output=False)
    return mask[0].astype(np.uint8)


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _contour_points(mask):
    """Extract (N, 2) array of contour (x, y) points from a binary mask."""
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if len(contours) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return np.concatenate([c.reshape(-1, 2) for c in contours], axis=0).astype(np.float64)


def _nearest_distances(mask_source, mask_target):
    """Nearest-neighbor distance from each mask_source contour point to
    mask_target's contour. Returns None if either mask is empty."""
    pts_src = _contour_points(mask_source)
    pts_tgt = _contour_points(mask_target)
    if len(pts_src) == 0 or len(pts_tgt) == 0:
        return None
    return cdist(pts_src, pts_tgt).min(axis=1)


# ---------------------------------------------------------------------------
# Distance metrics
# ---------------------------------------------------------------------------

def one_directional_chamfer_distance(mask_source, mask_target):
    """
    One-directional Chamfer distance from mask_source's contour to
    mask_target's contour: for every boundary point in mask_source, find the
    distance to the nearest boundary point in mask_target, then average.

    Use mask_source=observed mask, mask_target=rendered mask to avoid
    penalizing "missing" render boundary caused by occlusion.

    Parameters
    ----------
    mask_source : (H, W) array-like, binary (nonzero = foreground)
    mask_target : (H, W) array-like, binary (nonzero = foreground)

    Returns
    -------
    float
        Mean nearest-neighbor distance in pixels. Returns np.inf if either
        mask has no foreground pixels (empty contour).
    """
    dists = _nearest_distances(mask_source, mask_target)
    if dists is None:
        return np.inf
    return float(dists.mean())


def coverage_ratio(mask_source, mask_target, epsilon=1.0):
    """
    Fraction of mask_source's contour points that lie within `epsilon`
    pixels of mask_target's contour.

    Use mask_source=observed mask, mask_target=rendered mask: this measures
    how much of the observed silhouette is well-explained by the rendered
    pose, without penalizing render boundary that's simply not visible due
    to occlusion (a one-directional, threshold-based version of Chamfer).

    Parameters
    ----------
    mask_source : (H, W) array-like, binary (nonzero = foreground)
    mask_target : (H, W) array-like, binary (nonzero = foreground)
    epsilon : float
        Distance threshold in pixels for counting a point as "matched".

    Returns
    -------
    float
        Fraction in [0, 1] of mask_source's contour points with nearest-
        neighbor distance to mask_target's contour <= epsilon.
        Returns 0.0 if either mask is empty (no foreground pixels).
    """
    dists = _nearest_distances(mask_source, mask_target)
    if dists is None:
        return 0.0
    return float((dists <= epsilon).mean())


# usage example:
# from mask_utils import silhouette_from_sam, one_directional_chamfer_distance, coverage_ratio

# observed_mask = silhouette_from_sam(crop_image, box_xywh)
# chamfer = one_directional_chamfer_distance(observed_mask, render_mask)
# coverage = coverage_ratio(observed_mask, render_mask, epsilon=1.0)