"""Synthetic video generation and mask metrics for tests and demos.

We build a small video where a bright blob moves across a darker textured
background. The blob has a distinct color and texture so that an encoder which
groups locally coherent regions can tell it apart from the background. Each
frame ships with the ground truth object mask, which lets tests measure
overlap of a propagated mask against the true object.
"""

import numpy as np
import torch


def make_moving_object_video(
    num_frames: int = 8,
    height: int = 64,
    width: int = 64,
    radius: int = 8,
    start_xy=(14, 32),
    velocity=(5, 0),
    seed: int = 0,
):
    """Create a video of a moving disk on a textured background.

    Returns
    -------
    frames : torch.FloatTensor (T, 3, H, W) in [0, 1]
    masks  : torch.FloatTensor (T, H, W) in {0, 1}, ground truth object mask
    centers: list of (cx, cy) per frame
    """
    rng = np.random.default_rng(seed)

    # Static low contrast background texture, shared across frames so the only
    # thing that moves is the object.
    bg = rng.normal(0.35, 0.05, size=(height, width, 3)).astype(np.float32)
    bg = np.clip(bg, 0.0, 1.0)

    yy, xx = np.mgrid[0:height, 0:width]

    frames = np.zeros((num_frames, height, width, 3), dtype=np.float32)
    masks = np.zeros((num_frames, height, width), dtype=np.float32)
    centers = []

    cx0, cy0 = start_xy
    vx, vy = velocity

    for t in range(num_frames):
        cx = cx0 + vx * t
        cy = cy0 + vy * t
        cx = int(np.clip(cx, radius, width - radius - 1))
        cy = int(np.clip(cy, radius, height - radius - 1))
        centers.append((cx, cy))

        frame = bg.copy()
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2

        # Distinct bright reddish object with a little texture of its own.
        obj_color = np.array([0.95, 0.2, 0.2], dtype=np.float32)
        obj_tex = rng.normal(0.0, 0.02, size=(height, width, 3)).astype(np.float32)
        frame[disk] = np.clip(obj_color + obj_tex[disk], 0.0, 1.0)

        frames[t] = frame
        masks[t][disk] = 1.0

    frames_t = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
    masks_t = torch.from_numpy(masks).contiguous()
    return frames_t, masks_t, centers


def mask_iou(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Intersection over union of two binary masks."""
    pred = pred > 0.5
    gt = gt > 0.5
    inter = (pred & gt).sum().item()
    union = (pred | gt).sum().item()
    if union == 0:
        return 1.0
    return inter / union


def mask_object_overlap(pred: torch.Tensor, gt: torch.Tensor):
    """Compare how much of the prediction lands on object versus background.

    Returns (frac_on_object, frac_on_background) where the two fractions sum to
    one when the prediction is non empty. If the prediction is empty both are
    zero.
    """
    pred = pred > 0.5
    gt = gt > 0.5
    n = pred.sum().item()
    if n == 0:
        return 0.0, 0.0
    on_obj = (pred & gt).sum().item() / n
    on_bg = (pred & (~gt)).sum().item() / n
    return on_obj, on_bg
