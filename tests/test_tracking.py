"""Behavior tests for end to end mask propagation.

These are the core property checks the project is about:
  * a mask given only on the first frame propagates to later frames
  * the propagated mask follows the moving object
  * the propagated mask overlaps the object more than the background
"""

import torch

from src.tracker import VideoTracker
from src.video import make_moving_object_video, mask_iou, mask_object_overlap


def _centroid(mask: torch.Tensor):
    ys, xs = torch.where(mask > 0.5)
    if len(xs) == 0:
        return None
    return xs.float().mean().item(), ys.float().mean().item()


def test_first_frame_mask_is_preserved():
    frames, masks, _ = make_moving_object_video(num_frames=6, seed=0)
    tracker = VideoTracker()
    pred, _ = tracker.track(frames, masks[0])
    # frame 0 prediction equals the given mask exactly
    assert torch.equal(pred[0] > 0.5, masks[0] > 0.5)


def test_mask_propagates_to_every_later_frame():
    frames, masks, _ = make_moving_object_video(num_frames=8, velocity=(5, 0), seed=0)
    tracker = VideoTracker()
    pred, _ = tracker.track(frames, masks[0])
    # every later frame gets a non empty predicted mask
    for t in range(1, frames.shape[0]):
        assert (pred[t] > 0.5).sum().item() > 0, f"frame {t} mask vanished"


def test_propagated_mask_follows_the_moving_object():
    frames, masks, centers = make_moving_object_video(num_frames=8, velocity=(5, 0), seed=0)
    tracker = VideoTracker()
    pred, _ = tracker.track(frames, masks[0])

    # The predicted centroid x should advance across the clip, tracking the
    # object as it moves right.
    cx = []
    for t in range(frames.shape[0]):
        c = _centroid(pred[t])
        assert c is not None
        cx.append(c[0])
    assert cx[-1] > cx[0] + 10, "predicted mask did not travel with the object"

    # Predicted centroid should sit near the true object centroid each frame.
    for t in range(frames.shape[0]):
        gt_cx, gt_cy = centers[t]
        px, py = _centroid(pred[t])
        assert abs(px - gt_cx) <= 6, f"frame {t}: pred x {px:.1f} far from gt {gt_cx}"
        assert abs(py - gt_cy) <= 6, f"frame {t}: pred y {py:.1f} far from gt {gt_cy}"


def test_propagated_mask_overlaps_object_more_than_background():
    frames, masks, _ = make_moving_object_video(num_frames=8, velocity=(5, 0), seed=0)
    tracker = VideoTracker()
    pred, _ = tracker.track(frames, masks[0])

    for t in range(1, frames.shape[0]):
        on_obj, on_bg = mask_object_overlap(pred[t], masks[t])
        assert on_obj > on_bg, f"frame {t}: more mask on background ({on_bg}) than object ({on_obj})"
        assert on_obj > 0.6, f"frame {t}: only {on_obj:.2f} of mask on object"


def test_average_iou_is_reasonable():
    frames, masks, _ = make_moving_object_video(num_frames=8, velocity=(5, 0), seed=0)
    tracker = VideoTracker()
    pred, _ = tracker.track(frames, masks[0])
    ious = [mask_iou(pred[t], masks[t]) for t in range(1, frames.shape[0])]
    mean_iou = sum(ious) / len(ious)
    # The stand in encoder is not perfect, but propagation should clearly hold
    # the object rather than drift to noise.
    assert mean_iou > 0.5, f"mean IoU {mean_iou:.3f} too low; tracking is drifting"


def test_propagation_is_causal_first_frame_independent_of_future():
    # Truncating the clip must not change earlier predictions, since frame t
    # only ever attends to frames before it.
    frames, masks, _ = make_moving_object_video(num_frames=8, velocity=(5, 0), seed=0)
    tracker = VideoTracker()
    pred_full, _ = tracker.track(frames, masks[0])
    pred_short, _ = tracker.track(frames[:5], masks[0])
    for t in range(5):
        assert torch.equal(pred_full[t] > 0.5, pred_short[t] > 0.5)


def test_tracks_object_moving_in_a_different_direction():
    # Diagonal motion to confirm the tracker is not hard wired to one axis.
    frames, masks, centers = make_moving_object_video(
        num_frames=7, height=80, width=80, start_xy=(16, 16), velocity=(6, 6), seed=3
    )
    tracker = VideoTracker()
    pred, _ = tracker.track(frames, masks[0])
    for t in range(1, frames.shape[0]):
        on_obj, on_bg = mask_object_overlap(pred[t], masks[t])
        assert on_obj > on_bg
    c0 = _centroid(pred[0])
    cl = _centroid(pred[-1])
    assert cl[0] > c0[0] + 8 and cl[1] > c0[1] + 8
