"""Tiny demo: propagate a first frame mask across a synthetic clip.

Run with:  python demo.py
Prints, per frame, how much of the propagated mask lands on the object versus
the background and the IoU against ground truth. No downloads, runs on CPU.
"""

from src.tracker import VideoTracker
from src.video import make_moving_object_video, mask_iou, mask_object_overlap


def main():
    frames, masks, centers = make_moving_object_video(
        num_frames=8, velocity=(5, 0), seed=0
    )
    tracker = VideoTracker()
    pred, _ = tracker.track(frames, masks[0])

    print("frame  gt_center   pred_px   IoU    on_object  on_background")
    for t in range(frames.shape[0]):
        iou = mask_iou(pred[t], masks[t])
        on_obj, on_bg = mask_object_overlap(pred[t], masks[t])
        px = int((pred[t] > 0.5).sum())
        print(
            f"{t:>4}   {str(centers[t]):>9}   {px:>6}   {iou:0.3f}    "
            f"{on_obj:0.3f}      {on_bg:0.3f}"
        )


if __name__ == "__main__":
    main()
