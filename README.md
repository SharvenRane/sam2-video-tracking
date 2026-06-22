# sam2-video-tracking

Propagate a segmentation mask across the frames of a video using a SAM2 style
memory approach. You give a mask on the first frame and the tracker carries it
forward, following the object as it moves, without being told where the object
goes.

The point of this repo is the architecture, not a giant checkpoint. The real
SAM2 model leans on a heavy pretrained backbone that you would have to
download. To keep everything offline and testable I swapped that one piece for
a tiny fixed convolutional encoder. Every other part, the memory bank, the
memory attention, the causal propagation loop, and the mask decoder, is the
real mechanism.

## How it works

SAM2 treats video tracking as a memory problem. Frames that already have a mask
get written into a memory bank, and a new frame attends back into that memory
to recover where the object is now. This repo follows the same shape.

1. **Encoder** (`src/encoder.py`). A small convolutional trunk maps a frame to
   a dense feature grid at stride four, then L2 normalizes each feature vector
   so attention becomes cosine similarity. The weights are fixed and never
   trained. This is the stand in for the large pretrained backbone, kept tiny
   so tests run on CPU with nothing to download.

2. **Memory bank** (`src/memory.py`). Each stored frame becomes a set of
   feature tokens plus a per token value saying whether that location was
   inside the object. The bank always keeps the first frame, which carries the
   user mask, and a short window of the most recent frames. That mirrors the
   conditioning frame plus recent frames idea in SAM2.

3. **Memory attention** (`src/memory.py`). A new frame's tokens attend over all
   memory tokens by cosine similarity. The attention weights are used to read
   back the stored mask membership, so a token that looks like a remembered
   object token inherits a high membership value. This step has no trained
   parameters, just scaled softmax attention.

4. **Mask decoder** (`src/decoder.py`). The membership field lives at the
   coarse feature resolution. The decoder upsamples it to full resolution,
   lightly smooths it, and thresholds it into a binary mask.

5. **Tracker** (`src/tracker.py`). The propagation loop is causal. Frame zero
   is written from the given mask. Each later frame reads from memory, predicts
   its mask, then writes its own feature plus predicted mask back into memory
   so the object can keep being followed as it drifts across the scene. Frame t
   only ever sees frames before it.

## The synthetic video

`src/video.py` builds a small clip where a bright disk moves across a static
textured background. Every frame ships with a ground truth object mask, which
is what the tests measure against. Nothing in the tracker is told the motion;
it has to recover it from feature similarity alone.

## Running the demo

```
python demo.py
```

On the default clip (a disk moving right across eight frames) one run produced:

```
frame  gt_center   pred_px   IoU    on_object  on_background
   0    (14, 32)      197   1.000    1.000      0.000
   1    (19, 32)      172   0.724    0.901      0.099
   2    (24, 32)      179   0.757    0.905      0.095
   3    (29, 32)      143   0.692    0.972      0.028
   4    (34, 32)      162   0.760    0.957      0.043
   5    (39, 32)      176   0.727    0.892      0.108
   6    (44, 32)      179   0.741    0.894      0.106
   7    (49, 32)      138   0.667    0.971      0.029
```

Frame zero is the mask you provide, so its IoU is one by construction. After
that the mask keeps following the object: the predicted region sits mostly on
the object (the on_object column stays near nine in ten) and only a small
fraction lands on background. These are numbers from one local run on the
synthetic clip, not a benchmark claim.

## Running the tests

```
pip install -r requirements.txt
pytest tests/ -q
```

The suite has two halves. `tests/test_components.py` checks each block in
isolation: encoder shapes and determinism, the memory bank window policy,
attention reading the right membership back, the decoder upsampling, and the
metrics. `tests/test_tracking.py` checks the behavior that matters: the first
frame mask is preserved, it propagates to every later frame, the propagated
mask travels with the moving object, and it overlaps the object more than the
background. There is also a causality check and a diagonal motion case so the
tracker is not quietly hard wired to one direction.

Everything runs on CPU with tiny synthetic tensors. No API keys, no large
downloads.

## Layout

```
src/
  encoder.py   tiny fixed feature encoder (the stand in)
  memory.py    memory bank and memory attention read out
  decoder.py   upsample and threshold to a full resolution mask
  tracker.py   causal first frame to whole clip propagation loop
  video.py     synthetic moving object clips and mask metrics
tests/
  test_components.py   block level unit tests
  test_tracking.py     end to end propagation behavior
demo.py
```

## What is real and what is a stand in

Real: the memory bank policy, the attention based mask read out, the causal
propagation loop, the decode to full resolution, and the metrics. Stand in:
only the feature encoder, which is a small fixed CNN in place of a large
pretrained backbone. Swapping in a real backbone means replacing
`TinyImageEncoder` with something that returns the same kind of normalized
feature grid. The rest of the pipeline does not change.
