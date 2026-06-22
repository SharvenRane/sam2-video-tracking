"""Mask decoder.

The memory attention produces a soft membership value per feature token at the
encoder stride. The decoder turns that low resolution field into a full
resolution binary mask. SAM2 uses a transformer mask decoder with learned
upsampling. Here the decoding step is a deterministic upsample plus threshold,
which is the correct operation for this stand in setup and keeps the pipeline
offline. The interface matches a real decoder: soft logits at feature
resolution go in, a full resolution mask comes out.
"""

import torch
import torch.nn.functional as F


class MaskDecoder:
    def __init__(self, threshold: float = 0.5, smooth: bool = True):
        self.threshold = float(threshold)
        self.smooth = bool(smooth)

    @torch.no_grad()
    def decode(self, readout: torch.Tensor, feat_hw, out_hw):
        """Upsample token membership to a full resolution probability map.

        readout : (N,) membership in [0, 1] for N = Hf * Wf tokens in row major
        feat_hw : (Hf, Wf) spatial size of the feature grid
        out_hw  : (H, W) target full resolution

        Returns prob map (H, W) in [0, 1].
        """
        hf, wf = feat_hw
        h, w = out_hw
        grid = readout.view(1, 1, hf, wf)
        prob = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False)
        prob = prob[0, 0]
        if self.smooth:
            prob = self._box_blur(prob, k=3)
        return prob.clamp(0.0, 1.0)

    @torch.no_grad()
    def binarize(self, prob: torch.Tensor) -> torch.Tensor:
        return (prob >= self.threshold).to(torch.float32)

    @staticmethod
    def _box_blur(x: torch.Tensor, k: int = 3) -> torch.Tensor:
        pad = k // 2
        kernel = torch.ones(1, 1, k, k, dtype=x.dtype, device=x.device) / (k * k)
        xb = x.view(1, 1, *x.shape)
        xb = F.pad(xb, (pad, pad, pad, pad), mode="replicate")
        return F.conv2d(xb, kernel)[0, 0]
