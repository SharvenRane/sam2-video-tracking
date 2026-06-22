"""Video tracker that propagates a first frame mask across a clip.

This wires the encoder, memory bank, memory attention, and decoder into the
SAM2 style propagation loop:

  1. Encode the first frame and pool the user given mask down to the feature
     grid. Write that feature plus mask field into memory as the conditioning
     entry.
  2. For each later frame: encode it, read mask membership from memory by
     attention, decode to a full resolution mask, then write the new frame
     feature plus its predicted mask field back into memory so the object can
     keep being tracked as it moves.

The propagation is causal. Frame t only ever sees frames 0..t-1 in memory.
"""

import torch
import torch.nn.functional as F

from .encoder import TinyImageEncoder
from .memory import MemoryAttention, MemoryBank
from .decoder import MaskDecoder


class VideoTracker:
    def __init__(
        self,
        encoder: TinyImageEncoder = None,
        max_recent: int = 6,
        temperature: float = 0.01,
        threshold: float = 0.5,
    ):
        self.encoder = encoder if encoder is not None else TinyImageEncoder()
        self.attention = MemoryAttention(temperature=temperature)
        self.decoder = MaskDecoder(threshold=threshold)
        self.max_recent = max_recent

    @staticmethod
    def _pool_mask_to_grid(mask: torch.Tensor, feat_hw) -> torch.Tensor:
        """Average pool a full resolution mask down to the feature grid.

        mask : (H, W) in [0, 1]
        returns (Hf*Wf,) membership in [0, 1] in row major order.
        """
        hf, wf = feat_hw
        m = mask.view(1, 1, *mask.shape).float()
        pooled = F.interpolate(m, size=(hf, wf), mode="area")
        return pooled.view(-1).clamp(0.0, 1.0)

    @torch.no_grad()
    def _encode_tokens(self, frame: torch.Tensor):
        """Encode a single frame to (tokens, feat_hw).

        tokens : (Hf*Wf, D) L2 normalized feature tokens, row major
        """
        feat = self.encoder(frame.unsqueeze(0))      # (1, D, Hf, Wf)
        _, d, hf, wf = feat.shape
        tokens = feat[0].permute(1, 2, 0).reshape(hf * wf, d)
        return tokens, (hf, wf)

    @torch.no_grad()
    def track(self, frames: torch.Tensor, first_mask: torch.Tensor):
        """Propagate first_mask across all frames.

        frames     : (T, 3, H, W)
        first_mask : (H, W) binary mask for frame 0

        Returns
        -------
        pred_masks : (T, H, W) binary masks, frame 0 equals the given mask
        prob_maps  : (T, H, W) soft probability maps
        """
        assert frames.dim() == 4, "frames must be (T, 3, H, W)"
        t, _, h, w = frames.shape

        bank = MemoryBank(max_recent=self.max_recent)

        # Frame 0: write the conditioning entry from the user mask.
        tokens0, feat_hw = self._encode_tokens(frames[0])
        mask_grid0 = self._pool_mask_to_grid(first_mask, feat_hw)
        bank.add(tokens0, mask_grid0, frame_idx=0)

        pred_masks = torch.zeros(t, h, w)
        prob_maps = torch.zeros(t, h, w)
        pred_masks[0] = (first_mask > 0.5).float()
        prob_maps[0] = (first_mask > 0.5).float()

        for i in range(1, t):
            tokens, feat_hw = self._encode_tokens(frames[i])
            readout = self.attention.read(tokens, bank)             # (N,)
            prob = self.decoder.decode(readout, feat_hw, (h, w))    # (H, W)
            mask = self.decoder.binarize(prob)                      # (H, W)

            prob_maps[i] = prob
            pred_masks[i] = mask

            # Write the predicted mask field back into memory so the object can
            # be followed as it keeps moving. We use the token level readout,
            # not the upsampled mask, to stay at feature resolution.
            mem_mask = (readout >= self.decoder.threshold).float()
            bank.add(tokens, mem_mask, frame_idx=i)

        return pred_masks, prob_maps
