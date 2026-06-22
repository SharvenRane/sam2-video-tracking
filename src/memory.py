"""Memory bank and memory attention.

This is the heart of the SAM2 style approach. Each frame that has a known or
predicted mask is written into a memory bank as a set of spatial tokens. Every
token carries the frame feature at that location together with a scalar that
says whether the location was inside the object mask. When a new frame
arrives, its feature tokens attend over the memory tokens by feature
similarity, and they read back the mask membership of the most similar memory
locations. That read out becomes the conditioning signal the decoder turns
into a mask.

There are no learned parameters in the attention here. The similarity is plain
scaled cosine attention, which is correct and runs offline. The architecture
(write features plus mask into memory, read them back by attention on a later
frame) is the real SAM2 mechanism.
"""

from dataclasses import dataclass, field
from typing import List

import torch
import torch.nn.functional as F


@dataclass
class MemoryEntry:
    """One frame stored in memory.

    feat   : (N, D) L2 normalized feature tokens for the frame
    mask   : (N,)   mask membership in [0, 1] aligned to feat tokens
    frame_idx : index of the frame this entry came from
    """

    feat: torch.Tensor
    mask: torch.Tensor
    frame_idx: int


@dataclass
class MemoryBank:
    """Fixed capacity store of recent frames plus the first frame.

    SAM2 keeps the conditioning (first) frame plus a short window of recent
    frames. We mirror that: the first written entry is always retained and the
    rest follow a most recent window.
    """

    max_recent: int = 6
    _first: MemoryEntry = field(default=None, repr=False)
    _recent: List[MemoryEntry] = field(default_factory=list)

    def reset(self):
        self._first = None
        self._recent = []

    def add(self, feat: torch.Tensor, mask: torch.Tensor, frame_idx: int):
        entry = MemoryEntry(feat=feat.detach(), mask=mask.detach(), frame_idx=frame_idx)
        if self._first is None:
            self._first = entry
            return
        self._recent.append(entry)
        if len(self._recent) > self.max_recent:
            self._recent.pop(0)

    def entries(self) -> List[MemoryEntry]:
        out = []
        if self._first is not None:
            out.append(self._first)
        out.extend(self._recent)
        return out

    def __len__(self) -> int:
        return len(self.entries())


class MemoryAttention:
    """Read mask membership for query tokens by attending over memory.

    Given query feature tokens for the current frame and a memory bank, compute
    scaled cosine attention from each query token to every memory token, then
    use the attention weights to average the memory mask values. The result is
    a soft mask logit field for the current frame before any decoding.
    """

    def __init__(self, temperature: float = 0.01):
        # Lower temperature sharpens attention toward the most similar memory
        # tokens. Cosine similarities live in [-1, 1], so a small temperature
        # is needed to make the softmax selective.
        self.temperature = float(temperature)

    @torch.no_grad()
    def read(self, query_feat: torch.Tensor, bank: MemoryBank) -> torch.Tensor:
        """Return per query soft mask membership in [0, 1], shape (Nq,)."""
        entries = bank.entries()
        if len(entries) == 0:
            raise ValueError("memory bank is empty; write the first frame mask first")

        mem_feat = torch.cat([e.feat for e in entries], dim=0)   # (M, D)
        mem_mask = torch.cat([e.mask for e in entries], dim=0)   # (M,)

        # Cosine similarity since both sides are L2 normalized.
        sim = query_feat @ mem_feat.t()                          # (Nq, M)
        attn = F.softmax(sim / self.temperature, dim=1)          # (Nq, M)
        readout = attn @ mem_mask                                # (Nq,)
        return readout.clamp(0.0, 1.0)
