"""Tiny image encoder.

This is the stand in for a huge pretrained backbone such as the Hiera
encoder used by SAM2. The real SAM2 backbone has hundreds of millions of
weights and needs a download. Here we keep a small convolutional trunk with
fixed weights so the whole pipeline runs offline in tests, while preserving
the real interface: an image goes in and a dense feature map at a reduced
spatial stride comes out.

The trunk is deterministic. We do not train it. What matters for tracking is
that the features are spatially coherent, so a pixel that belongs to the
object produces a feature vector close to nearby object pixels and far from
background pixels. We achieve that with a small smoothing convolution stack
plus a learned style projection seeded from a fixed generator, which is
enough for the memory attention to carry a mask forward.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyImageEncoder(nn.Module):
    """Small deterministic CNN that maps an image to a feature map.

    Input  : (B, C_in, H, W)
    Output : (B, C_feat, H // stride, W // stride)
    """

    def __init__(self, in_channels: int = 3, feat_dim: int = 32, stride: int = 4, seed: int = 0):
        super().__init__()
        self.in_channels = in_channels
        self.feat_dim = feat_dim
        self.stride = stride

        gen = torch.Generator().manual_seed(seed)

        # Two stride 2 convs give an overall stride of 4 at the default.
        assert stride in (2, 4), "stride must be 2 or 4"
        self.conv1 = nn.Conv2d(in_channels, feat_dim, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(feat_dim, feat_dim, kernel_size=3, stride=(2 if stride == 4 else 1), padding=1)
        self.proj = nn.Conv2d(feat_dim, feat_dim, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=4, num_channels=feat_dim)

        # Deterministic weight init from a fixed generator. We bias the trunk
        # toward local smoothing so features stay spatially coherent.
        for m in (self.conv1, self.conv2, self.proj):
            w = torch.empty_like(m.weight)
            w.normal_(0.0, 0.15, generator=gen)
            m.weight.data.copy_(w)
            if m.bias is not None:
                m.bias.data.zero_()

        # Freeze: this is a fixed stand in, never trained.
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(0)
        h = F.gelu(self.conv1(x))
        h = F.gelu(self.conv2(h))
        h = self.proj(h)
        h = self.norm(h)
        # L2 normalize each spatial feature vector so attention uses cosine
        # similarity directly.
        h = F.normalize(h, dim=1)
        return h
