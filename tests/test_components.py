"""Unit tests for the individual building blocks."""

import torch
import torch.nn.functional as F

from src.encoder import TinyImageEncoder
from src.memory import MemoryBank, MemoryAttention
from src.decoder import MaskDecoder
from src.video import make_moving_object_video, mask_iou, mask_object_overlap


def test_encoder_shapes_and_stride():
    enc = TinyImageEncoder(in_channels=3, feat_dim=32, stride=4)
    x = torch.rand(2, 3, 64, 64)
    out = enc(x)
    assert out.shape == (2, 32, 16, 16)


def test_encoder_is_deterministic():
    e1 = TinyImageEncoder(seed=7)
    e2 = TinyImageEncoder(seed=7)
    x = torch.rand(1, 3, 32, 32)
    assert torch.allclose(e1(x), e2(x))


def test_encoder_outputs_unit_norm_tokens():
    enc = TinyImageEncoder()
    x = torch.rand(1, 3, 64, 64)
    out = enc(x)[0]  # (D, H, W)
    norms = out.pow(2).sum(dim=0).sqrt()
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_encoder_is_frozen():
    enc = TinyImageEncoder()
    assert all(not p.requires_grad for p in enc.parameters())


def test_memory_bank_keeps_first_and_windows_recent():
    bank = MemoryBank(max_recent=2)
    feat = torch.zeros(4, 8)
    bank.add(feat, torch.zeros(4), frame_idx=0)   # first
    bank.add(feat, torch.zeros(4), frame_idx=1)
    bank.add(feat, torch.zeros(4), frame_idx=2)
    bank.add(feat, torch.zeros(4), frame_idx=3)   # pushes out frame 1
    idxs = [e.frame_idx for e in bank.entries()]
    assert idxs[0] == 0          # first frame always retained
    assert idxs[-1] == 3         # most recent retained
    assert len(bank) == 3        # first plus window of 2


def test_memory_attention_reads_back_membership():
    # Two clearly separated memory tokens, one object one background.
    obj = F.normalize(torch.tensor([[1.0, 0.0]]), dim=1)
    bg = F.normalize(torch.tensor([[0.0, 1.0]]), dim=1)
    mem_feat = torch.cat([obj, bg], dim=0)
    mem_mask = torch.tensor([1.0, 0.0])
    bank = MemoryBank()
    bank.add(mem_feat, mem_mask, frame_idx=0)

    att = MemoryAttention(temperature=0.05)
    query = torch.cat([obj, bg], dim=0)   # ask about an object and a bg token
    readout = att.read(query, bank)
    assert readout[0] > 0.9   # object query reads object membership
    assert readout[1] < 0.1   # background query reads background membership


def test_memory_attention_empty_bank_raises():
    att = MemoryAttention()
    try:
        att.read(torch.zeros(1, 4), MemoryBank())
        assert False, "expected ValueError on empty bank"
    except ValueError:
        pass


def test_decoder_upsamples_to_full_resolution():
    dec = MaskDecoder(threshold=0.5)
    readout = torch.zeros(16)
    readout[5] = 1.0  # one hot active token
    prob = dec.decode(readout, feat_hw=(4, 4), out_hw=(32, 32))
    assert prob.shape == (32, 32)
    assert prob.max().item() <= 1.0 and prob.min().item() >= 0.0
    mask = dec.binarize(prob)
    assert mask.max().item() == 1.0  # active token becomes foreground


def test_decoder_all_zero_gives_empty_mask():
    dec = MaskDecoder(threshold=0.5)
    prob = dec.decode(torch.zeros(16), feat_hw=(4, 4), out_hw=(20, 20))
    mask = dec.binarize(prob)
    assert mask.sum().item() == 0.0


def test_metrics_iou_and_overlap():
    a = torch.zeros(8, 8)
    a[2:6, 2:6] = 1.0
    assert mask_iou(a, a) == 1.0

    gt = torch.zeros(8, 8)
    gt[2:6, 2:6] = 1.0
    pred = torch.zeros(8, 8)
    pred[2:6, 2:4] = 1.0  # inside object
    pred[2:6, 6:8] = 1.0  # outside object
    on_obj, on_bg = mask_object_overlap(pred, gt)
    assert abs(on_obj - 0.5) < 1e-6
    assert abs(on_bg - 0.5) < 1e-6


def test_video_generation_mask_follows_object():
    frames, masks, centers = make_moving_object_video(num_frames=5, velocity=(5, 0), seed=0)
    assert frames.shape == (5, 3, 64, 64)
    assert masks.shape == (5, 64, 64)
    # ground truth mask centroid should move with the configured velocity
    xs = []
    for t in range(5):
        ys, xx = torch.where(masks[t] > 0.5)
        xs.append(xx.float().mean().item())
    for t in range(1, 5):
        assert xs[t] > xs[t - 1]   # object moves to the right
