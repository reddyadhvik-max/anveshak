import numpy as np
import torch

from anveshak import infer


class Box(torch.nn.Module):
    """Fake head: one anchor whose box is the whole input image (xywh px)."""
    stride = torch.tensor([32.0])

    def forward(self, x):
        H, W = x.shape[2:]
        o = torch.zeros(1, 56, 1)
        o[0, :4, 0] = torch.tensor([W / 2, H / 2, W, H])
        return (o,)


def test_scaled_boxes_map_back(monkeypatch):
    monkeypatch.setattr(infer, "load_image", lambda p: torch.zeros(3, 64, 64))
    out = infer.forward(Box(), "x", "cpu", tta=True, scales=(1.0, 1.5))
    assert out.shape[1] == 8
    assert np.allclose(out[:4].T.numpy(), [[32, 32, 64, 64]] * 8)  # 96 px view divides back to 64
