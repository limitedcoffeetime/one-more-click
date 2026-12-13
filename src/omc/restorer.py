"""Clean-up filter applied after VQ decoding: a small residual conv net shared by all images. SAM stays frozen."""
import torch.nn as nn


class Restorer(nn.Module):
    def __init__(self, c: int = 256, h: int = 96, depth: int = 2):
        super().__init__()
        layers = [nn.Conv2d(c, h, 1), nn.GELU()]
        for _ in range(depth):
            layers += [nn.Conv2d(h, h, 3, padding=1), nn.GELU()]
        layers.append(nn.Conv2d(h, c, 1))
        self.f = nn.Sequential(*layers)
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)

    def forward(self, x):
        return x + self.f(x)


def load(path, device):
    """Load a filter saved with its shape (dict with h, depth, state) or a bare state dict (h=96, depth=2)."""
    import torch

    ck = torch.load(path, map_location=device)
    if "state" in ck:
        net = Restorer(h=ck["h"], depth=ck["depth"])
        net.load_state_dict(ck["state"])
    else:
        net = Restorer()
        net.load_state_dict(ck)
    return net.to(device).eval()
