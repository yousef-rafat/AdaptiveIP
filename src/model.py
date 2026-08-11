import torch
import torch.nn as nn
import torch.nn.functional as F

class DilatedResBlock(nn.Module):
    def __init__(self, ch, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.norm1 = nn.GroupNorm(8, ch)
        self.act1 = nn.GELU()
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(8, ch)
        self.act2 = nn.GELU()

    def forward(self, x):
        r = x
        x = self.act1(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return self.act2(x + r)


class ConvGRUCell(nn.Module):
    def __init__(self, in_ch, hidden, k=3):
        super().__init__()
        self.Wz = nn.Conv2d(in_ch, hidden, k, padding=1); self.Uz = nn.Conv2d(hidden, hidden, k, padding=1)
        self.Wr = nn.Conv2d(in_ch, hidden, k, padding=1); self.Ur = nn.Conv2d(hidden, hidden, k, padding=1)
        self.Wh = nn.Conv2d(in_ch, hidden, k, padding=1); self.Uh = nn.Conv2d(hidden, hidden, k, padding=1)

    def forward(self, x, h):
        if h is None:
            h = torch.zeros(x.shape[0], self.Uz.out_channels, x.shape[2], x.shape[3], device=x.device)
        z = torch.sigmoid(self.Wz(x) + self.Uz(h))
        r = torch.sigmoid(self.Wr(x) + self.Ur(h))
        h_hat = torch.tanh(self.Wh(x) + r * self.Uh(h))
        return (1 - z) * h + z * h_hat


class CoarseGate(nn.Module):
    """Stage 1 ACROSS time: recurrent coarse gate at 32x32."""
    def __init__(self, in_ch=3, base=32, hidden=32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, hidden, 3, 2, 1), nn.GroupNorm(8, hidden), nn.GELU(),
        )
        self.cell = ConvGRUCell(hidden, hidden)
        self.head = nn.Conv2d(hidden, 1, 1)

    def forward(self, x64, h=None):
        h = self.cell(self.enc(x64), h)
        return torch.sigmoid(self.head(h)), h


class FineRefiner(nn.Module):
    """Stage 2 WITHIN frame: residual-guided learned interpolation at 512."""
    def __init__(self, in_ch=3, base=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2*in_ch + 1, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, base, 3, 2, 1), nn.GroupNorm(8, base), nn.GELU(),
            DilatedResBlock(base, 2),
            DilatedResBlock(base, 4),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(base, base//2, 3, 1, 1), nn.GroupNorm(8, base//2), nn.GELU(),
            nn.Conv2d(base//2, 1, 1),
        )

    def forward(self, res512, coarse_up):
        x = torch.cat([res512, coarse_up, res512 * coarse_up], 1)
        return torch.sigmoid(self.net(x))


class MirageNet(nn.Module):
    """Video-native soft two-stage spectral gate. Image = T=1 (h=None)."""
    def __init__(self, in_ch=3, base=32, hidden=32):
        super().__init__()
        self.coarse = CoarseGate(in_ch, base, hidden)
        self.fine = FineRefiner(in_ch, base)

    def forward(self, res512, h=None):
        c, h = self.coarse(F.max_pool2d(res512, 8), h)
        cu = F.interpolate(c, scale_factor=16, mode="bilinear", align_corners=False)
        return self.fine(res512, cu), c, h
