import torch
import torch.nn as nn

# ============================================================
# ADAPTIVE I/P STREAMING WRAPPER
# core-agnostic: wrap any frozen image-to-image nn.Module and learn
# when to refresh (I-frame, full core) vs cheap P-frame delta update

class DeltaUpdater(nn.Module):
    """P-frame path: sparse residual correction of the cached output."""
    def __init__(self, in_ch=3, out_ch=3, base=16):
        super().__init__()
        self.out_ch = out_ch
        self.net = nn.Sequential(
            nn.Conv2d(in_ch + out_ch, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, out_ch + 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, g_prev):
        out = self.net(torch.cat([z, g_prev], 1))
        delta = torch.tanh(out[:, :self.out_ch])
        M = torch.sigmoid(out[:, self.out_ch:])
        return delta, M


class RefreshGate(nn.Module):
    """refresh probability from input change."""
    def __init__(self, in_ch=3, hid=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hid, 3, 2, 1), nn.GELU(),
            nn.Conv2d(hid, hid, 3, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(hid * 16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 2.0)

    def forward(self, z):
        return torch.sigmoid(self.net(z)).view(-1, 1, 1, 1)


class StreamingNet(nn.Module):
    def __init__(self, core, tau=0.5, in_ch=3, out_ch=3, clamp_out=True):
        super().__init__()
        self.core = core
        self.gate = RefreshGate(in_ch=in_ch)
        self.updater = DeltaUpdater(in_ch=in_ch, out_ch=out_ch)
        self.tau = tau
        self.clamp_out = clamp_out
        self.reset()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def reset(self):
        self.g_prev = None
        self.frame_prev = None
        self.core_calls = 0

    @torch.no_grad()
    def step(self, frame, force_refresh=False):
        """deployment path: the core runs ONLY on refresh frames"""
        B = frame.shape[0]
        z = (frame - self.frame_prev).abs() if self.frame_prev is not None else frame
        first = self.g_prev is None

        r = torch.ones(B, 1, 1, 1, device=frame.device) if first else self.gate(z)
        refresh = first or force_refresh or bool((r > self.tau).any())

        if refresh:
            with torch.autocast("cuda", enabled=frame.is_cuda):
                g = self.core(frame).float()
            self.core_calls += 1
        else:
            delta, M = self.updater(z, self.g_prev)
            g = self.g_prev + M * delta
        if self.clamp_out:
            g = g.clamp(0.0, 1.0)

        self.g_prev = g
        self.frame_prev = frame
        return g, r
