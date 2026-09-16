import math
import torch
import torch.nn as nn
import torch.nn.functional as F

@torch.no_grad()
def block_flow(prev, cur, pool=4, win=16, conf_min=0.25):
    # cross-correlation on FFTs with confidence gate
    B, C, H, W = cur.shape
    def gray(x):
        return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]

    # turn to gray and apply a low-pass filter (reducing compute and removing color)
    g1 = F.avg_pool2d(gray(prev)[:, None], pool)[:, 0]
    g2 = F.avg_pool2d(gray(cur)[:, None], pool)[:, 0]

    # split the frames into windows of win*win for locality
    gh, gw = g1.shape[-2] // win, g1.shape[-1] // win
    g1, g2 = g1[:, :gh * win, :gw * win], g2[:, :gh * win, :gw * win]
    def wins(x):
        return x.reshape(B, gh, win, gw, win).permute(0, 1, 3, 2, 4).reshape(-1, win, win)
    v1, v2 = wins(g1), wins(g2)

    # remove the dc componenet so difference in light won't matter
    v1 = v1 - v1.mean((-2, -1), keepdim=True)
    v2 = v2 - v2.mean((-2, -1), keepdim=True)

    # use the cross-correlation in the freq domain
    corr = torch.fft.irfft2(torch.fft.rfft2(v2).conj() * torch.fft.rfft2(v1), s=(win, win))
    flat = corr.reshape(-1, win * win)
    k = flat.argmax(1)
    py, px = k // win, k % win
    def at(di, dj):                                # circular neighbor of the peak
        idx = ((py + di) % win) * win + ((px + dj) % win)
        return flat.gather(1, idx.unsqueeze(1)).squeeze(1)
    def subpx(a, b, d):                            # parabola on the correlation peak (a max)
        den = a - 2 * b + d
        off = torch.where(den < -1e-6, 0.5 * (a - d) / den.clamp_max(-1e-6),
                          torch.zeros_like(den))
        return off.clamp(-0.75, 0.75)

    # find the brightest pixel in the map (best shift discovered) and 
    # apply polynomial interpolation for smoothing (decreasing discretization error)
    peak = at(0, 0)
    oy = subpx(at(-1, 0), peak, at(1, 0))
    ox = subpx(at(0, -1), peak, at(0, 1))

    # handles circular wraping that occur in frequency domain
    py = py - torch.where(py > win // 2, win, 0)
    px = px - torch.where(px > win // 2, win, 0)
    flow = torch.stack([px + ox, py + oy], dim=1).view(B, gh, gw, 2).permute(0, 3, 1, 2)
    flow = flow * pool

    # get the peak and normalize it to remove the energy parts from influencing
    na = v1.reshape(v1.shape[0], -1).norm(dim=1)
    nb = v2.reshape(v2.shape[0], -1).norm(dim=1)
    conf = (peak / (na * nb + 1e-6)).view(B, gh, gw)   # normalized peak in [0, 1]
    flow = flow * (conf > conf_min).unsqueeze(1)       # weak windows -> 0 flow
    flow = F.interpolate(flow.float(), size=(H, W), mode="bilinear", align_corners=False)
    return flow, conf.mean((1, 2))

class DeltaUpdater(nn.Module):
    """P-frame path: sparse residual correction of the motion-compensated output."""
    def __init__(self, in_ch=3, out_ch=3, base=16):
        super().__init__()
        self.out_ch = out_ch
        self.net = nn.Sequential(
            nn.Conv2d(in_ch + out_ch, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, base, 3, 1, 1), nn.GroupNorm(8, base), nn.GELU(),
            nn.Conv2d(base, out_ch + 1, 1),
        )
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, g_prev):
        out = self.net(torch.cat([z, g_prev], 1))
        delta = torch.tanh(out[:, :self.out_ch])
        M = torch.sigmoid(out[:, self.out_ch:])
        return delta, M


class RefreshGate(nn.Module):
    """refresh probability from input change + motion vectors (fed by StreamingNet)."""
    def __init__(self, in_ch=3, hid=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hid, 3, 2, 1), nn.GELU(),
            nn.Conv2d(hid, hid, 3, 2, 1), nn.GELU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten(),
            nn.Linear(hid * 16, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        return torch.sigmoid(self.net(z)).view(-1, 1, 1, 1)


class StreamingNet(nn.Module):
    def __init__(self, core_fn, state_ch, size, in_ch=3, up_base=16, tau=0.5):
        super().__init__()
        self.core_fn = core_fn
        self.state_ch = state_ch
        self.size = size
        self.tau = tau
        self.gate = RefreshGate(in_ch=in_ch + 5)
        self.updater = DeltaUpdater(in_ch=in_ch, out_ch=state_ch, base=up_base)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, size),
                                torch.linspace(-1, 1, size), indexing="ij")
        self.register_buffer("base_grid", torch.stack([xs, ys], -1).unsqueeze(0))

        self.drift_scale = 4.0
        self.reset()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def reset(self):
        self.g_ref = None
        self.frame_prev = None
        self.core_calls = 0
        self.acc_flow = None
        self.acc_drift = None

    def gate_in(self, z, flow, acc_flow, conf, acc_drift):
        B = z.shape[0]
        f = torch.zeros_like(z[:, :2]) if flow is None else flow / 16.0
        st = (torch.zeros_like(z[:, :1]) if acc_flow is None else
              torch.log1p(acc_flow.abs().mean(1, keepdim=True).clamp(max=96)) / math.log(97))
        c = torch.ones(B, device=z.device) if conf is None else conf
        c = c.view(B, 1, 1, 1).expand(B, 1, z.shape[-2], z.shape[-1])
        d = (torch.zeros(B, device=z.device) if acc_drift is None else
             torch.log1p(acc_drift.clamp(max=64)) / math.log(65))
        d = d.view(B, 1, 1, 1).expand(B, 1, z.shape[-2], z.shape[-1])
        return torch.cat([z, f, st, c, d], 1)

    def warp(self, g, flow):
        """motion-compensate a cached state (aligned to frame t-1) onto frame t."""
        if flow is None:
            return g
        grid = self.base_grid + flow.permute(0, 2, 3, 1) * (2.0 / (self.size - 1))
        return F.grid_sample(g, grid, mode="bilinear",
                             padding_mode="border", align_corners=True)

    def resize(self, frame):
        return F.interpolate(frame.float(), size=(self.size, self.size),
                             mode="bilinear", align_corners=False)

    @torch.no_grad()
    def run_core(self, f01):
        if f01.dtype == torch.uint8:
            f01 = f01.float() / 255.0
        else:
            f01 = f01.float()
        return self.core_fn((f01 - self.mean) / self.std).float()

    @torch.no_grad()
    def step(self, frame01, force_refresh=False, tau=None):
        """deployment path: the core runs ONLY on refresh frames"""
        f = self.resize(frame01)
        z = (f - self.frame_prev).abs() if self.frame_prev is not None else f
        flow, conf = block_flow(self.frame_prev, f) if self.frame_prev is not None else (None, None)
        first = self.g_ref is None
        thr = self.tau if tau is None else tau
        if self.acc_drift is None:
            self.acc_drift = torch.zeros(f.shape[0], device=f.device)

        if first:
            r = torch.ones(f.shape[0], 1, 1, 1, device=f.device)
        else:
            r = self.gate(self.gate_in(z, flow, self.acc_flow, conf, self.acc_drift))
        refresh = first or force_refresh or bool((r > thr).any())

        if refresh:
            g = self.run_core(f)
            self.core_calls += 1
            self.g_ref = g
            self.acc_flow = torch.zeros(f.shape[0], 2, self.size, self.size, device=f.device)
            self.acc_drift = torch.zeros_like(self.acc_drift)
        else:
            self.acc_flow = self.acc_flow + flow
            g_anchor = self.warp(self.g_ref, self.acc_flow)
            delta, M = self.updater(z, g_anchor)
            g = g_anchor + M * delta
            self.acc_drift = self.acc_drift + \
                (M * delta).detach().abs().mean((1, 2, 3)) / self.drift_scale

        self.frame_prev = f
        return g, refresh
