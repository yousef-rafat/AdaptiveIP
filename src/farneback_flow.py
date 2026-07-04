import torch
import triton
import triton.language as tl
import torch.nn.functional as F

def precompute_poly_weights(poly_n, poly_sigma, device):
    rad = poly_n // 2
    y, x = torch.meshgrid(
        torch.arange(-rad, rad + 1, dtype=torch.float32),
        torch.arange(-rad, rad + 1, dtype=torch.float32),
        indexing='ij'
    )
    w = torch.exp(-(x**2 + y**2) / (2 * poly_sigma**2))
    basis = torch.stack([torch.ones_like(x), x, y, x*x, x*y, y*y], dim=0)
    flat = basis.reshape(6, -1)
    wflat = w.reshape(-1)
    G = (flat * wflat[None, :]) @ flat.T
    # Removed 1e-6 to exactly match OpenCV's analytical inversion
    g_inv = torch.linalg.inv(G).contiguous()
    wb = (w[None, :, :] * basis).contiguous()
    return g_inv.to(device), wb.to(device)

def precompute_flow_weights(winsize, device):
    return torch.ones(winsize, winsize, dtype=torch.float32, device=device) / (winsize * winsize)

@triton.jit
def poly_expand_fused_kernel(img1_ptr, img2_ptr, out_ptr, ginv_ptr, wb_ptr,
                             H, W, H_pad, W_pad, RAD,
                             s_img1_b, s_img2_b, s_out_b,
                             POLY_N: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    off_h = tl.arange(0, BH)
    off_w = tl.arange(0, BW)
    gh = pid_h * BH + off_h[:, None]
    gw = pid_w * BW + off_w[None, :]
    
    # Safe mask and clamped indices for writing
    mask = (gh < H) & (gw < W)
    gh_safe = tl.minimum(gh, H - 1)
    gw_safe = tl.minimum(gw, W - 1)

    ph = gh + RAD
    pw = gw + RAD

    img1_ptr_b = img1_ptr + pid_b * s_img1_b
    img2_ptr_b = img2_ptr + pid_b * s_img2_b
    out_ptr_b = out_ptr + pid_b * s_out_b

    b_sum_0 = tl.zeros((BH, BW), dtype=tl.float32)
    b_sum_3 = tl.zeros((BH, BW), dtype=tl.float32)
    b_sum_4 = tl.zeros((BH, BW), dtype=tl.float32)
    b_sum_5 = tl.zeros((BH, BW), dtype=tl.float32)
    b_diff_1 = tl.zeros((BH, BW), dtype=tl.float32)
    b_diff_2 = tl.zeros((BH, BW), dtype=tl.float32)

    for dy in range(-RAD, RAD + 1):
        for dx in range(-RAD, RAD + 1):
            # No mask needed due to dynamic shape padding
            pix1 = tl.load(img1_ptr_b + (ph + dy) * W_pad + (pw + dx))
            pix2 = tl.load(img2_ptr_b + (ph + dy) * W_pad + (pw + dx))

            pix_sum = (pix1 + pix2) * 0.5
            pix_diff = (pix1 - pix2) * 0.5

            widx = (dy + RAD) * POLY_N + (dx + RAD)
            w0 = tl.load(wb_ptr + 0 * POLY_N * POLY_N + widx)
            w1 = tl.load(wb_ptr + 1 * POLY_N * POLY_N + widx)
            w2 = tl.load(wb_ptr + 2 * POLY_N * POLY_N + widx)
            w3 = tl.load(wb_ptr + 3 * POLY_N * POLY_N + widx)
            w4 = tl.load(wb_ptr + 4 * POLY_N * POLY_N + widx)
            w5 = tl.load(wb_ptr + 5 * POLY_N * POLY_N + widx)

            b_sum_0 += w0 * pix_sum
            b_sum_3 += w3 * pix_sum
            b_sum_4 += w4 * pix_sum
            b_sum_5 += w5 * pix_sum
            b_diff_1 += w1 * pix_diff
            b_diff_2 += w2 * pix_diff

    g30 = tl.load(ginv_ptr + 3*6 + 0)
    g33 = tl.load(ginv_ptr + 3*6 + 3)
    g35 = tl.load(ginv_ptr + 3*6 + 5)
    out_0 = g30*b_sum_0 + g33*b_sum_3 + g35*b_sum_5

    g44 = tl.load(ginv_ptr + 4*6 + 4)
    out_1 = (g44 * b_sum_4) * 0.5

    g50 = tl.load(ginv_ptr + 5*6 + 0)
    g53 = tl.load(ginv_ptr + 5*6 + 3)
    g55 = tl.load(ginv_ptr + 5*6 + 5)
    out_2 = g50*b_sum_0 + g53*b_sum_3 + g55*b_sum_5

    g11 = tl.load(ginv_ptr + 1*6 + 1)
    g12 = tl.load(ginv_ptr + 1*6 + 2)
    out_3 = g11*b_diff_1 + g12*b_diff_2

    g21 = tl.load(ginv_ptr + 2*6 + 1)
    g22 = tl.load(ginv_ptr + 2*6 + 2)
    out_4 = g21*b_diff_1 + g22*b_diff_2

    # Use clamped indices to avoid out-of-bounds writes
    tl.store(out_ptr_b + 0 * H * W + gh_safe * W + gw_safe, out_0, mask=mask)
    tl.store(out_ptr_b + 1 * H * W + gh_safe * W + gw_safe, out_1, mask=mask)
    tl.store(out_ptr_b + 2 * H * W + gh_safe * W + gw_safe, out_2, mask=mask)
    tl.store(out_ptr_b + 3 * H * W + gh_safe * W + gw_safe, out_3, mask=mask)
    tl.store(out_ptr_b + 4 * H * W + gh_safe * W + gw_safe, out_4, mask=mask)


@triton.jit
def flow_solve_kernel(c_ptr, flow_in_ptr, flow_out_ptr, fw_ptr, H, W, H_pad, W_pad, RAD,
                      s_c_b, s_f_b,
                      WIN: tl.constexpr, BH: tl.constexpr, BW: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    pid_b = tl.program_id(2)

    off_h = tl.arange(0, BH)
    off_w = tl.arange(0, BW)
    gh = pid_h * BH + off_h[:, None]
    gw = pid_w * BW + off_w[None, :]
    mask = (gh < H) & (gw < W)
    gh_safe = tl.minimum(gh, H - 1)
    gw_safe = tl.minimum(gw, W - 1)

    ph = gh + RAD
    pw = gw + RAD

    c_ptr_b = c_ptr + pid_b * s_c_b
    flow_in_ptr_b = flow_in_ptr + pid_b * s_f_b
    flow_out_ptr_b = flow_out_ptr + pid_b * s_f_b

    A11_sum = tl.zeros((BH, BW), dtype=tl.float32)
    A12_sum = tl.zeros((BH, BW), dtype=tl.float32)
    A22_sum = tl.zeros((BH, BW), dtype=tl.float32)
    b1_sum = tl.zeros((BH, BW), dtype=tl.float32)
    b2_sum = tl.zeros((BH, BW), dtype=tl.float32)

    for dy in range(-RAD, RAD + 1):
        for dx in range(-RAD, RAD + 1):
            fw = tl.load(fw_ptr + (dy + RAD) * WIN + (dx + RAD))

            nh = ph + dy
            nw = pw + dx

            # NO MASKS! Perfectly vectorized loads. Zero-padding guarantees correctness.
            n_A11 = tl.load(c_ptr_b + 0 * H_pad * W_pad + nh * W_pad + nw)
            n_A12 = tl.load(c_ptr_b + 1 * H_pad * W_pad + nh * W_pad + nw)
            n_A22 = tl.load(c_ptr_b + 2 * H_pad * W_pad + nh * W_pad + nw)
            n_b1  = tl.load(c_ptr_b + 3 * H_pad * W_pad + nh * W_pad + nw)
            n_b2  = tl.load(c_ptr_b + 4 * H_pad * W_pad + nh * W_pad + nw)

            fx_n = tl.load(flow_in_ptr_b + 0 * H_pad * W_pad + nh * W_pad + nw)
            fy_n = tl.load(flow_in_ptr_b + 1 * H_pad * W_pad + nh * W_pad + nw)

            b1 = n_b1 - n_A11 * fx_n - n_A12 * fy_n
            b2 = n_b2 - n_A12 * fx_n - n_A22 * fy_n

            A11_sum += fw * n_A11
            A12_sum += fw * n_A12
            A22_sum += fw * n_A22
            b1_sum += fw * b1
            b2_sum += fw * b2

    det = A11_sum * A22_sum - A12_sum * A12_sum
    valid_det = det > 1e-4
    safe_det = tl.where(valid_det, det, 1.0)
    inv_det = 1.0 / safe_det

    u = (A22_sum * b1_sum - A12_sum * b2_sum) * inv_det
    v = (A11_sum * b2_sum - A12_sum * b1_sum) * inv_det

    u = tl.where(valid_det, u, 0.0)
    v = tl.where(valid_det, v, 0.0)

    tl.store(flow_out_ptr_b + 0 * H * W + gh_safe * W + gw_safe, u, mask=mask)
    tl.store(flow_out_ptr_b + 1 * H * W + gh_safe * W + gw_safe, v, mask=mask)


# =============================================================================
# Wrapper (Batched)
# =============================================================================

class FarnebackTriton:
    def __init__(self, pyr_scale=0.4, levels=2, winsize=11, iterations=1,
                 poly_n=5, poly_sigma=1.1, device='cuda'):
        self.pyr_scale = pyr_scale
        self.levels = levels
        self.winsize = winsize
        self.iterations = iterations
        self.poly_n = poly_n
        self.poly_sigma = poly_sigma
        self.device = device
        self.rad = poly_n // 2
        self.rad_flow = winsize // 2
        self.BH = 32
        self.BW = 32

        self.ginv, self.wb = precompute_poly_weights(poly_n, poly_sigma, device)
        self.fw = precompute_flow_weights(winsize, device)
        self._mesh_cache = {}

    def _get_mesh(self, H, W):
        key = (H, W)
        if key not in self._mesh_cache:
            gy, gx = torch.meshgrid(
                torch.arange(H, dtype=torch.float32, device=self.device),
                torch.arange(W, dtype=torch.float32, device=self.device),
                indexing='ij'
            )
            self._mesh_cache[key] = (gy[None], gx[None])
        return self._mesh_cache[key]

    def _poly_expand_fused(self, img1, img2):
        B, H, W = img1.shape
        RAD = self.rad
        BH, BW = self.BH, self.BW
        
        # Dynamic shape padding to completely avoid out-of-bounds memory reads
        H_pad_bh = (H + BH - 1) // BH * BH
        W_pad_bw = (W + BW - 1) // BW * BW
        H_pad = H_pad_bh + 2 * RAD
        W_pad = W_pad_bw + 2 * RAD

        # Reflect padding for image, padded to perfect block multiples
        img1_pad = F.pad(img1[:, None], (RAD, RAD + W_pad_bw - W, RAD, RAD + H_pad_bh - H), mode='reflect')
        img2_pad = F.pad(img2[:, None], (RAD, RAD + W_pad_bw - W, RAD, RAD + H_pad_bh - H), mode='reflect')
        
        out = torch.empty((B, 5, H, W), dtype=torch.float32, device=img1.device)
        grid = (triton.cdiv(H, BH), triton.cdiv(W, BW), B)
        
        poly_expand_fused_kernel[grid](
            img1_pad, img2_pad, out, self.ginv, self.wb,
            H, W, H_pad, W_pad, RAD,
            img1_pad.stride(0), img2_pad.stride(0), out.stride(0),
            POLY_N=self.poly_n, BH=BH, BW=BW, num_warps=8
        )
        return out

    def _solve_flow(self, coeffs, flow_in):
        B, _, H, W = coeffs.shape
        RAD = self.rad_flow
        BH, BW = self.BH, self.BW
        
        H_pad_bh = (H + BH - 1) // BH * BH
        W_pad_bw = (W + BW - 1) // BW * BW
        H_pad = H_pad_bh + 2 * RAD
        W_pad = W_pad_bw + 2 * RAD

        # Zero-pad to eliminate all boundary masks in the kernel loop
        coeffs_pad = F.pad(coeffs, (RAD, RAD + W_pad_bw - W, RAD, RAD + H_pad_bh - H), mode='constant', value=0.0)
        flow_in_pad = F.pad(flow_in, (RAD, RAD + W_pad_bw - W, RAD, RAD + H_pad_bh - H), mode='constant', value=0.0)
        
        flow_out = torch.empty((B, 2, H, W), dtype=torch.float32, device=coeffs.device)
        grid = (triton.cdiv(H, BH), triton.cdiv(W, BW), B)
        
        flow_solve_kernel[grid](
            coeffs_pad, flow_in_pad, flow_out, self.fw, H, W, H_pad, W_pad, RAD,
            coeffs_pad.stride(0), flow_in_pad.stride(0),
            WIN=self.winsize, BH=BH, BW=BW, num_warps=8
        )
        return flow_out

    @staticmethod
    def _pyr_down(img, scale):
        B, h, w = img.shape
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        return F.interpolate(img[:, None], (nh, nw), mode='area')[:, 0]

    def __call__(self, im1, im2):
        pyr1, pyr2 = [im1], [im2]
        for _ in range(self.levels - 1):
            if min(pyr1[-1].shape[-2:]) < 16:
                break
            pyr1.append(self._pyr_down(pyr1[-1], self.pyr_scale))
            pyr2.append(self._pyr_down(pyr2[-1], self.pyr_scale))

        flow = None
        for lvl in range(len(pyr1) - 1, -1, -1):
            h, w = pyr1[lvl].shape[-2:]
            B = im1.shape[0]

            if flow is None:
                flow = torch.zeros((B, 2, h, w), dtype=torch.float32, device=im1.device)
            else:
                flow = F.interpolate(flow, (h, w), mode='bilinear', align_corners=False)
                flow[:, 0] *= w / flow.shape[-1] if flow.shape[-1] > 0 else 1.0
                flow[:, 1] *= h / flow.shape[-2] if flow.shape[-2] > 0 else 1.0

            coeffs = self._poly_expand_fused(pyr1[lvl], pyr2[lvl])

            for it in range(self.iterations):
                flow = self._solve_flow(coeffs, flow)

        return flow


_FB_CACHE = {}

def get_farneback(device, **kwargs):
    key = (device, tuple(sorted(kwargs.items())))
    if key not in _FB_CACHE:
        _FB_CACHE[key] = FarnebackTriton(device=device, **kwargs)
    return _FB_CACHE[key]
