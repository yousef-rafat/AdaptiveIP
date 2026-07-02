##############3333333333333
# Anisotropic interpolation
##############3333333333333

import torch
import triton
import triton.language as tl


@triton.jit
def anisotropic_ewa_kernel(
    output_ptr, source_ptr, grid_ptr,
    N_total,
    B, C, Hs, Ws, Hd, Wd,
    stride_ob, stride_oc, stride_oh, stride_ow,
    stride_sb, stride_sc, stride_sh, stride_sw,
    stride_gh, stride_gw,
    sigma: tl.constexpr,
    max_radius: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    pixel_offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = pixel_offsets < N_total

    # Decode 1D offsets back into b, c, h, w
    w = pixel_offsets % Wd
    pid_hw = pixel_offsets // Wd
    h = pid_hw % Hd
    pid_bc = pid_hw // Hd
    c = pid_bc % C
    b = pid_bc // C

    # Load grid (Hd, Wd, 2)
    off_g = h * stride_gh + w * stride_gw
    x_norm = tl.load(grid_ptr + off_g, mask=mask, other=0.0)
    y_norm = tl.load(grid_ptr + off_g + 1, mask=mask, other=0.0)

    # Right neighbor
    w_r = tl.minimum(w + 1, Wd - 1)
    off_gr = h * stride_gh + w_r * stride_gw
    x_norm_r = tl.load(grid_ptr + off_gr, mask=mask, other=0.0)
    y_norm_r = tl.load(grid_ptr + off_gr + 1, mask=mask, other=0.0)

    # Bottom neighbor
    h_b = tl.minimum(h + 1, Hd - 1)
    off_gb = h_b * stride_gh + w * stride_gw
    x_norm_b = tl.load(grid_ptr + off_gb, mask=mask, other=0.0)
    y_norm_b = tl.load(grid_ptr + off_gb + 1, mask=mask, other=0.0)

    # Jacobian
    ws_f = (Ws - 1) * 0.5
    hs_f = (Hs - 1) * 0.5

    ja = ws_f * (x_norm_r - x_norm)
    jb = ws_f * (x_norm_b - x_norm)
    jc = hs_f * (y_norm_r - y_norm)
    jd = hs_f * (y_norm_b - y_norm)

    det = ja * jd - jb * jc
    trace = ja * ja + jb * jb + jc * jc + jd * jd
    disc_sq = trace * trace - 4.0 * det * det
    disc = tl.sqrt(tl.maximum(disc_sq, 0.0))
    s1 = tl.sqrt(tl.maximum((trace + disc) * 0.5, 0.0))
    s2 = tl.sqrt(tl.maximum((trace - disc) * 0.5, 0.0))

    axis_major = tl.minimum(tl.maximum(s1 * sigma, 0.5), max_radius)
    axis_minor = tl.minimum(tl.maximum(s2 * sigma, 0.5), max_radius)

    # Division outside of the loop
    inv_axis_minor = 1.0 / (axis_minor + 1e-6)
    inv_axis_major = 1.0 / (axis_major + 1e-6)

    # Source position
    x_src = (x_norm + 1.0) * 0.5 * (Ws - 1)
    y_src = (y_norm + 1.0) * 0.5 * (Hs - 1)

    accum = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    weight_sum = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for dy in range(-max_radius, max_radius + 1):
        dy_f = dy.to(tl.float32)
        dist_y = dy_f * inv_axis_major
        dist_y_sq = dist_y * dist_y
        
        for dx in range(-max_radius, max_radius + 1):
            dx_f = dx.to(tl.float32)
            dist_x = dx_f * inv_axis_minor
            dist_sq = dist_x * dist_x + dist_y_sq

            mask_dist = dist_sq <= 1.0
            weight = tl.where(mask_dist, tl.exp(-0.5 * dist_sq), 0.0)

            sx = x_src + dx_f
            sy = y_src + dy_f
            sx = tl.maximum(0.0, tl.minimum(sx, Ws - 1.0))
            sy = tl.maximum(0.0, tl.minimum(sy, Hs - 1.0))

            sx0 = sx.to(tl.int32)
            sy0 = sy.to(tl.int32)
            sx1 = tl.minimum(sx0 + 1, Ws - 1)
            sy1 = tl.minimum(sy0 + 1, Hs - 1)
            sx0 = tl.maximum(sx0, 0)
            sy0 = tl.maximum(sy0, 0)

            wx1 = sx - sx0
            wy1 = sy - sy0
            wx0 = 1.0 - wx1
            wy0 = 1.0 - wy1

            # Vectorized memory offsets
            base_off = b * stride_sb + c * stride_sc
            off_s00 = base_off + sy0 * stride_sh + sx0 * stride_sw
            off_s01 = base_off + sy0 * stride_sh + sx1 * stride_sw
            off_s10 = base_off + sy1 * stride_sh + sx0 * stride_sw
            off_s11 = base_off + sy1 * stride_sh + sx1 * stride_sw

            v00 = tl.load(source_ptr + off_s00, mask=mask, other=0.0)
            v01 = tl.load(source_ptr + off_s01, mask=mask, other=0.0)
            v10 = tl.load(source_ptr + off_s10, mask=mask, other=0.0)
            v11 = tl.load(source_ptr + off_s11, mask=mask, other=0.0)

            v = v00 * wy0 * wx0 + v01 * wy0 * wx1 + v10 * wy1 * wx0 + v11 * wy1 * wx1

            accum += v * weight
            weight_sum += weight

    out = tl.where(weight_sum > 0, accum / weight_sum, 0.0)

    base_off_o = b * stride_ob + c * stride_oc + h * stride_oh + w * stride_ow
    tl.store(output_ptr + base_off_o, out, mask=mask)

def anisotropic_ewa_triton(source, grid, sigma=0.6, max_radius=8, BLOCK_SIZE=1024):
    B, C, Hs, Ws = source.shape
    if grid.dim() == 4:
        grid = grid[0]

    Hd, Wd, _ = grid.shape

    output = torch.empty(B, C, Hd, Wd, device=source.device, dtype=source.dtype)
    N_total = B * C * Hd * Wd
    
    # decrease the kernel launches
    grid_dims = (triton.cdiv(N_total, BLOCK_SIZE),)
    
    anisotropic_ewa_kernel[grid_dims](
        output, source, grid,
        N_total,
        B, C, Hs, Ws, Hd, Wd,
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        source.stride(0), source.stride(1), source.stride(2), source.stride(3),
        grid.stride(0), grid.stride(1),
        sigma=sigma, max_radius=max_radius, BLOCK_SIZE=BLOCK_SIZE,
    )
    return output
