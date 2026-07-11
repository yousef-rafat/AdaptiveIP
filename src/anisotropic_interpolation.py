import torch
import triton
import triton.language as tl

@triton.jit
def anisotropic_ewa_kernel(
    output_ptr, source_ptr, grid_ptr, weight_sum_ptr,
    N_total,
    B, C, Hs, Ws, Hd, Wd,
    stride_ob, stride_oc, stride_oh, stride_ow,
    stride_sb, stride_sc, stride_sh, stride_sw,
    stride_gh, stride_gw,
    stride_wsh, stride_wsw,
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

            # Skip loads outside the ellipse to save memory bandwidth
            mask_load = mask & mask_dist
            v00 = tl.load(source_ptr + off_s00, mask=mask_load, other=0.0)
            v01 = tl.load(source_ptr + off_s01, mask=mask_load, other=0.0)
            v10 = tl.load(source_ptr + off_s10, mask=mask_load, other=0.0)
            v11 = tl.load(source_ptr + off_s11, mask=mask_load, other=0.0)

            v = v00 * wy0 * wx0 + v01 * wy0 * wx1 + v10 * wy1 * wx0 + v11 * wy1 * wx1

            accum += v * weight
            weight_sum += weight

    out = tl.where(weight_sum > 0, accum / weight_sum, 0.0)

    base_off_o = b * stride_ob + c * stride_oc + h * stride_oh + w * stride_ow
    tl.store(output_ptr + base_off_o, out, mask=mask)

    # Save weight_sum for backward pass (only needs to be done once per spatial location)
    mask_write_ws = mask & (b == 0) & (c == 0)
    tl.store(weight_sum_ptr + h * stride_wsh + w * stride_wsw, weight_sum, mask=mask_write_ws)


@triton.jit
def anisotropic_ewa_backward_kernel(
    grad_output_ptr, grad_source_ptr, source_ptr, grid_ptr, weight_sum_ptr,
    N_total,
    B, C, Hs, Ws, Hd, Wd,
    stride_gob, stride_goc, stride_goh, stride_gow,
    stride_sb, stride_sc, stride_sh, stride_sw,
    stride_gh, stride_gw,
    stride_wsh, stride_wsw,
    sigma: tl.constexpr,
    max_radius: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    pixel_offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = pixel_offsets < N_total

    w = pixel_offsets % Wd
    pid_hw = pixel_offsets // Wd
    h = pid_hw % Hd
    pid_bc = pid_hw // Hd
    c = pid_bc % C
    b = pid_bc // C

    # Load grid
    off_g = h * stride_gh + w * stride_gw
    x_norm = tl.load(grid_ptr + off_g, mask=mask, other=0.0)
    y_norm = tl.load(grid_ptr + off_g + 1, mask=mask, other=0.0)

    w_r = tl.minimum(w + 1, Wd - 1)
    off_gr = h * stride_gh + w_r * stride_gw
    x_norm_r = tl.load(grid_ptr + off_gr, mask=mask, other=0.0)
    y_norm_r = tl.load(grid_ptr + off_gr + 1, mask=mask, other=0.0)

    h_b = tl.minimum(h + 1, Hd - 1)
    off_gb = h_b * stride_gh + w * stride_gw
    x_norm_b = tl.load(grid_ptr + off_gb, mask=mask, other=0.0)
    y_norm_b = tl.load(grid_ptr + off_gb + 1, mask=mask, other=0.0)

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

    inv_axis_minor = 1.0 / (axis_minor + 1e-6)
    inv_axis_major = 1.0 / (axis_major + 1e-6)

    x_src = (x_norm + 1.0) * 0.5 * (Ws - 1)
    y_src = (y_norm + 1.0) * 0.5 * (Hs - 1)

    # Load precomputed weight_sum and incoming gradient
    off_ws = h * stride_wsh + w * stride_wsw
    accum_weight = tl.load(weight_sum_ptr + off_ws, mask=mask, other=0.0)

    base_off_go = b * stride_gob + c * stride_goc + h * stride_goh + w * stride_gow
    grad_out = tl.load(grad_output_ptr + base_off_go, mask=mask, other=0.0)
    
    # Scale grad_out by 1/weight_sum 
    grad_out_scaled = tl.where(accum_weight > 0, grad_out / accum_weight, 0.0)

    # Scatter gradients back to source using atomic_add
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

            base_off_s = b * stride_sb + c * stride_sc
            off_s00 = base_off_s + sy0 * stride_sh + sx0 * stride_sw
            off_s01 = base_off_s + sy0 * stride_sh + sx1 * stride_sw
            off_s10 = base_off_s + sy1 * stride_sh + sx0 * stride_sw
            off_s11 = base_off_s + sy1 * stride_sh + sx1 * stride_sw

            # The gradient multiplier for each source pixel
            grad_val = grad_out_scaled * weight

            # Skip atomic adds entirely when outside the ellipse to save massive overhead
            mask_add = mask & mask_dist
            val00 = (grad_val * wy0 * wx0).to(tl.float32)
            val01 = (grad_val * wy0 * wx1).to(tl.float32)
            val10 = (grad_val * wy1 * wx0).to(tl.float32)
            val11 = (grad_val * wy1 * wx1).to(tl.float32)

            tl.atomic_add(grad_source_ptr + off_s00, val00, mask=mask_add)
            tl.atomic_add(grad_source_ptr + off_s01, val01, mask=mask_add)
            tl.atomic_add(grad_source_ptr + off_s10, val10, mask=mask_add)
            tl.atomic_add(grad_source_ptr + off_s11, val11, mask=mask_add)


class AnisotropicEWAFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, grid, sigma, max_radius, BLOCK_SIZE):
        B, C, Hs, Ws = source.shape
        if grid.dim() == 4:
            grid = grid[0]
        Hd, Wd, _ = grid.shape

        output = torch.empty(B, C, Hd, Wd, device=source.device, dtype=source.dtype)
        weight_sum = torch.empty(Hd, Wd, device=source.device, dtype=torch.float32)
        
        N_total = B * C * Hd * Wd
        grid_dims = (triton.cdiv(N_total, BLOCK_SIZE),)
        
        anisotropic_ewa_kernel[grid_dims](
            output, source, grid, weight_sum, N_total,
            B, C, Hs, Ws, Hd, Wd,
            output.stride(0), output.stride(1), output.stride(2), output.stride(3),
            source.stride(0), source.stride(1), source.stride(2), source.stride(3),
            grid.stride(0), grid.stride(1),
            weight_sum.stride(0), weight_sum.stride(1),
            sigma=sigma, max_radius=max_radius, BLOCK_SIZE=BLOCK_SIZE,
        )
        
        # Save for backward
        ctx.save_for_backward(source, grid, weight_sum)
        ctx.sigma = sigma
        ctx.max_radius = max_radius
        ctx.BLOCK_SIZE = BLOCK_SIZE
        return output

    @staticmethod
    def backward(ctx, grad_output):
        source, grid, weight_sum = ctx.saved_tensors
        sigma = ctx.sigma
        max_radius = ctx.max_radius
        BLOCK_SIZE = ctx.BLOCK_SIZE

        B, C, Hs, Ws = source.shape
        if grid.dim() == 4:
            grid = grid[0]
        Hd, Wd, _ = grid.shape

        # Allocate float32 buffer for gradient source to safely perform atomic_adds
        grad_source = torch.zeros_like(source, dtype=torch.float32)
        N_total = B * C * Hd * Wd
        grid_dims = (triton.cdiv(N_total, BLOCK_SIZE),)
        
        # Ensure grad_output is float32 for numerical stability in scaling
        grad_output_f32 = grad_output.to(torch.float32)
        
        anisotropic_ewa_backward_kernel[grid_dims](
            grad_output_f32, grad_source, source, grid, weight_sum, N_total,
            B, C, Hs, Ws, Hd, Wd,
            grad_output_f32.stride(0), grad_output_f32.stride(1), grad_output_f32.stride(2), grad_output_f32.stride(3),
            source.stride(0), source.stride(1), source.stride(2), source.stride(3),
            grid.stride(0), grid.stride(1),
            weight_sum.stride(0), weight_sum.stride(1),
            sigma=sigma, max_radius=max_radius, BLOCK_SIZE=BLOCK_SIZE,
        )
        
        # cast back to source dtype
        return grad_source.to(source.dtype), None, None, None, None

def anisotropic_ewa_triton(source, grid, sigma=0.6, max_radius=8, BLOCK_SIZE=1024):
    # Use the custom autograd function
    return AnisotropicEWAFunction.apply(source, grid, sigma, max_radius, BLOCK_SIZE)