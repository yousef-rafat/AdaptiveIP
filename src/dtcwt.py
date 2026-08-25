import numpy as np
import torch
import triton
import torch.nn as nn
import triton.language as tl
from pytorch_wavelets import DTCWTForward as _PytorchDTCWTForward
from pytorch_wavelets import DTCWTInverse as _PytorchDTCWTInverse


# --------------------------------------------------------------------------
# Host-side helpers: symmetric-extension index tables (shape-only, no data)
# These exactly replicate pytorch_wavelets.utils.reflect / symm_pad_1d.
# --------------------------------------------------------------------------
def _reflect(x, minx, maxx):
    x = np.asarray(x)
    rng = maxx - minx
    rng_by_2 = 2 * rng
    mod = np.fmod(x - minx, rng_by_2)
    normed_mod = np.where(mod < 0, mod + rng_by_2, mod)
    out = np.where(normed_mod >= rng, rng_by_2 - normed_mod, normed_mod) + minx
    return np.array(out, dtype=x.dtype)


def _symm_pad_1d(length, m):
    xe = _reflect(np.arange(-m, length + m, dtype=np.int64), -0.5, length - 0.5)
    return xe.astype(np.int64)


def make_sep_idx(axis_len, filt_len):
    """Index table for sep_conv1d_kernel (level-1 colfilter/rowfilter)."""
    m = filt_len // 2
    xe = _symm_pad_1d(axis_len, m)  # length axis_len + 2m
    return xe.astype(np.int32)


def make_decim_tables(axis_len, ha, hb, highpass):
    """Index + filter tables for decim_conv1d_kernel (coldfilt/rowdfilt).

    ha, hb: 1D numpy filters (already in the "as applied" / prep_filt order)
    Returns idx0, idx1, f0, f1 (all numpy), used for output parity 0 / 1.
    """
    filt_len = len(ha)
    xe = _symm_pad_1d(axis_len, filt_len)  # length axis_len + 2*filt_len
    i1 = xe[2::2]
    i2 = xe[3::2]
    if not highpass:
        idx0, f0 = i1, ha
        idx1, f1 = i2, hb
    else:
        idx0, f0 = i2, hb
        idx1, f1 = i1, ha
    return idx0.astype(np.int32), idx1.astype(np.int32), f0.astype(np.float32), f1.astype(np.float32)


def make_interp_tables(axis_len, ha, hb, highpass):
    """Index + filter tables for interp_conv1d_kernel (colifilt/rowifilt)."""
    m = len(ha)
    m2 = m // 2
    hao, hae = ha[1::2], ha[0::2]
    hbo, hbe = hb[1::2], hb[0::2]
    xe = _symm_pad_1d(axis_len, m2)

    if m2 % 2 == 0:
        h1, h2, h3, h4 = hae, hbe, hao, hbo
        if highpass:
            sel1, sel2, sel3, sel4 = xe[1:-2:2], xe[:-2:2], xe[3::2], xe[2::2]
        else:
            sel1, sel2, sel3, sel4 = xe[:-2:2], xe[1:-2:2], xe[2::2], xe[3::2]
    else:
        h1, h2, h3, h4 = hao, hbo, hae, hbe
        if highpass:
            sel1, sel2, sel3, sel4 = xe[2:-1:2], xe[1:-1:2], xe[2:-1:2], xe[1:-1:2]
        else:
            sel1, sel2, sel3, sel4 = xe[1:-1:2], xe[2:-1:2], xe[1:-1:2], xe[2:-1:2]

    return (sel1.astype(np.int32), sel2.astype(np.int32),
            sel3.astype(np.int32), sel4.astype(np.int32),
            h1.astype(np.float32), h2.astype(np.float32),
            h3.astype(np.float32), h4.astype(np.float32))


# --------------------------------------------------------------------------
# Triton kernels (forward)
# --------------------------------------------------------------------------
@triton.jit
def sep_conv1d_kernel(
    x_ptr, y_ptr, idx_ptr, h_ptr,
    AXIS_LEN, FREE_LEN,
    stride_bc_x, stride_ax_x, stride_free_x,
    stride_bc_y, stride_ax_y, stride_free_y,
    FILT_LEN: tl.constexpr,
    BLOCK_AX: tl.constexpr, BLOCK_FREE: tl.constexpr,
):
    """Same-length, stride-1 symmetric-boundary 1D convolution (level-1
    colfilter / rowfilter). One filter, output length == input length."""
    pid_bc = tl.program_id(0)
    pid_ax = tl.program_id(1)
    pid_free = tl.program_id(2)

    ax_offs = pid_ax * BLOCK_AX + tl.arange(0, BLOCK_AX)
    free_offs = pid_free * BLOCK_FREE + tl.arange(0, BLOCK_FREE)
    ax_mask = ax_offs < AXIS_LEN
    free_mask = free_offs < FREE_LEN
    mask2 = ax_mask[:, None] & free_mask[None, :]

    acc = tl.zeros((BLOCK_AX, BLOCK_FREE), dtype=tl.float32)
    for t in range(FILT_LEN):
        idx = tl.load(idx_ptr + ax_offs + t, mask=ax_mask, other=0)
        hval = tl.load(h_ptr + t)
        x_addrs = (x_ptr + pid_bc * stride_bc_x
                   + idx[:, None] * stride_ax_x
                   + free_offs[None, :] * stride_free_x)
        xv = tl.load(x_addrs, mask=mask2, other=0.0).to(tl.float32)
        acc += hval * xv

    y_addrs = (y_ptr + pid_bc * stride_bc_y
               + ax_offs[:, None] * stride_ax_y
               + free_offs[None, :] * stride_free_y)
    tl.store(y_addrs, acc.to(tl.float16), mask=mask2)


@triton.jit
def decim_conv1d_kernel(
    x_ptr, y_ptr, idx0_ptr, idx1_ptr, f0_ptr, f1_ptr,
    AXIS_LEN_OUT, FREE_LEN,
    stride_bc_x, stride_ax_x, stride_free_x,
    stride_bc_y, stride_ax_y, stride_free_y,
    FILT_LEN: tl.constexpr,
    BLOCK_AX: tl.constexpr, BLOCK_FREE: tl.constexpr,
):
    """Decimated (stride-2) two-phase filter (coldfilt / rowdfilt).
    Output axis length == input axis length // 2. Even output positions use
    (idx0, f0), odd output positions use (idx1, f1) -- the host has already
    pre-swapped these two phases according to the `highpass` flag."""
    pid_bc = tl.program_id(0)
    pid_ax = tl.program_id(1)
    pid_free = tl.program_id(2)

    ax_offs = pid_ax * BLOCK_AX + tl.arange(0, BLOCK_AX)
    free_offs = pid_free * BLOCK_FREE + tl.arange(0, BLOCK_FREE)
    ax_mask = ax_offs < AXIS_LEN_OUT
    free_mask = free_offs < FREE_LEN
    mask2 = ax_mask[:, None] & free_mask[None, :]

    j = ax_offs // 2
    parity = ax_offs % 2
    is0 = parity == 0
    win = j * 2

    acc = tl.zeros((BLOCK_AX, BLOCK_FREE), dtype=tl.float32)
    for t in range(FILT_LEN):
        i0 = tl.load(idx0_ptr + win + t, mask=ax_mask, other=0)
        i1 = tl.load(idx1_ptr + win + t, mask=ax_mask, other=0)
        idx = tl.where(is0, i0, i1)

        fv0 = tl.load(f0_ptr + t)
        fv1 = tl.load(f1_ptr + t)
        fval = tl.where(is0, fv0, fv1)

        x_addrs = (x_ptr + pid_bc * stride_bc_x
                   + idx[:, None] * stride_ax_x
                   + free_offs[None, :] * stride_free_x)
        xv = tl.load(x_addrs, mask=mask2, other=0.0).to(tl.float32)
        acc += fval[:, None] * xv

    y_addrs = (y_ptr + pid_bc * stride_bc_y
               + ax_offs[:, None] * stride_ax_y
               + free_offs[None, :] * stride_free_y)
    tl.store(y_addrs, acc.to(tl.float16), mask=mask2)


@triton.jit
def interp_conv1d_kernel(
    x_ptr, y_ptr,
    sel0_ptr, sel1_ptr, sel2_ptr, sel3_ptr,
    f0_ptr, f1_ptr, f2_ptr, f3_ptr,
    AXIS_LEN_OUT, FREE_LEN,
    stride_bc_x, stride_ax_x, stride_free_x,
    stride_bc_y, stride_ax_y, stride_free_y,
    FILT_LEN: tl.constexpr,
    BLOCK_AX: tl.constexpr, BLOCK_FREE: tl.constexpr,
):
    """Interpolating (stride-1, x2 upsample) four-phase filter
    (colifilt / rowifilt). Output axis length == input axis length * 2.
    Output position i = 4*j + k picks (sel_k, f_k), k in {0,1,2,3}; the host
    has already arranged sel0..sel3/f0..f3 for the requested highpass flag
    and filter-length parity, matching pytorch_wavelets exactly."""
    pid_bc = tl.program_id(0)
    pid_ax = tl.program_id(1)
    pid_free = tl.program_id(2)

    ax_offs = pid_ax * BLOCK_AX + tl.arange(0, BLOCK_AX)
    free_offs = pid_free * BLOCK_FREE + tl.arange(0, BLOCK_FREE)
    ax_mask = ax_offs < AXIS_LEN_OUT
    free_mask = free_offs < FREE_LEN
    mask2 = ax_mask[:, None] & free_mask[None, :]

    j = ax_offs // 4
    k = ax_offs % 4

    acc = tl.zeros((BLOCK_AX, BLOCK_FREE), dtype=tl.float32)
    for t in range(FILT_LEN):
        p = j + t
        i0 = tl.load(sel0_ptr + p, mask=ax_mask, other=0)
        i1 = tl.load(sel1_ptr + p, mask=ax_mask, other=0)
        i2 = tl.load(sel2_ptr + p, mask=ax_mask, other=0)
        i3 = tl.load(sel3_ptr + p, mask=ax_mask, other=0)
        idx = tl.where(k == 0, i0, tl.where(k == 1, i1, tl.where(k == 2, i2, i3)))

        fv0 = tl.load(f0_ptr + t)
        fv1 = tl.load(f1_ptr + t)
        fv2 = tl.load(f2_ptr + t)
        fv3 = tl.load(f3_ptr + t)
        fval = tl.where(k == 0, fv0, tl.where(k == 1, fv1, tl.where(k == 2, fv2, fv3)))

        x_addrs = (x_ptr + pid_bc * stride_bc_x
                   + idx[:, None] * stride_ax_x
                   + free_offs[None, :] * stride_free_x)
        xv = tl.load(x_addrs, mask=mask2, other=0.0).to(tl.float32)
        acc += fval[:, None] * xv

    y_addrs = (y_ptr + pid_bc * stride_bc_y
               + ax_offs[:, None] * stride_ax_y
               + free_offs[None, :] * stride_free_y)
    tl.store(y_addrs, acc.to(tl.float16), mask=mask2)


# --------------------------------------------------------------------------
# Triton kernels (backward). Each forward kernel above is a linear
# gather-and-weighted-sum: y[i] = sum_t h[t]*x[idx(i,t)]. Its adjoint is an
# atomic scatter-add of h[t]*grad_y[i] back into grad_x[idx(i,t)] -- same
# index/weight-selection logic as the matching forward kernel, just with
# tl.store replaced by tl.atomic_add (atomics are needed because symmetric
# boundary reflection means several (i,t) pairs can map to the same j).
# --------------------------------------------------------------------------
@triton.jit
def sep_conv1d_bwd_kernel(
    grad_y_ptr, grad_x_ptr, idx_ptr, h_ptr,
    AXIS_LEN, FREE_LEN,
    stride_bc_gy, stride_ax_gy, stride_free_gy,
    stride_bc_gx, stride_ax_gx, stride_free_gx,
    FILT_LEN: tl.constexpr,
    BLOCK_AX: tl.constexpr, BLOCK_FREE: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_ax = tl.program_id(1)
    pid_free = tl.program_id(2)

    ax_offs = pid_ax * BLOCK_AX + tl.arange(0, BLOCK_AX)
    free_offs = pid_free * BLOCK_FREE + tl.arange(0, BLOCK_FREE)
    ax_mask = ax_offs < AXIS_LEN
    free_mask = free_offs < FREE_LEN
    mask2 = ax_mask[:, None] & free_mask[None, :]

    gy_addrs = (grad_y_ptr + pid_bc * stride_bc_gy
                + ax_offs[:, None] * stride_ax_gy
                + free_offs[None, :] * stride_free_gy)
    gy = tl.load(gy_addrs, mask=mask2, other=0.0).to(tl.float32)

    for t in range(FILT_LEN):
        idx = tl.load(idx_ptr + ax_offs + t, mask=ax_mask, other=0)
        hval = tl.load(h_ptr + t)
        contrib = hval * gy
        gx_addrs = (grad_x_ptr + pid_bc * stride_bc_gx
                    + idx[:, None] * stride_ax_gx
                    + free_offs[None, :] * stride_free_gx)
        tl.atomic_add(gx_addrs, contrib, mask=mask2)


@triton.jit
def decim_conv1d_bwd_kernel(
    grad_y_ptr, grad_x_ptr, idx0_ptr, idx1_ptr, f0_ptr, f1_ptr,
    AXIS_LEN_OUT, FREE_LEN,
    stride_bc_gy, stride_ax_gy, stride_free_gy,
    stride_bc_gx, stride_ax_gx, stride_free_gx,
    FILT_LEN: tl.constexpr,
    BLOCK_AX: tl.constexpr, BLOCK_FREE: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_ax = tl.program_id(1)
    pid_free = tl.program_id(2)

    ax_offs = pid_ax * BLOCK_AX + tl.arange(0, BLOCK_AX)
    free_offs = pid_free * BLOCK_FREE + tl.arange(0, BLOCK_FREE)
    ax_mask = ax_offs < AXIS_LEN_OUT
    free_mask = free_offs < FREE_LEN
    mask2 = ax_mask[:, None] & free_mask[None, :]

    j = ax_offs // 2
    parity = ax_offs % 2
    is0 = parity == 0
    win = j * 2

    gy_addrs = (grad_y_ptr + pid_bc * stride_bc_gy
                + ax_offs[:, None] * stride_ax_gy
                + free_offs[None, :] * stride_free_gy)
    gy = tl.load(gy_addrs, mask=mask2, other=0.0).to(tl.float32)

    for t in range(FILT_LEN):
        i0 = tl.load(idx0_ptr + win + t, mask=ax_mask, other=0)
        i1 = tl.load(idx1_ptr + win + t, mask=ax_mask, other=0)
        idx = tl.where(is0, i0, i1)

        fv0 = tl.load(f0_ptr + t)
        fv1 = tl.load(f1_ptr + t)
        fval = tl.where(is0, fv0, fv1)

        contrib = fval[:, None] * gy
        gx_addrs = (grad_x_ptr + pid_bc * stride_bc_gx
                    + idx[:, None] * stride_ax_gx
                    + free_offs[None, :] * stride_free_gx)
        tl.atomic_add(gx_addrs, contrib, mask=mask2)


@triton.jit
def interp_conv1d_bwd_kernel(
    grad_y_ptr, grad_x_ptr,
    sel0_ptr, sel1_ptr, sel2_ptr, sel3_ptr,
    f0_ptr, f1_ptr, f2_ptr, f3_ptr,
    AXIS_LEN_OUT, FREE_LEN,
    stride_bc_gy, stride_ax_gy, stride_free_gy,
    stride_bc_gx, stride_ax_gx, stride_free_gx,
    FILT_LEN: tl.constexpr,
    BLOCK_AX: tl.constexpr, BLOCK_FREE: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    pid_ax = tl.program_id(1)
    pid_free = tl.program_id(2)

    ax_offs = pid_ax * BLOCK_AX + tl.arange(0, BLOCK_AX)
    free_offs = pid_free * BLOCK_FREE + tl.arange(0, BLOCK_FREE)
    ax_mask = ax_offs < AXIS_LEN_OUT
    free_mask = free_offs < FREE_LEN
    mask2 = ax_mask[:, None] & free_mask[None, :]

    j = ax_offs // 4
    k = ax_offs % 4

    gy_addrs = (grad_y_ptr + pid_bc * stride_bc_gy
                + ax_offs[:, None] * stride_ax_gy
                + free_offs[None, :] * stride_free_gy)
    gy = tl.load(gy_addrs, mask=mask2, other=0.0).to(tl.float32)

    for t in range(FILT_LEN):
        p = j + t
        i0 = tl.load(sel0_ptr + p, mask=ax_mask, other=0)
        i1 = tl.load(sel1_ptr + p, mask=ax_mask, other=0)
        i2 = tl.load(sel2_ptr + p, mask=ax_mask, other=0)
        i3 = tl.load(sel3_ptr + p, mask=ax_mask, other=0)
        idx = tl.where(k == 0, i0, tl.where(k == 1, i1, tl.where(k == 2, i2, i3)))

        fv0 = tl.load(f0_ptr + t)
        fv1 = tl.load(f1_ptr + t)
        fv2 = tl.load(f2_ptr + t)
        fv3 = tl.load(f3_ptr + t)
        fval = tl.where(k == 0, fv0, tl.where(k == 1, fv1, tl.where(k == 2, fv2, fv3)))

        contrib = fval[:, None] * gy
        gx_addrs = (grad_x_ptr + pid_bc * stride_bc_gx
                    + idx[:, None] * stride_ax_gx
                    + free_offs[None, :] * stride_free_gx)
        tl.atomic_add(gx_addrs, contrib, mask=mask2)


# --------------------------------------------------------------------------
# Thin Python wrappers: axis in {2 ("col" / H), 3 ("row" / W)}
# --------------------------------------------------------------------------
_BLOCK_AX, _BLOCK_FREE = 32, 32


def _axis_strides(H, W, axis):
    if axis == 2:
        return H, W, W, 1          # AXIS_LEN, FREE_LEN, stride_ax, stride_free
    else:
        return W, H, 1, W


# ---- autograd.Function wrappers: forward launches the *_kernel above,
# backward launches the matching *_bwd_kernel above. ----
class _SepFilterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, hten, axis, H, W):
        B, C, _, _ = x.shape
        BC = B * C
        xr = x.reshape(BC, H, W)
        AXIS_LEN, FREE_LEN, stride_ax, stride_free = _axis_strides(H, W, axis)
        stride_bc = H * W

        y = torch.empty(BC, H, W, dtype=torch.float16, device=x.device)
        grid = (BC, triton.cdiv(AXIS_LEN, _BLOCK_AX), triton.cdiv(FREE_LEN, _BLOCK_FREE))
        sep_conv1d_kernel[grid](
            xr, y, idx, hten,
            AXIS_LEN, FREE_LEN,
            stride_bc, stride_ax, stride_free,
            stride_bc, stride_ax, stride_free,
            FILT_LEN=hten.numel(), BLOCK_AX=_BLOCK_AX, BLOCK_FREE=_BLOCK_FREE,
        )
        ctx.save_for_backward(idx, hten)
        ctx.axis, ctx.H, ctx.W, ctx.B, ctx.C = axis, H, W, B, C
        return y.reshape(B, C, H, W)

    @staticmethod
    def backward(ctx, grad_y):
        idx, hten = ctx.saved_tensors
        axis, H, W, B, C = ctx.axis, ctx.H, ctx.W, ctx.B, ctx.C
        BC = B * C
        grad_y = grad_y.contiguous().reshape(BC, H, W)
        AXIS_LEN, FREE_LEN, stride_ax, stride_free = _axis_strides(H, W, axis)
        stride_bc = H * W

        grad_x = torch.zeros(BC, H, W, dtype=torch.float32, device=grad_y.device)
        grid = (BC, triton.cdiv(AXIS_LEN, _BLOCK_AX), triton.cdiv(FREE_LEN, _BLOCK_FREE))
        sep_conv1d_bwd_kernel[grid](
            grad_y, grad_x, idx, hten,
            AXIS_LEN, FREE_LEN,
            stride_bc, stride_ax, stride_free,
            stride_bc, stride_ax, stride_free,
            FILT_LEN=hten.numel(), BLOCK_AX=_BLOCK_AX, BLOCK_FREE=_BLOCK_FREE,
        )
        grad_x = grad_x.reshape(B, C, H, W).to(torch.float16)
        return grad_x, None, None, None, None, None


class _DecimFilterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx0, idx1, f0, f1, axis, H, W):
        B, C, _, _ = x.shape
        BC = B * C
        xr = x.reshape(BC, H, W)
        AXIS_LEN, FREE_LEN, stride_ax, stride_free = _axis_strides(H, W, axis)
        AXIS_LEN_OUT = AXIS_LEN // 2
        stride_bc = H * W

        if axis == 2:
            y = torch.empty(BC, AXIS_LEN_OUT, W, dtype=torch.float16, device=x.device)
            stride_bc_y, stride_ax_y, stride_free_y = AXIS_LEN_OUT * W, W, 1
            out_shape = (B, C, AXIS_LEN_OUT, W)
        else:
            y = torch.empty(BC, H, AXIS_LEN_OUT, dtype=torch.float16, device=x.device)
            stride_bc_y, stride_ax_y, stride_free_y = H * AXIS_LEN_OUT, 1, AXIS_LEN_OUT
            out_shape = (B, C, H, AXIS_LEN_OUT)

        grid = (BC, triton.cdiv(AXIS_LEN_OUT, _BLOCK_AX), triton.cdiv(FREE_LEN, _BLOCK_FREE))
        decim_conv1d_kernel[grid](
            xr, y, idx0, idx1, f0, f1,
            AXIS_LEN_OUT, FREE_LEN,
            stride_bc, stride_ax, stride_free,
            stride_bc_y, stride_ax_y, stride_free_y,
            FILT_LEN=f0.numel(), BLOCK_AX=_BLOCK_AX, BLOCK_FREE=_BLOCK_FREE,
        )
        ctx.save_for_backward(idx0, idx1, f0, f1)
        ctx.axis, ctx.H, ctx.W, ctx.B, ctx.C = axis, H, W, B, C
        return y.reshape(out_shape)

    @staticmethod
    def backward(ctx, grad_y):
        idx0, idx1, f0, f1 = ctx.saved_tensors
        axis, H, W, B, C = ctx.axis, ctx.H, ctx.W, ctx.B, ctx.C
        BC = B * C
        AXIS_LEN, FREE_LEN, stride_ax, stride_free = _axis_strides(H, W, axis)
        AXIS_LEN_OUT = AXIS_LEN // 2
        stride_bc = H * W

        if axis == 2:
            grad_y = grad_y.contiguous().reshape(BC, AXIS_LEN_OUT, W)
            stride_bc_gy, stride_ax_gy, stride_free_gy = AXIS_LEN_OUT * W, W, 1
        else:
            grad_y = grad_y.contiguous().reshape(BC, H, AXIS_LEN_OUT)
            stride_bc_gy, stride_ax_gy, stride_free_gy = H * AXIS_LEN_OUT, 1, AXIS_LEN_OUT

        grad_x = torch.zeros(BC, H, W, dtype=torch.float32, device=grad_y.device)
        grid = (BC, triton.cdiv(AXIS_LEN_OUT, _BLOCK_AX), triton.cdiv(FREE_LEN, _BLOCK_FREE))
        decim_conv1d_bwd_kernel[grid](
            grad_y, grad_x, idx0, idx1, f0, f1,
            AXIS_LEN_OUT, FREE_LEN,
            stride_bc_gy, stride_ax_gy, stride_free_gy,
            stride_bc, stride_ax, stride_free,
            FILT_LEN=f0.numel(), BLOCK_AX=_BLOCK_AX, BLOCK_FREE=_BLOCK_FREE,
        )
        grad_x = grad_x.reshape(B, C, H, W).to(torch.float16)
        return grad_x, None, None, None, None, None, None, None


class _InterpFilterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, sel0, sel1, sel2, sel3, f0, f1, f2, f3, axis, H, W):
        B, C, _, _ = x.shape
        BC = B * C
        xr = x.reshape(BC, H, W)
        AXIS_LEN, FREE_LEN, stride_ax, stride_free = _axis_strides(H, W, axis)
        AXIS_LEN_OUT = AXIS_LEN * 2
        stride_bc = H * W

        if axis == 2:
            y = torch.empty(BC, AXIS_LEN_OUT, W, dtype=torch.float16, device=x.device)
            stride_bc_y, stride_ax_y, stride_free_y = AXIS_LEN_OUT * W, W, 1
            out_shape = (B, C, AXIS_LEN_OUT, W)
        else:
            y = torch.empty(BC, H, AXIS_LEN_OUT, dtype=torch.float16, device=x.device)
            stride_bc_y, stride_ax_y, stride_free_y = H * AXIS_LEN_OUT, 1, AXIS_LEN_OUT
            out_shape = (B, C, H, AXIS_LEN_OUT)

        m2 = f0.numel()
        grid = (BC, triton.cdiv(AXIS_LEN_OUT, _BLOCK_AX), triton.cdiv(FREE_LEN, _BLOCK_FREE))
        interp_conv1d_kernel[grid](
            xr, y, sel0, sel1, sel2, sel3, f0, f1, f2, f3,
            AXIS_LEN_OUT, FREE_LEN,
            stride_bc, stride_ax, stride_free,
            stride_bc_y, stride_ax_y, stride_free_y,
            FILT_LEN=m2, BLOCK_AX=_BLOCK_AX, BLOCK_FREE=_BLOCK_FREE,
        )
        ctx.save_for_backward(sel0, sel1, sel2, sel3, f0, f1, f2, f3)
        ctx.axis, ctx.H, ctx.W, ctx.B, ctx.C = axis, H, W, B, C
        return y.reshape(out_shape)

    @staticmethod
    def backward(ctx, grad_y):
        sel0, sel1, sel2, sel3, f0, f1, f2, f3 = ctx.saved_tensors
        axis, H, W, B, C = ctx.axis, ctx.H, ctx.W, ctx.B, ctx.C
        BC = B * C
        AXIS_LEN, FREE_LEN, stride_ax, stride_free = _axis_strides(H, W, axis)
        AXIS_LEN_OUT = AXIS_LEN * 2
        stride_bc = H * W

        if axis == 2:
            grad_y = grad_y.contiguous().reshape(BC, AXIS_LEN_OUT, W)
            stride_bc_gy, stride_ax_gy, stride_free_gy = AXIS_LEN_OUT * W, W, 1
        else:
            grad_y = grad_y.contiguous().reshape(BC, H, AXIS_LEN_OUT)
            stride_bc_gy, stride_ax_gy, stride_free_gy = H * AXIS_LEN_OUT, 1, AXIS_LEN_OUT

        grad_x = torch.zeros(BC, H, W, dtype=torch.float32, device=grad_y.device)
        m2 = f0.numel()
        grid = (BC, triton.cdiv(AXIS_LEN_OUT, _BLOCK_AX), triton.cdiv(FREE_LEN, _BLOCK_FREE))
        interp_conv1d_bwd_kernel[grid](
            grad_y, grad_x, sel0, sel1, sel2, sel3, f0, f1, f2, f3,
            AXIS_LEN_OUT, FREE_LEN,
            stride_bc_gy, stride_ax_gy, stride_free_gy,
            stride_bc, stride_ax, stride_free,
            FILT_LEN=m2, BLOCK_AX=_BLOCK_AX, BLOCK_FREE=_BLOCK_FREE,
        )
        grad_x = grad_x.reshape(B, C, H, W).to(torch.float16)
        return grad_x, None, None, None, None, None, None, None, None, None, None, None


def sep_filter(x, h_np, axis, cache):
    """colfilter (axis=2) / rowfilter (axis=3). x: (B,C,H,W) fp16.
    Differentiable w.r.t. x via _SepFilterFn (gradients w.r.t. the fixed
    filter taps are not computed -- they are constants)."""
    # IMPORTANT: force contiguity before reshaping. torch.reshape() is only
    # guaranteed to preserve *values*, not the standard row-major strides --
    # e.g. squeezing a trivial size-1 batch*channel dim off a tensor that was
    # itself a non-contiguous slice (as happens after the crop-back step in
    # the inverse transform) can return a *view* whose H/W strides don't
    # match the canonical (H*W, W, 1) layout this kernel assumes. Without
    # this, the kernel silently gathers from the wrong memory offsets.
    x = x.contiguous()
    B, C, H, W = x.shape
    AXIS_LEN, _, _, _ = _axis_strides(H, W, axis)

    key = ("sep", axis, AXIS_LEN, len(h_np), h_np.tobytes())
    if key not in cache:
        idx = torch.from_numpy(make_sep_idx(AXIS_LEN, len(h_np))).to(x.device)
        hten = torch.from_numpy(h_np.astype(np.float32)).to(x.device)
        cache[key] = (idx, hten)
    idx, hten = cache[key]

    return _SepFilterFn.apply(x, idx, hten, axis, H, W)


def decim_filter(x, ha_np, hb_np, axis, highpass, cache):
    """coldfilt (axis=2) / rowdfilt (axis=3). Halves the given axis."""
    x = x.contiguous()  # see comment in sep_filter
    B, C, H, W = x.shape
    AXIS_LEN, _, _, _ = _axis_strides(H, W, axis)

    key = ("decim", axis, AXIS_LEN, highpass, ha_np.tobytes(), hb_np.tobytes())
    if key not in cache:
        idx0, idx1, f0, f1 = make_decim_tables(AXIS_LEN, ha_np, hb_np, highpass)
        cache[key] = tuple(torch.from_numpy(a).to(x.device) for a in (idx0, idx1, f0, f1))
    idx0, idx1, f0, f1 = cache[key]

    return _DecimFilterFn.apply(x, idx0, idx1, f0, f1, axis, H, W)


def interp_filter(x, ha_np, hb_np, axis, highpass, cache):
    """colifilt (axis=2) / rowifilt (axis=3). Doubles the given axis."""
    x = x.contiguous()  # see comment in sep_filter
    B, C, H, W = x.shape
    AXIS_LEN, _, _, _ = _axis_strides(H, W, axis)

    key = ("interp", axis, AXIS_LEN, highpass, ha_np.tobytes(), hb_np.tobytes())
    if key not in cache:
        tabs = make_interp_tables(AXIS_LEN, ha_np, hb_np, highpass)
        cache[key] = tuple(torch.from_numpy(a).to(x.device) for a in tabs)
    sel0, sel1, sel2, sel3, f0, f1, f2, f3 = cache[key]

    return _InterpFilterFn.apply(x, sel0, sel1, sel2, sel3, f0, f1, f2, f3, axis, H, W)


_SQRT2 = 2 ** 0.5


def _to_np(buf):
    return buf.detach().cpu().numpy().ravel().astype(np.float32)


# --------------------------------------------------------------------------
# q2c / c2q  (quad-sample <-> complex-pair repacking, o_dim=2, ri_dim=-1)
# --------------------------------------------------------------------------
def _q2c(y):
    y = y * (1.0 / _SQRT2)
    a = y[:, :, 0::2, 0::2]
    b = y[:, :, 0::2, 1::2]
    c = y[:, :, 1::2, 0::2]
    d = y[:, :, 1::2, 1::2]
    return (a - d, b + c), (a + d, b - c)


def _c2q(w1, w2):
    w1r, w1i = w1
    w2r, w2i = w2
    x1 = w1r + w2r
    x2 = w1i + w2i
    x3 = w1i - w2i
    x4 = -w1r + w2r
    b, ch, r, c = w1r.shape
    y = w1r.new_zeros((b, ch, r * 2, c * 2))
    y[:, :, 0::2, 0::2] = x1
    y[:, :, 0::2, 1::2] = x2
    y[:, :, 1::2, 0::2] = x3
    y[:, :, 1::2, 1::2] = x4
    y = y * (1.0 / _SQRT2)
    return y


def _highs_to_orientations(lh, hl, hh):
    (d15r, d15i), (d165r, d165i) = _q2c(lh)
    (d45r, d45i), (d135r, d135i) = _q2c(hh)
    (d75r, d75i), (d105r, d105i) = _q2c(hl)
    reals = torch.stack([d15r, d45r, d75r, d105r, d135r, d165r], dim=2)
    imags = torch.stack([d15i, d45i, d75i, d105i, d135i, d165i], dim=2)
    return reals, imags


def _orientations_to_highs(reals, imags):
    dev = reals.device
    horiz = torch.index_select(reals, 2, torch.tensor([0, 5], device=dev))
    diag = torch.index_select(reals, 2, torch.tensor([1, 4], device=dev))
    vertic = torch.index_select(reals, 2, torch.tensor([2, 3], device=dev))
    deg15r, deg165r = torch.unbind(horiz, dim=2)
    deg45r, deg135r = torch.unbind(diag, dim=2)
    deg75r, deg105r = torch.unbind(vertic, dim=2)

    horiz = torch.index_select(imags, 2, torch.tensor([0, 5], device=dev))
    diag = torch.index_select(imags, 2, torch.tensor([1, 4], device=dev))
    vertic = torch.index_select(imags, 2, torch.tensor([2, 3], device=dev))
    deg15i, deg165i = torch.unbind(horiz, dim=2)
    deg45i, deg135i = torch.unbind(diag, dim=2)
    deg75i, deg105i = torch.unbind(vertic, dim=2)

    lh = _c2q((deg15r, deg15i), (deg165r, deg165i))
    hl = _c2q((deg75r, deg75i), (deg105r, deg105i))
    hh = _c2q((deg45r, deg45i), (deg135r, deg135i))
    return lh, hl, hh


def _combine_orientations(lh, hl, hh):
    highr, highi = _highs_to_orientations(lh, hl, hh)
    return torch.stack((highr, highi), dim=-1)  # (B,C,6,H,W,2)


# --------------------------------------------------------------------------
# Forward
# --------------------------------------------------------------------------
def dtcwt_forward_kernel(x, dwt, J=None):
    """
    x: (B, C, H, W) fp16 tensor.
    dwt: a pytorch_wavelets.DTCWTForward instance (its h0o/h1o/h0a/h0b/h1a/h1b
         buffers are used) -- or any object exposing those attributes.
    Returns (low, highs) matching dwt(x) with include_scale=False:
        low:  (B, C, H', W') fp16
        highs: list of length J, each (B, C, 6, H_j, W_j, 2) fp16
    """
    assert x.dtype == torch.float16, "dtcwt_forward_kernel expects fp16 input"
    if J is None:
        J = dwt.J

    h0o = _to_np(dwt.h0o); h1o = _to_np(dwt.h1o)
    h0a = _to_np(dwt.h0a); h0b = _to_np(dwt.h0b)
    h1a = _to_np(dwt.h1a); h1b = _to_np(dwt.h1b)

    cache = {}
    B, C, H, W = x.shape
    if H % 2 != 0:
        x = torch.cat((x, x[:, :, -1:]), dim=2)
    if W % 2 != 0:
        x = torch.cat((x, x[:, :, :, -1:]), dim=3)

    highs = [None] * J

    # ---- level 1 (biorthogonal near_sym_a) ----
    lo = sep_filter(x, h0o, axis=3, cache=cache)
    hi = sep_filter(x, h1o, axis=3, cache=cache)
    ll = sep_filter(lo, h0o, axis=2, cache=cache)
    lh = sep_filter(lo, h1o, axis=2, cache=cache)
    hl = sep_filter(hi, h0o, axis=2, cache=cache)
    hh = sep_filter(hi, h1o, axis=2, cache=cache)
    highs[0] = _combine_orientations(lh, hl, hh)
    low = ll

    # ---- levels 2..J (q-shift, dual tree) ----
    for j in range(1, J):
        r, c = low.shape[2:]
        if r % 4 != 0:
            low = torch.cat((low[:, :, 0:1], low, low[:, :, -1:]), dim=2)
        if c % 4 != 0:
            low = torch.cat((low[:, :, :, 0:1], low, low[:, :, :, -1:]), dim=3)

        lo = decim_filter(low, h0b, h0a, axis=3, highpass=False, cache=cache)
        hi = decim_filter(low, h1b, h1a, axis=3, highpass=True, cache=cache)

        ll = decim_filter(lo, h0b, h0a, axis=2, highpass=False, cache=cache)
        lh = decim_filter(lo, h1b, h1a, axis=2, highpass=True, cache=cache)
        hl = decim_filter(hi, h0b, h0a, axis=2, highpass=False, cache=cache)
        hh = decim_filter(hi, h1b, h1a, axis=2, highpass=True, cache=cache)

        highs[j] = _combine_orientations(lh, hl, hh)
        low = ll

    return low, highs


# --------------------------------------------------------------------------
# Inverse
# --------------------------------------------------------------------------
def _inv_j1(ll, s, g0, g1):
    if s is None:
        return sep_filter(sep_filter(ll, g0, axis=2, cache=_inv_j1.cache), g0, axis=3, cache=_inv_j1.cache)
    highr, highi = s[..., 0], s[..., 1]
    lh, hl, hh = _orientations_to_highs(highr, highi)
    cache = _inv_j1.cache
    hi = sep_filter(hh, g1, axis=2, cache=cache) + sep_filter(hl, g0, axis=2, cache=cache)
    lo = sep_filter(lh, g1, axis=2, cache=cache) + sep_filter(ll, g0, axis=2, cache=cache)
    y = sep_filter(hi, g1, axis=3, cache=cache) + sep_filter(lo, g0, axis=3, cache=cache)
    return y


def _inv_j2plus(ll, s, g0a, g1a, g0b, g1b):
    cache = _inv_j2plus.cache
    if s is None:
        t = interp_filter(ll, g0b, g0a, axis=2, highpass=False, cache=cache)
        return interp_filter(t, g0b, g0a, axis=3, highpass=False, cache=cache)
    highr, highi = s[..., 0], s[..., 1]
    lh, hl, hh = _orientations_to_highs(highr, highi)
    hi = (interp_filter(hh, g1b, g1a, axis=2, highpass=True, cache=cache)
          + interp_filter(hl, g0b, g0a, axis=2, highpass=False, cache=cache))
    lo = (interp_filter(lh, g1b, g1a, axis=2, highpass=True, cache=cache)
          + interp_filter(ll, g0b, g0a, axis=2, highpass=False, cache=cache))
    y = (interp_filter(hi, g1b, g1a, axis=3, highpass=True, cache=cache)
         + interp_filter(lo, g0b, g0a, axis=3, highpass=False, cache=cache))
    return y


def dtcwt_inverse_kernel(low, highs, iwt):
    """
    low: (B, C, H', W') fp16 final lowpass
    highs: list of J highpass tensors, each (B, C, 6, H_j, W_j, 2) fp16
    iwt: a pytorch_wavelets.DTCWTInverse instance (its g0o/g1o/g0a/g0b/g1a/g1b
         buffers are used).
    Returns reconstructed (B, C, H, W) fp16 tensor.
    """
    assert low.dtype == torch.float16
    g0o = _to_np(iwt.g0o); g1o = _to_np(iwt.g1o)
    g0a = _to_np(iwt.g0a); g0b = _to_np(iwt.g0b)
    g1a = _to_np(iwt.g1a); g1b = _to_np(iwt.g1b)

    _inv_j1.cache = {}
    _inv_j2plus.cache = {}

    J = len(highs)
    for j in range(J - 1, 0, -1):
        s = highs[j]
        if s is not None:
            r, c = low.shape[2:]
            r1, c1 = s.shape[3], s.shape[4]
            if r != r1 * 2:
                low = low[:, :, 1:-1]
            if c != c1 * 2:
                low = low[:, :, :, 1:-1]
        low = _inv_j2plus(low, s, g0a, g1a, g0b, g1b)

    if highs[0] is not None:
        r, c = low.shape[2:]
        r1, c1 = highs[0].shape[3], highs[0].shape[4]
        if r != r1 * 2:
            low = low[:, :, 1:-1]
        if c != c1 * 2:
            low = low[:, :, :, 1:-1]

    low = _inv_j1(low, highs[0], g0o, g1o)
    return low


class DTCWTForward(nn.Module):
    """FP16 Triton-accelerated DTCWT forward. Drop-in for pytorch_wavelets."""

    def __init__(self, J=3, biort='near_sym_a', qshift='qshift_a',
                 o_dim=2, ri_dim=-1, mode='symmetric', include_scale=False):
        super().__init__()
        # Use pytorch_wavelets instance just to get filter coefficients
        self._ref = _PytorchDTCWTForward(
            J=J, biort=biort, qshift=qshift,
            o_dim=o_dim, ri_dim=ri_dim, mode=mode,
            include_scale=include_scale,
        )
        self.J = J
        self.include_scale = include_scale

        # Register filter buffers so they move with .to(device)
        for name in ['h0o', 'h1o', 'h0a', 'h0b', 'h1a', 'h1b']:
            buf = getattr(self._ref, name)
            self.register_buffer(name, buf.clone())

    def forward(self, x):
        """
        x: (B, C, H, W) fp32 tensor
        Returns: (low, highs) in fp32, differentiable w.r.t. x
        """
        # Convert to fp16 for Triton kernels
        x_fp16 = x.half()

        # Run Triton forward
        low_fp16, highs_fp16 = dtcwt_forward_kernel(x_fp16, self, J=self.J)

        # Convert back to fp32 for downstream complex math
        low = low_fp16.float()
        highs = [h.float() if h is not None else None for h in highs_fp16]

        if self.include_scale:
            return low, highs
        return low, highs

    def extra_repr(self):
        return f"J={self.J}, Triton FP16"


class DTCWTInverse(nn.Module):
    """FP16 Triton-accelerated DTCWT inverse. Drop-in for pytorch_wavelets."""

    def __init__(self, biort='near_sym_a', qshift='qshift_a',
                 o_dim=2, ri_dim=-1, mode='symmetric'):
        super().__init__()
        self._ref = _PytorchDTCWTInverse(
            biort=biort, qshift=qshift,
            o_dim=o_dim, ri_dim=ri_dim, mode=mode,
        )

        for name in ['g0o', 'g1o', 'g0a', 'g0b', 'g1a', 'g1b']:
            buf = getattr(self._ref, name)
            self.register_buffer(name, buf.clone())

    def forward(self, coeffs):
        """
        coeffs: (low, highs) in fp32
        Returns: (B, C, H, W) fp32 reconstructed tensor, differentiable
        w.r.t. low and every tensor in highs.
        """
        low, highs = coeffs

        # Convert to fp16 for Triton kernels
        low_fp16 = low.half()
        highs_fp16 = [h.half() if h is not None else None for h in highs]

        # Run Triton inverse
        recon_fp16 = dtcwt_inverse_kernel(low_fp16, highs_fp16, self)

        # Convert back to fp32
        return recon_fp16.float()
