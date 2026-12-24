"""Triton kernels for :mod:`curvelets.torch._triton_fold` (imported only with Triton)."""

# mypy: disable-error-code="misc, no-untyped-def"

# pylint: disable=invalid-name
from __future__ import annotations

import functools
import importlib.util
import tempfile
from pathlib import Path
from typing import Any

# Triton is optional: this module is imported only when it is installed.
import triton  # pylint: disable=import-error
import triton.language as tl  # pylint: disable=import-error

MAX_DIRECT_GROUP_PTRS = 32


@triton.jit  # type: ignore[untyped-decorator]
def csr_fold_kernel(
    src_ptr,
    out_ptr,
    row_ptr,
    col_ptr,
    w_ptr,
    rows,
    num_targets,
    src_row_stride,
    out_row_stride,
    BLOCK_T: tl.constexpr,
    BLOCK_B: tl.constexpr,
    PAIR: tl.constexpr,
):
    """``out[b, t] = sum_k w[k] * src[b, col[k]]`` over ``k`` in ``row_ptr[t]:row_ptr[t+1]``.

    Complex values are interleaved real pairs; ``PAIR`` weights scale the real and
    imaginary parts separately. Each program owns ``BLOCK_B`` rows x ``BLOCK_T``
    targets and loads every table entry once for all of its rows.
    """
    pid_t = tl.program_id(0)
    pid_b = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < num_targets
    start = tl.load(row_ptr + t, mask=t_mask, other=0)
    stop = tl.load(row_ptr + t + 1, mask=t_mask, other=0)
    count = stop - start
    b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    b_mask = b < rows
    src_rows = src_ptr + b.to(tl.int64)[:, None] * src_row_stride
    acc_dtype = src_ptr.dtype.element_ty
    acc_re = tl.zeros((BLOCK_B, BLOCK_T), dtype=acc_dtype)
    acc_im = tl.zeros((BLOCK_B, BLOCK_T), dtype=acc_dtype)
    for k in range(tl.max(count, axis=0)):
        m = t_mask & (k < count)
        j = start + k
        s = tl.load(col_ptr + j, mask=m, other=0).to(tl.int64)
        if PAIR:
            w_re = tl.load(w_ptr + 2 * j, mask=m, other=0.0).to(acc_dtype)
            w_im = tl.load(w_ptr + 2 * j + 1, mask=m, other=0.0).to(acc_dtype)
        else:
            w_re = tl.load(w_ptr + j, mask=m, other=0.0).to(acc_dtype)
            w_im = w_re
        mm = b_mask[:, None] & m[None, :]
        p = src_rows + 2 * s[None, :]
        acc_re += tl.load(p, mask=mm, other=0.0) * w_re[None, :]
        acc_im += tl.load(p + 1, mask=mm, other=0.0) * w_im[None, :]
    o = out_ptr + b.to(tl.int64)[:, None] * out_row_stride + 2 * t[None, :]
    om = b_mask[:, None] & t_mask[None, :]
    tl.store(o, acc_re, mask=om)
    tl.store(o + 1, acc_im, mask=om)


@triton.jit  # type: ignore[untyped-decorator]
def csr_fold_fwd_group_major_kernel(
    src_ptr,
    out_gm_ptr,
    row_ptr,
    col_ptr,
    w_ptr,
    t_goff_ptr,
    t_glen_ptr,
    t_loc_ptr,
    rows,
    num_targets,
    src_row_stride,
    BLOCK_T: tl.constexpr,
    BLOCK_B: tl.constexpr,
    PAIR: tl.constexpr,
):
    """Forward CSR fold writing directly into group-major contiguous layout.

    Each target ``t`` maps to ``out_gm[rows * goff[t] + b * glen[t] + loc[t]]``,
    so every group slice ``out_gm[rows * goff : rows * (goff + glen)]`` is
    contiguous with shape ``(rows, g.count, *g.shape)``.
    """
    pid_t = tl.program_id(0)
    pid_b = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < num_targets
    start = tl.load(row_ptr + t, mask=t_mask, other=0)
    stop = tl.load(row_ptr + t + 1, mask=t_mask, other=0)
    count = stop - start
    b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    b_mask = b < rows
    b64 = b.to(tl.int64)[:, None]

    goff = tl.load(t_goff_ptr + t, mask=t_mask, other=0).to(tl.int64)[None, :]
    glen = tl.load(t_glen_ptr + t, mask=t_mask, other=0).to(tl.int64)[None, :]
    loc = tl.load(t_loc_ptr + t, mask=t_mask, other=0).to(tl.int64)[None, :]

    src_rows = src_ptr + b64 * src_row_stride
    acc_dtype = src_ptr.dtype.element_ty
    acc_re = tl.zeros((BLOCK_B, BLOCK_T), dtype=acc_dtype)
    acc_im = tl.zeros((BLOCK_B, BLOCK_T), dtype=acc_dtype)
    for k in range(tl.max(count, axis=0)):
        m = t_mask & (k < count)
        j = start + k
        c = tl.load(col_ptr + j, mask=m, other=0).to(tl.int64)
        if PAIR:
            w_re = tl.load(w_ptr + 2 * j, mask=m, other=0.0).to(acc_dtype)
            w_im = tl.load(w_ptr + 2 * j + 1, mask=m, other=0.0).to(acc_dtype)
        else:
            w_re = tl.load(w_ptr + j, mask=m, other=0.0).to(acc_dtype)
            w_im = w_re
        mm = b_mask[:, None] & m[None, :]
        p = src_rows + 2 * c[None, :]
        acc_re += tl.load(p, mask=mm, other=0.0) * w_re[None, :]
        acc_im += tl.load(p + 1, mask=mm, other=0.0) * w_im[None, :]

    # Do NOT call rows.to(tl.int64): Triton specializes rows=1 as Python int.
    # Multiplying by int64 ``goff`` promotes cleanly for all rows >= 1.
    out_idx = rows * goff + b64 * glen + loc
    om = b_mask[:, None] & t_mask[None, :]
    tl.store(out_gm_ptr + 2 * out_idx, acc_re, mask=om)
    tl.store(out_gm_ptr + 2 * out_idx + 1, acc_im, mask=om)


@triton.jit  # type: ignore[untyped-decorator]
def csr_fold_fwd_slice_gm_kernel(
    src_ptr,
    out_gm_ptr,
    row_ptr,
    col_ptr,
    w_ptr,
    t_goff_ptr,
    t_glen_ptr,
    t_loc_ptr,
    rows,
    slice_len,
    src_row_stride,
    BLOCK_T: tl.constexpr,
    BLOCK_B: tl.constexpr,
    PAIR: tl.constexpr,
):
    """Forward CSR fold for a contiguous target slice into group-major layout."""
    pid_t = tl.program_id(0)
    pid_b = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < slice_len
    start = tl.load(row_ptr + t, mask=t_mask, other=0)
    stop = tl.load(row_ptr + t + 1, mask=t_mask, other=0)
    count = stop - start
    b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    b_mask = b < rows
    b64 = b.to(tl.int64)[:, None]

    goff = tl.load(t_goff_ptr + t, mask=t_mask, other=0).to(tl.int64)[None, :]
    glen = tl.load(t_glen_ptr + t, mask=t_mask, other=0).to(tl.int64)[None, :]
    loc = tl.load(t_loc_ptr + t, mask=t_mask, other=0).to(tl.int64)[None, :]

    src_rows = src_ptr + b64 * src_row_stride
    acc_dtype = src_ptr.dtype.element_ty
    acc_re = tl.zeros((BLOCK_B, BLOCK_T), dtype=acc_dtype)
    acc_im = tl.zeros((BLOCK_B, BLOCK_T), dtype=acc_dtype)
    for k in range(tl.max(count, axis=0)):
        m = t_mask & (k < count)
        j = start + k
        c = tl.load(col_ptr + j, mask=m, other=0).to(tl.int64)
        if PAIR:
            w_re = tl.load(w_ptr + 2 * j, mask=m, other=0.0).to(acc_dtype)
            w_im = tl.load(w_ptr + 2 * j + 1, mask=m, other=0.0).to(acc_dtype)
        else:
            w_re = tl.load(w_ptr + j, mask=m, other=0.0).to(acc_dtype)
            w_im = w_re
        mm = b_mask[:, None] & m[None, :]
        p = src_rows + 2 * c[None, :]
        acc_re += tl.load(p, mask=mm, other=0.0) * w_re[None, :]
        acc_im += tl.load(p + 1, mask=mm, other=0.0) * w_im[None, :]

    out_idx = rows * goff + b64 * glen + loc
    om = b_mask[:, None] & t_mask[None, :]
    tl.store(out_gm_ptr + 2 * out_idx, acc_re, mask=om)
    tl.store(out_gm_ptr + 2 * out_idx + 1, acc_im, mask=om)


@functools.lru_cache(maxsize=32)
def get_csr_fold_bwd_groups_kernel(num_groups: int) -> Any:
    """Return a cached, CUDA-graph-safe backward fold kernel for ``num_groups`` pointers.

    Each group FFT output is passed as its own pointer argument (``s0_ptr`` ..
    ``s{G-1}_ptr``) so there is zero host-to-device pointer-table copy and the
    kernel is safe inside ``torch.cuda.CUDAGraph``.
    """
    if not isinstance(num_groups, int) or num_groups < 1:
        msg = f"num_groups must be a positive int, got {num_groups!r}"
        raise ValueError(msg)
    if num_groups > MAX_DIRECT_GROUP_PTRS:
        msg = (
            f"num_groups={num_groups} exceeds MAX_DIRECT_GROUP_PTRS="
            f"{MAX_DIRECT_GROUP_PTRS}"
        )
        raise ValueError(msg)

    ptrs = ", ".join(f"s{i}_ptr" for i in range(num_groups))
    lens = ", ".join(f"L{i}: tl.constexpr" for i in range(num_groups))
    loads = "\n".join(
        f"        m{i} = mm & (g == {i})[None, :]\n"
        f"        p{i} = s{i}_ptr + b64 * (2 * L{i}) + 2 * loc[None, :]\n"
        f"        v_re += tl.load(p{i}, mask=m{i}, other=0.0)\n"
        f"        v_im += tl.load(p{i} + 1, mask=m{i}, other=0.0)"
        for i in range(num_groups)
    )
    src = f"""
@triton.jit
def _csr_fold_bwd_{num_groups}grp_kernel(
    {ptrs},
    out_ptr,
    row_ptr,
    col_grp_ptr,
    col_loc_ptr,
    w_ptr,
    rows,
    num_targets,
    out_row_stride,
    {lens},
    BLOCK_T: tl.constexpr,
    BLOCK_B: tl.constexpr,
    PAIR: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_b = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < num_targets
    start = tl.load(row_ptr + t, mask=t_mask, other=0)
    stop = tl.load(row_ptr + t + 1, mask=t_mask, other=0)
    count = stop - start
    b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
    b_mask = b < rows
    b64 = b.to(tl.int64)[:, None]

    acc_dtype = out_ptr.dtype.element_ty
    acc_re = tl.zeros((BLOCK_B, BLOCK_T), dtype=acc_dtype)
    acc_im = tl.zeros((BLOCK_B, BLOCK_T), dtype=acc_dtype)
    for k in range(tl.max(count, axis=0)):
        m = t_mask & (k < count)
        j = start + k
        g = tl.load(col_grp_ptr + j, mask=m, other=0)
        loc = tl.load(col_loc_ptr + j, mask=m, other=0).to(tl.int64)
        if PAIR:
            w_re = tl.load(w_ptr + 2 * j, mask=m, other=0.0).to(acc_dtype)
            w_im = tl.load(w_ptr + 2 * j + 1, mask=m, other=0.0).to(acc_dtype)
        else:
            w_re = tl.load(w_ptr + j, mask=m, other=0.0).to(acc_dtype)
            w_im = w_re
        mm = b_mask[:, None] & m[None, :]
        v_re = tl.zeros((BLOCK_B, BLOCK_T), dtype=acc_dtype)
        v_im = tl.zeros((BLOCK_B, BLOCK_T), dtype=acc_dtype)
{loads}
        acc_re += v_re * w_re[None, :]
        acc_im += v_im * w_im[None, :]

    o = out_ptr + b64 * out_row_stride + 2 * t[None, :]
    om = b_mask[:, None] & t_mask[None, :]
    tl.store(o, acc_re, mask=om)
    tl.store(o + 1, acc_im, mask=om)
"""
    gen_dir = Path(tempfile.gettempdir()) / "curvelets_triton_gen"
    gen_dir.mkdir(parents=True, exist_ok=True)
    mod_name = f"_curvelets_csr_fold_bwd_{num_groups}grp_v1"
    mod_path = gen_dir / f"{mod_name}.py"
    full_src = "import triton\nimport triton.language as tl\n" + src
    if not mod_path.exists() or mod_path.read_text(encoding="utf-8") != full_src:
        tmp_path = mod_path.with_suffix(".py.tmp")
        tmp_path.write_text(full_src, encoding="utf-8")
        tmp_path.replace(mod_path)
    spec = importlib.util.spec_from_file_location(mod_name, mod_path)
    if spec is None or spec.loader is None:
        msg = f"failed to load generated Triton kernel module {mod_path}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, f"_csr_fold_bwd_{num_groups}grp_kernel")
