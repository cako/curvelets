"""Tests for group-major UDCTPlan execution, scale slicing, and batch_chunk_bytes."""

# mypy: disable-error-code="untyped-decorator"

from __future__ import annotations

import pytest
import torch

from curvelets.torch import UDCT
from curvelets.torch._triton_fold import triton_available


def _select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.mark.parametrize("shape", [(64, 64), (16, 16, 16)])
@pytest.mark.parametrize("transform_kind", ["real", "complex"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batch_shape", [(), (1,), (2,), (4,)])
def test_group_major_matches_flat(
    shape: tuple[int, ...],
    transform_kind: str,
    dtype: torch.dtype,
    batch_shape: tuple[int, ...],
) -> None:
    device = _select_device()
    num_scales = 3 if len(shape) == 2 else 2
    udct = UDCT(
        shape=shape,
        num_scales=num_scales,
        wedges_per_direction=3,
        transform_kind=transform_kind,  # type: ignore[arg-type]
        dtype=dtype,
    ).to(device)
    plan = udct._get_plan()  # pylint: disable=protected-access
    gen = torch.Generator(device="cpu").manual_seed(0)
    in_dtype = (
        torch.promote_types(dtype, torch.complex64)
        if transform_kind == "complex"
        else dtype
    )
    x = torch.randn(*batch_shape, *shape, generator=gen, dtype=in_dtype).to(device)

    ref_groups = plan.forward_groups(x)
    gm_groups = plan.forward_group_major(x)
    assert len(gm_groups) == len(ref_groups)
    atol = 1e-5 if dtype == torch.float32 else 1e-12
    for ref, got in zip(ref_groups, gm_groups, strict=True):
        assert got.is_contiguous()
        assert got.shape == ref.shape
        assert torch.allclose(got, ref, atol=atol, rtol=atol)

    ref_flat = plan.forward_flat(x)
    ref_recon = plan.backward_flat(ref_flat)
    gm_recon = plan.backward_group_major(gm_groups)
    assert gm_recon.shape == ref_recon.shape
    assert torch.allclose(gm_recon, ref_recon, atol=atol, rtol=atol)


def test_forward_group_major_scales() -> None:
    device = _select_device()
    udct = UDCT(
        shape=(64, 64),
        num_scales=4,
        wedges_per_direction=3,
        transform_kind="real",
        dtype=torch.float32,
    ).to(device)
    plan = udct._get_plan()  # pylint: disable=protected-access
    x = torch.randn(3, 64, 64, device=device, dtype=torch.float32)

    full = plan.forward_group_major(x)
    group_scales: list[set[int]] = []
    entry_idx = 0
    for g in plan.groups:
        group_scales.append({plan.layout[entry_idx + k][0] for k in range(g.count)})
        entry_idx += g.count

    # Single scale (contiguous slice of groups)
    s1 = plan.forward_group_major(x, scales=[1])
    expected_s1 = [full[i] for i, gs in enumerate(group_scales) if 1 in gs]
    assert len(s1) == len(expected_s1)
    for got, ref in zip(s1, expected_s1, strict=True):
        assert got.is_contiguous()
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)

    # Non-contiguous scales
    s02 = plan.forward_group_major(x, scales=[0, 2])
    expected_s02 = [full[i] for i, gs in enumerate(group_scales) if 0 in gs or 2 in gs]
    assert len(s02) == len(expected_s02)
    for got, ref in zip(s02, expected_s02, strict=True):
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="non-empty"):
        plan.forward_group_major(x, scales=[])
    with pytest.raises(ValueError, match="out of range"):
        plan.forward_group_major(x, scales=[99])


def test_batch_chunk_bytes_configurable() -> None:
    udct_none = UDCT(
        shape=(32, 32), num_scales=2, wedges_per_direction=3, batch_chunk_bytes=None
    )
    assert udct_none._get_plan().batch_chunk_bytes is None  # pylint: disable=protected-access

    udct_custom = UDCT(
        shape=(32, 32), num_scales=2, wedges_per_direction=3, batch_chunk_bytes=12345
    )
    assert udct_custom._get_plan().batch_chunk_bytes == 12345  # pylint: disable=protected-access


def test_group_major_empty_batch() -> None:
    device = _select_device()
    udct = UDCT(
        shape=(32, 32), num_scales=2, wedges_per_direction=3, transform_kind="real"
    ).to(device)
    plan = udct._get_plan()  # pylint: disable=protected-access
    x = torch.empty(0, 32, 32, device=device, dtype=torch.float32)
    gm = plan.forward_group_major(x)
    assert len(gm) == len(plan.groups)
    assert all(g.shape[0] == 0 for g in gm)
    recon = plan.backward_group_major(gm)
    assert recon.shape == x.shape


@pytest.mark.skipif(
    not torch.cuda.is_available() or not triton_available(),
    reason="requires CUDA + Triton",
)
def test_group_major_cuda_graph_safe() -> None:
    device = torch.device("cuda")
    udct = UDCT(
        shape=(256, 128),
        num_scales=4,
        wedges_per_direction=3,
        transform_kind="real",
        dtype=torch.float32,
        batch_chunk_bytes=None,
    ).to(device)
    plan = udct._get_plan()  # pylint: disable=protected-access
    x = torch.randn(4, 256, 128, device=device, dtype=torch.float32)

    # Warmup
    ref_g = plan.forward_group_major(x)
    ref_r = plan.backward_group_major(ref_g)
    torch.cuda.synchronize()

    static_x = x.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g = plan.forward_group_major(static_x)
        out_r = plan.backward_group_major(out_g)

    static_x.copy_(x)
    g.replay()
    torch.cuda.synchronize()
    for a, b in zip(out_g, ref_g, strict=True):
        assert torch.allclose(a, b, atol=0.0, rtol=0.0)
    assert torch.allclose(out_r, ref_r, atol=0.0, rtol=0.0)

    # New input values on replay
    x2 = torch.randn_like(x)
    ref_g2 = plan.forward_group_major(x2)
    ref_r2 = plan.backward_group_major(ref_g2)
    static_x.copy_(x2)
    g.replay()
    torch.cuda.synchronize()
    for a, b in zip(out_g, ref_g2, strict=True):
        assert torch.allclose(a, b, atol=0.0, rtol=0.0)
    assert torch.allclose(out_r, ref_r2, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("transform_kind", ["real", "complex"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_udct_default_nested_autograd(transform_kind: str, dtype: torch.dtype) -> None:
    device = _select_device()
    udct = UDCT(
        shape=(64, 64),
        num_scales=3,
        wedges_per_direction=3,
        transform_kind=transform_kind,  # type: ignore[arg-type]
        dtype=dtype,
    ).to(device)
    in_dtype = (
        torch.promote_types(dtype, torch.complex64)
        if transform_kind == "complex"
        else dtype
    )
    x = torch.randn(2, 64, 64, device=device, dtype=in_dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    # Default nested forward + backward with gradients
    coeffs = udct.forward(x)
    recon = udct.backward(coeffs)
    loss = recon.abs().pow(2).sum()
    loss.backward()

    # Flat reference
    flat_ref = udct.forward(x_ref, structured=False)
    recon_ref = udct.backward(flat_ref)
    loss_ref = recon_ref.abs().pow(2).sum()
    loss_ref.backward()

    atol = 1e-4 if dtype == torch.float32 else 1e-11
    assert torch.allclose(recon, recon_ref, atol=atol, rtol=atol)
    assert x.grad is not None
    assert x_ref.grad is not None
    assert torch.allclose(x.grad, x_ref.grad, atol=atol, rtol=atol)
