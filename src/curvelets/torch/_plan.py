"""Fused execution plan for the PyTorch UDCT.

The reference implementation (``_forward_transform`` / ``_backward_transform``)
handles one wedge at a time: a gather, a fold, a small FFT and a scale per wedge,
i.e. roughly ten kernel launches per wedge. On a GPU that makes the transform
launch-bound: thousands of tiny kernels for large configurations.

:class:`UDCTPlan` precomputes the same arithmetic for *all* wedges at once:

- forward: one full-size FFT, one fold of every window sample into a flat
  buffer laid out in :meth:`UDCT.vect` order, and one batched inverse FFT per run
  of consecutive equal-shape wedges;
- backward: the mirror image (batched FFTs, one fold, one full-size inverse FFT).

The fold step has one implementation per device class:

- GPUs and other accelerators: one deterministic CSR fold over all
  wedges (:class:`~._foldmap.CsrFold`) and batched FFTs, i.e. few launches.
- CPUs: sorted scatter-adds (:class:`~._foldmap.ScatterFold`), applied row by
  row, with no redundant arithmetic. The forward folds all wedges at once (it
  has to read the whole spectrum anyway). The backward is cache-blocked: wedges
  are processed in chunks of about :data:`CPU_CHUNK_ELEMENTS` coefficients,
  each transformed and folded into the spectrum while it is still in cache, so
  the large intermediate buffer of all coefficient spectra never exists.
The real transform works on half spectra: the forward gathers from ``rfftn`` of
the (real) input, reading ``conj(F[-k])`` for frequencies outside the stored
half, and the backward accumulates the Hermitian part of the spectrum,
``A + conj(B)``, whose ``irfftn`` equals ``ifftn(F).real``. That halves the
full-size FFTs and buffers. The CSR folds apply the conjugation on the fly
with per-term weight pairs ``(w, -w)`` for the real and imaginary parts, so the
backward is one fold and the forward reads the half spectrum directly; the CPU
scatter folds read conjugated terms from a ``[F, conj(F)]`` scratch buffer.
On accelerators, the ``1/size`` normalization of each wedge's inverse FFT is
also folded into the forward weights (the FFTs then run unnormalized).

Large batches on accelerators are processed one row at a time when a single
row's working set already exceeds the device's L2 cache
(:attr:`UDCTPlan.batch_chunk_bytes`). A whole batch of such inputs runs every
stage at DRAM bandwidth, while row by row each stage's buffers stay largely in
L2, and each row still has enough GPU work to hide its kernel launches.
Batches of smaller inputs run whole: for them, more launches would cost more
than the cache saves.

The launch count does not grow with the number of wedges. Every op is
out-of-place and differentiable, so the plan works under autograd and
``torch.vmap``, and it accepts arbitrary leading batch dimensions. The CSR
path traces into a single graph under ``torch.compile``.
"""

from __future__ import annotations

# pylint: disable=duplicate-code,too-many-lines
import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import torch

from ._foldmap import CsrFold, ScatterFold, _functorch_wrapped, _index_dtype
from ._periodized_fft import _ravel_multi_index, _unravel_index
from ._sparse_window import SparseWindow
from ._triton_fold import triton_device
from ._utils import ParamUDCT
from .typing import UDCTCoefficients, UDCTWindows

CPU_CHUNK_ELEMENTS = 1 << 19  # coefficients per CPU chunk (~4 MiB as complex64)

# Gather plans fold each wedge's 1/size into the forward weights.
_IFFTN_UNNORMALIZED = partial(torch.fft.ifftn, norm="forward")


def _direct_ok(tensor: torch.Tensor) -> bool:
    """Whether FFT results may be written in place into a preallocated buffer.

    ``out=`` variants are not differentiable and are not supported inside
    functorch transforms (``vmap``, ``grad``) or traced graphs
    (``torch.compile``), so fall back in those cases.
    """
    if torch.compiler.is_compiling():
        return False
    if torch.is_grad_enabled() and tensor.requires_grad:
        return False
    return not _functorch_wrapped(tensor)


@dataclass(frozen=True)
class _Group:
    """Run of consecutive wedges (in ``vect`` order) that share a decimated shape."""

    offset: int
    count: int
    shape: tuple[int, ...]
    fwd_scale: tuple[float, ...]
    bwd_scale: tuple[float, ...]

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def stop(self) -> int:
        return self.offset + self.count * self.size


@dataclass(frozen=True)
class _Entry:
    window: SparseWindow
    flip: bool
    fwd_scale: float
    bwd_scale: float
    position: tuple[int, int, int]  # (scale, direction, wedge) in the output


@dataclass(frozen=True)
class _CpuChunk:
    """Consecutive wedges of one group, folded and transformed together on CPU."""

    start: int  # slot range [start, stop) in the flat coefficient vector
    stop: int
    count: int
    shape: tuple[int, ...]
    bwd: tuple[ScatterFold, ...]  # this chunk's spectra -> spectrum (plain, conj)


@dataclass(frozen=True)
class _GroupMajorMeta:
    """Lazily built index tables for group-major Triton forward/backward."""

    t_goff: torch.Tensor
    t_glen: torch.Tensor
    t_loc: torch.Tensor
    bwd_col_grp: torch.Tensor
    bwd_col_loc: torch.Tensor
    group_lens: tuple[int, ...]
    group_scales: tuple[tuple[int, ...], ...]


@dataclass
class UDCTPlan:
    """
    Flattened index maps and scale factors for a fused forward/backward UDCT.

    Build it with :meth:`build`; the coefficient layout matches :meth:`UDCT.vect`
    and the results match the per-wedge reference implementation.
    """

    shape: tuple[int, ...]
    complex_output: bool
    groups: list[_Group]
    layout: list[tuple[int, int, int]]
    num_directions: list[int]
    ncoef: int
    # Forward: spectrum -> folded coefficients. Gather: reads the (half)
    # spectrum, conj via weight pairs. Scatter: reads [F, conj F] (real) or F.
    fwd_map: CsrFold | ScatterFold
    # Accelerator backward (CSR strategy): one fold over all wedges.
    bwd_map: CsrFold | None  # coefficient spectra -> spectrum (half or full)
    # CPU backward (scatter strategy): cache-sized chunks of wedges.
    cpu_chunks: list[_CpuChunk] | None
    # Accelerators: the device's L2 size. Batches whose rows each need more
    # working memory than this run row by row; None runs every batch whole.
    batch_chunk_bytes: int | None = None
    # Device the plan was built for: its fold strategy, Triton kernels and
    # batch chunking are chosen for it. ``torch.load(map_location=...)`` moves
    # the tensors but not these choices, so the owner rebuilds on a mismatch.
    device: torch.device | None = None
    # CPU forward scratch space ([F, conj F]), reused across calls per thread.
    # Freshly allocated large buffers cost about as much as the FFTs on CPUs,
    # because every page is faulted in again; GPU memory is recycled by PyTorch.
    _scratch: threading.local = field(
        default_factory=threading.local, repr=False, compare=False
    )
    _gm_meta: _GroupMajorMeta | None = field(default=None, repr=False, compare=False)

    # ------------------------------------------------------------------ build
    @classmethod
    def build(
        cls,
        parameters: ParamUDCT,
        windows: UDCTWindows,
        decimation_ratios: list[torch.Tensor],
        *,
        complex_mode: bool,
        fold_strategy: str | None = None,
    ) -> UDCTPlan:
        """
        Build the plan from windows with attached periodized maps.

        Parameters
        ----------
        parameters : ParamUDCT
            Transform parameters.
        windows : UDCTWindows
            Windows with ``attach_periodized`` maps (and flipped maps in complex
            mode).
        decimation_ratios : list[torch.Tensor]
            Decimation ratios (CPU tensors preferred; only read via ``tolist``).
        complex_mode : bool
            Complex transform (separate positive/negative frequency bands).
        fold_strategy : {"scatter", "csr"}, optional
            Execution strategy. By default CPUs get ``"scatter"`` (cache-blocked
            chunks) and every other device (CUDA, MPS, XPU, ...) ``"csr"``.

        Returns
        -------
        UDCTPlan
            The plan. Entry order, scale factors and wavelet-mode handling mirror
            ``_apply_forward_transform_*`` and ``_apply_backward_transform_*``.
        """
        entries = _plan_entries(
            parameters, windows, decimation_ratios, complex_mode=complex_mode
        )
        groups: list[_Group] = []
        idx: list[torch.Tensor] = []
        gidx: list[torch.Tensor] = []
        fwd_w: list[torch.Tensor] = []
        bwd_w: list[torch.Tensor] = []
        offset = 0
        for entry in entries:
            window = entry.window
            if window.out_shape is None:
                msg = "windows must have periodized maps attached"
                raise ValueError(msg)
            indices, folded = window.resolve_indices(flip=entry.flip)
            out_shape = tuple(window.out_shape)
            last = groups[-1] if groups else None
            if last is not None and last.shape == out_shape:
                groups[-1] = _Group(
                    last.offset,
                    last.count + 1,
                    out_shape,
                    (*last.fwd_scale, entry.fwd_scale),
                    (*last.bwd_scale, entry.bwd_scale),
                )
            else:
                groups.append(
                    _Group(offset, 1, out_shape, (entry.fwd_scale,), (entry.bwd_scale,))
                )
            idx.append(indices)
            gidx.append(folded + offset)
            # Per-wedge normalizations are folded into the fold weights: the
            # FFTs are linear, so scaling before them saves a full pass over
            # the coefficients in each direction.
            fwd_w.append(window.values * entry.fwd_scale)
            bwd_w.append(window.values * entry.bwd_scale)
            offset += math.prod(out_shape)

        fwd_idx = torch.cat(idx)
        fwd_gidx = torch.cat(gidx)
        fwd_vals = torch.cat(fwd_w)
        bwd_vals = torch.cat(bwd_w)
        bwd_idx, bwd_gidx = fwd_idx, fwd_gidx

        shape = tuple(parameters.shape)
        numel = math.prod(shape)
        if complex_mode:
            fwd_c = (fwd_gidx, fwd_idx, fwd_vals)
            bwd_c = [(bwd_idx, bwd_gidx, bwd_vals)]
            num_spectrum, num_fwd_sources = numel, numel
        else:
            fwd_c, bwd_c, num_spectrum = _half_spectrum_contributions(
                shape, (fwd_idx, fwd_gidx, fwd_vals), (bwd_idx, bwd_gidx, bwd_vals)
            )
            num_fwd_sources = 2 * num_spectrum

        strategy = fold_strategy
        if strategy is None:
            strategy = "scatter" if fwd_idx.device.type == "cpu" else "csr"
        fwd_map: CsrFold | ScatterFold
        bwd_map = None
        cpu_chunks = None
        if strategy == "csr":
            fwd_map, bwd_map = _csr_folds(
                groups, fwd_c, bwd_c, offset, num_spectrum, complex_mode=complex_mode
            )
        elif strategy == "scatter":
            fwd_map = ScatterFold.build(*fwd_c, offset, num_fwd_sources)
            cpu_chunks = _cpu_chunks(groups, bwd_c, num_spectrum)
        else:
            msg = f"unknown fold strategy {strategy!r}"
            raise ValueError(msg)

        num_directions = [1] + [
            2 * parameters.ndim
            if complex_mode and len(windows[scale_idx]) > 1
            else len(windows[scale_idx])
            for scale_idx in range(1, parameters.num_scales)
        ]
        return cls(
            shape=shape,
            complex_output=complex_mode,
            groups=groups,
            layout=[entry.position for entry in entries],
            num_directions=num_directions,
            ncoef=offset,
            fwd_map=fwd_map,
            bwd_map=bwd_map,
            cpu_chunks=cpu_chunks,
            batch_chunk_bytes=(
                _l2_cache_bytes(fwd_idx.device) if strategy == "csr" else None
            ),
            device=fwd_idx.device,
        )

    # Thread-local scratch cannot be pickled or deep-copied (``copy.deepcopy``,
    # ``torch.save`` of a module): drop it, and start empty on the copy.
    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        del state["_scratch"]
        state["_gm_meta"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._scratch = threading.local()
        self._gm_meta = None

    def _get_gm_meta(self) -> _GroupMajorMeta:
        """Build and cache group-major index tables on the plan's device."""
        meta = self._gm_meta
        if meta is not None:
            return meta
        if not isinstance(self.fwd_map, CsrFold) or self.bwd_map is None:
            msg = "group-major Triton metadata requires a CSR plan"
            raise RuntimeError(msg)
        device = self.fwd_map.row_ptr.device
        t_goff = torch.empty(self.ncoef, device=device, dtype=torch.int32)
        t_glen = torch.empty(self.ncoef, device=device, dtype=torch.int32)
        t_loc = torch.empty(self.ncoef, device=device, dtype=torch.int32)
        col_grp = torch.empty(self.ncoef, device=device, dtype=torch.int32)
        group_lens: list[int] = []
        group_scales: list[tuple[int, ...]] = []
        entry_idx = 0
        for gi, g in enumerate(self.groups):
            glen = g.stop - g.offset
            t_goff[g.offset : g.stop] = g.offset
            t_glen[g.offset : g.stop] = glen
            t_loc[g.offset : g.stop] = torch.arange(
                glen, device=device, dtype=torch.int32
            )
            col_grp[g.offset : g.stop] = gi
            group_lens.append(glen)
            scales_in_group = sorted({
                self.layout[entry_idx + k][0] for k in range(g.count)
            })
            group_scales.append(tuple(scales_in_group))
            entry_idx += g.count
        bwd_col = self.bwd_map.col.to(torch.int64)
        meta = _GroupMajorMeta(
            t_goff=t_goff,
            t_glen=t_glen,
            t_loc=t_loc,
            bwd_col_grp=col_grp[bwd_col].contiguous(),
            bwd_col_loc=t_loc[bwd_col].contiguous(),
            group_lens=tuple(group_lens),
            group_scales=tuple(group_scales),
        )
        self._gm_meta = meta
        return meta

    def _group_indices_for_scales(self, scales: Sequence[int]) -> list[int]:
        """Return sorted group indices containing any of the requested scales."""
        num_scales = len(self.num_directions)
        if not scales:
            msg = "scales must be non-empty"
            raise ValueError(msg)
        scale_set: set[int] = set()
        for s in scales:
            if s < 0 or s >= num_scales:
                msg = f"scale {s} out of range [0, {num_scales})"
                raise ValueError(msg)
            scale_set.add(s)
        meta = self._get_gm_meta()
        return [
            gi
            for gi, gs in enumerate(meta.group_scales)
            if any(s in scale_set for s in gs)
        ]

    # ---------------------------------------------------------------- helpers
    @property
    def ndim(self) -> int:
        """Number of transform dimensions."""
        return len(self.shape)

    @property
    def spectrum_shape(self) -> tuple[int, ...]:
        """Shape of the stored spectrum (half spectrum for the real transform)."""
        if self.complex_output:
            return self.shape
        return (*self.shape[:-1], self.shape[-1] // 2 + 1)

    def _dims(self) -> tuple[int, ...]:
        return tuple(range(-self.ndim, 0))

    def _buffer(
        self,
        name: str,
        like: torch.Tensor,
        factor: int,
        shape: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Thread-local reusable buffer (CPU forward scratch space)."""
        if shape is None:
            shape = (like.shape[0], like.shape[1] * factor)
        cached: torch.Tensor | None = getattr(self._scratch, name, None)
        if (
            cached is None
            or tuple(cached.shape) != shape
            or cached.dtype != like.dtype
            or cached.device != like.device
        ):
            cached = torch.empty(shape, dtype=like.dtype, device=like.device)
            setattr(self._scratch, name, cached)
        return cached

    def _batched_ffts(
        self,
        flat: torch.Tensor,
        transform: Callable[..., torch.Tensor],
        out_dtype: torch.dtype,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply ``transform`` (fftn/ifftn) to every group of a ``(B, ncoef)`` buffer.

        Without autograd or functorch in the way, each group is written straight
        into one output buffer (``out``, allocated if not given); otherwise the
        groups are concatenated.
        """
        rows = flat.shape[0]
        dims = self._dims()
        chunks = [
            flat[:, g.offset : g.stop].view(rows, g.count, *g.shape)
            for g in self.groups
        ]
        if out is not None or _direct_ok(flat):
            if out is None:
                out = torch.empty(rows, self.ncoef, dtype=out_dtype, device=flat.device)
            for g, chunk in zip(self.groups, chunks, strict=True):
                transform(
                    chunk,
                    dim=dims,
                    out=out[:, g.offset : g.stop].view(rows, g.count, *g.shape),
                )
            return out
        parts = [transform(chunk, dim=dims).reshape(rows, -1) for chunk in chunks]
        return torch.cat(parts, dim=1)

    # ---------------------------------------------------------------- forward
    def forward_flat(self, image: torch.Tensor) -> torch.Tensor:
        """
        Forward transform as a ``(*batch, ncoef)`` tensor in ``vect`` order.

        Parameters
        ----------
        image : torch.Tensor
            Input of shape ``(*batch, *shape)``.

        Returns
        -------
        torch.Tensor
            Flattened coefficients.
        """
        batch = image.shape[: image.ndim - self.ndim]
        if image.numel() == 0:
            cdtype = torch.promote_types(image.dtype, torch.complex64)
            return torch.empty(*batch, self.ncoef, dtype=cdtype, device=image.device)
        if isinstance(self.fwd_map, CsrFold):
            images = image.reshape(-1, *self.shape)
            return self._csr_forward(images).reshape(*batch, self.ncoef)
        flat = self._spectrum(image)
        reuse = _direct_ok(flat)
        if not self.complex_output:
            pair = [flat, flat.conj()]
            if reuse:
                flat = torch.cat(pair, dim=-1, out=self._buffer("ext", flat, 2))
            else:
                flat = torch.cat(pair, dim=-1)
        folded = self.fwd_map.apply(flat)
        if reuse:
            # The folded buffer becomes the result: inverse FFTs run in place, so
            # each call touches exactly one fresh coefficient-sized buffer.
            dims = self._dims()
            for g in self.groups:
                view = folded[:, g.offset : g.stop].view(-1, g.count, *g.shape)
                torch.fft.ifftn(view, dim=dims, out=view)  # pylint: disable=not-callable
            coeffs = folded
        else:
            coeffs = self._batched_ffts(folded, torch.fft.ifftn, folded.dtype)
        return coeffs.reshape(*batch, self.ncoef)

    def _spectrum(self, image: torch.Tensor) -> torch.Tensor:
        """(Half) spectrum of ``(*batch, *shape)`` input as ``(rows, size)``."""
        if self.complex_output:
            spectrum = torch.fft.fftn(image, dim=self._dims())  # pylint: disable=not-callable
        else:
            spectrum = torch.fft.rfftn(image, dim=self._dims())  # pylint: disable=not-callable
        return spectrum.reshape(-1, math.prod(self.spectrum_shape))

    def _rows_per_chunk(self, rows: int, complex_itemsize: int) -> int:
        """Batch rows per accelerator chunk: 1 for rows larger than the budget.

        The working set of one row is about one spectrum plus two coefficient
        vectors (folded and transformed), in the complex working dtype. Without
        a budget, or for rows that fit in it, the whole batch is one chunk.
        """
        rows = max(rows, 1)
        if self.batch_chunk_bytes is None:
            return rows
        per_row = (2 * self.ncoef + math.prod(self.spectrum_shape)) * complex_itemsize
        return 1 if per_row > self.batch_chunk_bytes else rows

    def _csr_forward(self, images: torch.Tensor) -> torch.Tensor:
        """Accelerator forward of ``(rows, *shape)``, in cache-sized row chunks."""
        rows = images.shape[0]
        itemsize = images.element_size() * (1 if images.is_complex() else 2)
        step = self._rows_per_chunk(rows, itemsize)
        out = None
        if step < rows and _direct_ok(images):
            cdtype = torch.promote_types(images.dtype, torch.complex64)
            out = torch.empty(rows, self.ncoef, dtype=cdtype, device=images.device)
        parts = []
        for start in range(0, max(rows, 1), step):  # one pass for an empty batch
            # Conjugated terms and the inverse FFTs' 1/size are in the weights.
            folded = self.fwd_map.apply(self._spectrum(images[start : start + step]))
            dest = None if out is None else out[start : start + step]
            parts.append(
                self._batched_ffts(folded, _IFFTN_UNNORMALIZED, folded.dtype, dest)
            )
        if out is not None:
            return out
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def forward_groups(self, image: torch.Tensor) -> list[torch.Tensor]:
        """
        Forward transform, one view per group.

        Parameters
        ----------
        image : torch.Tensor
            Input of shape ``(*batch, *shape)``.

        Returns
        -------
        list[torch.Tensor]
            Group ``g`` has shape ``(*batch, g.count, *g.shape)``; all groups are
            views of one flat buffer.
        """
        flat = self.forward_flat(image)
        return [
            flat[..., g.offset : g.stop].unflatten(-1, (g.count, *g.shape))
            for g in self.groups
        ]

    def supports_group_major(self, *tensors: torch.Tensor) -> bool:
        """Whether the group-major Triton fast path is safe for ``tensors``."""
        if (
            not isinstance(self.fwd_map, CsrFold)
            or self.bwd_map is None
            or torch.compiler.is_compiling()
        ):
            return False
        return all(
            triton_device(t.device) and not _functorch_wrapped(t) for t in tensors
        )

    def forward_group_major(
        self,
        image: torch.Tensor,
        *,
        scales: Sequence[int] | None = None,
    ) -> list[torch.Tensor]:
        """
        Forward transform returning contiguous group-major tensors.

        Unlike :meth:`forward_groups` (which returns views of one batch-major
        ``(*batch, ncoef)`` buffer), each returned tensor is contiguous with
        shape ``(*batch, g.count, *g.shape)``. On CUDA with Triton, the forward
        CSR fold writes directly into group-major memory and each group inverse
        FFT runs without ``out=``, avoiding ``aten::copy_`` and ``aten::mul``.

        Parameters
        ----------
        image : torch.Tensor
            Input of shape ``(*batch, *shape)``.
        scales : Sequence[int], optional
            If given, return only groups containing any of the requested scales.
            When those groups form a contiguous range, only their CSR rows and
            group inverse FFTs are executed.

        Returns
        -------
        list[torch.Tensor]
            One contiguous tensor per selected group, in group order.
        """
        batch = image.shape[: image.ndim - self.ndim]
        if (
            image.numel() == 0
            or not isinstance(self.fwd_map, CsrFold)
            or self.bwd_map is None
            or not triton_device(image.device)
            or not _direct_ok(image)
        ):
            all_groups = [g.contiguous() for g in self.forward_groups(image)]
            if scales is None:
                return all_groups
            num_scales = len(self.num_directions)
            if not scales:
                msg = "scales must be non-empty"
                raise ValueError(msg)
            scale_set = set()
            for s in scales:
                if s < 0 or s >= num_scales:
                    msg = f"scale {s} out of range [0, {num_scales})"
                    raise ValueError(msg)
                scale_set.add(s)
            selected: list[int] = []
            entry_idx = 0
            for gi, g in enumerate(self.groups):
                if any(
                    self.layout[entry_idx + k][0] in scale_set for k in range(g.count)
                ):
                    selected.append(gi)
                entry_idx += g.count
            return [all_groups[gi] for gi in selected]

        meta = self._get_gm_meta()
        images = image.reshape(-1, *self.shape)
        rows = images.shape[0]
        dims = self._dims()
        spectrum = self._spectrum(images)

        if scales is None:
            group_indices = list(range(len(self.groups)))
            slice_start = 0
            slice_stop = self.ncoef
        else:
            group_indices = self._group_indices_for_scales(scales)
            expected = list(range(group_indices[0], group_indices[-1] + 1))
            if group_indices == expected:
                slice_start = self.groups[group_indices[0]].offset
                slice_stop = self.groups[group_indices[-1]].stop
            else:
                # Non-contiguous scales: compute full group-major and select.
                slice_start = 0
                slice_stop = self.ncoef

        folded_gm = self.fwd_map.apply_group_major(
            spectrum,
            meta.t_goff,
            meta.t_glen,
            meta.t_loc,
            slice_start=slice_start,
            slice_stop=slice_stop,
        )
        # Note: intentionally omit ``out=`` so PyTorch 2.x cuFFT does not emit
        # a redundant elementwise ``aten::mul`` kernel.
        results: list[torch.Tensor] = []
        for gi in group_indices:
            g = self.groups[gi]
            local_start = g.offset - slice_start
            local_stop = g.stop - slice_start
            chunk = folded_gm[rows * local_start : rows * local_stop].view(
                rows, g.count, *g.shape
            )
            results.append(
                _IFFTN_UNNORMALIZED(chunk, dim=dims).reshape(*batch, g.count, *g.shape)
            )
        return results

    def backward_group_major(self, groups: Sequence[torch.Tensor]) -> torch.Tensor:
        """
        Backward transform from contiguous group-major tensors.

        Mirror of :meth:`forward_group_major`: on CUDA with Triton, each group
        FFT runs without ``out=``, the backward CSR fold reads directly from
        the group spectra via per-group pointers (CUDA-graph safe), and the
        final inverse FFT runs without ``out=``.

        Parameters
        ----------
        groups : Sequence[torch.Tensor]
            One tensor per plan group, each of shape ``(*batch, g.count, *g.shape)``.

        Returns
        -------
        torch.Tensor
            Reconstruction of shape ``(*batch, *shape)``.
        """
        if len(groups) != len(self.groups):
            msg = f"expected {len(self.groups)} groups, got {len(groups)}"
            raise ValueError(msg)
        first = groups[0]
        batch = first.shape[: first.ndim - self.ndim - 1]
        if first.numel() == 0:
            dtype = (
                torch.promote_types(first.dtype, torch.complex64)
                if self.complex_output
                else first.real.dtype
            )
            return torch.empty(*batch, *self.shape, dtype=dtype, device=first.device)
        if (
            not isinstance(self.fwd_map, CsrFold)
            or self.bwd_map is None
            or not triton_device(first.device)
            or any(not _direct_ok(g) for g in groups)
        ):
            flat = torch.cat(
                [g.reshape(*batch, -1) for g in groups],
                dim=-1,
            )
            return self.backward_flat(flat)

        meta = self._get_gm_meta()
        dims = self._dims()
        rows = math.prod(batch) if batch else 1
        # Intentionally omit ``out=`` on both group FFTs and full inverse FFT
        # to avoid spurious ``aten::mul`` kernels in PyTorch 2.x cuFFT.
        specs = [
            torch.fft.fftn(
                g.reshape(rows, g.shape[-self.ndim - 1], *g.shape[-self.ndim :]),
                dim=dims,
            )  # pylint: disable=not-callable
            for g in groups
        ]
        folded = self.bwd_map.apply_from_groups(
            specs,
            meta.bwd_col_grp,
            meta.bwd_col_loc,
            meta.group_lens,
        )
        spectrum = folded.view(rows, *self.spectrum_shape)
        return self._inverse_full(spectrum).reshape(*batch, *self.shape)

    def nest_groups(self, groups: Sequence[torch.Tensor]) -> UDCTCoefficients:
        """Arrange group tensors into the nested ``[scale][direction][wedge]`` layout."""
        coeffs: UDCTCoefficients = [
            [[] for _ in range(ndir)] for ndir in self.num_directions
        ]
        entry = 0
        for tensor in groups:
            for wedge in tensor.unbind(dim=-self.ndim - 1):
                scale_idx, dir_idx, _ = self.layout[entry]
                coeffs[scale_idx][dir_idx].append(wedge)
                entry += 1
        return coeffs

    def pack_groups(self, coefficients: UDCTCoefficients) -> list[torch.Tensor]:
        """Pack nested coefficients directly into contiguous group-major tensors."""
        groups: list[torch.Tensor] = []
        entry = 0
        for group in self.groups:
            wedges: list[torch.Tensor] = []
            for _ in range(group.count):
                scale_idx, dir_idx, wedge_idx = self.layout[entry]
                wedges.append(coefficients[scale_idx][dir_idx][wedge_idx])
                entry += 1
            if len(wedges) == 1:
                groups.append(wedges[0].unsqueeze(-self.ndim - 1).contiguous())
            else:
                groups.append(torch.stack(wedges, dim=-self.ndim - 1).contiguous())
        return groups

    def forward_nested(self, image: torch.Tensor) -> UDCTCoefficients:
        """
        Forward transform in the nested ``[scale][direction][wedge]`` layout.

        Parameters
        ----------
        image : torch.Tensor
            Input of shape ``(*batch, *shape)``.

        Returns
        -------
        UDCTCoefficients
            Each coefficient is a view of shape ``(*batch, *wedge_shape)``.
        """
        if triton_device(image.device) and isinstance(self.fwd_map, CsrFold):
            return self.nest_groups(self.forward_group_major(image))
        return self.nest_groups(self.forward_groups(image))

    def unflatten(self, vector: torch.Tensor) -> UDCTCoefficients:
        """
        Views of a ``(*batch, ncoef)`` vector in the nested layout.

        Parameters
        ----------
        vector : torch.Tensor
            Flattened coefficients in ``vect`` order.

        Returns
        -------
        UDCTCoefficients
            Each coefficient is a view of shape ``(*batch, *wedge_shape)``.
        """
        coeffs: UDCTCoefficients = [
            [[] for _ in range(ndir)] for ndir in self.num_directions
        ]
        entry = 0
        for group in self.groups:
            for i in range(group.count):
                start = group.offset + i * group.size
                scale_idx, dir_idx, _ = self.layout[entry]
                coeffs[scale_idx][dir_idx].append(
                    vector[..., start : start + group.size].unflatten(-1, group.shape)
                )
                entry += 1
        return coeffs

    # --------------------------------------------------------------- backward
    def flatten(self, coefficients: UDCTCoefficients) -> torch.Tensor:
        """
        Flatten nested coefficients to ``(*batch, ncoef)`` in ``vect`` order.

        Parameters
        ----------
        coefficients : UDCTCoefficients
            Nested coefficients, each of shape ``(*batch, *wedge_shape)``.

        Returns
        -------
        torch.Tensor
            Flattened coefficients.
        """
        parts = []
        for scale_idx, dir_idx, wedge_idx in self.layout:
            coeff = coefficients[scale_idx][dir_idx][wedge_idx]
            batch = coeff.shape[: coeff.ndim - self.ndim]
            parts.append(coeff.reshape(*batch, -1))
        return torch.cat(parts, dim=-1)

    def backward_flat(self, vector: torch.Tensor) -> torch.Tensor:
        """
        Backward transform of ``(*batch, ncoef)`` coefficients.

        Parameters
        ----------
        vector : torch.Tensor
            Flattened coefficients in ``vect`` order.

        Returns
        -------
        torch.Tensor
            Reconstruction of shape ``(*batch, *shape)``; real for the real
            transform, complex for the complex transform.
        """
        batch = vector.shape[:-1]
        if vector.numel() == 0:
            dtype = (
                torch.promote_types(vector.dtype, torch.complex64)
                if self.complex_output
                else vector.real.dtype
            )
            return torch.empty(*batch, *self.shape, dtype=dtype, device=vector.device)
        flat = vector.reshape(-1, self.ncoef)
        # Same as ``dtype.to_complex()``, which TorchDynamo cannot trace.
        cdtype = torch.promote_types(flat.dtype, torch.complex64)
        if self.cpu_chunks is None:
            return self._csr_backward(flat, cdtype).reshape(*batch, *self.shape)
        spectrum = _stack_rows([self._cpu_backward_row(row, cdtype) for row in flat])
        return self._inverse_full(spectrum.reshape(*batch, *self.spectrum_shape))

    def _inverse_full(
        self, spectrum: torch.Tensor, out: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Full-size inverse FFT of a (half) spectrum ``(*batch, *spectrum_shape)``."""
        dims = self._dims()
        if self.complex_output:
            return torch.fft.ifftn(spectrum, dim=dims, out=out)  # pylint: disable=not-callable
        return torch.fft.irfftn(spectrum, s=self.shape, dim=dims, out=out)  # pylint: disable=not-callable

    def _csr_backward(self, flat: torch.Tensor, cdtype: torch.dtype) -> torch.Tensor:
        """Accelerator backward of ``(rows, ncoef)``, in cache-sized row chunks."""
        assert self.bwd_map is not None
        rows = flat.shape[0]
        itemsize = flat.element_size() * (1 if flat.is_complex() else 2)
        step = self._rows_per_chunk(rows, itemsize)
        out = None
        if step < rows and _direct_ok(flat):
            dtype = cdtype if self.complex_output else flat.real.dtype
            out = torch.empty(rows, *self.shape, dtype=dtype, device=flat.device)
        parts = []
        for start in range(0, max(rows, 1), step):  # one pass for an empty batch
            small = self._batched_ffts(
                flat[start : start + step], torch.fft.fftn, cdtype
            )
            spectrum = self.bwd_map.apply(small).reshape(-1, *self.spectrum_shape)
            dest = None if out is None else out[start : start + step]
            parts.append(self._inverse_full(spectrum, dest))
        if out is not None:
            return out
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def _cpu_backward_row(self, row: torch.Tensor, cdtype: torch.dtype) -> torch.Tensor:
        """One coefficient vector -> (half) spectrum, chunk by chunk (CPU)."""
        assert self.cpu_chunks is not None
        dims = self._dims()
        size = math.prod(self.spectrum_shape)
        terms = 1 if self.complex_output else 2
        acc = [torch.zeros(size, dtype=cdtype) for _ in range(terms)]
        for chunk in self.cpu_chunks:
            spec = torch.fft.fftn(  # pylint: disable=not-callable
                row[chunk.start : chunk.stop].view(chunk.count, *chunk.shape), dim=dims
            ).reshape(-1)
            for k, fold in enumerate(chunk.bwd):
                acc[k] = fold.add_row(acc[k], spec)
        return acc[0] if terms == 1 else acc[0] + acc[1].conj()


def _l2_cache_bytes(device: torch.device) -> int | None:
    """L2 cache size of a CUDA (or ROCm) device; ``None`` where unknown."""
    if device.type != "cuda":
        return None
    size = getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 0)
    return int(size) or None


def _stack_rows(rows: list[torch.Tensor]) -> torch.Tensor:
    return rows[0].unsqueeze(0) if len(rows) == 1 else torch.stack(rows)


def _cpu_chunks(
    groups: list[_Group],
    bwd: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    num_spectrum: int,
) -> list[_CpuChunk]:
    """Split the backward contributions into cache-sized chunks of wedges.

    Each ``bwd`` entry is ``(spectrum target, slot source, weight)``. Each list
    is sorted once by (chunk, target), and the chunk folds are views into the
    sorted tensors: a handful of allocations instead of several per chunk, which
    keeps the CPU heap unfragmented for the large per-call buffers.
    """
    bounds: list[
        tuple[int, int, int, tuple[int, ...]]
    ] = []  # start, stop, count, shape
    for group in groups:
        per_chunk = max(1, CPU_CHUNK_ELEMENTS // group.size)
        for first in range(0, group.count, per_chunk):
            count = min(per_chunk, group.count - first)
            start = group.offset + first * group.size
            bounds.append((start, start + count * group.size, count, group.shape))
    num_chunks = len(bounds)
    ncoef = bounds[-1][1]
    target_dtype = _index_dtype(num_spectrum)
    source_dtype = _index_dtype(ncoef)

    folds_per_chunk: list[list[ScatterFold]] = [[] for _ in range(num_chunks)]
    for targets, raw_sources, weights in bwd:
        device = raw_sources.device
        starts = torch.tensor([b[0] for b in bounds], dtype=torch.int64, device=device)
        sources = raw_sources.to(torch.int64)
        chunk_of = torch.searchsorted(starts, sources, right=True) - 1
        order = torch.argsort(chunk_of * num_spectrum + targets.to(torch.int64))
        chunk_sorted = chunk_of[order]
        sorted_targets = targets[order].to(target_dtype)
        local_sources = (sources - starts[chunk_of])[order].to(source_dtype)
        sorted_weights = weights[order]
        ends = torch.cumsum(
            torch.bincount(chunk_sorted, minlength=num_chunks), dim=0
        ).tolist()
        lo = 0
        for chunk_idx, hi in enumerate(ends):
            start, stop, _, _ = bounds[chunk_idx]
            folds_per_chunk[chunk_idx].append(
                ScatterFold(
                    num_targets=num_spectrum,
                    num_sources=stop - start,
                    targets=sorted_targets[lo:hi],
                    sources=local_sources[lo:hi],
                    weights=sorted_weights[lo:hi],
                )
            )
            lo = hi

    return [
        _CpuChunk(start, stop, count, shape, tuple(folds))
        for (start, stop, count, shape), folds in zip(
            bounds, folds_per_chunk, strict=True
        )
    ]


def _csr_folds(
    groups: list[_Group],
    fwd: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    bwd: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ncoef: int,
    num_spectrum: int,
    *,
    complex_mode: bool,
) -> tuple[CsrFold, CsrFold]:
    """Forward and backward CSR folds (accelerator strategy).

    ``fwd`` is ``(slot, source, weight)``; for the real transform its sources
    index ``[F_half, conj(F_half)]``, which becomes a source in ``F_half`` and the
    weight pair ``(w, -w)``. The forward weights also absorb ``1/size`` of each
    wedge's inverse FFT, which then runs unnormalized. ``bwd`` holds the
    ``(spectrum target, slot, weight)`` contributions, plain and (real
    transform) conjugated; they are merged into one fold with weight pairs
    ``(w, w)`` and ``(w, -w)``.
    """
    targets, sources, weights = fwd
    slot_size = torch.empty(ncoef, dtype=weights.dtype, device=weights.device)
    for group in groups:
        slot_size[group.offset : group.stop] = group.size
    weights = weights / slot_size[targets]
    if not complex_mode:
        conj = sources >= num_spectrum
        sources = torch.where(conj, sources - num_spectrum, sources)
        weights = torch.stack([weights, torch.where(conj, -weights, weights)], dim=-1)
    fwd_map = CsrFold.build(targets, sources, weights, ncoef, num_spectrum)

    if complex_mode:
        (bwd_c,) = bwd
        return fwd_map, CsrFold.build(*bwd_c, num_spectrum, ncoef)
    (t_plain, s_plain, w_plain), (t_conj, s_conj, w_conj) = bwd
    bwd_map = CsrFold.build(
        torch.cat([t_plain, t_conj]),
        torch.cat([s_plain, s_conj]),
        torch.cat([
            torch.stack([w_plain, w_plain], dim=-1),
            torch.stack([w_conj, -w_conj], dim=-1),
        ]),
        num_spectrum,
        ncoef,
    )
    return fwd_map, bwd_map


def _half_spectrum_contributions(
    shape: tuple[int, ...],
    fwd: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    bwd: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    int,
]:
    """
    Fold contributions that read from / write to the ``rfftn`` half spectrum.

    A full-grid frequency ``k`` lives in the stored half when its last coordinate
    is at most ``n_last // 2``; otherwise ``F[k] = conj(F[-k])`` for real input.
    The backward produces ``H[k] = (F[k] + conj(F[-k])) / 2`` on the stored half,
    whose ``irfftn`` is ``ifftn(F).real``.

    Returns the forward contributions ``(target slot, source, weight)`` with
    sources in ``[F_half, conj(F_half)]``, the backward contributions for ``A``
    and ``B`` with ``H = A(c) + conj(B(c))``, and the half-spectrum length.
    """
    fwd_idx, fwd_gidx, fwd_vals = fwd
    bwd_idx, bwd_gidx, bwd_vals = bwd
    half_shape = (*shape[:-1], shape[-1] // 2 + 1)
    half_numel = math.prod(half_shape)
    half_last = half_shape[-1]

    def locate(
        full: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        coords = _unravel_index(full, shape)
        neg = tuple((-c) % n for c, n in zip(coords, shape, strict=True))
        own_in_half = coords[-1] < half_last
        neg_in_half = neg[-1] < half_last
        zero = torch.zeros_like(coords[-1])
        own = _ravel_multi_index(
            (*coords[:-1], torch.where(own_in_half, coords[-1], zero)), half_shape
        )
        mirror = _ravel_multi_index(
            (*neg[:-1], torch.where(neg_in_half, neg[-1], zero)), half_shape
        )
        return own, own_in_half, mirror, neg_in_half

    own, own_in_half, mirror, _ = locate(fwd_idx)
    # Conjugated samples come from the second half of [F_half, conj(F_half)].
    fwd_src = torch.where(own_in_half, own, mirror + half_numel)

    own, own_in_half, mirror, neg_in_half = locate(bwd_idx)
    plain = (own[own_in_half], bwd_gidx[own_in_half], 0.5 * bwd_vals[own_in_half])
    conj = (mirror[neg_in_half], bwd_gidx[neg_in_half], 0.5 * bwd_vals[neg_in_half])
    return (fwd_gidx, fwd_src, fwd_vals), [plain, conj], half_numel


def _plan_entries(
    parameters: ParamUDCT,
    windows: UDCTWindows,
    decimation_ratios: list[torch.Tensor],
    *,
    complex_mode: bool,
) -> list[_Entry]:
    """Wedges in ``vect`` order with their forward/backward scale factors."""
    ndim = parameters.ndim
    num_scales = parameters.num_scales
    half = math.sqrt(0.5) if complex_mode else 1.0

    def dec_prod(scale_idx: int, dir_idx: int) -> float:
        ratios = decimation_ratios[scale_idx]
        row = ratios[0] if ratios.shape[0] == 1 else ratios[dir_idx]
        return float(math.prod(int(v) for v in row.tolist()))

    pd0 = dec_prod(0, 0)
    scale_norm = math.sqrt(float(2 ** (num_scales - 2)) ** ndim)
    entries = [
        _Entry(windows[0][0][0], False, scale_norm / pd0, math.sqrt(pd0), (0, 0, 0))
    ]

    def add(
        scale_idx: int,
        dir_idx: int,
        out_dir: int,
        flip: bool,
        *,
        symmetric: bool = False,
    ) -> None:
        pd = dec_prod(scale_idx, dir_idx)
        if symmetric:
            fwd = 1.0 / math.sqrt(pd)
            bwd = math.sqrt(pd)
        else:
            fwd = math.sqrt(2.0 * pd) / pd * half
            bwd = math.sqrt(pd / 2.0) * half * 2.0
        for wedge_idx, window in enumerate(windows[scale_idx][dir_idx]):
            entries.append(
                _Entry(window, flip, fwd, bwd, (scale_idx, out_dir, wedge_idx))
            )

    for scale_idx in range(1, num_scales):
        if len(windows[scale_idx]) == 1:
            add(scale_idx, 0, 0, False, symmetric=True)
            continue
        if not complex_mode:
            for dir_idx in range(len(windows[scale_idx])):
                add(scale_idx, dir_idx, dir_idx, False)
            continue
        for flip in (False, True):
            for dir_idx in range(ndim):
                out_dir = dir_idx + ndim if flip else dir_idx
                add(scale_idx, dir_idx, out_dir, flip)
    return entries
