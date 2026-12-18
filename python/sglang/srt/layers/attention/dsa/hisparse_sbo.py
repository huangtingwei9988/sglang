"""Overlap HiSparse's speculative copy with the other half of target verify.

The spec swap consists of three stages:
  1. prepare (init + gather + bucket_plan): ~bs/2 CTAs, fast when given all SMs.
  2. copy (spec_bucketed_copy): fixed 6 CTAs (`kSpecCopyCtas`), PCIe-bound.
  3. commit (directory update): ~bs/2 CTAs, reads scratch snapshot only.

Running gather/plan/commit on the main stream (with full SM availability) and
restricting the high-priority side stream (`priority=-1`) exclusively to the
6-CTA host-to-device copy eliminates SM starvation on gather and keeps PCIe
copying back-to-back across both halves using two disjoint copy_workspace slots:

1. Main stream: score half 0 (all SMs) -> prepare half 0 (slot 0, all SMs).
2. Side stream (6 CTAs, high priority): copy half 0 (slot 0).
3. Main stream (overlaps copy 0): score half 1 (sm_count - 6) -> prepare half 1
   (slot 1) -> Q-prep (w_kc BMM / RoPE / KV write).
4. Side stream (FIFO right after copy 0, zero PCIe bubble): copy half 1 (slot 1).
5. Main stream (overlaps copy 0/1): commit half 0 -> wait(done0) -> attn half 0
   -> commit half 1 -> wait(done1) -> attn half 1.

Shared-index prefetch wants the same side stream for a full-batch plan, so
this schedule stays off while prefetch is on. Anything that fails a gate
returns to the existing full-batch indexer and swap.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.srt.environ import envs

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
        BaseIndexerMetadata,
    )
    from sglang.srt.managers.schedule_batch import ForwardBatch

logger = logging.getLogger(__name__)

# Lockstep with kSpecCopyCtas. The reservation is the copy's CTA count.
COPY_CTAS = 6
MIN_REQUESTS = 32


def request_halves(num_reqs: int) -> tuple[tuple[int, int], tuple[int, int]]:
    half = num_reqs // 2
    return (0, half), (half, num_reqs)


def sbo_block_reason(
    *,
    enabled: bool,
    is_cuda: bool,
    is_target_verify: bool,
    deep_gemm: bool,
    num_reqs: int,
    next_n: int,
    q_rows: int,
    q_offset: int,
    sm_count: int,
    attn_tp_size: int,
    two_batch_overlap: bool,
    prefetch: bool,
    spec_swap: bool,
    decode_impl: str,
    draft_tokens: int,
    topk_v2: bool,
    index_topk: int,
    score_table_rows: int,
    seqlen_rows: int,
    pool_reqs: int,
) -> Optional[str]:
    """Why this batch stays on the full-batch path. None means run the schedule."""
    if not enabled:
        return "disabled"
    if not is_cuda:
        return "not_cuda"
    if not is_target_verify:
        return "not_target_verify"
    if not deep_gemm:
        return "no_deep_gemm"
    if not spec_swap:
        return "no_spec_swap"
    if prefetch:
        return "prefetch"
    if decode_impl != "flashmla_sparse":
        return "decode_impl"
    if two_batch_overlap:
        return "two_batch_overlap"
    if attn_tp_size != 1:
        return "attn_tp"
    if num_reqs < MIN_REQUESTS or num_reqs % 2 != 0:
        return "batch"
    if next_n < 2 or draft_tokens != next_n:
        return "draft_tokens"
    if pool_reqs != num_reqs or q_offset != num_reqs * next_n or q_rows != q_offset:
        return "shape"
    if sm_count <= COPY_CTAS:
        return "sms"
    if not topk_v2 or not 0 < index_topk <= 2048:
        return "topk"
    if score_table_rows < q_offset or seqlen_rows != q_offset:
        return "rows"
    return None


class _LayerEvents(NamedTuple):
    start0: torch.cuda.Event
    start1: torch.cuda.Event
    done0: torch.cuda.Event
    done1: torch.cuda.Event


class _BatchPlanCache:
    """Per-forward-batch cache of half-batch DeepGEMM schedules and top-k plans.

    Invalidated whenever a new forward pass begins (layer_id <= last_layer_id),
    any input tensor/shape/SM configuration changes, or stream capture state
    changes (so CUDA graph capture always records fresh planning kernels after
    eager warmup).
    """

    def __init__(self, key: tuple, layer_id: int) -> None:
        self.key = key
        self.last_layer_id = layer_id
        self.schedules: list[Optional[list[torch.Tensor]]] = [None, None]
        self.planned: list[bool] = [False, False]


class HiSparseSbo:
    """Side stream, per-layer events, and the top-k plan buffers.

    The plan buffers are captured by CUDA graphs, so a later eager batch that
    needs larger ones keeps the old storage alive.
    """

    def __init__(self) -> None:
        self.stream: Optional[torch.cuda.Stream] = None
        self.events: dict[int, _LayerEvents] = {}
        self.plans: Optional[torch.Tensor] = None
        self._retired_plans: list[torch.Tensor] = []
        self._batch_cache: Optional[_BatchPlanCache] = None
        self.announced = False

    @staticmethod
    def attach(backend) -> HiSparseSbo:
        sbo = getattr(backend, "_hisparse_sbo", None)
        if sbo is None:
            sbo = HiSparseSbo()
            backend._hisparse_sbo = sbo
        return sbo

    def ensure_stream(self) -> torch.cuda.Stream:
        if self.stream is None:
            # High priority lets the 6-CTA PCIe copy claim 6 SMs immediately
            # instead of queueing behind full-GPU compute kernels on main.
            self.stream = torch.cuda.Stream(priority=-1)
        return self.stream

    def ensure_events(self, layer_id: int) -> _LayerEvents:
        ev = self.events.get(layer_id)
        if ev is None:
            ev = _LayerEvents(
                start0=torch.cuda.Event(),
                start1=torch.cuda.Event(),
                done0=torch.cuda.Event(),
                done1=torch.cuda.Event(),
            )
            self.events[layer_id] = ev
        return ev

    def ensure_plans(
        self, half0_rows: int, half1_rows: int, device: torch.device
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        need0 = half0_rows + 1
        need1 = half1_rows + 1
        need = max(need0, need1)
        if self.plans is not None and self.plans.shape[1] >= need:
            return self.plans[0, :need0], self.plans[1, :need1]
        if get_is_capture_mode():
            return None
        if self.plans is not None:
            self._retired_plans.append(self.plans)
        self.plans = torch.empty((2, need, 2), dtype=torch.int32, device=device)
        return self.plans[0, :need0], self.plans[1, :need1]

    def prepare_launch(
        self, layer_id: int, half0_rows: int, half1_rows: int, device: torch.device
    ):
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        capturing = get_is_capture_mode()
        if self.stream is None or layer_id not in self.events:
            if capturing:
                return None
            self.ensure_stream()
            self.ensure_events(layer_id)
        plans = self.ensure_plans(half0_rows, half1_rows, device)
        if plans is None:
            return None
        return self.events[layer_id], plans

    def batch_cache_for(self, key: tuple, layer_id: int) -> _BatchPlanCache:
        cache = self._batch_cache
        if cache is None or cache.key != key or layer_id <= cache.last_layer_id:
            cache = _BatchPlanCache(key, layer_id)
            self._batch_cache = cache
        else:
            cache.last_layer_id = layer_id
        return cache


class _Pending:
    def __init__(
        self,
        sbo: HiSparseSbo,
        backend,
        layer_id: int,
        page_table: torch.Tensor,
        half_reqs: int,
        num_steps: int,
        events: _LayerEvents,
        commit0: Optional[dict] = None,
        commit1: Optional[dict] = None,
    ) -> None:
        self.sbo = sbo
        self.backend = backend
        self.layer_id = layer_id
        self.page_table = page_table
        self.half_reqs = half_reqs
        self.num_steps = num_steps
        self.events = events
        self.commit0 = commit0
        self.commit1 = commit1
        self._committed = [commit0 is None, commit1 is None]

    def _run_commit(self, half_idx: int) -> None:
        if self._committed[half_idx]:
            return
        args = self.commit0 if half_idx == 0 else self.commit1
        if args is not None:
            _run_swap_stage(**args)
        self._committed[half_idx] = True

    def _release(self) -> None:
        # Keep the object if attention raised before the second copy was joined,
        # so the next forward can drain it instead of reusing the workspace.
        if getattr(self.backend, "_hisparse_sbo_pending", None) is self:
            self.backend._hisparse_sbo_pending = None

    def finish_both(self) -> None:
        self._run_commit(0)
        self._run_commit(1)
        # Both copies were enqueued FIFO on sbo.stream, so done1 covers both.
        torch.cuda.current_stream().wait_event(self.events.done1)
        self._release()

    def attend(
        self,
        backend,
        q_all: torch.Tensor,
        kv_cache: torch.Tensor,
        sm_scale: float,
        v_head_dim: int,
        topk_length: Optional[torch.Tensor],
        attn_sink: Optional[torch.Tensor],
    ) -> torch.Tensor:
        rows = self.half_reqs * self.num_steps
        if q_all.shape[0] != self.page_table.shape[0]:
            self.finish_both()
            return backend._forward_flashmla_sparse(
                q_all=q_all,
                kv_cache=kv_cache,
                page_table_1=self.page_table,
                sm_scale=sm_scale,
                v_head_dim=v_head_dim,
                topk_length=topk_length,
                attn_sink=attn_sink,
                allow_small_heads=True,
            )
        try:
            current = torch.cuda.current_stream()
            # Commit reads the gather snapshot only (not the bytes copy0 writes),
            # so commit0 overlaps copy0/copy1 before half 0 attention waits on done0.
            self._run_commit(0)
            current.wait_event(self.events.done0)
            out0 = backend._forward_flashmla_sparse(
                q_all=q_all[:rows],
                kv_cache=kv_cache,
                page_table_1=self.page_table[:rows],
                sm_scale=sm_scale,
                v_head_dim=v_head_dim,
                topk_length=_slice_topk_length(topk_length, self.page_table, 0, rows),
                attn_sink=attn_sink,
                allow_small_heads=True,
            )
            self._run_commit(1)
            current.wait_event(self.events.done1)
            out1 = backend._forward_flashmla_sparse(
                q_all=q_all[rows:],
                kv_cache=kv_cache,
                page_table_1=self.page_table[rows:],
                sm_scale=sm_scale,
                v_head_dim=v_head_dim,
                topk_length=_slice_topk_length(
                    topk_length, self.page_table, rows, self.page_table.shape[0]
                ),
                attn_sink=attn_sink,
                allow_small_heads=True,
            )
            self._release()
            return torch.cat((out0, out1), dim=0)
        except BaseException:
            torch.cuda.current_stream().wait_event(self.events.done1)
            self._release()
            raise


def _slice_topk_length(topk_length, page_table, start: int, end: int):
    if topk_length is None or topk_length.shape[0] != page_table.shape[0]:
        return None
    return topk_length[start:end]


def _run_swap_stage(
    *,
    coordinator,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    topk_rows: torch.Tensor,
    layer_id: int,
    req_offset: int,
    num_steps: int,
    stage_mask: int,
    workspace_slot: int,
) -> None:
    if not seq_lens.is_contiguous():
        seq_lens = seq_lens.contiguous()
    grouped = topk_rows.view(req_pool_indices.shape[0], num_steps, topk_rows.shape[-1])
    coordinator.swap_in_selected_pages(
        req_pool_indices,
        seq_lens,
        grouped,
        layer_id,
        req_offset=req_offset,
        stage_mask=stage_mask,
        workspace_slot=workspace_slot,
    )


def _launch_copy_on_side_stream(
    sbo: HiSparseSbo,
    start_event: torch.cuda.Event,
    done_event: torch.cuda.Event,
    *,
    coordinator,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    topk_rows: torch.Tensor,
    layer_id: int,
    req_offset: int,
    num_steps: int,
    stage_mask: int,
    workspace_slot: int,
) -> None:
    current = torch.cuda.current_stream()
    assert sbo.stream is not None
    start_event.record(current)
    sbo.stream.wait_event(start_event)
    with torch.cuda.stream(sbo.stream):
        _run_swap_stage(
            coordinator=coordinator,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            topk_rows=topk_rows,
            layer_id=layer_id,
            req_offset=req_offset,
            num_steps=num_steps,
            stage_mask=stage_mask,
            workspace_slot=workspace_slot,
        )
        done_event.record()


def _parallel_gates() -> tuple[int, bool]:
    from sglang.srt.runtime_context import get_exec, get_parallel

    try:
        return (
            get_parallel().attn_tp_size,
            bool(get_exec().overlap.enable_two_batch_overlap),
        )
    except (AttributeError, RuntimeError, ValueError):
        return 0, True


def _build_schedules(
    ctx: torch.Tensor, blocksize: int, num_sms: int, meta_fn
) -> list[torch.Tensor]:
    batch_size = ctx.shape[0]
    if batch_size <= num_sms:
        return [meta_fn(ctx, blocksize, num_sms)]
    return [
        meta_fn(ctx[start : min(start + num_sms, batch_size)], blocksize, num_sms)
        for start in range(0, batch_size, num_sms)
    ]


def _score_half(
    indexer,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    block_tables: torch.Tensor,
    ctx_lens_2d: torch.Tensor,
    seqlens: torch.Tensor,
    max_seq_len: int,
    next_n: int,
    req_start: int,
    req_end: int,
    num_sms: int,
    blocksize: int,
    plan: torch.Tensor,
    out: torch.Tensor,
    batch_cache: _BatchPlanCache,
    half_idx: int,
    use_dg_native: bool = True,
) -> torch.Tensor:
    from sglang.kernels.ops.attention.dsa.paged_mqa_logits import _restore_row_stride
    from sglang.kernels.ops.attention.dsv4.topk import (
        plan_topk_v2,
        topk_transform_paged_v2,
    )
    from sglang.srt.layers.attention.dsa.utils import (
        resolve_paged_mqa_logits_metadata_fn,
    )
    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
        configure_deep_gemm_num_sms,
    )

    row0 = req_start * next_n
    row1 = req_end * next_n
    half = req_end - req_start
    if use_dg_native:
        q = q_fp8[row0:row1].view(half, next_n, q_fp8.shape[1], q_fp8.shape[2])
        ctx = ctx_lens_2d[req_start:req_end]
        pages = block_tables[row0:row1:next_n]
        chunk_next_n = next_n
    else:
        # SM90 paged MQA logits takes per-token split inputs [rows, 1, H, D].
        q = q_fp8[row0:row1].unsqueeze(1)
        ctx = ctx_lens_2d[row0:row1]
        pages = block_tables[row0:row1]
        chunk_next_n = 1
    schedules = batch_cache.schedules[half_idx]
    if schedules is None:
        meta_fn = resolve_paged_mqa_logits_metadata_fn()
        schedules = _build_schedules(ctx, blocksize, num_sms, meta_fn)
        batch_cache.schedules[half_idx] = schedules
    with configure_deep_gemm_num_sms(num_sms):
        logits = _chunked_logits(
            indexer,
            q,
            kv_cache_fp8,
            weights[row0:row1],
            ctx,
            pages,
            schedules,
            max_seq_len,
            num_sms,
            chunk_next_n,
        )
    logits = _restore_row_stride(logits)
    if logits.dim() == 3:
        logits = logits.reshape(-1, logits.shape[-1])
    if logits.shape[0] != row1 - row0:
        raise RuntimeError(
            f"HiSparse SBO logits rows {logits.shape[0]} != {row1 - row0}"
        )
    lengths = seqlens[row0:row1]
    if not lengths.is_contiguous():
        lengths = lengths.contiguous()
    indexer._mask_init_and_local_tokens(logits, lengths)
    # The plan's cluster threshold is chosen from the rows it is given. Each
    # half is planned on its own. A row near that boundary can take the other
    # kernel than it would in the full-batch plan and break a tie differently;
    # the selected set matches when the scores are unique.
    if not batch_cache.planned[half_idx]:
        plan_topk_v2(lengths, out=plan)
        batch_cache.planned[half_idx] = True
    # HiSparse swap-in indexes host_cache_locs by raw logical token position
    # (0..seq_len-1), not physical KV pool slot. Passing page_tables=None
    # selects raw logical indices directly and compiles out the table gather.
    topk_transform_paged_v2(
        logits,
        lengths,
        None,
        out,
        1,
        plan,
    )
    return out


def _chunked_logits(
    indexer,
    q,
    kv,
    w,
    ctx,
    pages,
    schedules: list[torch.Tensor],
    max_len,
    num_sms,
    next_n,
):
    batch_size = q.shape[0]
    if batch_size <= num_sms:
        return indexer._paged_mqa_logits(
            q, kv, w, ctx, pages, schedules[0], max_len, clean_logits=False
        )
    chunks = []
    for chunk_idx, start in enumerate(range(0, batch_size, num_sms)):
        end = min(start + num_sms, batch_size)
        chunks.append(
            indexer._paged_mqa_logits(
                q[start:end],
                kv,
                w[start * next_n : end * next_n],
                ctx[start:end],
                pages[start:end],
                schedules[chunk_idx],
                max_len,
                clean_logits=False,
            )
        )
    return torch.cat(chunks, dim=0)


def try_hisparse_sbo_topk(
    *,
    indexer: Indexer,
    forward_batch: ForwardBatch,
    layer_id: int,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    metadata: BaseIndexerMetadata,
    kv_cache_fp8: torch.Tensor,
    block_tables: torch.Tensor,
    seqlens_32: torch.Tensor,
    ctx_lens_2d: torch.Tensor,
    max_seq_len: int,
    blocksize: int,
    q_offset: int,
    num_reqs: int,
    next_n: int,
    use_dg_native: bool = True,
) -> Optional[torch.Tensor]:
    """Score both halves and start the first swap. None keeps the full path."""
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import ENABLE_JIT_DEEPGEMM
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    coordinator = getattr(backend, "hisparse_coordinator", None)
    spec = getattr(coordinator, "spec_swap", None) if coordinator is not None else None
    attn_meta = getattr(metadata, "attn_metadata", None)
    attn_tp, tbo = _parallel_gates()
    pool = getattr(forward_batch, "req_pool_indices", None)
    try:
        # Note: DSAAttentionBackend.get_indexer_metadata() sets
        # force_unfused_topk=True whenever HiSparse is active because HiSparse
        # consumes raw logical token indices rather than page-table-mapped KV
        # slots. topk_transform_paged_v2(..., page_tables=None) produces raw
        # logical indices directly, so force_unfused_topk must not block SBO.
        topk_v2 = (
            metadata.topk_backend.should_use_topk_v2()
            and metadata.topk_transform_method == TopkTransformMethod.PAGED
        )
        reason = sbo_block_reason(
            enabled=envs.SGLANG_HISPARSE_SBO.get(),
            is_cuda=q_fp8.is_cuda,
            is_target_verify=forward_batch.forward_mode.is_target_verify(),
            deep_gemm=bool(ENABLE_JIT_DEEPGEMM),
            num_reqs=num_reqs,
            next_n=next_n,
            q_rows=q_fp8.shape[0],
            q_offset=q_offset,
            sm_count=indexer.sm_count,
            attn_tp_size=attn_tp,
            two_batch_overlap=tbo,
            prefetch=bool(getattr(coordinator, "enable_prefetch", True)),
            spec_swap=bool(spec is not None and getattr(spec, "enabled", False)),
            decode_impl=str(getattr(backend, "dsa_decode_impl", "")),
            draft_tokens=int(getattr(backend, "speculative_num_draft_tokens", 0) or 0),
            topk_v2=topk_v2,
            index_topk=int(indexer.index_topk),
            score_table_rows=int(block_tables.shape[0]),
            seqlen_rows=int(seqlens_32.shape[0]) if seqlens_32.ndim == 1 else -1,
            pool_reqs=-1 if pool is None or pool.ndim != 1 else int(pool.shape[0]),
        )
    except AttributeError:
        return None
    if reason is not None:
        return None
    expected_ctx_shape = (num_reqs, next_n) if use_dg_native else (q_offset, 1)
    if tuple(ctx_lens_2d.shape) != expected_ctx_shape:
        return None

    stale = getattr(backend, "_hisparse_sbo_pending", None)
    if stale is not None:
        backend._hisparse_sbo_pending = None
        stale.finish_both()

    (req0, mid), (_, req1) = request_halves(num_reqs)
    half0_rows = (mid - req0) * next_n
    half1_rows = (req1 - mid) * next_n
    sbo = HiSparseSbo.attach(backend)
    prepared = sbo.prepare_launch(layer_id, half0_rows, half1_rows, q_fp8.device)
    if prepared is None:
        return None
    events, (plan0, plan1) = prepared
    assert coordinator is not None

    batch_key = (
        id(forward_batch),
        id(attn_meta),
        ctx_lens_2d.data_ptr(),
        seqlens_32.data_ptr(),
        num_reqs,
        next_n,
        blocksize,
        indexer.sm_count,
        bool(use_dg_native),
        bool(torch.cuda.is_current_stream_capturing()),
    )
    batch_cache = sbo.batch_cache_for(batch_key, layer_id)

    from sglang.kernels.ops.kvcache.hisparse import (
        SPEC_STAGE_COMMIT,
        SPEC_STAGE_COPY,
        SPEC_STAGE_PREPARE,
    )

    topk = q_fp8.new_empty((q_offset, indexer.index_topk), dtype=torch.int32)
    topk0 = topk[:half0_rows]
    topk1 = topk[half0_rows:]
    pool0 = pool[req0:mid]
    pool1 = pool[mid:req1]
    seq0 = seqlens_32[req0 * next_n : mid * next_n]
    seq1 = seqlens_32[mid * next_n : req1 * next_n]

    half0_common = dict(
        coordinator=coordinator,
        req_pool_indices=pool0,
        seq_lens=seq0,
        topk_rows=topk0,
        layer_id=layer_id,
        req_offset=req0,
        num_steps=next_n,
        workspace_slot=0,
    )
    half1_common = dict(
        coordinator=coordinator,
        req_pool_indices=pool1,
        seq_lens=seq1,
        topk_rows=topk1,
        layer_id=layer_id,
        req_offset=mid,
        num_steps=next_n,
        workspace_slot=1,
    )

    try:
        _score_half(
            indexer,
            q_fp8,
            weights,
            kv_cache_fp8,
            block_tables,
            ctx_lens_2d,
            seqlens_32,
            max_seq_len,
            next_n,
            req0,
            mid,
            indexer.sm_count,
            blocksize,
            plan0,
            topk0,
            batch_cache,
            0,
            use_dg_native=use_dg_native,
        )
        # Run gather + bucket_plan on main stream with all SMs so they are never
        # starved to 6 SMs while DeepGEMM runs on half 1.
        _run_swap_stage(stage_mask=SPEC_STAGE_PREPARE, **half0_common)
    except BaseException:
        sbo._batch_cache = None
        raise
    _launch_copy_on_side_stream(
        sbo,
        events.start0,
        events.done0,
        stage_mask=SPEC_STAGE_COPY,
        **half0_common,
    )
    try:
        _score_half(
            indexer,
            q_fp8,
            weights,
            kv_cache_fp8,
            block_tables,
            ctx_lens_2d,
            seqlens_32,
            max_seq_len,
            next_n,
            mid,
            req1,
            indexer.sm_count - COPY_CTAS,
            blocksize,
            plan1,
            topk1,
            batch_cache,
            1,
            use_dg_native=use_dg_native,
        )
        # Prepare half 1 on main stream (126 SMs) into workspace slot 1 while
        # copy 0 streams on the 6-CTA side stream, then queue copy 1 FIFO
        # directly after copy 0 for zero PCIe bubble between halves.
        _run_swap_stage(stage_mask=SPEC_STAGE_PREPARE, **half1_common)
        _launch_copy_on_side_stream(
            sbo,
            events.start1,
            events.done1,
            stage_mask=SPEC_STAGE_COPY,
            **half1_common,
        )
    except BaseException:
        sbo._batch_cache = None
        assert sbo.stream is not None
        torch.cuda.current_stream().wait_stream(sbo.stream)
        raise

    assert spec is not None and spec.top_k_device_locs is not None
    num_topk = topk.shape[-1]
    page = spec.top_k_device_locs[:num_reqs, :next_n, :num_topk].view(
        num_reqs * next_n, num_topk
    )
    backend._hisparse_sbo_pending = _Pending(
        sbo,
        backend,
        layer_id,
        page,
        mid,
        next_n,
        events,
        commit0=dict(stage_mask=SPEC_STAGE_COMMIT, **half0_common),
        commit1=dict(stage_mask=SPEC_STAGE_COMMIT, **half1_common),
    )
    if not sbo.announced:
        logger.info(
            "HiSparse SBO: %s-CTA spec copy overlaps the other half "
            "(requests=%s, draft=%s)",
            COPY_CTAS,
            num_reqs,
            next_n,
        )
        sbo.announced = True
    return topk


def take_pending_for_layer(backend, layer_id: int):
    pending = backend._hisparse_sbo_pending
    if pending is None:
        return None
    if pending.layer_id != layer_id:
        # finish_both clears the slot. This layer still takes the full swap.
        pending.finish_both()
        return None
    return pending


def _coordinator_layer_ids(coordinator) -> list[int]:
    layer_ids: set[int] = set()
    pool = getattr(coordinator, "mem_pool_device", None)
    start_layer = getattr(pool, "start_layer", None)
    end_layer = getattr(pool, "end_layer", None)
    if isinstance(start_layer, int) and isinstance(end_layer, int) and end_layer > start_layer:
        layer_ids.update(range(start_layer, end_layer))
    pool_layer_index = getattr(coordinator, "_pool_layer_index", None)
    if isinstance(pool_layer_index, dict):
        layer_ids.update(pool_layer_index.keys())
    if not layer_ids:
        kv_buffer = getattr(pool, "kv_buffer", None)
        if kv_buffer is not None:
            layer_ids.update(range(len(kv_buffer)))
    return sorted(layer_ids)


def prepare_hisparse_sbo(backend, max_rows: int) -> None:
    coordinator = backend.hisparse_coordinator
    if coordinator is None:
        return
    device = torch.device(backend.device)
    if device.type != "cuda":
        return
    sbo = HiSparseSbo.attach(backend)
    sbo.ensure_stream()
    sbo.ensure_plans(max_rows, max_rows, device)
    for layer_id in _coordinator_layer_ids(coordinator):
        sbo.ensure_events(layer_id)
