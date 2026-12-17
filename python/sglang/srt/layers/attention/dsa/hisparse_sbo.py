"""Overlap HiSparse's speculative copy with the other half of target verify.

The spec copy launches a fixed grid (`kSpecCopyCtas` in `hisparse_spec.cuh`).
That grid is the whole batch, and it shares one workspace, so the two halves
are copied one after the other. Splitting the batch puts each copy beside
work that does not touch the workspace:

1. Score half 0 on every SM, then copy it on a side stream.
2. Score half 1 on ``sm_count - copy_ctas`` while that copy runs.
3. Attention on half 0 overlaps the second copy. Attention on half 1 waits
   until the copy has committed, because the hot-buffer directory is installed
   at commit time.

Shared-index prefetch wants the same side stream for a full-batch plan, so
this schedule stays off while prefetch is on. Anything that fails a gate
returns to the existing full-batch indexer and swap.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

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
    page_table_rows: int,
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
    if (
        page_table_rows != q_offset
        or score_table_rows < q_offset
        or seqlen_rows != q_offset
    ):
        return "rows"
    return None


class HiSparseSbo:
    """Side stream, per-layer events, and the top-k plan buffer.

    The plan buffer is captured by CUDA graphs, so a later eager batch that
    needs a larger one keeps the old storage alive.
    """

    def __init__(self) -> None:
        self.stream: Optional[torch.cuda.Stream] = None
        self.events: dict[int, tuple[torch.cuda.Event, torch.cuda.Event]] = {}
        self.plan: Optional[torch.Tensor] = None
        self._retired_plans: list[torch.Tensor] = []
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
            self.stream = torch.cuda.Stream()
        return self.stream

    def ensure_events(self, layer_id: int) -> tuple[torch.cuda.Event, torch.cuda.Event]:
        pair = self.events.get(layer_id)
        if pair is None:
            pair = (torch.cuda.Event(), torch.cuda.Event())
            self.events[layer_id] = pair
        return pair

    def ensure_plan(self, rows: int, device: torch.device) -> Optional[torch.Tensor]:
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        need = rows + 1
        if self.plan is not None and self.plan.shape[0] >= need:
            return self.plan[:need]
        if get_is_capture_mode():
            return None
        if self.plan is not None:
            self._retired_plans.append(self.plan)
        self.plan = torch.empty((need, 2), dtype=torch.int32, device=device)
        return self.plan

    def prepare_launch(self, layer_id: int, plan_rows: int, device: torch.device):
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        capturing = get_is_capture_mode()
        if self.stream is None or layer_id not in self.events:
            if capturing:
                return None
            self.ensure_stream()
            self.ensure_events(layer_id)
        plan = self.ensure_plan(plan_rows, device)
        if plan is None:
            return None
        return self.events[layer_id], plan


class _Pending:
    def __init__(
        self,
        sbo: HiSparseSbo,
        backend,
        layer_id: int,
        page_table: torch.Tensor,
        half_reqs: int,
        num_steps: int,
        done: tuple[torch.cuda.Event, torch.cuda.Event],
        second: dict,
    ) -> None:
        self.sbo = sbo
        self.backend = backend
        self.layer_id = layer_id
        self.page_table = page_table
        self.half_reqs = half_reqs
        self.num_steps = num_steps
        self.done = done
        self.second = second
        self.second_launched = False

    def _release(self) -> None:
        # Keep the object if attention raised before the second copy was joined,
        # so the next forward can drain it instead of reusing the workspace.
        if getattr(self.backend, "_hisparse_sbo_pending", None) is self:
            self.backend._hisparse_sbo_pending = None

    def begin_second(self) -> None:
        if self.second_launched:
            return
        current = torch.cuda.current_stream()
        current.wait_event(self.done[0])
        _launch_swap(self.sbo, self.done[1], **self.second)
        self.second_launched = True

    def finish_both(self) -> None:
        self.begin_second()
        torch.cuda.current_stream().wait_event(self.done[1])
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
            self.begin_second()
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
            torch.cuda.current_stream().wait_event(self.done[1])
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
            # Swap 1 is in flight only after begin_second records its event.
            # Waiting on an event that was never recorded would hang.
            if self.second_launched:
                torch.cuda.current_stream().wait_event(self.done[1])
            raise


def _slice_topk_length(topk_length, page_table, start: int, end: int):
    if topk_length is None or topk_length.shape[0] != page_table.shape[0]:
        return None
    return topk_length[start:end]


def _launch_swap(
    sbo: HiSparseSbo,
    event: torch.cuda.Event,
    *,
    coordinator,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    topk_rows: torch.Tensor,
    layer_id: int,
    req_offset: int,
    num_steps: int,
) -> None:
    current = torch.cuda.current_stream()
    assert sbo.stream is not None
    sbo.stream.wait_stream(current)
    if not seq_lens.is_contiguous():
        seq_lens = seq_lens.contiguous()
    grouped = topk_rows.view(req_pool_indices.shape[0], num_steps, topk_rows.shape[-1])
    with torch.cuda.stream(sbo.stream):
        coordinator.swap_in_selected_pages(
            req_pool_indices,
            seq_lens,
            grouped,
            layer_id,
            req_offset=req_offset,
        )
        event.record()


def _parallel_gates() -> tuple[int, bool]:
    from sglang.srt.runtime_context import get_exec, get_parallel

    try:
        return (
            get_parallel().attn_tp_size,
            bool(get_exec().overlap.enable_two_batch_overlap),
        )
    except (AttributeError, RuntimeError, ValueError):
        return 0, True


def _score_half(
    indexer,
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    block_tables: torch.Tensor,
    ctx_lens_2d: torch.Tensor,
    seqlens: torch.Tensor,
    real_page_table: torch.Tensor,
    page_size: int,
    max_seq_len: int,
    next_n: int,
    req_start: int,
    req_end: int,
    num_sms: int,
    blocksize: int,
    plan: torch.Tensor,
    index_topk: int,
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
    q = q_fp8[row0:row1].view(half, next_n, q_fp8.shape[1], q_fp8.shape[2])
    ctx = ctx_lens_2d[req_start:req_end]
    pages = block_tables[row0:row1:next_n]
    meta_fn = resolve_paged_mqa_logits_metadata_fn()
    schedule = meta_fn(ctx, blocksize, num_sms)
    with configure_deep_gemm_num_sms(num_sms):
        logits = _chunked_logits(
            indexer,
            q,
            kv_cache_fp8,
            weights[row0:row1],
            ctx,
            pages,
            schedule,
            max_seq_len,
            num_sms,
            next_n,
            blocksize,
            meta_fn,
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
    plan_topk_v2(lengths, out=plan)
    out = logits.new_empty((logits.shape[0], index_topk), dtype=torch.int32)
    topk_transform_paged_v2(
        logits,
        lengths,
        real_page_table[row0:row1],
        out,
        page_size,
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
    schedule,
    max_len,
    num_sms,
    next_n,
    blocksize,
    meta_fn,
):
    batch_size = q.shape[0]
    if batch_size <= num_sms:
        return indexer._paged_mqa_logits(
            q, kv, w, ctx, pages, schedule, max_len, clean_logits=False
        )
    chunks = []
    for start in range(0, batch_size, num_sms):
        end = min(start + num_sms, batch_size)
        sub_ctx = ctx[start:end]
        chunks.append(
            indexer._paged_mqa_logits(
                q[start:end],
                kv,
                w[start * next_n : end * next_n],
                sub_ctx,
                pages[start:end],
                meta_fn(sub_ctx, blocksize, num_sms),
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
) -> Optional[torch.Tensor]:
    """Score both halves and start the first swap. None keeps the full path."""
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import ENABLE_JIT_DEEPGEMM
    from sglang.srt.model_executor.forward_context import get_attn_backend

    backend = get_attn_backend()
    coordinator = getattr(backend, "hisparse_coordinator", None)
    spec = getattr(coordinator, "spec_swap", None) if coordinator is not None else None
    attn_meta = getattr(metadata, "attn_metadata", None)
    real_page_table = getattr(attn_meta, "real_page_table", None)
    page_size = getattr(attn_meta, "page_size", 0)
    attn_tp, tbo = _parallel_gates()
    pool = getattr(forward_batch, "req_pool_indices", None)
    try:
        topk_v2 = (
            envs.SGLANG_DSA_FUSE_TOPK.get()
            and not getattr(metadata, "force_unfused_topk", False)
            and metadata.topk_backend.should_use_topk_v2()
            and metadata.topk_transform_method == TopkTransformMethod.PAGED
            and real_page_table is not None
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
            page_table_rows=(
                -1 if real_page_table is None else int(real_page_table.shape[0])
            ),
            score_table_rows=int(block_tables.shape[0]),
            seqlen_rows=int(seqlens_32.shape[0]) if seqlens_32.ndim == 1 else -1,
            pool_reqs=-1 if pool is None or pool.ndim != 1 else int(pool.shape[0]),
        )
    except AttributeError:
        return None
    if reason is not None:
        return None

    stale = getattr(backend, "_hisparse_sbo_pending", None)
    if stale is not None:
        backend._hisparse_sbo_pending = None
        stale.finish_both()

    (req0, mid), (_, req1) = request_halves(num_reqs)
    sbo = HiSparseSbo.attach(backend)
    prepared = sbo.prepare_launch(layer_id, mid * next_n, q_fp8.device)
    if prepared is None:
        return None
    done, plan = prepared
    assert coordinator is not None
    assert real_page_table is not None

    topk0 = _score_half(
        indexer,
        q_fp8,
        weights,
        kv_cache_fp8,
        block_tables,
        ctx_lens_2d,
        seqlens_32,
        real_page_table,
        page_size,
        max_seq_len,
        next_n,
        req0,
        mid,
        indexer.sm_count,
        blocksize,
        plan,
        indexer.index_topk,
    )
    _launch_swap(
        sbo,
        done[0],
        coordinator=coordinator,
        req_pool_indices=pool[req0:mid],
        seq_lens=seqlens_32[req0 * next_n : mid * next_n],
        topk_rows=topk0,
        layer_id=layer_id,
        req_offset=req0,
        num_steps=next_n,
    )
    try:
        topk1 = _score_half(
            indexer,
            q_fp8,
            weights,
            kv_cache_fp8,
            block_tables,
            ctx_lens_2d,
            seqlens_32,
            real_page_table,
            page_size,
            max_seq_len,
            next_n,
            mid,
            req1,
            indexer.sm_count - COPY_CTAS,
            blocksize,
            plan,
            indexer.index_topk,
        )
    except BaseException:
        torch.cuda.current_stream().wait_event(done[0])
        raise

    assert spec is not None and spec.top_k_device_locs is not None
    num_topk = topk0.shape[-1]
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
        done,
        second=dict(
            coordinator=coordinator,
            req_pool_indices=pool[mid:req1],
            seq_lens=seqlens_32[mid * next_n : req1 * next_n],
            topk_rows=topk1,
            layer_id=layer_id,
            req_offset=mid,
            num_steps=next_n,
        ),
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
    return torch.cat((topk0, topk1), dim=0)


def take_pending_for_layer(backend, layer_id: int):
    pending = backend._hisparse_sbo_pending
    if pending is None:
        return None
    if pending.layer_id != layer_id:
        # finish_both clears the slot. This layer still takes the full swap.
        pending.finish_both()
        return None
    return pending


def prepare_hisparse_sbo(backend, max_rows: int) -> None:
    if backend.hisparse_coordinator is None:
        return
    device = torch.device(backend.device)
    if device.type != "cuda":
        return
    sbo = HiSparseSbo.attach(backend)
    sbo.ensure_stream()
    sbo.ensure_plan(max_rows, device)
