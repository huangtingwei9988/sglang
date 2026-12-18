"""Gates and scheduling invariants for HiSparse SBO."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from sglang.srt.layers.attention.dsa.hisparse_sbo import (  # noqa: E402
    COPY_CTAS,
    MIN_REQUESTS,
    HiSparseSbo,
    _coordinator_layer_ids,
    _Pending,
    prepare_hisparse_sbo,
    request_halves,
    sbo_block_reason,
)
from sglang.srt.model_executor.runner_utils.capture_mode import (  # noqa: E402
    model_capture_mode,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _reason(**overrides) -> str | None:
    num_reqs = MIN_REQUESTS
    next_n = 2
    rows = num_reqs * next_n
    fields = dict(
        enabled=True,
        is_cuda=True,
        is_target_verify=True,
        deep_gemm=True,
        num_reqs=num_reqs,
        next_n=next_n,
        q_rows=rows,
        q_offset=rows,
        sm_count=COPY_CTAS + 1,
        attn_tp_size=1,
        two_batch_overlap=False,
        prefetch=False,
        spec_swap=True,
        decode_impl="flashmla_sparse",
        draft_tokens=next_n,
        topk_v2=True,
        index_topk=2048,
        score_table_rows=rows,
        seqlen_rows=rows,
        pool_reqs=num_reqs,
    )
    fields.update(overrides)
    return sbo_block_reason(**fields)


def test_even_target_verify_batch_is_eligible():
    assert _reason() is None
    assert COPY_CTAS == 6


def test_halves_cover_the_batch_without_overlap():
    left, right = request_halves(MIN_REQUESTS)
    assert left == (0, MIN_REQUESTS // 2)
    assert right == (MIN_REQUESTS // 2, MIN_REQUESTS)
    assert left[1] == right[0]
    assert left[0] == 0 and right[1] == MIN_REQUESTS


def test_gates_keep_the_full_batch_path():
    assert _reason(enabled=False) == "disabled"
    assert _reason(is_cuda=False) == "not_cuda"
    assert _reason(is_target_verify=False) == "not_target_verify"
    assert _reason(deep_gemm=False) == "no_deep_gemm"
    assert _reason(spec_swap=False) == "no_spec_swap"
    assert _reason(prefetch=True) == "prefetch"
    assert _reason(decode_impl="flashmla_kv") == "decode_impl"
    assert _reason(two_batch_overlap=True) == "two_batch_overlap"
    assert _reason(attn_tp_size=2) == "attn_tp"
    assert _reason(num_reqs=MIN_REQUESTS - 1) == "batch"
    assert _reason(num_reqs=MIN_REQUESTS + 1) == "batch"
    rows = MIN_REQUESTS
    assert (
        _reason(
            next_n=1,
            draft_tokens=1,
            q_rows=rows,
            q_offset=rows,
            score_table_rows=rows,
            seqlen_rows=rows,
        )
        == "draft_tokens"
    )
    assert _reason(draft_tokens=3) == "draft_tokens"
    assert _reason(q_rows=MIN_REQUESTS * 2 + 4) == "shape"
    assert _reason(sm_count=COPY_CTAS) == "sms"
    assert _reason(topk_v2=False) == "topk"
    assert _reason(index_topk=0) == "topk"
    assert _reason(index_topk=2049) == "topk"
    assert _reason(score_table_rows=MIN_REQUESTS) == "rows"
    assert _reason(seqlen_rows=MIN_REQUESTS) == "rows"
    assert _reason(pool_reqs=MIN_REQUESTS - 1) == "shape"


class _FakeEvent:
    def __init__(self) -> None:
        self.records: list[object] = []

    def record(self, stream=None) -> None:
        self.records.append(stream)


class _FakeStream:
    def __init__(self, name: str = "side") -> None:
        self.name = name
        self.waited_events: list[object] = []

    def wait_event(self, event) -> None:
        self.waited_events.append(event)


def test_coordinator_layer_ids_covers_pp_and_layer_map():
    coord_pp = SimpleNamespace(
        mem_pool_device=SimpleNamespace(start_layer=16, end_layer=20),
        _pool_layer_index=None,
    )
    assert _coordinator_layer_ids(coord_pp) == [16, 17, 18, 19]

    coord_map = SimpleNamespace(
        mem_pool_device=SimpleNamespace(start_layer=0, end_layer=2),
        _pool_layer_index={0: 0, 2: 1, 4: 2},
    )
    assert _coordinator_layer_ids(coord_map) == [0, 1, 2, 4]


def test_prepare_hisparse_sbo_preallocates_events_for_cuda_graph_capture():
    backend = SimpleNamespace(
        device="cuda:0",
        hisparse_coordinator=SimpleNamespace(
            mem_pool_device=SimpleNamespace(start_layer=0, end_layer=4),
            _pool_layer_index=None,
        ),
    )

    real_empty = torch.empty

    def cpu_empty(size, *, dtype=None, device=None):
        return real_empty(size, dtype=dtype, device="cpu")

    with (
        patch("torch.cuda.Stream", side_effect=lambda *a, **kw: _FakeStream("sbo")),
        patch("torch.cuda.Event", side_effect=_FakeEvent),
        patch("torch.empty", side_effect=cpu_empty),
    ):
        prepare_hisparse_sbo(backend, max_rows=256)
        sbo = HiSparseSbo.attach(backend)
        assert sorted(sbo.events.keys()) == [0, 1, 2, 3]
        assert sbo.plans is not None
        assert sbo.plans.shape == (2, 257, 2)

        # During model_capture_mode(), prepare_launch must succeed for every
        # prepared layer instead of silently falling back to the full-batch path.
        with model_capture_mode():
            for layer_id in range(4):
                prepared = sbo.prepare_launch(layer_id, 64, 64, torch.device("cpu"))
                assert prepared is not None
                events, (plan0, plan1) = prepared
                assert events is sbo.events[layer_id]
                assert plan0.shape == (65, 2)
                assert plan1.shape == (65, 2)
                assert plan0.data_ptr() != plan1.data_ptr()

            # An unprepared layer still refuses to allocate events mid-capture.
            assert sbo.prepare_launch(99, 64, 64, torch.device("cpu")) is None


def test_batch_plan_cache_reuses_within_batch_and_resets_across_passes():
    sbo = HiSparseSbo()
    key_eager = (1, 2, 100, 200, 32, 4, 64, 132, False)
    key_capture = (1, 2, 100, 200, 32, 4, 64, 132, True)

    c0 = sbo.batch_cache_for(key_eager, layer_id=0)
    c0.schedules[0] = [torch.zeros(1)]
    c0.planned[0] = True

    # Next layer in the same pass reuses the cache.
    c1 = sbo.batch_cache_for(key_eager, layer_id=1)
    assert c1 is c0
    assert c1.planned[0] is True

    # Transition from warmup to stream capture resets even on the same batch.
    c_cap0 = sbo.batch_cache_for(key_capture, layer_id=0)
    assert c_cap0 is not c0
    assert c_cap0.schedules == [None, None]
    assert c_cap0.planned == [False, False]

    c_cap1 = sbo.batch_cache_for(key_capture, layer_id=2)
    assert c_cap1 is c_cap0

    # A new forward pass (layer_id <= last_layer_id) resets even with the same key.
    c_next = sbo.batch_cache_for(key_capture, layer_id=0)
    assert c_next is not c_cap0


def test_pending_attend_waits_done0_then_done1_and_releases():
    sbo = HiSparseSbo()
    current = _FakeStream("current")
    with patch("torch.cuda.Event", side_effect=_FakeEvent):
        events = sbo.ensure_events(0)

    calls: list[tuple[str, int]] = []

    class _FakeBackend:
        def __init__(self) -> None:
            self._hisparse_sbo_pending = None

        def _forward_flashmla_sparse(self, *, q_all, page_table_1, **_kwargs):
            calls.append(("attn", q_all.shape[0]))
            return q_all + 1

    backend = _FakeBackend()
    page = torch.zeros((8, 4), dtype=torch.int32)
    pending = _Pending(sbo, backend, 0, page, half_reqs=2, num_steps=2, events=events)
    backend._hisparse_sbo_pending = pending

    q_all = torch.arange(8 * 2, dtype=torch.float32).view(8, 2)
    with patch("torch.cuda.current_stream", return_value=current):
        out = pending.attend(backend, q_all, torch.empty(0), 1.0, 2, None, None)

    torch.testing.assert_close(out, q_all + 1)
    assert calls == [("attn", 4), ("attn", 4)]
    assert current.waited_events == [events.done0, events.done1]
    assert backend._hisparse_sbo_pending is None


def test_score_half_requests_raw_logical_indices_without_page_table():
    from sglang.srt.layers.attention.dsa.hisparse_sbo import (
        _BatchPlanCache,
        _score_half,
    )

    recorded: dict[str, object] = {}

    class _FakeIndexer:
        def _paged_mqa_logits(
            self, q, kv, w, ctx, pages, sched, max_len, clean_logits=False
        ):
            recorded["pages_shape"] = tuple(pages.shape)
            return torch.zeros((q.shape[0] * q.shape[1], max_len), dtype=torch.float32)

        def _mask_init_and_local_tokens(self, logits, lengths):
            return logits

    def _fake_topk(scores, seq_lens, page_tables, out, page_size, metadata):
        recorded["page_tables"] = page_tables
        recorded["page_size"] = page_size
        out.zero_()

    with (
        patch(
            "sglang.srt.layers.attention.dsa.utils.resolve_paged_mqa_logits_metadata_fn",
            return_value=lambda ctx, bs, sms: torch.zeros(1, dtype=torch.int32),
        ),
        patch(
            "sglang.srt.layers.deep_gemm_wrapper.entrypoint.configure_deep_gemm_num_sms",
            side_effect=lambda sms: patch.dict({}, {}),
        ),
        patch(
            "sglang.kernels.ops.attention.dsv4.topk.plan_topk_v2",
            side_effect=lambda lengths, out: out.zero_(),
        ),
        patch(
            "sglang.kernels.ops.attention.dsv4.topk.topk_transform_paged_v2",
            side_effect=_fake_topk,
        ),
    ):
        num_reqs, next_n, topk = 4, 2, 8
        rows = num_reqs * next_n
        out = torch.empty((rows // 2, topk), dtype=torch.int32)
        plan = torch.empty((rows // 2 + 1, 2), dtype=torch.int32)
        cache = _BatchPlanCache(key=("k",), layer_id=0)
        _score_half(
            _FakeIndexer(),
            q_fp8=torch.zeros((rows, 2, 4), dtype=torch.float32),
            weights=torch.zeros((rows, 2), dtype=torch.float32),
            kv_cache_fp8=torch.zeros((1, 1), dtype=torch.float32),
            block_tables=torch.zeros((rows, 4), dtype=torch.int32),
            ctx_lens_2d=torch.full((num_reqs, next_n), 16, dtype=torch.int32),
            seqlens=torch.full((rows,), 16, dtype=torch.int32),
            max_seq_len=32,
            next_n=next_n,
            req_start=0,
            req_end=num_reqs // 2,
            num_sms=132,
            blocksize=64,
            plan=plan,
            out=out,
            batch_cache=cache,
            half_idx=0,
        )

    assert recorded["page_tables"] is None
    assert recorded["page_size"] == 1
    assert recorded["pages_shape"] == (num_reqs // 2, 4)


def test_score_half_split_mode_slices_per_token_rows_for_sm90():
    from sglang.srt.layers.attention.dsa.hisparse_sbo import (
        _BatchPlanCache,
        _score_half,
    )

    recorded: dict[str, object] = {}

    class _FakeIndexer:
        def _paged_mqa_logits(
            self, q, kv, w, ctx, pages, sched, max_len, clean_logits=False
        ):
            recorded["q_shape"] = tuple(q.shape)
            recorded["ctx_shape"] = tuple(ctx.shape)
            recorded["pages_shape"] = tuple(pages.shape)
            recorded["w_shape"] = tuple(w.shape)
            return torch.zeros((q.shape[0] * q.shape[1], max_len), dtype=torch.float32)

        def _mask_init_and_local_tokens(self, logits, lengths):
            return logits

    with (
        patch(
            "sglang.srt.layers.attention.dsa.utils.resolve_paged_mqa_logits_metadata_fn",
            return_value=lambda ctx, bs, sms: torch.zeros(1, dtype=torch.int32),
        ),
        patch(
            "sglang.srt.layers.deep_gemm_wrapper.entrypoint.configure_deep_gemm_num_sms",
            side_effect=lambda sms: patch.dict({}, {}),
        ),
        patch(
            "sglang.kernels.ops.attention.dsv4.topk.plan_topk_v2",
            side_effect=lambda lengths, out: out.zero_(),
        ),
        patch(
            "sglang.kernels.ops.attention.dsv4.topk.topk_transform_paged_v2",
            side_effect=lambda scores, seq_lens, page_tables, out, page_size, metadata: out.zero_(),
        ),
    ):
        num_reqs, next_n, topk = 4, 2, 8
        rows = num_reqs * next_n
        half_rows = rows // 2
        out = torch.empty((half_rows, topk), dtype=torch.int32)
        plan = torch.empty((half_rows + 1, 2), dtype=torch.int32)
        cache = _BatchPlanCache(key=("k",), layer_id=0)
        _score_half(
            _FakeIndexer(),
            q_fp8=torch.zeros((rows, 2, 4), dtype=torch.float32),
            weights=torch.zeros((rows, 2), dtype=torch.float32),
            kv_cache_fp8=torch.zeros((1, 1), dtype=torch.float32),
            block_tables=torch.zeros((rows, 4), dtype=torch.int32),
            ctx_lens_2d=torch.full((rows, 1), 16, dtype=torch.int32),
            seqlens=torch.full((rows,), 16, dtype=torch.int32),
            max_seq_len=32,
            next_n=next_n,
            req_start=num_reqs // 2,
            req_end=num_reqs,
            num_sms=126,
            blocksize=64,
            plan=plan,
            out=out,
            batch_cache=cache,
            half_idx=1,
            use_dg_native=False,
        )

    assert recorded["q_shape"] == (half_rows, 1, 2, 4)
    assert recorded["ctx_shape"] == (half_rows, 1)
    assert recorded["pages_shape"] == (half_rows, 4)
    assert recorded["w_shape"] == (half_rows, 2)


