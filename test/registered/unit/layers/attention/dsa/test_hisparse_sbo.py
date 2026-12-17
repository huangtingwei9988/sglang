"""Gates for overlapping HiSparse's speculative copy with the other half."""

import pytest

pytest.importorskip("torch")

from sglang.srt.layers.attention.dsa.hisparse_sbo import (  # noqa: E402
    COPY_CTAS,
    MIN_REQUESTS,
    request_halves,
    sbo_block_reason,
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
        page_table_rows=rows,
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
            page_table_rows=rows,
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
    assert _reason(page_table_rows=1) == "rows"
    assert _reason(score_table_rows=MIN_REQUESTS) == "rows"
    assert _reason(pool_reqs=MIN_REQUESTS - 1) == "shape"
