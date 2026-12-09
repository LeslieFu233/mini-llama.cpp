"""ops.py 逐算子单测：与独立手写的参考实现（模拟 C++ naive 语义）对照。

参考实现全部用标量 float32 循环写成，独立于 ops.py 的 numpy 向量化路径，
逐位（exact）比对，验证顺序累加/结合顺序的对齐。
"""

import numpy as np
import pytest

from mllama_sim import ops
from mllama_sim.gguf_model import F32Weight, Q80Weight

RNG = np.random.default_rng(42)


def f32(x):
    return np.asarray(x, dtype=np.float32)


# ---------------------------------------------------------------------------
# 参考实现（标量循环，直译 C++ naive 路径）
# ---------------------------------------------------------------------------
def ref_rms_norm(x, w, eps):
    n = x.shape[0]
    ss = np.float32(0.0)
    for i in range(n):
        ss = np.float32(ss + np.float32(x[i] * x[i]))
    ss = np.float32(ss / np.float32(n))
    rms = np.float32(np.float32(1.0) / np.float32(np.sqrt(np.float32(ss + np.float32(eps)))))
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        out[i] = np.float32(np.float32(x[i] * rms) * w[i])
    return out


def ref_softmax(x):
    n = x.shape[0]
    m = x[0]
    for i in range(1, n):
        if x[i] > m:
            m = x[i]
    total = np.float32(0.0)
    for i in range(n):
        total = np.float32(total + np.float32(np.exp(np.float32(x[i] - m))))
    inv = np.float32(np.float32(1.0) / total)
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        out[i] = np.float32(np.float32(np.exp(np.float32(x[i] - m))) * inv)
    return out


def ref_swi_glu(gate, up):
    n = gate.shape[0]
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        sig = np.float32(np.float32(1.0) / np.float32(np.float32(1.0) + np.float32(np.exp(np.float32(-gate[i])))))
        out[i] = np.float32(np.float32(sig * gate[i]) * up[i])
    return out


def ref_linear_f32(w, x):
    out_rows, in_f = w.shape
    out = np.empty(out_rows, dtype=np.float32)
    for i in range(out_rows):
        s = np.float32(0.0)
        for j in range(in_f):
            s = np.float32(s + np.float32(x[j] * w[i, j]))
        out[i] = s
    return out


def ref_linear_q80(d, qs, n_cols, x):
    """linearQ80Naive：sum += (x[k]*d)*qs[k]，块内/块间顺序累加。"""
    out_rows, n_blocks = d.shape
    out = np.empty(out_rows, dtype=np.float32)
    for r in range(out_rows):
        s = np.float32(0.0)
        for rb in range(n_blocks):
            dd = d[r, rb]
            base = rb * 32
            k_end = min(base + 32, n_cols)
            for k in range(base, k_end):
                s = np.float32(s + np.float32(np.float32(x[k] * dd) * np.float32(qs[r, rb, k - base])))
        out[r] = s
    return out


def ref_linear_q80_dequant(d, qs, n_cols, x):
    """tied lm_head 语义：w = d*qs 反量化，linearNaive 的 sum += x*w。"""
    out_rows, n_blocks = d.shape
    out = np.empty(out_rows, dtype=np.float32)
    for r in range(out_rows):
        s = np.float32(0.0)
        for k in range(n_cols):
            w = np.float32(d[r, k // 32] * np.float32(qs[r, k // 32, k % 32]))
            s = np.float32(s + np.float32(x[k] * w))
        out[r] = s
    return out


def ref_rope_normal(x, pos, theta):
    n_heads, d_head = x.shape
    out = x.copy()
    for h in range(n_heads):
        for i in range(0, d_head, 2):
            freq = np.float32(np.float32(1.0) / np.float32(np.power(np.float32(theta), np.float32(i) / np.float32(d_head))))
            cos_v = np.float32(np.cos(np.float32(np.float32(pos) * freq)))
            sin_v = np.float32(np.sin(np.float32(np.float32(pos) * freq)))
            x1, x2 = out[h, i], out[h, i + 1]
            out[h, i] = np.float32(np.float32(x1 * cos_v) - np.float32(x2 * sin_v))
            out[h, i + 1] = np.float32(np.float32(x1 * sin_v) + np.float32(x2 * cos_v))
    return out


def ref_rope_neox(x, pos, theta):
    n_heads, d_head = x.shape
    half = d_head // 2
    out = x.copy()
    for h in range(n_heads):
        for i in range(half):
            freq = np.float32(np.float32(1.0) / np.float32(np.power(np.float32(theta), np.float32(i) / np.float32(half))))
            cos_v = np.float32(np.cos(np.float32(np.float32(pos) * freq)))
            sin_v = np.float32(np.sin(np.float32(np.float32(pos) * freq)))
            x1, x2 = out[h, i], out[h, i + half]
            out[h, i] = np.float32(np.float32(x1 * cos_v) - np.float32(x2 * sin_v))
            out[h, i + half] = np.float32(np.float32(x1 * sin_v) + np.float32(x2 * cos_v))
    return out


def ref_attention(q, k_hist, v_hist, n_heads, n_kv_heads, head_dim):
    """forwardAttention：scale=1/sqrt(head_dim)，GQA 映射，softmax，Σ p*v。"""
    t_len = k_hist.shape[1]
    group = n_heads // n_kv_heads
    scale = np.float32(np.float32(1.0) / np.float32(np.sqrt(np.float32(head_dim))))
    out = np.zeros((n_heads, head_dim), dtype=np.float32)
    scores = np.empty((n_heads, t_len), dtype=np.float32)
    probs = np.empty((n_heads, t_len), dtype=np.float32)
    for h in range(n_heads):
        kv_h = h // group
        s = np.empty(t_len, dtype=np.float32)
        for t in range(t_len):
            dot = np.float32(0.0)
            for dd in range(head_dim):
                dot = np.float32(dot + np.float32(q[h, dd] * k_hist[kv_h, t, dd]))
            s[t] = np.float32(dot * scale)
        scores[h] = s
        p = ref_softmax(s)
        probs[h] = p
        for dd in range(head_dim):
            acc = np.float32(0.0)
            for t in range(t_len):
                acc = np.float32(acc + np.float32(v_hist[kv_h, t, dd] * p[t]))
            out[h, dd] = acc
    return out, scores, probs


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------
def test_fold_matvec_matches_sequential():
    w = f32(RNG.standard_normal((7, 33)))
    x = f32(RNG.standard_normal(33))
    got = ops.fold_matvec(w, x)
    want = ref_linear_f32(w, x)
    np.testing.assert_array_equal(got, want)


def test_rms_norm_bit_exact():
    x = f32(RNG.standard_normal(896) * 3)
    w = f32(RNG.standard_normal(896))
    np.testing.assert_array_equal(ops.rms_norm(x, w, 1e-5), ref_rms_norm(x, w, 1e-5))


def test_softmax_bit_exact():
    x = f32(RNG.standard_normal(17) * 5)
    np.testing.assert_array_equal(ops.softmax(x), ref_softmax(x))


def test_swi_glu_bit_exact():
    g = f32(RNG.standard_normal(97))
    u = f32(RNG.standard_normal(97))
    np.testing.assert_array_equal(ops.swi_glu(g, u), ref_swi_glu(g, u))


def test_linear_f32_weight_bit_exact():
    w = f32(RNG.standard_normal((5, 32)))
    x = f32(RNG.standard_normal(32))
    np.testing.assert_array_equal(F32Weight(w).matvec(x), ref_linear_f32(w, x))


def test_linear_q80_bit_exact():
    out_rows, n_cols = 5, 64  # 2 块
    n_blocks = n_cols // 32
    d = (RNG.standard_normal((out_rows, n_blocks)) * 0.1).astype(np.float32)
    qs = RNG.integers(-127, 128, size=(out_rows, n_blocks, 32)).astype(np.int8)
    x = f32(RNG.standard_normal(n_cols))
    w = Q80Weight(d, qs, n_cols)
    np.testing.assert_array_equal(w.matvec(x), ref_linear_q80(d, qs, n_cols, x))


def test_linear_q80_tail_block():
    """in 不是 32 倍数时尾块截断（k_end）语义。"""
    out_rows, n_cols = 3, 40  # 2 块，尾块只用 8 个
    n_blocks = 2
    d = (RNG.standard_normal((out_rows, n_blocks)) * 0.1).astype(np.float32)
    qs = RNG.integers(-127, 128, size=(out_rows, n_blocks, 32)).astype(np.int8)
    x = f32(RNG.standard_normal(n_cols))
    w = Q80Weight(d, qs, n_cols)
    np.testing.assert_array_equal(w.matvec(x), ref_linear_q80(d, qs, n_cols, x))


def test_linear_q80_dequant_tied_lm_head():
    out_rows, n_cols = 4, 32
    d = (RNG.standard_normal((out_rows, 1)) * 0.1).astype(np.float32)
    qs = RNG.integers(-127, 128, size=(out_rows, 1, 32)).astype(np.int8)
    x = f32(RNG.standard_normal(n_cols))
    w = Q80Weight(d, qs, n_cols)
    np.testing.assert_array_equal(w.matvec_dequant(x), ref_linear_q80_dequant(d, qs, n_cols, x))


def test_q80_dequant_rows_matches_cpp():
    """dequantizeFromQ80：w = d*qs。"""
    out_rows, n_cols = 3, 64
    d = (RNG.standard_normal((out_rows, 2)) * 0.2).astype(np.float32)
    qs = RNG.integers(-127, 128, size=(out_rows, 2, 32)).astype(np.int8)
    w = Q80Weight(d, qs, n_cols)
    got = w.dequant_rows(0, out_rows)
    want = np.empty((out_rows, n_cols), dtype=np.float32)
    for r in range(out_rows):
        for k in range(n_cols):
            want[r, k] = np.float32(d[r, k // 32] * np.float32(qs[r, k // 32, k % 32]))
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("rope_type", ["normal", "neox"])
def test_rope_bit_exact(rope_type):
    n_heads, head_dim = 3, 8
    q = f32(RNG.standard_normal((n_heads, head_dim)))
    k = f32(RNG.standard_normal((2, head_dim)))
    q2, k2 = q.copy(), k.copy()
    ops.rope(q2, k2, 5, 10000.0, rope_type)
    ref = ref_rope_normal if rope_type == "normal" else ref_rope_neox
    np.testing.assert_array_equal(q2, ref(q, 5, 10000.0))
    np.testing.assert_array_equal(k2, ref(k, 5, 10000.0))


def test_rope_inplace_input_not_copied():
    q = f32(RNG.standard_normal((2, 4)))
    k = f32(RNG.standard_normal((2, 4)))
    before = q.copy()
    ops.rope(q, k, 1, 1000.0, "normal")
    assert not np.array_equal(q, before)


def test_attention_bit_exact():
    n_heads, n_kv_heads, head_dim = 4, 2, 8
    t_len = 3  # pos = 2
    q = f32(RNG.standard_normal((n_heads, head_dim)))
    k_hist = f32(RNG.standard_normal((n_kv_heads, t_len, head_dim)))
    v_hist = f32(RNG.standard_normal((n_kv_heads, t_len, head_dim)))
    got_out, got_s, got_p = ops.attention(q, k_hist, v_hist, n_heads, n_kv_heads, head_dim)
    want_out, want_s, want_p = ref_attention(q, k_hist, v_hist, n_heads, n_kv_heads, head_dim)
    np.testing.assert_array_equal(got_out, want_out)
    np.testing.assert_array_equal(got_s, want_s)
    np.testing.assert_array_equal(got_p, want_p)


def test_add_inplace():
    dst = f32([1.0, 2.0])
    ops.add_inplace(dst, f32([0.5, -0.25]))
    np.testing.assert_array_equal(dst, f32([1.5, 1.75]))
