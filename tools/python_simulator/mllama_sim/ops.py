"""算子实现：逐算子严格对齐 src/ops_impl/ 的 naive 语义（README §3.2）。

数值对齐要点（全部与 C++ 表达式逐运算对应）：

- rmsNorm:   sum_square 顺序累加 → /= dim → rms = 1/sqrt(ss+eps) → y = (x*rms)*w
- softmax:   max 平移 → e=exp(x-max) 顺序累加 → inv=1/sum → y = e*inv
- linear:    F32 权重 sum += x[j]*w[i,j]；Q8_0 权重 sum += (x[k]*d)*qs[k]
             （注意 linearQ80Naive 的乘法结合顺序是 (x*d)*q，与反量化的 d*q 不同，
             matvec 保留各自顺序，见 Q80Weight.matvec）
- swiGlu:    sig = 1/(1+exp(-g))，y = (sig*g)*up
- rope:      Normal 配对 (i,i+1)，freq = 1/theta^(i/head_dim)；
             NeoX 配对 (i,i+half)，freq = 1/theta^(i/half)；旋转 (x1*cos-x2*sin, x1*sin+x2*cos)
- attention: scale = 1/sqrt(head_dim)；score = (Σ q*k)*scale；每头 softmax；
             out[head] = Σ_t p_t*v_t（沿 t 顺序累加）
- add:       dst += src

顺序累加用 np.cumsum(..., dtype=同dtype)[-1] 实现：numpy 的 cumsum 即逐元素
顺序累加，与显式 float32 循环逐位一致（已在验证脚本中确认）。
"""

from __future__ import annotations

import numpy as np

# 每个临时乘积数组的元素预算（≈4M 元素 = 16MB float32），控制 matvec 分块
FOLD_BUDGET = 1 << 22


def fold_sum(prods: np.ndarray, axis: int = -1) -> np.ndarray:
    """顺序累加 prods 沿 axis，返回最后一个累加值（与 C++ `sum += ...` 一致）。"""
    cs = np.cumsum(prods, axis=axis, dtype=prods.dtype)
    idx = [slice(None)] * cs.ndim
    idx[axis] = -1
    return cs[tuple(idx)]


def fold_matvec(w: np.ndarray, x: np.ndarray, chunk_rows: int = 0) -> np.ndarray:
    """y = W @ x，按 C++ linearNaive 的顺序累加：sum += x[j]*w[i,j]。

    w: [out, in]（任意浮点 dtype），x: [in]，返回 [out]（x.dtype）。
    行方向分块控制临时内存。
    """
    x = np.asarray(x)
    dt = x.dtype
    w = np.asarray(w)
    if w.dtype != dt:
        w = w.astype(dt, copy=False)
    n_rows, n_cols = w.shape
    if x.shape != (n_cols,):
        raise ValueError(f"fold_matvec: x shape {x.shape} != ({n_cols},)")
    if chunk_rows <= 0:
        chunk_rows = max(1, FOLD_BUDGET // max(n_cols, 1))
    out = np.empty(n_rows, dtype=dt)
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        prods = w[r0:r1] * x[None, :]  # 乘法可交换，与 x*w 逐位一致
        out[r0:r1] = fold_sum(prods, axis=1)
    return out


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """对齐 rmsNormNaive：y = (x * (1/sqrt(mean(x²)+eps))) * w。"""
    dt = x.dtype
    sum_square = fold_sum(x * x)  # sum_square += x[i]*x[i] 顺序累加
    sum_square = sum_square / dt.type(x.shape[0])  # sum_square /= feature_num
    rms = dt.type(1.0) / np.sqrt(sum_square + dt.type(eps))
    return (x * rms) * w  # x*rms*w 左结合


def softmax(x: np.ndarray) -> np.ndarray:
    """对齐 softmaxNaive：y = exp(x-max) * (1/Σexp(x-max))。"""
    dt = x.dtype
    max_num = np.max(x)  # 与顺序扫描求 max 同值
    e = np.exp(x - max_num)
    total = fold_sum(e)  # sum += exp(...) 顺序累加
    inv = dt.type(1.0) / total  # C++: sum = 1/sum
    return e * inv


def swi_glu(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """对齐 swiGlu：y = (sigmoid(gate) * gate) * up，sigmoid = 1/(1+exp(-g))。"""
    dt = gate.dtype
    sigmoid = dt.type(1.0) / (dt.type(1.0) + np.exp(-gate))
    return (sigmoid * gate) * up


def add_inplace(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
    """对齐 addNaive：dst[i] += src[i]。"""
    dst += src
    return dst


def linear(weight, x: np.ndarray) -> np.ndarray:
    """对齐 forwardLinear → linear(x, weight)：y = W @ x（顺序累加）。"""
    return weight.matvec(x)


def rope(
    q: np.ndarray, k: np.ndarray, pos: int, theta: float, rope_type: str = "normal"
) -> None:
    """对齐 applyRopeNormalToHeadsNaive / applyRopeNeoXToHeadsNaive（原地修改）。

    q: [n_heads, head_dim]，k: [n_kv_heads, head_dim]。
    """
    dt = q.dtype
    theta_d = dt.type(theta)
    pos_d = dt.type(pos)

    def apply(x: np.ndarray) -> None:
        d_head = x.shape[1]
        if rope_type == "neox":
            half = d_head // 2
            pairs = [(i, i + half) for i in range(half)]
            denom = half
        else:
            pairs = [(i, i + 1) for i in range(0, d_head, 2)]
            denom = d_head
        for i1, i2 in pairs:
            # freq = 1.0f / std::pow(base, (float)i / (float)denom)
            freq = dt.type(1.0) / np.power(theta_d, dt.type(i1) / dt.type(denom))
            angle = pos_d * freq
            cos_val = np.cos(angle)
            sin_val = np.sin(angle)
            x1 = x[:, i1].copy()
            x2 = x[:, i2].copy()
            x[:, i1] = x1 * cos_val - x2 * sin_val
            x[:, i2] = x1 * sin_val + x2 * cos_val

    if q.shape[1] != k.shape[1]:
        raise ValueError("rope: q and k head_dim mismatch")
    if q.shape[1] <= 0 or q.shape[1] % 2 != 0:
        raise ValueError("rope: head_dim must be positive and even")
    if not np.isfinite(theta) or theta <= 0:
        raise ValueError("rope: theta must be finite and positive")
    if pos < 0:
        raise ValueError("rope: position must be non-negative")
    apply(q)
    apply(k)


def attention(
    q: np.ndarray,
    k_hist: np.ndarray,
    v_hist: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
) -> tuple:
    """对齐 forwardAttention（因果注意力，t = 0..pos 全在历史里）。

    q: [n_heads, head_dim]
    k_hist/v_hist: [n_kv_heads, T, head_dim]，T = pos+1（含当前位置）
    返回 (attn_out [n_heads, head_dim], scores [n_heads, T], probs [n_heads, T])
    """
    dt = q.dtype
    t_len = k_hist.shape[1]
    if k_hist.shape != (n_kv_heads, t_len, head_dim) or v_hist.shape != k_hist.shape:
        raise ValueError("attention: k/v history shape mismatch")
    group = n_heads // n_kv_heads
    # scale = 1.0f / std::sqrt((float)head_dim)
    scale = dt.type(1.0) / np.sqrt(dt.type(head_dim))

    attn_out = np.zeros((n_heads, head_dim), dtype=dt)
    scores = np.empty((n_heads, t_len), dtype=dt)
    probs = np.empty((n_heads, t_len), dtype=dt)

    for h in range(n_heads):
        kv_head = h // group
        # dot[t] = Σ_d q[h,d] * k[kv_head,t,d]，沿 d 顺序累加
        prod_qk = q[h][None, :] * k_hist[kv_head]
        dots = fold_sum(prod_qk, axis=1)
        scores[h] = dots * scale
        pr = softmax(scores[h])
        probs[h] = pr
        # out[h,d] = Σ_t v[kv_head,t,d] * p[t]，沿 t 顺序累加
        prod_v = v_hist[kv_head] * pr[:, None]
        attn_out[h] = fold_sum(prod_v, axis=0)

    return attn_out, scores, probs
