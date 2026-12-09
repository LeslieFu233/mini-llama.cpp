"""前向推理：复现 src/forward.cc 的 forwardToken / forwardLayer / computeLogits。

每一步的中间张量按 README §5.2 的约定生成 dump 条目（编号前缀 = 计算序，
字典序即计算序，便于 diff 两个 dump 目录定位首个分歧点）。

与 C++ 的逐位对齐点：

- embedToken:      行查表
- forwardLayer:    rmsNorm → qkv(+bias) → reshape → rope → attention(先写
                   KV cache) → wo → +x → ffn_norm → gate/up → swiGlu →
                   down → +attn_proj
- computeLogits:   final_norm → lm_head
- tied lm_head 走 matvec_dequant（反量化后 linearNaive），独立 lm_head 走
  matvec（linearQ80Naive / linearNaive 自身语义）
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import ops
from .gguf_model import Model

# 每层 dump 点（顺序 = forwardLayer 计算顺序）
_LAYER_STAGES = [
    "attn_norm",
    "q",
    "k",
    "v",
    "q_rope",
    "k_rope",
    "attn_scores",
    "attn_probs",
    "attn_out",
    "attn_proj",
    "resid_attn",
    "ffn_norm",
    "ffn_gate",
    "ffn_up",
    "ffn_swiglu",
    "ffn_down",
    "out",
]


class KvCache:
    """单序列 KV cache：k/v[layer] 按 pos 顺序追加（对齐 KvCache::write）。"""

    def __init__(self, n_layers: int):
        self.keys: list = [[] for _ in range(n_layers)]
        self.values: list = [[] for _ in range(n_layers)]

    def write(self, layer: int, pos: int, k: np.ndarray, v: np.ndarray) -> None:
        bucket_k, bucket_v = self.keys[layer], self.values[layer]
        if pos != len(bucket_k):
            raise ValueError(f"KvCache: expected pos {len(bucket_k)}, got {pos}")
        bucket_k.append(np.array(k, copy=True))
        bucket_v.append(np.array(v, copy=True))

    def history(self, layer: int) -> tuple:
        """→ (k_hist, v_hist) [n_kv_heads, T, head_dim]，T = pos+1。"""
        k = np.stack(self.keys[layer], axis=1)  # [n_kv, T, hd]
        v = np.stack(self.values[layer], axis=1)
        return k, v


@dataclass
class DumpEntry:
    filename: str
    name: str
    arr: np.ndarray
    layer: int | None = None  # None = 全局 dump 点
    is_score: bool = False  # attn_scores / attn_probs


def _total_dump_files(n_layers: int) -> int:
    return 2 + 17 * n_layers  # embedding + 每层 17 个 + final_norm + logits


def forward_token(
    model: Model,
    kv: KvCache,
    token: int,
    pos: int,
    dtype=np.float32,
) -> tuple:
    """单 token 前向（对齐 forwardToken）。→ (logits, [DumpEntry, ...])。

    dump 文件名带全局编号前缀（宽度按层数据量自适应），保证
    字典序 == 计算序。
    """
    c = model.config
    if not (0 <= token < c.vocab_size):
        raise ValueError(f"token id {token} out of range [0, {c.vocab_size})")
    if not (0 <= pos < c.max_seq_len):
        raise ValueError(f"pos {pos} out of range [0, {c.max_seq_len})")

    width = max(3, len(str(_total_dump_files(c.n_layers))))
    dumps: list = []
    counter = [0]

    def dump(label: str, name: str, arr: np.ndarray, layer=None, is_score=False):
        filename = f"{counter[0]:0{width}d}_{label}.txt"
        counter[0] += 1
        dumps.append(DumpEntry(filename, name, np.asarray(arr, dtype=dtype), layer, is_score))

    # ---- embedToken：token_embedding[token_id] 行查表 ----
    x = np.array(model.token_embedding.row(token), dtype=dtype, copy=True)
    dump("embedding", "embedding", x)

    for layer in range(c.n_layers):
        lw = model.layers[layer]
        prefix = f"layer{layer:02d}"

        # ---- rmsNorm（attention_norm）----
        h = ops.rms_norm(x, lw.attention_norm, c.rms_norm_eps)
        dump(f"{prefix}_attn_norm", f"layers.{layer}.attn_norm", h, layer)

        # ---- QKV 投影（+可选 bias，对齐 forwardQkvProjection/addOptionalBias）----
        q_flat = ops.linear(lw.wq, h)
        if lw.bq is not None:
            q_flat = q_flat + lw.bq.astype(dtype, copy=False)
        k_flat = ops.linear(lw.wk, h)
        if lw.bk is not None:
            k_flat = k_flat + lw.bk.astype(dtype, copy=False)
        v_flat = ops.linear(lw.wv, h)
        if lw.bv is not None:
            v_flat = v_flat + lw.bv.astype(dtype, copy=False)

        q = q_flat.reshape(c.n_heads, c.head_dim)
        k = k_flat.reshape(c.n_kv_heads, c.head_dim)
        v = v_flat.reshape(c.n_kv_heads, c.head_dim)
        dump(f"{prefix}_q", f"layers.{layer}.q", q, layer)
        dump(f"{prefix}_k", f"layers.{layer}.k", k, layer)
        dump(f"{prefix}_v", f"layers.{layer}.v", v, layer)

        # ---- RoPE（原地）----
        ops.rope(q, k, pos, c.rope_theta, c.rope_type)
        dump(f"{prefix}_q_rope", f"layers.{layer}.q_rope", q, layer)
        dump(f"{prefix}_k_rope", f"layers.{layer}.k_rope", k, layer)

        # ---- attention：先写 KV cache，再算因果注意力 ----
        kv.write(layer, pos, k, v)
        k_hist, v_hist = kv.history(layer)
        attn_out, scores, probs = ops.attention(
            q, k_hist, v_hist, c.n_heads, c.n_kv_heads, c.head_dim
        )
        dump(f"{prefix}_attn_scores", f"layers.{layer}.attn_scores", scores, layer, is_score=True)
        dump(f"{prefix}_attn_probs", f"layers.{layer}.attn_probs", probs, layer, is_score=True)
        dump(f"{prefix}_attn_out", f"layers.{layer}.attn_out", attn_out, layer)

        # ---- wo 投影 + 残差（对齐 reshape{1,q_dim} → linear → reshape{dim} → add）----
        attn_proj = ops.linear(lw.wo, attn_out.reshape(-1))
        dump(f"{prefix}_attn_proj", f"layers.{layer}.attn_proj", attn_proj, layer)
        ops.add_inplace(attn_proj, x)  # attn_proj += x
        dump(f"{prefix}_resid_attn", f"layers.{layer}.resid_attn", attn_proj, layer)

        # ---- FFN 子层（对齐 forwardFFN）----
        h2 = ops.rms_norm(attn_proj, lw.ffn_norm, c.rms_norm_eps)
        dump(f"{prefix}_ffn_norm", f"layers.{layer}.ffn_norm", h2, layer)
        gate = ops.linear(lw.w_gate, h2)
        up = ops.linear(lw.w_up, h2)
        dump(f"{prefix}_ffn_gate", f"layers.{layer}.ffn_gate", gate, layer)
        dump(f"{prefix}_ffn_up", f"layers.{layer}.ffn_up", up, layer)
        swiglu = ops.swi_glu(gate, up)
        dump(f"{prefix}_ffn_swiglu", f"layers.{layer}.ffn_swiglu", swiglu, layer)
        ff = ops.linear(lw.w_down, swiglu)
        dump(f"{prefix}_ffn_down", f"layers.{layer}.ffn_down", ff, layer)
        ops.add_inplace(ff, attn_proj)  # ff += attn_proj
        dump(f"{prefix}_out", f"layers.{layer}.out", ff, layer)

        x = ff

    # ---- computeLogits：final_norm → lm_head ----
    normed = ops.rms_norm(x, model.final_norm, c.rms_norm_eps)
    dump("final_norm", "final_norm", normed)
    logits = model.lm_head_matvec(normed)
    dump("logits", "logits", logits)

    return logits, dumps


def run_tokens(
    model: Model,
    tokens: list,
    dtype=np.float32,
    layers_filter=None,
    dump_scores: bool = True,
    writer=None,
) -> list:
    """对 token 序列逐个 forwardToken，返回每步 logits。

    writer 非 None 时按 README §5.2 写 dump 文件；layers_filter 为层号集合
    （None=全部层）；dump_scores=False 跳过 attn_scores/attn_probs。
    """
    kv = KvCache(model.config.n_layers)
    all_logits = []
    for step, token in enumerate(tokens):
        logits, dumps = forward_token(model, kv, int(token), step, dtype=dtype)
        all_logits.append(logits)
        if writer is not None:
            for entry in dumps:
                if entry.layer is not None and layers_filter is not None:
                    if entry.layer not in layers_filter:
                        continue
                if entry.is_score and not dump_scores:
                    continue
                writer.write_step_tensor(
                    step, entry.filename, entry.arr, entry.name, token=int(token), pos=step
                )
    return all_logits
