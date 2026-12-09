"""GGUF 模型加载：元数据 → ModelConfig，张量 → numpy 权重。

严格对齐 src/gguf_loader.cc 的语义（见 README.md §3.1）：

- 张量名映射与 mapTensorName 一致
- 配置键 qwen2.* 优先、llama.* 回退；vocab_size 取 tokenizer.ggml.tokens 数组长度
- GGML 2D 张量是 [in, out]（ne0 最快），gguf-py 的 t.data 已是 numpy 行主序
  [out, in]，与 C++ mapGgufShape 的转置结果一致，直接使用
- output.weight 缺失时 lm_head 与 token_embedding 绑定
- general.architecture == "qwen2" → NeoX RoPE，否则 Normal

**乘法结合顺序**（对逐位对数至关重要）：

- 层权重（load_weight → linearQ80Naive）：sum += (x*d)*qs
- tied lm_head（load_f32 反量化 → toQuantizedTensor(F32) → linearNaive）：
  w = d*qs，sum += x*w
- token_embedding 行（load_f32 → dequantizeFromQ80）：w = d*qs

因此 Q80Weight 提供 matvec（(x*d)*q 顺序）与 matvec_dequant（(d*q) 再 x*w
顺序）两个入口，forward 按加载路径选择。两者的 (d*q) 与 (q*d) 乘法可交换，
IEEE 下逐位一致。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

try:
    import gguf as _gguf
except ImportError as exc:  # pragma: no cover
    raise ImportError("需要 gguf 包：pip install -r requirements.txt") from exc

# Q8_0 块布局（对齐 include/mllama/quantized_tensor.h 的 BlockQ80：
# float16 标度 d + 32 个 int8，块大小 32，无对齐填充）
Q80_BLOCK_SIZE = 32
_Q80_BLOCK_DTYPE = np.dtype([("d", "<u2"), ("qs", "i1", (Q80_BLOCK_SIZE,))])
assert _Q80_BLOCK_DTYPE.itemsize == 2 + Q80_BLOCK_SIZE


@dataclass
class ModelConfig:
    """与 include/mllama/model.h 的 ModelConfig 对应。"""

    vocab_size: int = 128
    dim: int = 32
    hidden_dim: int = 86
    n_layers: int = 2
    n_heads: int = 4
    n_kv_heads: int = 4
    head_dim: int = 8
    max_seq_len: int = 128
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    rope_type: str = "normal"  # "normal" | "neox"

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim


# ---------------------------------------------------------------------------
# 权重容器：统一 matvec / row 接口
# ---------------------------------------------------------------------------
class F32Weight:
    """float32 权重 [out, in]，对应 linearNaive：sum += x[j]*w[i,j]。"""

    def __init__(self, data: np.ndarray):
        if data.ndim != 2:
            raise ValueError(f"F32Weight expects 2D data, got {data.shape}")
        self.data = np.ascontiguousarray(data)

    @property
    def n_rows(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_cols(self) -> int:
        return int(self.data.shape[1])

    @property
    def shape(self) -> tuple:
        return tuple(self.data.shape)

    def row(self, i: int) -> np.ndarray:
        """取第 i 行 [in]（embedToken 查表语义）。"""
        return np.asarray(self.data[i])

    def matvec(self, x: np.ndarray, chunk_rows: int = 0) -> np.ndarray:
        from .ops import fold_matvec

        return fold_matvec(self.data, x, chunk_rows=chunk_rows)

    # F32 权重两种语义一致（linearNaive）
    matvec_dequant = matvec


class Q80Weight:
    """Q8_0 量化权重 [out, in]，保留块结构（d: fp16→fp32 标度，qs: int8）。

    块沿行内 in 维排布（块不跨行），与 linearQ80Naive 的访问顺序一致。
    """

    def __init__(self, d: np.ndarray, qs: np.ndarray, n_cols: int):
        # d:  [out, n_blocks] float32（fp16 精确转换而来）
        # qs: [out, n_blocks, 32] int8
        if d.ndim != 2 or qs.ndim != 3 or qs.shape[:2] != d.shape:
            raise ValueError("Q80Weight: d/qs shape mismatch")
        self.d = np.ascontiguousarray(d)
        self.qs = np.ascontiguousarray(qs)
        self._n_cols = int(n_cols)

    @property
    def n_rows(self) -> int:
        return int(self.d.shape[0])

    @property
    def n_cols(self) -> int:
        return self._n_cols

    @property
    def shape(self) -> tuple:
        return (self.n_rows, self.n_cols)

    def dequant_rows(self, r0: int, r1: int, dtype=np.float32) -> np.ndarray:
        """反量化行区间 → [r1-r0, in]，w = d*qs（与 dequantizeFromQ80 同舍入）。"""
        blocks = self.qs[r0:r1].astype(dtype) * self.d[r0:r1, :, None].astype(dtype)
        flat = blocks.reshape(r1 - r0, -1)
        return flat[:, : self._n_cols]

    def row(self, i: int) -> np.ndarray:
        return self.dequant_rows(i, i + 1)[0]

    def matvec(self, x: np.ndarray, chunk_rows: int = 0) -> np.ndarray:
        """linearQ80Naive 语义：sum += (x[k]*d)*qs[k]，顺序累加。"""
        from .ops import FOLD_BUDGET, fold_sum

        dt = x.dtype
        n_blocks = self.d.shape[1]
        # 补齐到块边界，尾部丢弃（与 C++ k_end 截断一致）
        x_pad = np.zeros(n_blocks * Q80_BLOCK_SIZE, dtype=dt)
        x_pad[: self._n_cols] = x
        xb = x_pad.reshape(n_blocks, Q80_BLOCK_SIZE)

        if chunk_rows <= 0:
            chunk_rows = max(1, FOLD_BUDGET // (n_blocks * Q80_BLOCK_SIZE))
        out = np.empty(self.n_rows, dtype=dt)
        for r0 in range(0, self.n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, self.n_rows)
            dd = self.d[r0:r1].astype(dt)     # [c, nb]
            qq = self.qs[r0:r1].astype(dt)    # [c, nb, 32]
            # (x*d)*q —— 与 linearQ80Naive 的 x.data[k]*d*qs[k] 左结合一致
            prods = (xb[None, :, :] * dd[:, :, None]) * qq
            flat = prods.reshape(r1 - r0, -1)[:, : self._n_cols]
            out[r0:r1] = fold_sum(flat, axis=1)
        return out

    def matvec_dequant(self, x: np.ndarray, chunk_rows: int = 0) -> np.ndarray:
        """tied lm_head 语义：w = d*qs 反量化后 linearNaive 的 sum += x*w。"""
        from .ops import FOLD_BUDGET, fold_matvec

        if chunk_rows <= 0:
            chunk_rows = max(1, FOLD_BUDGET // max(self._n_cols, 1))
        out = np.empty(self.n_rows, dtype=x.dtype)
        for r0 in range(0, self.n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, self.n_rows)
            w = self.dequant_rows(r0, r1, dtype=x.dtype)
            out[r0:r1] = fold_matvec(w, x)
        return out


# ---------------------------------------------------------------------------
# 层权重（与 include/mllama/model.h 的 LayerWeights 对应）
# ---------------------------------------------------------------------------
@dataclass
class LayerWeights:
    attention_norm: np.ndarray  # [dim] F32
    wq: object                  # [q_dim, dim]
    wk: object                  # [kv_dim, dim]
    wv: object                  # [kv_dim, dim]
    bq: Optional[np.ndarray] = None  # [q_dim] 可选
    bk: Optional[np.ndarray] = None  # [kv_dim] 可选
    bv: Optional[np.ndarray] = None  # [kv_dim] 可选
    wo: object = None               # [dim, q_dim]
    ffn_norm: Optional[np.ndarray] = None  # [dim]
    w_gate: object = None           # [hidden_dim, dim]
    w_up: object = None             # [hidden_dim, dim]
    w_down: object = None           # [dim, hidden_dim]


@dataclass
class Model:
    config: ModelConfig
    token_embedding: object          # [vocab, dim]，支持 .row(i)
    final_norm: np.ndarray           # [dim]
    lm_head: object                  # [vocab, dim]，支持 .matvec / .matvec_dequant
    layers: list = field(default_factory=list)
    tied_lm_head: bool = False
    source_path: str = ""

    def lm_head_matvec(self, x: np.ndarray) -> np.ndarray:
        """LM head 投影：tied 走反量化语义，独立 lm_head 走权重自身语义。"""
        if self.tied_lm_head:
            return self.lm_head.matvec_dequant(x)
        return self.lm_head.matvec(x)

    def summary(self) -> str:
        c = self.config
        return (
            f"GGUF config: vocab={c.vocab_size} dim={c.dim} layers={c.n_layers} "
            f"heads={c.n_heads} kv_heads={c.n_kv_heads} head_dim={c.head_dim} "
            f"hidden_dim={c.hidden_dim} max_seq_len={c.max_seq_len} "
            f"rope={c.rope_type} theta={c.rope_theta} eps={c.rms_norm_eps}"
        )


# ---------------------------------------------------------------------------
# GGUF 张量名映射（对齐 mapTensorName）
# ---------------------------------------------------------------------------
def map_tensor_name(gguf_name: str) -> str:
    if gguf_name == "token_embd.weight":
        return "token_embedding"
    if gguf_name == "output_norm.weight":
        return "final_norm"
    if gguf_name == "output.weight":
        return "lm_head"

    if gguf_name.startswith("blk."):
        rest = gguf_name[4:]
        parts = rest.split(".", 2)
        if len(parts) != 3:
            return ""
        layer_str, op, suffix = parts
        if not layer_str.isdigit():
            return ""
        if suffix == "bias":
            mapped_op = {"attn_q": "bq", "attn_k": "bk", "attn_v": "bv"}.get(op, "")
        elif suffix == "weight":
            mapped_op = {
                "attn_norm": "attention_norm",
                "attn_q": "wq",
                "attn_k": "wk",
                "attn_v": "wv",
                "attn_output": "wo",
                "ffn_norm": "ffn_norm",
                "ffn_gate": "w_gate",
                "ffn_up": "w_up",
                "ffn_down": "w_down",
            }.get(op, "")
        else:
            mapped_op = ""
        if not mapped_op:
            return ""
        return f"layers.{layer_str}.{mapped_op}"

    return ""


# ---------------------------------------------------------------------------
# 元数据读取（对齐 get_u32 / get_f32 / get_str / get_array_len 的回退语义）
# ---------------------------------------------------------------------------
def _get_u32(reader, key: str, fallback: int) -> int:
    f = reader.fields.get(key)
    if f is None:
        return fallback
    v = f.contents()
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        return fallback
    return int(v)


def _get_f32(reader, key: str, fallback: float) -> float:
    f = reader.fields.get(key)
    if f is None:
        return fallback
    v = f.contents()
    # C++ 只接受 Float32/Float64 类型字段
    if isinstance(v, bool) or not isinstance(v, (float, np.floating)):
        return fallback
    return float(v)


def _get_str(reader, key: str) -> Optional[str]:
    f = reader.fields.get(key)
    if f is None:
        return None
    v = f.contents()
    return v if isinstance(v, str) else None


def _get_array_len(reader, key: str) -> Optional[int]:
    f = reader.fields.get(key)
    if f is None:
        return None
    v = f.contents()
    if isinstance(v, (list, tuple)):
        return len(v)
    return None


# ---------------------------------------------------------------------------
# 张量 → 权重容器
# ---------------------------------------------------------------------------
def _tensor_logical_shape(t) -> tuple:
    """ggml ne（ne0 最快）→ numpy 行主序 shape（转置，同 mapGgufShape）。"""
    ne = tuple(int(s) for s in t.shape)
    return tuple(reversed(ne))


def _parse_q80(t, out: int, inn: int):
    """解析 Q8_0 原始块 → (d [out, nb] f32, qs [out, nb, 32] i8)。"""
    n_blocks = (inn + Q80_BLOCK_SIZE - 1) // Q80_BLOCK_SIZE
    raw = np.asarray(t.data)
    if raw.dtype != np.uint8:
        raw = raw.view(np.uint8)
    raw = np.ascontiguousarray(raw).reshape(-1, n_blocks * _Q80_BLOCK_DTYPE.itemsize)
    if raw.shape[0] != out:
        raise ValueError(f"Q8_0 block row count mismatch: {raw.shape[0]} != {out}")
    blocks = raw.view(_Q80_BLOCK_DTYPE)
    # fp16 → fp32 位级精确（同 halfToFloat）
    d = np.ascontiguousarray(blocks["d"]).view(np.float16).astype(np.float32)
    qs = np.ascontiguousarray(blocks["qs"])
    return d, qs


def _tensor_to_weight(t) -> object:
    """2D 权重张量 → F32Weight / Q80Weight。"""
    tt = t.tensor_type
    name = _gguf.GGMLQuantizationType
    logical = _tensor_logical_shape(t)
    if len(logical) != 2:
        raise ValueError(f"weight tensor must be 2D, got {logical}")

    if tt == name.F32:
        data = np.asarray(t.data).reshape(logical)
        return F32Weight(data.astype(np.float32, copy=False))

    if tt == name.Q8_0:
        out, inn = logical
        d, qs = _parse_q80(t, out, inn)
        return Q80Weight(d, qs, n_cols=inn)

    # F16 / Q4_0 / Q4_1：C++ 计算侧（linear）只支持 F32/Q8_0，这里反量化成
    # F32 以便实验，数值与 ggml 反量化一致。
    deq = _gguf.quants.dequantize(np.asarray(t.data), tt)
    deq = np.asarray(deq, dtype=np.float32).reshape(logical)
    return F32Weight(deq)


def _tensor_to_f32(t) -> np.ndarray:
    """1D（或任意）张量 → float32（对齐 load_f32）。

    F32 直读；Q8_0 走 dequantizeFromQ80 的 w = d*qs 舍入。
    """
    tt = t.tensor_type
    name = _gguf.GGMLQuantizationType
    logical = _tensor_logical_shape(t)

    if tt == name.F32:
        return np.asarray(t.data).reshape(logical).astype(np.float32, copy=False)

    if tt == name.Q8_0:
        total = 1
        for s in logical:
            total *= s
        n_blocks = (total + Q80_BLOCK_SIZE - 1) // Q80_BLOCK_SIZE
        raw = np.asarray(t.data)
        if raw.dtype != np.uint8:
            raw = raw.view(np.uint8)
        raw = np.ascontiguousarray(raw).reshape(-1, n_blocks * _Q80_BLOCK_DTYPE.itemsize)
        blocks = raw.view(_Q80_BLOCK_DTYPE)
        d = np.ascontiguousarray(blocks["d"]).view(np.float16).astype(np.float32)
        qs = np.ascontiguousarray(blocks["qs"]).astype(np.float32)
        flat = (d[:, :, None] * qs).reshape(-1)[:total]
        return flat.reshape(logical).astype(np.float32, copy=False)

    deq = _gguf.quants.dequantize(np.asarray(t.data), tt)
    return np.asarray(deq, dtype=np.float32).reshape(logical)


# ---------------------------------------------------------------------------
# 加载入口
# ---------------------------------------------------------------------------
def build_config(reader) -> ModelConfig:
    """对齐 buildConfig：qwen2.* 优先、llama.* 回退，校验规则一致。"""
    config = ModelConfig()
    arch = _get_str(reader, "general.architecture")
    if arch == "qwen2":
        config.rope_type = "neox"

    def both(key: str, fallback: int) -> int:
        return _get_u32(reader, f"qwen2.{key}", _get_u32(reader, f"llama.{key}", fallback))

    def both_f32(key: str, fallback: float) -> float:
        return _get_f32(reader, f"qwen2.{key}", _get_f32(reader, f"llama.{key}", fallback))

    config.n_layers = both("block_count", 0)
    config.dim = both("embedding_length", 0)
    config.hidden_dim = both("feed_forward_length", 0)
    config.n_heads = both("attention.head_count", 0)
    config.n_kv_heads = both("attention.head_count_kv", 0)
    config.max_seq_len = both("context_length", 0)
    config.rope_theta = both_f32("rope.freq_base", 10000.0)
    config.rms_norm_eps = both_f32("attention.layer_norm_rms_epsilon", 1e-5)

    vocab = _get_array_len(reader, "tokenizer.ggml.tokens")
    if vocab is not None:
        config.vocab_size = vocab

    if (
        config.n_layers <= 0
        or config.dim <= 0
        or config.hidden_dim <= 0
        or config.n_heads <= 0
        or config.n_kv_heads <= 0
        or config.max_seq_len <= 0
        or config.vocab_size <= 0
    ):
        raise ValueError(
            f"Invalid model config from GGUF: dim={config.dim} layers={config.n_layers} "
            f"heads={config.n_heads} vocab={config.vocab_size}"
        )
    if config.dim % config.n_heads != 0:
        raise ValueError("dim not divisible by n_heads")
    if config.n_heads % config.n_kv_heads != 0:
        raise ValueError("n_heads not divisible by n_kv_heads")
    config.head_dim = config.dim // config.n_heads
    return config


def validate_shapes(model: Model) -> None:
    """对齐 validateLoadedShapes。"""
    c = model.config
    q_dim, kv_dim = c.q_dim, c.kv_dim

    def need(w, expected: tuple, name: str):
        if w is None:
            raise ValueError(f"missing tensor: {name}")
        if tuple(w.shape) != tuple(expected):
            raise ValueError(f"{name}: expected shape {expected}, got {tuple(w.shape)}")

    def need_arr(a, expected: tuple, name: str):
        if a is None:
            return  # 可选 bias
        if tuple(a.shape) != tuple(expected):
            raise ValueError(f"{name}: expected shape {expected}, got {tuple(a.shape)}")

    need(model.token_embedding, (c.vocab_size, c.dim), "token_embedding")
    need_arr(model.final_norm, (c.dim,), "final_norm")
    need(model.lm_head, (c.vocab_size, c.dim), "lm_head")
    if len(model.layers) != c.n_layers:
        raise ValueError(f"layer count mismatch: expected {c.n_layers}, got {len(model.layers)}")

    for i, lw in enumerate(model.layers):
        p = f"layers.{i}."
        need_arr(lw.attention_norm, (c.dim,), p + "attention_norm")
        need(lw.wq, (q_dim, c.dim), p + "wq")
        need(lw.wk, (kv_dim, c.dim), p + "wk")
        need(lw.wv, (kv_dim, c.dim), p + "wv")
        need_arr(lw.bq, (q_dim,), p + "bq")
        need_arr(lw.bk, (kv_dim,), p + "bk")
        need_arr(lw.bv, (kv_dim,), p + "bv")
        need(lw.wo, (c.dim, q_dim), p + "wo")
        need_arr(lw.ffn_norm, (c.dim,), p + "ffn_norm")
        need(lw.w_gate, (c.hidden_dim, c.dim), p + "w_gate")
        need(lw.w_up, (c.hidden_dim, c.dim), p + "w_up")
        need(lw.w_down, (c.dim, c.hidden_dim), p + "w_down")


def load_model(gguf_path: str) -> Model:
    """对齐 loadGgufModel：解析 → config → 名称映射 → 加载 → 形状校验。"""
    reader = _gguf.GGUFReader(gguf_path)
    config = build_config(reader)

    tensor_map = {}
    for t in reader.tensors:
        mapped = map_tensor_name(t.name)
        if mapped:
            tensor_map[mapped] = t

    def load_weight(name: str):
        t = tensor_map.get(name)
        if t is None:
            raise ValueError(f"Missing tensor: {name}")
        return _tensor_to_weight(t)

    def load_f32(name: str) -> np.ndarray:
        t = tensor_map.get(name)
        if t is None:
            raise ValueError(f"Missing tensor: {name}")
        return _tensor_to_f32(t)

    def load_optional_f32(name: str) -> Optional[np.ndarray]:
        t = tensor_map.get(name)
        return None if t is None else _tensor_to_f32(t)

    token_embedding = load_weight("token_embedding")
    final_norm = load_f32("final_norm")

    layers = []
    for i in range(config.n_layers):
        p = f"layers.{i}."
        layers.append(
            LayerWeights(
                attention_norm=load_f32(p + "attention_norm"),
                wq=load_weight(p + "wq"),
                wk=load_weight(p + "wk"),
                wv=load_weight(p + "wv"),
                bq=load_optional_f32(p + "bq"),
                bk=load_optional_f32(p + "bk"),
                bv=load_optional_f32(p + "bv"),
                wo=load_weight(p + "wo"),
                ffn_norm=load_f32(p + "ffn_norm"),
                w_gate=load_weight(p + "w_gate"),
                w_up=load_weight(p + "w_up"),
                w_down=load_weight(p + "w_down"),
            )
        )

    # LM head：有 output.weight 用之，否则与 token_embedding 绑定（C++ 同）
    tied = "lm_head" not in tensor_map
    lm_head = token_embedding if tied else load_weight("lm_head")

    model = Model(
        config=config,
        token_embedding=token_embedding,
        final_norm=final_norm,
        lm_head=lm_head,
        layers=layers,
        tied_lm_head=tied,
        source_path=gguf_path,
    )
    validate_shapes(model)
    return model
