"""gguf_model.py 单测：张量名映射、config 解析、Q8_0 解析。"""

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from mllama_sim.gguf_model import (
    Q80Weight,
    _parse_q80,
    map_tensor_name,
    validate_shapes,
    Model,
    ModelConfig,
    F32Weight,
)


def test_map_tensor_name_embedding_head():
    assert map_tensor_name("token_embd.weight") == "token_embedding"
    assert map_tensor_name("output_norm.weight") == "final_norm"
    assert map_tensor_name("output.weight") == "lm_head"


def test_map_tensor_name_layers():
    assert map_tensor_name("blk.0.attn_norm.weight") == "layers.0.attention_norm"
    assert map_tensor_name("blk.3.attn_q.weight") == "layers.3.wq"
    assert map_tensor_name("blk.3.attn_k.weight") == "layers.3.wk"
    assert map_tensor_name("blk.3.attn_v.weight") == "layers.3.wv"
    assert map_tensor_name("blk.3.attn_q.bias") == "layers.3.bq"
    assert map_tensor_name("blk.3.attn_k.bias") == "layers.3.bk"
    assert map_tensor_name("blk.3.attn_v.bias") == "layers.3.bv"
    assert map_tensor_name("blk.12.attn_output.weight") == "layers.12.wo"
    assert map_tensor_name("blk.2.ffn_norm.weight") == "layers.2.ffn_norm"
    assert map_tensor_name("blk.2.ffn_gate.weight") == "layers.2.w_gate"
    assert map_tensor_name("blk.2.ffn_up.weight") == "layers.2.w_up"
    assert map_tensor_name("blk.2.ffn_down.weight") == "layers.2.w_down"


def test_map_tensor_name_rejects_unknown():
    assert map_tensor_name("blk.0.unknown.weight") == ""
    assert map_tensor_name("blk.0.attn_q.unknown") == ""
    assert map_tensor_name("blk.x.attn_q.weight") == ""
    assert map_tensor_name("something.else") == ""
    assert map_tensor_name("") == ""


class _FakeTensor:
    def __init__(self, data, shape):
        self.data = data
        self.shape = shape


def test_parse_q80_layout():
    """块布局：fp16 d + 32×int8，按行排布；fp16→fp32 位级精确。"""
    out, inn = 2, 64
    n_blocks = 2
    # 构造原始字节
    raw = np.zeros((out, n_blocks * 34), dtype=np.uint8)
    d_vals = np.array([[0.5, -0.25], [1.5, 2.0]], dtype=np.float16)
    d_bytes = d_vals.view(np.uint8).reshape(out, n_blocks, 2)
    for r in range(out):
        for b in range(n_blocks):
            base = b * 34
            raw[r, base : base + 2] = d_bytes[r, b]
            raw[r, base + 2 : base + 34] = np.arange(32, dtype=np.int8).view(np.uint8)
    t = _FakeTensor(raw, [inn, out])  # ggml ne 顺序
    d, qs = _parse_q80(t, out, inn)
    np.testing.assert_array_equal(d, d_vals.astype(np.float32))
    np.testing.assert_array_equal(qs, np.broadcast_to(np.arange(32, dtype=np.int8), (out, n_blocks, 32)))


def test_validate_shapes_ok():
    c = ModelConfig(vocab_size=8, dim=4, hidden_dim=6, n_layers=1, n_heads=2, n_kv_heads=1,
                    head_dim=2, max_seq_len=16)
    w = lambda r, cc: F32Weight(np.zeros((r, cc), np.float32))
    m = Model(
        config=c,
        token_embedding=w(8, 4),
        final_norm=np.zeros(4, np.float32),
        lm_head=w(8, 4),
        layers=[],
    )
    from mllama_sim.gguf_model import LayerWeights

    m.layers = [LayerWeights(
        attention_norm=np.zeros(4, np.float32),
        wq=w(4, 4), wk=w(2, 4), wv=w(2, 4),
        bq=np.zeros(4, np.float32), bk=np.zeros(2, np.float32), bv=np.zeros(2, np.float32),
        wo=w(4, 4), ffn_norm=np.zeros(4, np.float32),
        w_gate=w(6, 4), w_up=w(6, 4), w_down=w(4, 6),
    )]
    validate_shapes(m)  # 不抛异常即通过


def test_validate_shapes_rejects_bad_wq():
    import pytest

    c = ModelConfig(vocab_size=8, dim=4, hidden_dim=6, n_layers=1, n_heads=2, n_kv_heads=1,
                    head_dim=2, max_seq_len=16)
    w = lambda r, cc: F32Weight(np.zeros((r, cc), np.float32))
    from mllama_sim.gguf_model import LayerWeights

    m = Model(
        config=c,
        token_embedding=w(8, 4),
        final_norm=np.zeros(4, np.float32),
        lm_head=w(8, 4),
        layers=[LayerWeights(
            attention_norm=np.zeros(4, np.float32),
            wq=w(2, 4),  # 错误：应为 [q_dim=4, dim=4]
            wk=w(2, 4), wv=w(2, 4),
            wo=w(4, 4), ffn_norm=np.zeros(4, np.float32),
            w_gate=w(6, 4), w_up=w(6, 4), w_down=w(4, 6),
        )],
    )
    with pytest.raises(ValueError, match="wq"):
        validate_shapes(m)
