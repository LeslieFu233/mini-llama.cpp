"""mllama_sim — mini-llama.cpp 的 Python 推理模拟器。

直接读取 GGUF，复现 src/forward.cc 的逐层前向计算，并把每层原始输出
dump 成高精度文本用于与 C++ 实现对数校验。模块划分见 README.md §4。
"""

from .dump import read_tensor, write_tensor
from .gguf_model import F32Weight, LayerWeights, Model, ModelConfig, Q80Weight, load_model

__all__ = [
    "F32Weight",
    "LayerWeights",
    "Model",
    "ModelConfig",
    "Q80Weight",
    "load_model",
    "read_tensor",
    "write_tensor",
]
