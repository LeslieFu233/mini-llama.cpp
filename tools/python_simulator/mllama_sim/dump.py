"""Dump 文件读写：高精度文本格式（README §5.1）。

格式（每文件一个张量）：

    # name: layers.0.attn_norm_out
    # shape: 896          （空白分隔，C-order）
    # dtype: float32
    # token: 1512         （可选：输入 token id）
    # pos: 3              （可选：序列位置）
    -0.0125341797
    ...

数值行格式 %.9g（float32 无损往返）；float64 张量用 %.17g（无损往返）。
解析规则：`# key: value` 为元数据，其余行按 C-order 依 shape 还原。
"""

from __future__ import annotations

import numpy as np

__all__ = ["write_tensor", "read_tensor", "DumpWriter"]

_FORMAT_F32 = "%.9g"
_FORMAT_F64 = "%.17g"


def write_tensor(
    path: str,
    arr: np.ndarray,
    name: str = "",
    token: int | None = None,
    pos: int | None = None,
) -> None:
    """把张量写成 dump 文本文件。arr 按 C-order 展平逐行输出。"""
    arr = np.asarray(arr)
    if arr.dtype != np.float32 and arr.dtype != np.float64:
        arr = arr.astype(np.float32)
    lines = []
    if name:
        lines.append(f"# name: {name}")
    lines.append("# shape: " + " ".join(str(s) for s in arr.shape))
    lines.append(f"# dtype: {arr.dtype}")
    if token is not None:
        lines.append(f"# token: {int(token)}")
    if pos is not None:
        lines.append(f"# pos: {int(pos)}")
    flat = arr.reshape(-1)
    fmt = _FORMAT_F64 if arr.dtype == np.float64 else _FORMAT_F32
    body = "\n".join(fmt % v for v in flat)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n" + body + "\n")


def read_tensor(path: str) -> dict:
    """读取 dump 文件 → dict(name/shape/dtype/token/pos/data)。"""
    meta: dict = {"name": "", "shape": None, "dtype": "float32", "token": None, "pos": None}
    values: list = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                body = line[1:].strip()
                if ":" in body:
                    key, _, value = body.partition(":")
                    key, value = key.strip(), value.strip()
                    if key == "shape":
                        meta["shape"] = tuple(int(v) for v in value.split())
                    elif key in ("token", "pos"):
                        meta[key] = int(value)
                    else:
                        meta[key] = value
                continue
            values.append(float(line))

    dtype = np.float32 if meta.get("dtype") != "float64" else np.float64
    data = np.array(values, dtype=dtype)
    shape = meta.get("shape")
    if shape:
        expected = 1
        for s in shape:
            expected *= s
        if expected != data.size:
            raise ValueError(f"{path}: shape {shape} needs {expected} values, got {data.size}")
        data = data.reshape(shape)
    meta["data"] = data
    return meta


class DumpWriter:
    """按 README §5.2 的目录/命名约定组织 dump 输出。

    每个 step（一个 token 的前向）一个 step_XXX 目录；文件名带编号前缀，
    字典序 = 计算序：
        00_embedding.txt
        01_layer00_attn_norm.txt ... 17_layer00_out.txt
        01_layer01_attn_norm.txt ...
        90_final_norm.txt
        99_logits.txt
    """

    def __init__(self, root: str, dtype=np.float32):
        import os

        self.root = root
        self.dtype = dtype
        os.makedirs(root, exist_ok=True)

    def step_dir(self, step: int) -> str:
        import os

        d = os.path.join(self.root, f"step_{step:03d}")
        os.makedirs(d, exist_ok=True)
        return d

    def write_step_tensor(
        self,
        step: int,
        filename: str,
        arr: np.ndarray,
        name: str,
        token: int | None = None,
        pos: int | None = None,
    ) -> None:
        import os

        write_tensor(
            os.path.join(self.step_dir(step), filename),
            np.asarray(arr, dtype=self.dtype),
            name=name,
            token=token,
            pos=pos,
        )
