#!/usr/bin/env python3
"""run_sim.py — python_simulator CLI 入口。

    .venv/bin/python run_sim.py --model models/qwen2/xxx.gguf \
        --tokens 1512,8947 --out dumps_py/ [--dtype f32|f64] \
        [--layers 0,23] [--no-dump-scores]

读取 GGUF → 逐 token 前向 → 每层原始输出 dump 到 <out>/step_XXX/*.txt。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from mllama_sim.dump import DumpWriter  # noqa: E402
from mllama_sim.forward import run_tokens  # noqa: E402
from mllama_sim.gguf_model import load_model  # noqa: E402


def parse_tokens(spec: str) -> list:
    tokens = [int(x) for x in spec.replace(" ", "").split(",") if x]
    if not tokens:
        raise argparse.ArgumentTypeError("empty token list")
    return tokens


def parse_layers(spec: str):
    if not spec:
        return None
    return {int(x) for x in spec.replace(" ", "").split(",") if x}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="GGUF 逐层 dump 模拟器")
    p.add_argument("--model", required=True, help="GGUF 模型路径")
    p.add_argument("--tokens", required=True, help="输入 token id 序列，如 1512,8947")
    p.add_argument("--out", required=True, help="dump 输出目录")
    p.add_argument("--dtype", choices=("f32", "f64"), default="f32")
    p.add_argument("--layers", default="", help="只 dump 指定层，如 0,23（默认全部）")
    p.add_argument("--no-dump-scores", action="store_true", help="跳过 attn_scores/probs")
    args = p.parse_args(argv)

    tokens = parse_tokens(args.tokens)
    layers_filter = parse_layers(args.layers)
    dtype = np.float32 if args.dtype == "f32" else np.float64

    model = load_model(args.model)
    print(model.summary())
    print(f"tied_lm_head={model.tied_lm_head} tokens={tokens} dtype={args.dtype}")

    writer = DumpWriter(args.out, dtype=dtype)
    logits = run_tokens(
        model,
        tokens,
        dtype=dtype,
        layers_filter=layers_filter,
        dump_scores=not args.no_dump_scores,
        writer=writer,
    )

    # meta.txt：模型/输入/config 摘要
    with open(os.path.join(args.out, "meta.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"model: {os.path.abspath(args.model)}\n")
        fh.write(f"tokens: {','.join(str(t) for t in tokens)}\n")
        fh.write(f"dtype: {args.dtype}\n")
        fh.write(f"tied_lm_head: {model.tied_lm_head}\n")
        fh.write(model.summary() + "\n")

    for step, lg in enumerate(logits):
        top = int(np.argmax(lg))
        print(f"step {step}: logits[{lg.size}] argmax={top}")
    print(f"dump written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
