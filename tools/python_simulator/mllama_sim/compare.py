"""compare.py — 比对两份 dump 目录，逐文件输出 max abs/rel diff 报告。

用法：
    python compare.py <dir_a> <dir_b> [--rtol 1e-4] [--atol 1e-5]

判定规则：
    FAIL: 任一元素 |a-b| > atol + rtol*|b|（np.allclose 语义）
    WARN: 通过但 max_rel > rtol/2（接近阈值，提示关注）
    PASS: 其余
退出码：存在 FAIL 时为 1，否则 0。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

# 允许直接脚本运行：把包根目录加进 sys.path
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from mllama_sim.dump import read_tensor  # noqa: E402


def collect_dump_files(root: str) -> list:
    """收集目录下所有 step_*/**.txt（相对路径，排序 = 计算序）。"""
    out = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith(".txt") and fn != "meta.txt":
                rel = os.path.relpath(os.path.join(dirpath, fn), root)
                out.append(rel.replace(os.sep, "/"))
    return sorted(out)


def compare_files(path_a: str, path_b: str, rtol: float, atol: float) -> dict:
    a = read_tensor(path_a)
    b = read_tensor(path_b)
    da, db = a["data"], b["data"]
    if da.shape != db.shape:
        return {"status": "FAIL", "max_abs": float("nan"), "max_rel": float("nan"),
                "note": f"shape {da.shape} vs {db.shape}"}
    diff = np.abs(da.astype(np.float64) - db.astype(np.float64))
    max_abs = float(diff.max()) if diff.size else 0.0
    denom = np.maximum(np.abs(db.astype(np.float64)), 1e-30)
    max_rel = float((diff / denom).max()) if diff.size else 0.0
    if np.allclose(da, db, rtol=rtol, atol=atol):
        status = "WARN" if max_rel > rtol / 2 else "PASS"
    else:
        status = "FAIL"
    return {"status": status, "max_abs": max_abs, "max_rel": max_rel, "note": ""}


def compare_dirs(dir_a: str, dir_b: str, rtol: float = 1e-4, atol: float = 1e-5) -> int:
    files_a = set(collect_dump_files(dir_a))
    files_b = set(collect_dump_files(dir_b))
    all_files = sorted(files_a | files_b)

    n_pass = n_warn = n_fail = 0
    for rel in all_files:
        if rel not in files_a or rel not in files_b:
            print(f"{rel:48s} MISSING  (only in {'A' if rel not in files_b else 'B'})")
            n_fail += 1
            continue
        r = compare_files(os.path.join(dir_a, rel), os.path.join(dir_b, rel), rtol, atol)
        note = f"  {r['note']}" if r["note"] else ""
        extra = f" (rtol {r['max_rel']:.1e})" if r["status"] == "WARN" else ""
        print(f"{rel:48s} max_abs={r['max_abs']:.1e}  {r['status']}{extra}{note}")
        if r["status"] == "PASS":
            n_pass += 1
        elif r["status"] == "WARN":
            n_warn += 1
        else:
            n_fail += 1

    total = n_pass + n_warn + n_fail
    print(f"总计: {total} 文件, {n_pass} PASS, {n_warn} WARN, {n_fail} FAIL")
    return 1 if n_fail else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="比对两份 dump 目录（%.9g 文本格式）")
    p.add_argument("dir_a")
    p.add_argument("dir_b")
    p.add_argument("--rtol", type=float, default=1e-4)
    p.add_argument("--atol", type=float, default=1e-5)
    args = p.parse_args(argv)
    return compare_dirs(args.dir_a, args.dir_b, rtol=args.rtol, atol=args.atol)


if __name__ == "__main__":
    sys.exit(main())
