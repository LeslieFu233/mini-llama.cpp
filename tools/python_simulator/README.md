# python_simulator — 设计文档（v1）

Python 侧推理模拟器：**直接读取 GGUF 文件**，独立复现 `src/forward.cc` 的完整前向链路，
并把**每一层的原始输出 dump 到高精度文本文件**，与 C++ 实现逐层数值对数校验。

> 状态：设计定稿（依赖调研已完成并实测验证），代码实现待启动。

---

## 1. 目标与非目标

**目标**

1. 不依赖本仓库 C++ 代码，仅用 Python 直接解析 GGUF（元数据 + 张量 + 反量化）。
2. 复现 `forward.cc` 的每一步中间计算：embedding → 每层(attn_norm → qkv → rope →
   attention → wo → 残差 → ffn_norm → swiglu → down → 残差) → final_norm → logits。
3. 每个中间张量写成独立 dump 文件（高精度文本），供与 C++ 侧 dump 逐文件 diff。
4. 提供 `compare.py`：比对两份 dump 目录，输出逐张量 max abs/rel diff 报告。

**非目标**

- 不追求 Python 侧性能（模型小，Qwen2-0.5B 级别足够）。
- 不实现采样/对话/KV cache 管理策略——只实现单序列逐步前向（与 `forwardToken` 一致）。
- tokenizer 不在本期范围：输入为 **token id 序列**（与 C++ `main.cc --dump-tokens`
  的产物对接），避免 tokenizer 差异干扰数值校验。

---

## 2. 依赖库调研结论

| 库 | 版本 | 用途 | 必要性 |
|---|---|---|---|
| `gguf`（官方 gguf-py） | 0.19.0 | 解析 GGUF 元数据/张量表，mmap 读取张量原始数据，Q8_0/Q4_0/Q4_1/F16/F32 反量化 | **必需** |
| `numpy` | ≥1.26 | 数值计算底座（gguf 自身的依赖） | **必需** |
| `pytest` | ≥7.0 | 模拟器自身单元测试 | 可选 |
| ~~torch~~ | — | 见下方"否决项" | 不引入 |

**否决项与理由**

- **PyTorch**：全量 CPU float32 数值链路 numpy 完全够用；引入 torch 体积巨大，
  且其算子内部 reduction 顺序不可控，反而**更难**和 C++ naive 实现对数。
- **transformers / tokenizers**：本期输入是 token id，不需要 tokenizer。
- **纯手写 GGUF 解析**：GGUF 格式虽简单，但量化块布局（Q8_0/Q4_0/Q4_1）容易写错；
  官方 `gguf` 包布局与 llama.cpp 一致（本仓库 C++ 的量化格式即对齐 ggml），
  且已实测可用，拿来当解析底座最稳。

**环境实测事实（已验证）**

- 系统 Python 3.10.12；`~/.local` 目录只读，`pip install --user` 会失败 →
  **必须使用 venv**：`tools/python_simulator/.venv`（已创建，已装 gguf 0.19.0 + numpy 2.2.6）。
- 实测读取 `models/qwen2/Qwen2-0.5B-Instruct-Q8_0.gguf`：GGUF v3、26 个 KV、
  290 个张量（169 × Q8_0 + 121 × F32）；`token_embd.weight` 反量化为 (151936, 896) float32。
- `gguf.quants.quantize/dequantize` 对 F32/F16/Q4_0/Q4_1/Q8_0 往返测试全部通过。

安装方式：

```bash
python3 -m venv tools/python_simulator/.venv
tools/python_simulator/.venv/bin/pip install -r tools/python_simulator/requirements.txt
```

---

## 3. 被校验对象：C++ 前向链路的精确语义

模拟器必须逐条对齐下列**从代码提取的**数值细节（引文为源码位置）：

### 3.1 GGUF 加载（`src/gguf_loader.cc`）

- **张量名映射**（`mapTensorName`）：
  | GGUF 名 | 内部名 |
  |---|---|
  | `token_embd.weight` | `token_embedding` |
  | `output_norm.weight` | `final_norm` |
  | `output.weight` | `lm_head`（**缺失时与 `token_embedding` 绑定**） |
  | `blk.{L}.attn_norm.weight` | `layers.{L}.attention_norm` |
  | `blk.{L}.attn_q/k/v.weight` | `layers.{L}.wq/wk/wv` |
  | `blk.{L}.attn_q/k/v.bias` | `layers.{L}.bq/bk/bv`（可选，Qwen2 有） |
  | `blk.{L}.attn_output.weight` | `layers.{L}.wo` |
  | `blk.{L}.ffn_norm.weight` | `layers.{L}.ffn_norm` |
  | `blk.{L}.ffn_gate/up/down.weight` | `layers.{L}.w_gate/w_up/w_down` |
- **配置键**：优先 `qwen2.*`，回退 `llama.*`：`block_count`、`embedding_length`、
  `feed_forward_length`、`attention.head_count`、`attention.head_count_kv`、
  `context_length`、`rope.freq_base`、`attention.layer_norm_rms_epsilon`。
- **shape 映射**：GGUF 的 2D shape 需要**转置**（GGML 列主序 → 行主序），
  即 `weight [out, in]`；1D 逐元素对应。
- **RoPE 类型**：`general.architecture == "qwen2"` → NeoX 风格，否则 Normal 风格。
- 量化类型支持面：F32(0)/F16(1)/Q4_0(2)/Q4_1(3)/Q8_0(8)。

### 3.2 前向计算（`src/forward.cc`、`src/ops_impl/`）

| 算子 | 精确语义 |
|---|---|
| `embedToken` | 查表 `token_embedding[token_id]` → `[dim]` |
| `rmsNorm` | `mean_sq = Σx²/dim`（除以 dim）；`rms = 1/√(mean_sq + eps)`；`y = x * rms * w` |
| `linear` | `y = W @ x`（weight `[out,in]`），bias 由 `addOptionalBias` 单独加 |
| `rope (Normal)` | 配对 `(i, i+1)`，`freq = 1/theta^(i/head_dim)`，旋转角 `pos*freq` |
| `rope (NeoX)` | 配对 `(i, i+half)`，`freq = 1/theta^(i/half)`，half = head_dim/2 |
| `attention` | 先写 KV cache；`scale = 1/√head_dim`；GQA 映射 `kvHead = head / (n_heads/n_kv_heads)`；对 t=0..pos 算 `score = (q·k_t)*scale`；softmax（先减 max）；`out[head] = Σ_t p_t * v_t` |
| `swiGlu` | `sigmoid(gate) * gate * up`，其中 `sigmoid = 1/(1+exp(-gate))`（即 silu(gate)*up） |
| `FFN` | `down(swiGlu(gate(h), up(h)))` |
| 层残差顺序 | `x → attn_norm → qkv → rope → attn → wo → (+x) → ffn_norm → gate/up → swiglu → down → (+前值)` |
| `computeLogits` | `final_norm` → `lm_head` 线性投影 → `[vocab_size]` |

> 注意 C++ 是 float32 + naive 顺序累加；Python 侧数值对齐策略见 §7。

---

## 4. 模块设计

```
tools/python_simulator/
├── README.md            # 本文档
├── requirements.txt     # 依赖（gguf / numpy / pytest）
├── .venv/               # 虚拟环境（已建，勿提交 git）
├── mllama_sim/
│   ├── __init__.py
│   ├── gguf_model.py    # GGUF 读取：config + 张量加载/反量化 + 名称映射（对齐 §3.1）
│   ├── ops.py           # rmsNorm / linear / rope(normal,neox) / softmax / swiGlu（对齐 §3.2）
│   ├── forward.py       # forward_token()：复现 forward.cc 的层循环，携带 dump 钩子
│   ├── dump.py          # dump 文件读写（写/读 %.9g 文本格式，§5）
│   └── compare.py       # 两目录逐文件比对，输出 diff 报告
├── run_sim.py           # CLI 入口
└── tests/               # pytest 单测（ops 逐算子对照 C++ tests 语义）
```

职责边界：

- `gguf_model.py` 只管"把 GGUF 变成 numpy 权重 + config"，不做任何计算。
- `ops.py` 每个函数是纯函数，便于单测。
- `forward.py` 的层循环刻意与 `forward.cc` 的 `forwardLayer` **逐步同序**，
  中间变量命名一致，方便人工比对源码。
- `dump.py` 与 C++ 侧未来的 dump 实现共用同一文件格式（§5），保证可 diff。

---

## 5. Dump 文件设计（核心交付）

### 5.1 格式：高精度文本（%.9g）

每文件一个张量，头部为 `#` 注释行，其后每行一个数值（`%.9g`，float32 可无损往返）：

```
# name: layers.0.attn_norm_out
# shape: 896
# dtype: float32
# token: 1512          # 输入 token id
# pos: 3               # 序列位置（0-based）
-0.0125341797
1.87523412
...
```

解析规则：`# key: value` 行为元数据；其余行按 C-order 依 `shape` 还原。

### 5.2 目录与命名

```
<out_dir>/
├── meta.txt                     # 模型路径/输入 token 序列/config 摘要
├── step_000/                    # 每个输入 token 一个目录（pos = 000）
│   ├── 00_embedding.txt
│   ├── 01_layer00_attn_norm.txt
│   ├── 02_layer00_q.txt         # rope 前（含 bias 后）
│   ├── 03_layer00_k.txt
│   ├── 04_layer00_v.txt
│   ├── 05_layer00_q_rope.txt    # rope 后
│   ├── 06_layer00_k_rope.txt
│   ├── 07_layer00_attn_scores.txt   # [n_heads, pos+1] softmax 前
│   ├── 08_layer00_attn_probs.txt    # [n_heads, pos+1] softmax 后
│   ├── 09_layer00_attn_out.txt
│   ├── 10_layer00_attn_proj.txt     # wo 之后
│   ├── 11_layer00_resid_attn.txt    # +x 之后
│   ├── 12_layer00_ffn_norm.txt
│   ├── 13_layer00_ffn_gate.txt
│   ├── 14_layer00_ffn_up.txt
│   ├── 15_layer00_ffn_swiglu.txt
│   ├── 16_layer00_ffn_down.txt
│   ├── 17_layer00_out.txt           # 本层最终输出（残差后）
│   ├── 01_layer01_attn_norm.txt     # …逐层同构…
│   ├── ...
│   ├── 90_final_norm.txt
│   └── 99_logits.txt
└── step_001/ ...
```

设计要点：

- **编号前缀**保证字典序 = 计算序，`diff -r` 两目录即可肉眼定位第一个分歧点。
- 每层固定 17 个 dump 点（见上），与 `forwardLayer` 的中间变量一一对应。
- `attn_scores/attn_probs` 形状为 `[n_heads, pos+1]`（每头一行），方便定位是哪个头出问题。
- 文件名同时出现在 C++ 侧 dump 时保持一致（§6）。

---

## 6. 与 C++ 侧对数流程

**现状**：C++ `main.cc` 已有 `--dump-logits <dir>`（每步 logits）与
`--dump-tokens`（生成的 token 序列）。

**建议增量**（C++ 侧，另行实现）：加 `--dump-all <dir>`，在 `forwardLayer` /
`computeLogits` 的同名中间变量处按 §5 格式写同名文件。之后：

```bash
# 1) C++ 侧跑固定 token 序列并全量 dump
./build/mini_llama --model models/qwen2/Qwen2-0.5B-Instruct-Q8_0.gguf \
    --prompt-tokens "1512,8947,11319" --dump-all dumps_cpp/ --dump-tokens tokens.txt

# 2) Python 模拟器跑同一 token 序列
tools/python_simulator/.venv/bin/python tools/python_simulator/run_sim.py \
    --model models/qwen2/Qwen2-0.5B-Instruct-Q8_0.gguf \
    --tokens 1512,8947,11319 --out dumps_py/

# 3) 逐文件比对
tools/python_simulator/.venv/bin/python tools/python_simulator/mllama_sim/compare.py \
    dumps_cpp/ dumps_py/ --rtol 1e-4 --atol 1e-5
```

`compare.py` 输出示例：

```
step_000/00_embedding.txt        max_abs=0.0e+00  PASS
step_000/02_layer00_q.txt        max_abs=2.4e-06  PASS
step_000/07_layer00_attn_scores  max_abs=1.1e-05  PASS
...
step_002/99_logits.txt           max_abs=3.2e-04  WARN (rtol 5.6e-05)
总计: 55 文件, 54 PASS, 1 WARN, 0 FAIL
```

在 C++ 侧 dump 钩子就绪前，可先用 `99_logits.txt` 与现有 `--dump-logits`
产物对数（模拟器可读取该目录格式），打通端到端流程。

---

## 7. 数值对齐策略

1. **默认 f32 模式**：numpy `float32` 计算，尽量复现 C++ naive 顺序
   （如 rmsNorm 的 `Σx²` 顺序求和、attention 点积累加顺序），把 ULP 级误差压到最小。
2. **f64 参考模式**（`--dtype f64`）：全链路 float64，作为 golden reference，
   用于判断 f32 双侧实现是否都在正确值附近。
3. **容差建议**：f32-vs-f32 逐张量 `atol=1e-5, rtol=1e-4`；logits/深层输出可放宽到
   `rtol=1e-3`（误差随深度累积属正常）。FAIL 阈值外的分歧视为实现 bug。
4. 已知误差来源：numpy `@`/`sum` 的 reduction 顺序与 C++ 逐元素累加不同；
   若对数不达标，把对应算子改为显式 Python 标量循环（慢但精确）作为对照模式。

---

## 8. CLI（`run_sim.py`）

```
--model <path.gguf>        必需，GGUF 模型路径
--tokens <id,id,...>       必需，输入 token id 序列
--out <dir>                必需，dump 输出目录
--dtype {f32,f64}          默认 f32
--layers <spec>            可选，只 dump 指定层（如 "0,23"），默认全部
--no-dump-scores           可选，跳过 attn_scores/probs（体积大时）
```

---

## 9. 任务拆解（实现顺序）

| 里程碑 | 内容 | 验收 |
|---|---|---|
| M1 | `gguf_model.py` + `dump.py` | 能加载 Qwen2 gguf，config/张量形状与 C++ 打印一致 |
| M2 | `ops.py` + `tests/` | 逐算子单测过（含 Q8_0 权重 matmul 对照手算） |
| M3 | `forward.py` + `run_sim.py` | 端到端出 dump；logits 与 C++ `--dump-logits` 对数 PASS |
| M4 | `compare.py` + C++ `--dump-all` 钩子 | 全层 dump 逐文件 PASS，容差内 |

---

## 10. 变更记录

- 2026-12-09 v1：依赖调研定稿（gguf 0.19.0 + numpy，否决 torch/transformers）；
  venv 已建并实测读取 Qwen2-0.5B GGUF；dump 格式定为 %.9g 文本。
