# 测试说明（Test Specification）

本文档是 `tests/` 目录下全部单元测试的规格说明：**测什么（测试项）** 与 **怎么测（测试方法）**。
文档与 `tests/*_test.cc` 同步维护，新增/修改用例时须更新本文档。

| | |
|---|---|
| 测试框架 | GoogleTest（`libgtest-dev`），驱动方式 `ctest` |
| 语言标准 | C++17 |
| 用例总数 | **227**（11 个测试可执行文件） |
| 被测代码 | `include/mllama/`、`src/`（测试代码不修改被测代码） |

## 1. 被测对象与测试文件映射

| 测试文件 | CMake 目标 | 被测接口 | 被测实现 | 用例数 |
|---|---|---|---|---|
| `tests/tensor_test.cc` | `tensor_test` | `Tensor` 构造/查询/下标/工厂 | `include/mllama/tensor.h`、`src/tensor.cc` | 29 |
| `tests/matmul_test.cc` | `matmul_test` | `matmul`、`matmulDispatch` | `src/ops_impl/matmul_impl.cc` | 18 |
| `tests/linear_test.cc` | `linear_test` | `linear`、`linearDispatch` | `src/ops_impl/linear_impl.cc` | 19 |
| `tests/normalize_test.cc` | `normalize_test` | `rmsNorm`、`softmax` 及各自 Dispatch | `src/ops_impl/normalize_impl.cc` | 20 |
| `tests/element_wise_test.cc` | `element_wise_test` | `swiGlu`、`swiGluDispatch` | `src/ops_impl/element_wise.cc` | 11 |
| `tests/radix_tree_test.cc` | `radix_tree_test` | `RadixTree` insert/longestPrefix/clear | `include/mllama/radix_tree.h`、`src/radix_tree.cc` | 20 |
| `tests/sampler_test.cc` | `sampler_test` | `MllamaSampler`、`sampleGreedy`、`sampleTopK` | `include/mllama/sampler.h`、`src/sampler.cc` | 22 |
| `tests/forward_test.cc` | `forward_test` | `forwardToken`、`forwardBatch` 推理链路 | `include/mllama/forward.h`、`src/forward.cc` | 20 |
| `tests/quant_test.cc` | `quant_test` | Q8_0 量化/反量化、fp16 标度转换 | `include/mllama/quant.h`、`src/quant.cc` | 23 |
| `tests/cuda_runtime_test.cc` | `cuda_runtime_test` | CUDA 运行时封装与 CudaDeviceBuffer | `include/mllama/cuda/cuda_runtime.h`、`src/cuda/cuda_runtime.cc` | 35 |
| `tests/cuda_quant_test.cc` | `cuda_quant_test` | CUDA Q8_0 矩阵乘三入口 | `src/cuda/cuda_quant.cc`、`src/cuda/cuda_quant.cu` | 10 |

## 2. 测试环境与运行方法

依赖：CMake ≥ 3.14、C++17 编译器、googletest（如 `apt install libgtest-dev`）。

```bash
cmake -S . -B build          # 配置
cmake --build build -j       # 构建（含全部测试目标）
ctest --test-dir build --output-on-failure   # 全量执行
```

按套件 / 用例过滤执行（调试常用）：

```bash
ctest --test-dir build -R 'SoftmaxTest' --output-on-failure    # 按套件名
./build/normalize_test --gtest_filter='SoftmaxTest.SumsToOne'  # 按单个用例
./build/element_wise_test --gtest_filter='SwiGluTest.*:SwiGluContractTest.*'  # 多套件
```

> 当前状态（2026-12-08）：全量 **159 项通过**；D4 已修复。历史失败与缺陷映射见 §6。

## 3. 测试方法

| 编号 | 方法 | 说明 |
|---|---|---|
| M1 | 手算期望值 | 小规模输入，人工推导精确期望（刻意选整数或精确二进制小数），逐元素断言 |
| M2 | 独立参考实现对照（oracle） | 测试内另写一份朴素参考实现（经 `at1/at2` 校验路径访问、`double` 精度累加），与被测实现的裸 `data[]`/float 路径互为独立计算；中等规模输入逐元素对照 |
| M3 | 异常契约 | 非法输入（错误维度/形状/下标/越界）断言抛出异常及类型 |
| M4 | 数学性质 / 不变式 | 断言算子的数学性质：缩放不变、平移不变、和为 1、单位阵中性、转置对合等 |
| M5 | 边界与数值稳定性 | 全零、单元素、`k=1`、极大值（exp 溢出场景）、`out > in` 等极端尺寸 |
| M6 | 模式一致性 | `OpsMode` 四种模式（kNaive/kThreaded/kSimd/kThreadedSimd）结果逐位一致；`wrapper ≡ dispatch(默认模式)` |
| M7 | 无副作用 | 调用前后输入张量 `data` 逐位不变（`==` 精确比较） |
| M8 | 形状契约 | 输出 `shape`/`data.size()` 精确断言（如 linear 输出维度跟 `out_feature`） |
| M9 | 随机可复现与必然性契约 | 同种子构造的对象产出序列逐项相等（完全确定）；结果必属合法集合（如 top-k 集合、[0, numel)），与种子无关 |
| M10 | 统计分布检验 | 固定种子 + 大样本 + 超宽分布容差（±13σ 量级）验证分布形态，避免 flaky；跨 stdlib 稳健 |

**浮点容差策略**：

| 场景 | 断言 | 容差 |
|---|---|---|
| 整数结果、0 / 0.5 / 1 等精确二进制小数 | `EXPECT_FLOAT_EQ` | ≈ 4 ulp |
| 手算含 `sqrt`/`exp`（M1） | `EXPECT_NEAR` | 1e-6 |
| oracle 对照、概率和为 1（M2/M4） | `EXPECT_NEAR` | 1e-5（实现 float 累加 vs 参考 double） |
| 渐近性质（如 sigmoid(10)≈1） | `EXPECT_NEAR` | 1e-4 |
| 逐位一致性（模式/输入不变/对合） | `==`（vector 精确） | 0 |
| 统计分布（M10） | `EXPECT_GT/LT` 区间断言 | ±13σ 量级（如 2000 样本取 [700,1300]） |

**辅助设施**（各测试文件内匿名命名空间）：

- `makePatterned(shape)`：生成由位置决定取值（含负数）的确定性测试张量，免随机数、可复现；
- `makeMatrix(m, n, values)`：按行主序填充 2D 张量（`tensor_test`/`matmul_test`/`linear_test`）；
- `referenceXxx(...)`：M2 的 oracle 参考实现；
- `expectNearVector(actual, expected, tol)`：逐元素容差比较并打印下标。

## 4. 测试项明细

方法列中 `M1/M8` 表示该用例同时使用两种方法。

### 4.1 Tensor（tensor_test.cc，29 项）

| # | 用例（Suite.Name） | 测试项 | 方法 | 预期结果 |
|---|---|---|---|---|
| 1 | TensorConstructTest.DefaultTensorIsEmpty | 默认构造为空张量 | M8 | data/shape 为空、dimsNum=0、numel=0 |
| 2 | TensorConstructTest.ShapeConstructorAllocatesFilledTensor | shape+fill 构造 | M1/M8 | shape、行主序 strides、data.size=∏shape、元素=fill |
| 3 | TensorConstructTest.ShapeConstructorDefaultsToZeroFill | fill 缺省为 0 | M1 | 全部元素 0 |
| 4 | TensorConstructTest.ConstructorSupports1DTo4D | 1D~4D 构造 | M1/M8 | dimsNum/totalShapeNum/data.size 正确 |
| 5 | TensorConstructTest.ConstructorThrowsOnDimLessThanOne | 非法维度防御 | M3 | dim<1 抛 `std::runtime_error` |
| 6 | TensorConstructTest.ConstructorThrowsOnElementCountOverflow | 元素数溢出防御 | M3/M5 | 2^22×3 维溢出抛 `std::runtime_error` |
| 7 | TensorQueryTest.DimsNumMatchesShapeSize | dimsNum 语义 | M1 | = shape.size() |
| 8 | TensorQueryTest.TotalShapeNumIsProductOfDims | totalShapeNum 语义 | M1 | = ∏shape = data.size() |
| 9 | TensorFlatIndexTest.FlatIndexComputesRowMajorOrder | 行主序展开公式 | M1 | flat(i,j)=i·shape[1]+j（含 3D/4D） |
| 10 | TensorFlatIndexTest.FlatIndexThrowsOnRankMismatch | 秩校验 | M3 | 索引数≠ndim 抛 `std::runtime_error` |
| 11 | TensorFlatIndexTest.FlatIndexThrowsOnIndexOutOfRange | 越界/负下标 | M3 | 抛 `std::out_of_range` |
| 12 | TensorAtTest.AtReadsAndWritesElements | at 读写、与 at2 一致 | M1 | 写后读回、两接口同值 |
| 13 | TensorAtTest.ConstAtReturnsElementValue | const 版只读访问 | M1 | 返回元素值 |
| 14 | TensorAtTest.AtThrowsOnRankMismatch | at 秩校验 | M3 | `std::runtime_error` |
| 15 | TensorAtTest.AtThrowsOnIndexOutOfRange | at 越界校验 | M3 | `std::out_of_range` |
| 16 | TensorAtFixedRankTest.At1ReadsAndWrites1D | at1 读写 | M1 | 1D 读写回读一致 |
| 17 | TensorAtFixedRankTest.At2MatchesRowMajorOrder | at2 下标公式 | M1 | = d0·shape[1]+d1 |
| 18 | TensorAtFixedRankTest.At3MatchesRowMajorOrder | at3 下标公式 | M1 | = (d0·shape[1]+d1)·shape[2]+d2 |
| 19 | TensorAtFixedRankTest.FixedRankAccessorsThrowOnWrongRank | 定秩接口秩校验 | M3 | 秩不匹配抛 `std::runtime_error` |
| 20 | TensorAtFixedRankTest.At1ToAt3ThrowOnIndexOutOfRange | 定秩接口越界校验 | M3 | 抛 `std::out_of_range` |
| 21 | TensorGetRowPtrTest.GetRowPtrPointsToRowStart | 行指针位置 | M1 | getRowPtr(r)=data+r·行步长 |
| 22 | TensorGetRowPtrTest.GetRowPtrRowSliceMatchesAt2 | 行内偏移与 at2 一致 | M1 | getRowPtr(r)[c]=at2(r,c) |
| 23 | TensorFactoryTest.MakeTensor1DCreatesFilledVector | makeTensor1D | M1/M8 | 形状/填充值正确 |
| 24 | TensorFactoryTest.MakeTensor2DCreatesFilledMatrix | makeTensor2D | M1/M8 | 同上（2D） |
| 25 | TensorFactoryTest.MakeTensor3DCreatesFilledCube | makeTensor3D | M1/M8 | 同上（3D） |
| 26 | TensorFactoryTest.MakeTensor4DCreatesFilledTensor | makeTensor4D | M1/M8 | 同上（4D） |
| 27 | TensorAt4Test.At4MatchesRowMajorOrder | at4 下标公式与可写性 | M1 | = ((d0·s1+d1)·s2+d2)·s3+d3，写后 `data[下标]` 更新 |
| 28 | TensorAt4Test.At4ThrowsOnIndexOutOfRange | at4 全下标校验（含 d3） | M3/M5 | 边界正例不抛；越界抛 `std::out_of_range` |
| 29 | TensorAt4Test.ConstAt4ReturnsElementValue | const 版返回元素值 | M1 | 返回正确元素（曾缺 return） |

### 4.2 matmul（matmul_test.cc，18 项）

语义契约：`c = a × b`，`a[m,k]`、`b[k,n]`、`c[m,n]`，行主序。

| # | 用例 | 测试项 | 方法 | 预期结果 |
|---|---|---|---|---|
| 1 | MatmulTest.Multiplies2x2By2x2 | 2×2 手算 | M1 | [[19,22],[43,50]] |
| 2 | MatmulTest.MultipliesRectangular2x3By3x2 | 非方阵手算 | M1 | [[58,64],[139,154]] |
| 3 | MatmulTest.Multiplies1x1Scalars | 1×1 退化 | M1/M5 | 6.0 |
| 4 | MatmulTest.MultipliesRowVectorByMatrix | 行向量×矩阵 | M1 | [58,64] |
| 5 | MatmulTest.MultipliesMatrixByColumnVector | 矩阵×列向量 | M1 | [13,31] |
| 6 | MatmulTest.InnerDimOneIsOuterProduct | k=1 外积 | M1/M5 | [[3,4],[6,8]] |
| 7 | MatmulTest.IdentityMatrixIsNeutral | 单位阵中性 | M4 | I·A=A、A·I=A（逐位） |
| 8 | MatmulTest.ZerosMatrixProductIsZero | 零矩阵吸收 | M4/M5 | 全零 |
| 9 | MatmulTest.HandlesNegativeAndFractionalValues | 负数/小数 | M1 | [[-5,-5],[3,1]] |
| 10 | MatmulTest.ResultShapeIsMByN | 输出形状 | M8 | c.shape={m,n} |
| 11 | MatmulContractTest.MatmulDoesNotModifyInputs | 无副作用 | M7 | 输入逐位不变 |
| 12 | MatmulContractTest.ThrowsOnNon2dOperands | 非 2D 输入 | M3 | `std::runtime_error` |
| 13 | MatmulContractTest.ThrowsOnInnerDimMismatch | 内维不匹配 | M3 | `std::runtime_error` |
| 14 | MatmulOracleTest.MatchesReferenceOnPatternedMatrices | oracle 对照 8×6·6×9 | M2 | 逐元素 1e-5 |
| 15 | MatmulOracleTest.MatchesReferenceOnTallAndWide | 长内积对照 3×32·32×2 | M2/M5 | 逐元素 1e-5 |
| 16 | OpsModeTest.MatmulMatchesDispatchWithDefaultMode | wrapper 一致性 | M6 | matmul ≡ dispatch(默认) 逐位 |
| 17 | OpsModeTest.AllModesProduceSameResult | 四模式一致 | M6 | 各模式结果逐位相同 |
| 18 | OpsModeTest.DispatchPerformsSameValidation | dispatch 校验完整 | M3 | 非法输入同样抛异常 |

### 4.3 linear（linear_test.cc，19 项）

语义契约：`c = x × wᵀ`，`x[in]` 或 `[1,in]`，`w[out,in]`，输出 `[out]` 或 `[1,out]`。

| # | 用例 | 测试项 | 方法 | 预期结果 |
|---|---|---|---|---|
| 1 | LinearValueTest.Linear1DComputesDotProducts | 1D 点积 | M1 | [1,2]（选择权重） |
| 2 | LinearValueTest.Linear2DComputesDotProducts | 2D 点积 | M1 | [[1,2]] |
| 3 | LinearValueTest.HandlesNegativeAndFractionalValues | 负数/小数 | M1 | [5, 2.5] |
| 4 | LinearValueTest.ZeroWeightGivesZeroOutput | 零权重 | M4/M5 | 全零 |
| 5 | LinearValueTest.ZeroInputGivesZeroOutput | 零输入 | M4/M5 | 全零 |
| 6 | LinearOracleTest.MatchesReferenceOn1DInput | oracle 对照（1D，in=16） | M2 | 逐元素 1e-3 |
| 7 | LinearOracleTest.MatchesReferenceOn2DInput | oracle 对照（2D，k=32） | M2/M5 | 逐元素 1e-3 |
| 8 | LinearShapeTest.Linear1DOutputShapeIsOutFeature | 1D 输出形状 | M8 | {out_feature} |
| 9 | LinearShapeTest.Linear2DOutputShapeIsOneByOutFeature | 2D 输出形状 | M8 | {1, out_feature} |
| 10 | LinearShapeTest.OutputShapeFollowsOutFeatureNotInFeature | 形状跟 out 非 in | M8 | {1,3}（in=4,out=3） |
| 11 | LinearContractTest.ThrowsOnNon2DWeight | 权重非 2D | M3 | `std::runtime_error` |
| 12 | LinearContractTest.ThrowsOnBadInputRank | 输入秩非法（3D/空） | M3 | `std::runtime_error` |
| 13 | LinearContractTest.ThrowsOnBatchedInput | batch>1 当前拒绝 | M3 | `std::runtime_error`（契约见 §6 注） |
| 14 | LinearContractTest.ThrowsOnInFeatureMismatch | in_feature 不匹配 | M3 | `std::runtime_error` |
| 15 | LinearContractTest.LinearDoesNotModifyInputs | 无副作用 | M7 | 输入逐位不变 |
| 16 | OpsModeTest.DispatchDefaultMatchesNaive | 默认模式=naive 一致 | M6 | 逐位相同 |
| 17 | OpsModeTest.LinearMatchesDispatchWithDefaultMode | wrapper 一致性 | M6 | linear ≡ dispatch(默认) 逐位 |
| 18 | OpsModeTest.AllModesProduceSameResult | 四模式一致 | M6 | 逐位相同 |
| 19 | LinearShapeTest.OutLargerThanInStillHasCorrectShape | out>in 形状（曾有越界写风险） | M5/M8 | {1,4}（in=3,out=4） |

### 4.4 rmsNorm / softmax（normalize_test.cc，20 项）

语义契约：
`rmsNorm: y_i = x_i·w_i / √(mean(x²)+eps)`（x、w 为同形 1D）；
`softmax: y_i = exp(x_i−max)/Σexp(x_j−max)`（x 为 1D）。

| # | 用例 | 测试项 | 方法 | 预期结果 |
|---|---|---|---|---|
| 1 | RmsNormTest.ComputesKnownValues | 手算（eps 在根号内） | M1 | x·w/3（mean+eps=9） |
| 2 | RmsNormTest.UnitWeightIsPlainRmsScaling | 单位权重=纯 RMS 缩放 | M1 | x/2.5 |
| 3 | RmsNormTest.IsInvariantToPositiveScaling | 正数缩放不变性 | M4 | rmsNorm(2x)=rmsNorm(x) |
| 4 | RmsNormTest.AllZeroInputGivesZeroNotNan | 全零输入（除零风险） | M5 | 全零（非 NaN） |
| 5 | RmsNormTest.OutputShapeMatchesInput | 输出形状 | M8 | {feature} |
| 6 | RmsNormTest.MatchesReferenceOracle | oracle 对照（k=32） | M2 | 逐元素 1e-5 |
| 7 | RmsNormContractTest.ThrowsOnNon1D | 非 1D 输入 | M3 | `std::runtime_error` |
| 8 | RmsNormContractTest.ThrowsOnShapeMismatch | x/w 形状不一致 | M3 | `std::runtime_error` |
| 9 | RmsNormContractTest.DoesNotModifyInputs | 无副作用 | M7 | 输入逐位不变 |
| 10 | RmsNormModeTest.AllModesProduceSameResult | 四模式一致 | M6 | 逐位相同 |
| 11 | SoftmaxTest.SingleElementIsOne | 单元素退化 | M5 | [1] |
| 12 | SoftmaxTest.EqualElementsAreUniform | 等值均匀性 | M4 | [0.5,0.5] |
| 13 | SoftmaxTest.SumsToOne | 概率和为 1 | M4 | Σy≈1（1e-5） |
| 14 | SoftmaxTest.IsNumericallyStableForLargeValues | 极大值稳定（防 exp 溢出） | M5 | [1000,1000]→[0.5,0.5]；[1000,1001]→[0.268941,0.731059] |
| 15 | SoftmaxTest.IsShiftInvariant | 平移不变性 | M4 | softmax(x)=softmax(x+c) |
| 16 | SoftmaxTest.MatchesReferenceOracle | oracle 对照 | M2 | 逐元素 1e-6 |
| 17 | SoftmaxContractTest.ThrowsOnNon1D | 非 1D 输入（含空张量） | M3 | `std::runtime_error` |
| 18 | SoftmaxContractTest.DoesNotModifyInputs | 无副作用 | M7 | 输入逐位不变 |
| 19 | SoftmaxModeTest.WrapperMatchesDispatchWithDefaultMode | wrapper 一致性 | M6 | softmax ≡ dispatch(默认) 逐位 |
| 20 | SoftmaxModeTest.AllModesProduceSameResult | 四模式一致 | M6 | 逐位相同 |

### 4.5 swiGlu（element_wise_test.cc，11 项）

语义契约（SwiGLU 标准定义）：`y_i = gate_i·σ(gate_i)·up_i`，`σ(x)=1/(1+exp(−x))`。

| # | 用例 | 测试项 | 方法 | 预期结果 |
|---|---|---|---|---|
| 1 | SwiGluTest.ComputesSwishTimesUp | 手算（正/负门控） | M1 | [0.731059, 5.284781, −0.268941] |
| 2 | SwiGluTest.ZeroGateGivesZero | 零门控 | M4/M5 | 全零 |
| 3 | SwiGluTest.LargeGateApproachesGateTimesUp | 渐近性质 σ(10)≈1 | M4/M5 | ≈9.999546（1e-4） |
| 4 | SwiGluTest.NegativeGateMirrorsPositivelyScaled | 负门控对称 σ(−x)=1−σ(x) | M4 | −0.537883 |
| 5 | SwiGluTest.MatchesReferenceOracle | oracle 对照 | M2 | 逐元素 1e-5 |
| 6 | SwiGluTest.WorksElementwiseOn2D | 2D 逐元素语义 | M2/M8 | 同形状、逐元素一致 |
| 7 | SwiGluContractTest.OutputShapeMatchesGate | 输出形状=gate 形状 | M8 | {2,3} |
| 8 | SwiGluContractTest.ThrowsOnShapeMismatch | gate/up 形状不一致 | M3 | `std::runtime_error` |
| 9 | SwiGluContractTest.DoesNotModifyInputs | 无副作用 | M7 | 输入逐位不变 |
| 10 | SwiGluModeTest.WrapperMatchesDispatchWithDefaultMode | wrapper 一致性 | M6 | swiGlu ≡ dispatch(默认) 逐位 |
| 11 | SwiGluModeTest.AllModesProduceSameResult | 四模式一致 | M6 | 逐位相同 |

### 4.6 sampler（sampler_test.cc，22 项）

语义契约：`greedy = argMax`（平手取首个最大）；`top_k==1` 或 `temperature<1e-6` 走 greedy；
否则取 top-k 候选做 `softmax(候选/temperature)` 轮盘采样（须在候选内减最大值防溢出）；
`top_k >` 候选数时钳制；异常（`std::runtime_error`）：空 logits / 非有限 logits /
温度非有限或 <0 / `top_k <= 0`。
（用例头注释的随机原则 R1~R4 分别对应 M9、M9、M10、M5。）

| # | 用例 | 测试项 | 方法 | 预期结果 |
|---|---|---|---|---|
| 1 | SamplerGreedyTest.PicksMaxIndex | greedy 取最大下标 | M1 | [1,5,3] → 1 |
| 2 | SamplerGreedyTest.PicksFirstMaxOnTies | 平手取首个最大（现状契约） | M1 | [5,5,1] → 0 |
| 3 | SamplerGreedyTest.HandlesNegativeLogits | 负 logits | M1 | [-3,-1,-7] → 1 |
| 4 | SamplerGreedyTest.PicksLastElement | 最大在末位 | M1/M5 | [1,2,3] → 2 |
| 5 | SamplerGreedyTest.Flattens2DLogits | 2D 按扁平候选处理（现状契约） | M1 | 扁平最大下标 4 → 4 |
| 6 | SamplerGreedyTest.LegacyFreeFunctionMatchesStatic | legacy 自由函数一致 | M6 | 与静态版同值 |
| 7 | SamplerGreedyTest.ThrowsOnEmptyLogits | 空 logits | M3 | `std::runtime_error` |
| 8 | SamplerGreedyTest.ThrowsOnNonFiniteLogits | NaN / ±inf logits | M3 | `std::runtime_error` |
| 9 | SamplerTopKTest.TopKOneIsGreedy | top_k=1 退化 greedy | M5 | = argMax |
| 10 | SamplerTopKTest.ZeroTemperatureIsGreedy | T=0 退化 greedy | M5 | = argMax |
| 11 | SamplerTopKTest.TinyTemperatureIsGreedy | T<1e-6 退化 greedy | M5 | = argMax |
| 12 | SamplerTopKTest.TopKLargerThanVocabClamps | top_k > 候选数钳制 | M5 | 不崩，结果在候选内 |
| 13 | SamplerTopKTest.ResultWithinRange | 结果范围 [0, numel) | M9 | 32 次全部合法 |
| 14 | SamplerContractTest.ThrowsOnEmptyLogits | 空 logits（sampleTopK） | M3 | `std::runtime_error` |
| 15 | SamplerContractTest.ThrowsOnNonFiniteLogits | 非有限 logits | M3 | `std::runtime_error` |
| 16 | SamplerContractTest.ThrowsOnNegativeTemperature | 负温度 | M3 | `std::runtime_error` |
| 17 | SamplerContractTest.ThrowsOnNonFiniteTemperature | NaN / inf 温度 | M3 | `std::runtime_error` |
| 18 | SamplerContractTest.ThrowsOnNonPositiveTopK | top_k ≤ 0 | M3 | `std::runtime_error` |
| 19 | SamplerRandomTest.SameSeedReproducesSameSequence | 同种子逐项相同 | M9 | 20 次序列两两相等 |
| 20 | SamplerRandomTest.ResultAlwaysWithinTopKSet | 结果必属 top-k 集合 | M9 | 8 种子 × 4 次 ∈ {1,3,4} |
| 21 | SamplerRandomTest.UniformLogitsGiveRoughlyUniformDistribution | 等值 logits 均匀分布 | M10 | 2000 样本 35%~65% |
| 22 | SamplerRandomTest.TopKSamplingSurvivesLargeLogitGap | 大间隔数值稳定（防 exp 溢出） | M5/M9 | 全部返回最大项（当前红，见 §6 D4） |

### 4.7 radix tree（radix_tree_test.cc，20 项）

语义契约：树存不同 token 序列集合；`size()` = 不同序列数（重复插入不计数，含空序列）；
`longestPrefix(q)` = q 在树内的最长前缀长度（**经过非 terminal 节点也算命中**，前缀复用语义）；
`clear()` 后可复用；移动构造把所有权交给目标对象。
结构操作（分裂/合并）为私有，用"同一集合任意插入顺序 → 查询结果一致"的黑盒不变式验证。

| # | 用例 | 测试项 | 方法 | 预期结果 |
|---|---|---|---|---|
| 1 | RadixTreeQueryTest.EmptyTreeHasNoMatch | 空树查询基线 | M1 | empty/size=0/命中 0 |
| 2 | RadixTreeQueryTest.LongestPrefixMatchesWholeSequence | 整序列命中 | M1 | = 序列长度 |
| 3 | RadixTreeQueryTest.LongestPrefixMatchesProperPrefixes | 真前缀命中（非 terminal） | M1 | = 前缀长度 |
| 4 | RadixTreeQueryTest.LongestPrefixStopsAtDivergence | 分叉处停止 | M1 | 精确长度 |
| 5 | RadixTreeQueryTest.LongestPrefixOfLongerQueryReturnsStoredPrefix | 查询长于序列 | M1 | = 存储前缀长度 |
| 6 | RadixTreeQueryTest.LongestPrefixOnEmptyQueryIsZero | 空查询 | M5 | 0 |
| 7 | RadixTreeQueryTest.LongestPrefixAfterSplit | 分裂后查询 | M1 | 三条路径长度正确 |
| 8 | RadixTreeQueryTest.LongestPrefixWithDuplicateTokens | 重复 token 序列 | M1 | 正确长度 |
| 9 | RadixTreeInsertTest.InsertSingleSequence | 插入单序列 | M1 | size=1 |
| 10 | RadixTreeInsertTest.DuplicateInsertCountsOnce | 重复插入去重 | M4 | size=1 |
| 11 | RadixTreeInsertTest.SizeCountsPrefixRelatedSequences | 前缀关系序列都计数 | M4 | size=3 |
| 12 | RadixTreeInsertTest.SizeCountsEmptySequenceOnce | 空序列计一次 | M5 | size 正确 |
| 13 | RadixTreeInsertTest.DivergentTailsSharePrefixNode | 尾部分叉 | M1 | 各命中正确 |
| 14 | RadixTreeInsertTest.SplitOnShorterPrefixInsert | 后插短序列（连续分裂） | M1 | 五组查询正确 |
| 15 | RadixTreeInsertTest.ExtendAfterSplit | 分裂后继续扩展 | M1 | 三组查询正确 |
| 16 | RadixTreeInsertTest.MultipleRootBranches | 多根分支 | M1 | 互不干扰 |
| 17 | RadixTreeInsertTest.InsertOrderDoesNotMatter | 插入顺序不变式 | M4 | 任意顺序查询一致 |
| 18 | RadixTreeContractTest.ClearResetsTree | clear 后复用 | M7 | 全部归零且可再用 |
| 19 | RadixTreeContractTest.MoveTransfersOwnership | 移动语义 | M7 | 目标接管；源清空后可复用 |
| 20 | RadixTreeContractTest.LongestPrefixNeverExceedsInputLength | 结果范围契约 | M8/M9 | ≤ 查询长度 |

### 4.8 forward 推理链路（forward_test.cc，20 项）

测试策略：小配置 + F32 确定性权重构造玩具模型，验证组合结构/确定性/等价性
（数学正确性由各算子测试保证，forward 测它们的组合）。
语义契约：`forwardToken` 返回 `[vocab_size]` 有限 logits；`forwardBatch` 逐 token 顺序处理、
返回**最后一个** token 的 logits、推进 `ctx.pos` 并记录 `token_history`（forwardToken 两者都不做）；
异常：未加载 `std::runtime_error`，token/pos 越界 `std::out_of_range`，batch 空/长度不匹配 `std::runtime_error`。

| # | 用例 | 测试项 | 方法 | 预期结果 |
|---|---|---|---|---|
| 1 | ForwardTokenTest.ProducesVocabLogits | 输出形状与有限性 | M8 | [vocab] 全有限 |
| 2 | ForwardTokenTest.IsDeterministicAcrossFreshContexts | 确定性 | M9 | 逐位一致 |
| 3 | ForwardTokenTest.ThrowsOnUnloadedModel | 未加载模型 | M3 | `std::runtime_error` |
| 4 | ForwardTokenTest.ThrowsOnTokenOutOfRange | token 越界 | M3 | `std::out_of_range` |
| 5 | ForwardTokenTest.ThrowsOnPositionOutOfRange | pos 越界 | M3 | `std::out_of_range` |
| 6 | ForwardTokenTest.DifferentTokensProduceDifferentLogits | token 影响输出 | M4 | 不同 |
| 7 | ForwardTokenTest.PositionChangesOutput | 位置影响输出 | M4 | 不同 |
| 8 | ForwardTokenTest.WritesKvCache | KV cache 写入 | M7 | k/v 非零 |
| 9 | ForwardTokenTest.DoesNotAdvancePosOrHistory | 状态职责（现状契约） | M7 | pos/history 不动 |
| 10 | ForwardBatchTest.MatchesSequentialSingleTokenCalls | 批处理 ≡ 逐 token | M2 | 逐位一致 |
| 11 | ForwardBatchTest.ReturnsLastTokenLogits | 只返回最后 logits（现状） | M1 | 与单步末位一致 |
| 12 | ForwardBatchTest.FromTokensAssignsConsecutivePositions | 连续位置分配 | M1 | pos/history 正确 |
| 13 | ForwardBatchTest.SingleBuildsOneTokenBatch | 单 token batch | M1 | 形状与状态正确 |
| 14 | ForwardBatchTest.ThrowsOnEmptyBatch | 空 batch | M3 | `std::runtime_error` |
| 15 | ForwardBatchTest.ThrowsOnSizeMismatch | tokens/positions 不一致 | M3 | `std::runtime_error` |
| 16 | ForwardModelTest.SupportsGqaModel | GQA（kv_heads<heads） | M5 | 跑通、有限 |
| 17 | ForwardModelTest.ZeroBiasMatchesNoBias | 零偏置 ≡ 无偏置 | M4 | 逐位一致 |
| 18 | ForwardModelTest.ContextsAreIndependent | 上下文互不串扰 | M7 | 与单独跑一致 |
| 19 | ForwardModelTest.LastPositionInCapacityWorks | 容量边界 pos=max-1 | M5 | 跑通 |
| 20 | ForwardModelTest.OutputsStayFiniteAcrossLongSequence | 长序列数值稳定 | M5 | 全有限 |

### 4.9 Q8_0 量化（quant_test.cc，23 项）

语义契约：`q = round(x/d)`，`d = max|x|/127`，反量化 `y = d*q`，块长 32、块不跨行、
尾块补 0 码；逐元素 `|y-x| <= stored_d/2`（量化与反量化共用 fp16 存取后的同一个
stored_d）。重点三轴：转换正确性、尺寸边界、计算精度。

| # | 用例 | 测试项 | 方法 | 预期结果 |
|---|---|---|---|---|
| 1 | QuantHalfTest.HalfRoundTripIsBitExact | fp16 全 65536 位模式往返 | M2 | 逐位还原（NaN 载荷除外） |
| 2 | QuantHalfTest.HalfKnownValues | 已知值锚点 | M1 | 2^-14/2^-24/65504 等精确 |
| 3 | QuantHalfTest.HalfPreservesSpecials | ±0/±inf/NaN | M5 | 保号、NaN 仍为 NaN |
| 4 | QuantHalfTest.FloatToHalfSaturatesToInfinity | 上溢饱和 | M5 | 1e30→inf；65504 不得变 inf |
| 5 | QuantHalfTest.FloatToHalfUnderflowToZero | 下溢归零 | M5 | 1e-9→±0 |
| 6 | QuantRoundTripTest.RoundTripErrorWithinHalfStep | 逐元素误差界 d/2 | M2 | 256 元素全满足 |
| 7 | QuantRoundTripTest.QuantizationHasNoSystematicBias | 无系统性偏置 | M4 | 正数据均值误差≈0 |
| 8 | QuantRoundTripTest.MaxAbsElementMapsToFullScale | 峰值映射满量程 | M1 | ±max→±127 |
| 9 | QuantRoundTripTest.ExactlyRepresentableValuesRoundTripExactly | 精确可表示值无损 | M1 | 逐位还原 |
| 10 | QuantRoundTripTest.NegativeValuesQuantizeSymmetrically | 负值对称性 | M4 | q(-x)=-q(x) |
| 11 | QuantRoundTripTest.ZeroBlockStaysZero | 全零块 | M5 | d=0、码全 0、往返 0 |
| 12 | QuantSizeTest.EmptyTensorRoundTrips | 空张量往返闭合 | M5 | 0 块且反量化回空 |
| 13 | QuantSizeTest.SingleElementUsesOneBlock | 1 元素 | M5 | 1 块 |
| 14 | QuantSizeTest.ExactlyOneBlockOf32 | 整块 32 | M5 | 1 块 |
| 15 | QuantSizeTest.PartialBlocksPadWithZeroCodes | 33 元素尾块填充 | M5 | 2 块、尾 31 位为 0 码 |
| 16 | QuantSizeTest.HundredElementsUseFourBlocks | 100 元素 | M5 | 4 块 |
| 17 | QuantSizeTest.MultiDimRowsNeverShareBlocks | 多维分行（{2,3,33}） | M5 | 12 块、行边界不串 |
| 18 | QuantSizeTest.GetBlockSizeMatchesLayout | 布局参数 | M1 | 33/6/2 |
| 19 | QuantSizeTest.BlockCountMismatchThrows | 块数校验 | M3 | `std::runtime_error` |
| 20 | QuantSizeTest.InvalidShapeThrows | 非法 shape 校验 | M3 | `std::runtime_error` |
| 21 | QuantEdgeTest.TinyValuesZeroScaleProducesZeroCodes | d 下溢为 0 的退化块 | M5 | 码全 0、无 UB |
| 22 | QuantEdgeTest.SubnormalScaleBlockStillWorks | d 为 fp16 非正规数 | M5 | 正常量化且保持 d/2 界 |
| 23 | QuantEdgeTest.HugeValuesFailExplicitlyOrStayBounded | d 超出 fp16 范围 | M5 | 显式报错或误差有界 |

### 4.10 cuda_runtime（cuda_runtime_test.cc，35 项）

**三态测试设计**（同一份用例在三种环境都给出有效断言）：A stub 构建（未定义
`MLLAMA_WITH_CUDA`）验证防御契约——所有运行函数抛 `std::runtime_error`；
B CUDA 构建无驱动——底层错误包装成 `runtime_error` 传播、不崩溃；
C 有 GPU——验证正向语义。无 GPU 时正向用例 `GTEST_SKIP` 并注明原因。
纯函数（cudaFormatDeviceInfo）与不依赖 CUDA 的防御检查（尺寸/null 校验、
默认与移动语义）在任何环境都完整执行。

| # | 用例 | 测试项 | 方法 | 预期结果 |
|---|---|---|---|---|
| 1 | CudaStubTest.RuntimeBuiltFlagMatchesBuildConfiguration | 构建宏与运行时一致 | M1 | 与 MLLAMA_WITH_CUDA 同真值 |
| 2 | CudaStubTest.AllRuntimeFunctionsThrowNotBuilt | stub 全函数防御契约 | M3 | 全部抛 `std::runtime_error` |
| 3 | CudaStubTest.NotBuiltMessageIsActionable | 错误信息可操作 | M1 | 含 "CUDA backend was not built" |
| 4 | CudaDeviceTest.DeviceCountWorksOrPropagatesDriverError | count 或驱动错误传播 | M3 | 不崩溃、信息非空 |
| 5 | CudaDeviceTest.DeviceCountCrashesOnMissingDriver | 无驱动以异常报告 | M3 | 抛异常而非崩溃 |
| 6 | CudaDeviceTest.SetDeviceIdRejectsInvalidIds | 非法设备号 | M3 | -1/越界抛异常 |
| 7 | CudaDeviceTest.GetDeviceInfoFieldsAreSane | 设备信息字段合理性 | M1 | name 非空、memory>0、版本>0 |
| 8 | CudaDeviceTest.GetDeviceInfoRejectsInvalidIds | info 边界校验 | M3 | 负数/越界抛异常 |
| 9 | CudaFormatTest.FormatsKnownFieldsExactly | 格式化精确字符串 | M1 | 逐字符相等 |
| 10 | CudaFormatTest.FormatsZeroInfoWithoutCrash | 零值字段 | M5 | 不崩、格式完整 |
| 11 | CudaFormatTest.FormatsFractionalMemoryWithDefaultPrecision | GiB 换算与精度 | M1 | "8.5"/"12.3457" |
| 12 | CudaMemcpyTest.ZeroByteCopyIsNoop | 0 字节拷贝约定 | M5 | built 时不抛（no-op） |
| 13 | CudaMemcpyTest.RejectsNullPointersForNonEmptyCopy | null 参数校验 | M3 | 消息含 "non-null" |
| 14 | CudaMemcpyTest.HostToDeviceRoundTripPreservesBytes | H2D→D2H 往返 | M2 | 逐位一致 |
| 15 | CudaMemcpyTest.DeviceToDeviceCopyPreservesBytes | D2D 拷贝 | M2 | 逐位一致 |
| 16 | CudaMemcpyTest.HostToHostCopyWorks | H2H 拷贝 | M2 | 逐位一致 |
| 17 | CudaMemcpyTest.MallocZeroReturnsNull | 0 字节分配 | M5 | 返回 nullptr |
| 18 | CudaMemcpyTest.FreeNullptrIsSafe | free(nullptr) | M5 | 不抛 |
| 19 | CudaMemcpyTest.HugeAllocationFailsWithRuntimeError | 超大分配 | M5 | 抛异常不崩 |
| 20 | CudaBufferTest.DefaultBufferIsEmpty | 默认构造状态 | M1 | 全默认值 |
| 21 | CudaBufferTest.ZeroByteConstructionKeepsDeviceId | 零字节构造 | M5 | deviceId 保留 |
| 22 | CudaBufferTest.AllocThrowsInCurrentEnvironment | 分配（分模式） | M3 | stub/无驱动抛；有 GPU 成功 |
| 23 | CudaBufferTest.MoveTransfersOwnership | 移动构造 | M7 | 源归零、目标接管 |
| 24 | CudaBufferTest.MoveAssignmentReleasesTarget | 移动赋值释放目标 | M7 | 无泄漏语义 |
| 25 | CudaBufferTest.SelfMoveIsSafe | 自移动 | M7 | 状态不变 |
| 26 | CudaBufferTest.ResetClearsStateIncludingDeviceId | reset() 全清契约 | M7 | 默认态（红→问题 3） |
| 27 | CudaBufferTest.ResetWithZeroBytesKeepsDeviceId | reset(0,id) 现状 | M5 | deviceId 保留 |
| 28 | CudaBufferTest.UploadDownloadZeroBytesIsNoop | 0 字节无害约定 | M5 | 不抛（红→问题 2） |
| 29 | CudaBufferTest.UploadExceedsBufferThrows | 上传越界 | M3 | "exceeds" 异常 |
| 30 | CudaBufferTest.DownloadExceedsBufferThrows | 下载越界 | M3 | "exceeds" 异常 |
| 31 | CudaBufferTest.DestructorNeverThrows | 析构静默 | M7 | 空/移动后不抛 |
| 32 | CudaBufferTest.RoundTripPreservesBytes | upload→download 往返 | M2 | 逐位一致（GPU） |
| 33 | CudaBufferTest.PartialUploadAndDownloadRespectsBounds | 部分传输与边界 | M5 | 恰等容量合法、越界抛 |
| 34 | CudaBufferTest.ResetReallocatesAcrossSizes | 大小重分配序列 | M5 | 状态正确（GPU） |
| 35 | CudaBufferTest.MovedFromBufferIsReusable | 移动后源可复用 | M7 | 重新分配成功（GPU） |

### 4.11 cuda_quant Q8_0 矩阵乘（cuda_quant_test.cc，10 项）

**三步测试思路**（教学型用例，注释讲"为什么这么测"）：① 先写独立的 CPU 参考实现
（oracle，double 累加、与被测代码零共享）并用 CPU linear 自检它可信；
② GPU 输出 ≈ oracle（容差 1e-4：warp 规约顺序不同，浮点加法不结合）；
③ 契约与错误路径（断言错误信息**内容**以定位错误层次）。无 GPU 时正向用例
GTEST_SKIP 并注明根因；校验类用例在任何环境真实执行。

| # | 用例 | 测试项 | 方法 | 预期结果 |
|---|---|---|---|---|
| 1 | CudaQuantReferenceTest.ReferenceAgreesWithCpuLinear | oracle 自检 | M2 | 与 CPU linear 一致 1e-5 |
| 2 | CudaQuantTest.TinyHandComputedCase | 手算 2×2（含量化损失容差） | M1 | [1.0, 1.75] ±0.02 |
| 3 | CudaQuantTest.GpuMatchesCpuReference | 批量+尾块核心正确性 | M2 | 逐元素 1e-4 |
| 4 | CudaQuantTest.BiasIsAdded | bias 语义（差分断言） | M4 | 差 == bias |
| 5 | CudaQuantTest.OneDAndSingleRowAgree | 1D ≡ [1,in] 入口等价 | M4 | 逐位一致 |
| 6 | CudaQuantTest.DeviceWeightMatchesHostWeight | 显存权重 ≡ 内存权重 | M4 | 逐位一致 |
| 7 | CudaQuantTest.DeviceInputMatchesHostInput | 全 GPU 路径 ≡ host 路径 | M4 | 逐位一致 |
| 8 | CudaQuantContractTest.ThrowsOnBadShapeAndBlockCount | 形状/块数校验 | M3 | 消息含 "dimension mismatch"/"block count mismatch" |
| 9 | CudaQuantContractTest.ThrowsOnNullDeviceWeight | 空指针防御 | M3 | 消息含 "null" |
| 10 | CudaQuantContractTest.StubOrDriverErrorsAreClean | stub/无驱动防御 | M3 | 异常而非崩溃、结果有限 |

## 5. 命名与组织规范

- **测试文件**：`tests/<模块>_test.cc`，与被测实现文件一一对应（`normalize_test.cc` 覆盖 rmsNorm+softmax 两个同文件算子）。
- **测试套件**：`<模块><类别>Test`，类别词固定为：
  `Construct`（构造）/ `Query`（查询）/ `Access`（访问）/ `Factory`（工厂）/
  `Value`（数值）/ `Oracle`（对照）/ `Shape`（形状）/ `Contract`（异常与副作用）/
  `Mode`（分发与模式）/ `Greedy`（贪心语义）/ `TopK`（采样主路径）/ `Random`（随机契约）/
  `Insert`（结构插入）/ `Token`（单步推理）/ `Batch`（批推理）/ `Model`（模型级契约）/
  `Half`（浮点转换）/ `RoundTrip`（量化往返精度）/ `Size`（尺寸布局）/ `Edge`（退化与超范围）/
  `Stub`（防御契约）/ `Device`（设备查询）/ `Format`（格式化）/ `Memcpy`（拷贝语义）/ `Buffer`（RAII 缓冲）/
  `Reference`（参考实现自检）。
- **用例名**：PascalCase，动宾或性质描述（如 `ThrowsOnShapeMismatch`、`IsShiftInvariant`）。
- **同名套件约定**：`OpsModeTest` 在 matmul/linear 两个二进制中各自成立（gtest 套件名在进程内唯一即可）。
- **helper**：`makeXxx`（构造）、`referenceXxx`（oracle）、`expectXxx`（断言），放各文件匿名命名空间，不跨文件共享。
- **白盒依赖**：dispatch 层（`OpsMode`/`*Dispatch`）已移入内部头 `src/ops_impl/ops_impl.h`，
  ops 类测试以相对路径 `#include "../src/ops_impl/ops_impl.h"` 覆盖模式一致性（内部接口变更会在编译期暴露）。

## 6. 当前已知失败与缺陷映射

红用例即缺陷定位（截至本文档编写时）：

| 缺陷 | 现象（红用例） | 位置 | 修法 |
|---|---|---|---|
| D1 `rmsNormDispatch` 签名不匹配（声明 3 参 / 定义 4 参） | 全部目标链接失败 `undefined reference` | `include/mllama/ops.h:27`、`src/ops_impl/normalize_impl.cc:44` | 头文件声明补 `float eps`；`ops.cc` 的 wrapper 调用同步加 `eps` |
| D2 softmax 用 `*std::max(begin,end)` 解引用 end()（UB，读到垃圾最大值） | `SoftmaxTest.IsNumericallyStableForLargeValues`、`SoftmaxTest.IsShiftInvariant`、`SoftmaxModeTest.AllModesProduceSameResult` | `src/ops_impl/normalize_impl.cc:28` | `std::max` → `std::max_element` |
| D3 swiGlu 的 sigmoid 符号反（`exp(x)` 应为 `exp(-x)`） | `SwiGluTest` 全部 5 个值类用例 | `src/ops_impl/element_wise.cc:10` | `std::exp(-gate)` |
| D4 sampleTopK 的 `max_logit` 只在替换分支更新、填充阶段漏记 → exp 溢出 inf/NaN → 退回任意 fallback | `SamplerRandomTest.TopKSamplingSurvivesLargeLogitGap` | `src/sampler.cc:53,65` | 候选确定后取候选最大值作为减 max 基准 |
| D5 量化公式写反：`id = 1/stored_d` 后又做 `q/id`（等于乘 d），应为 `q*id` → 典型数据全部量化成 0 | `QuantRoundTripTest` 值类 5 项、`QuantSizeTest` 往返 3 项、`QuantEdgeTest` 3 项 | `src/quant.cc:131` | 改 `q * id`，并用 `round` 而非向零截断 |
| D6 `quantizeToQ80` 缺 `return blocks;` → UB（`-Wreturn-type` 警告 + UBSan 运行时实锤） | quant 全部用例（返回垃圾/崩溃） | `src/quant.cc:146` | 函数末尾补 `return blocks;` |
| D7 `floatToHalf` 舍入条件错：`(man & 0x6000) == 0x6000` 与舍入余数无关，精确值被多加 1 ULP（65504→inf） | `QuantHalfTest.HalfRoundTripIsBitExact`、`FloatToHalfSaturatesToInfinity` | `src/quant.cc:85` | ✅ 已修复（2026-12-09）：判据改为按 13 位余数 `rem > 0x1000 \|\| (rem == 0x1000 && m&1)` |
| D8 退化标度无防护：d 在 fp16 下溢为 0 时 `q/id` 除零（UB），上溢为 inf 时静默出垃圾；空张量量化/反量化往返不闭合 | `QuantEdgeTest.TinyValues/HugeValues`、`QuantSizeTest.EmptyTensorRoundTrips` | `src/quant.cc:123-135`、`checkedNumel` 空 shape 语义 | 零标度块码置 0；d 超出 fp16 范围显式报错；空 shape 往返闭合 |
| D9 CUDA 构建断链：glob 不收录 `src/cuda/`，`cuda_runtime.cc` 从未编译（`cuda_backend.cu` 被注释），但 `MLLAMA_ENABLE_CUDA` 默认 ON（全库定义 `MLLAMA_WITH_CUDA` 并链 cudart）→ 调用者 `undefined reference` | 全部 cuda 用例（链接失败） | CMakeLists 的 `src/*.cc` glob | glob 加 `src/cuda/*.cc` |
| D10 `upload`/`download` 0 字节不一致：先 `cudaSetDeviceId` 再拷贝，空 buffer 上 0 字节操作也抛异常（`cudaMemcpyBytes` 自身约定 0 字节 no-op） | `CudaBufferTest.UploadDownloadZeroBytesIsNoop` | `src/cuda/cuda_runtime.cc:206-220` | 0 字节直接返回 |
| D11 `reset()`/`deviceId()` 语义不一致：空 buffer 上 `reset()` 提前返回不清 `device_id_`，与 `reset(0,id)` 的保留语义纠缠 | `CudaBufferTest.ResetClearsStateIncludingDeviceId` | `src/cuda/cuda_runtime.cc:183-192` | `reset()` 无条件回到默认态 |
| D12 d 落在 fp16 非正规区间时 scale 向下舍入（步长 5.96e-8 可偏小 ~38%）→ 峰值元素 `x/id > 127` 被钳位 → 误差达 ~40·(d/2) | `QuantEdgeTest.SubnormalScaleBlockStillWorks` | `src/quant.cc` scale 存储处 | scale 向上取整到可表示的 fp16（保证 `max|x| <= 127*stored_d`） |
| D13 host 输入路径把**主机指针**传进 kernel（`x.data.data()`/`y.data.data()`），`x_dev`/`y_dev` 白建；kernel 解引用主机地址 → illegal memory access，且 `y_dev.download` 用未初始化设备缓冲覆盖输出 | `CudaQuantTest` 数值类 6 项（GPU 上必红） | `src/cuda/cuda_quant.cu:196-198` | kernel 参数改传 `x_dev.data()`/`y_dev.data()` |
| D14 Q40/Q41 的 CUDA 实现缺失：`cuda_quant.cu` 只有 Q80 kernel，6 个 Q40/Q41 函数在 CUDA 构建下无定义 | （调用即链接失败；测试刻意不触碰） | `src/cuda/cuda_quant.cc:40-100` | 补 kernel 或 stub 化 |
| D15 `cudaQuantBuilt()` 只有声明没有定义（调用即链接失败） | 测试改用 `cudaRuntimeBuilt()` 规避 | `include/mllama/cuda/cuda_quant.h:7` | 仿 `cudaRuntimeBuilt` 补定义 |

> 状态更新（2026-12-08）：D1（rmsNormDispatch 签名）、D2（softmax `std::max` UB，
> 已改为手写求 max 循环）、D3（swiGlu 符号）、D4（sampleTopK max_logit 溢出）均已修复
> 并回归通过，全量 159 项绿。
>
> 状态更新（2026-12-09）：新发现 D5~D8（Q8_0 量化）。D5/D6 已修复，D7 已修复
> （测试代理修复）；当前剩 D4（截断取整，5 红）与 D8（边界防护，2 红）、
> 及空张量往返（1 红），共 8 红待修。
>
> 状态更新（2026-12-10）：新发现 D9~D11（cuda_runtime）。D9 修复前 cuda_runtime_test
> 链接失败；双配置验证（stub/CUDA）各 2 红 = D10+D11，正向用例待有 GPU 的环境执行。
>
> 状态更新（2026-12-10 晚）：dispatch 层移入内部头后测试以白盒 include 适配
> （模式一致性用例保留，为 threaded/SIMD 实现护航）；D4（截断取整）已修复、
> D9 已由用户修复；新发现 D12。当前 217 项 **212 绿 5 红**（quant 3：EmptyTensor /
> SubnormalScale(D12) / HugeValues(D8)；cuda 2：D10/D11）。
>
> 状态更新（2026-12-21）：新发现 D13~D15（cuda_quant）。D8a 已修复。当前 227 项
> **223 绿 4 红**（SubnormalScale=D12、HugeValues=D8b、ResetClears=D11、
> UploadDownloadZeroBytes=D10）；D13 会在有 GPU 的机器上让 CudaQuantTest 数值类
> 6 项变红（本机无 GPU 按设计 skip），修好 D13 前勿在 GPU 上跑基线。

**代码审查遗留项（无红用例，待设计决策/文档化）**：

- forward：CUDA 分支静默 `return {}`（应 throw "not implemented"）；`forwardToken` 与
  `forwardBatch` 的 pos/历史维护职责不一致；"位置须从 0 递增填充"的前提未校验（空位
  会被当零向量历史参与注意力）；`validateForwardInputs` 不校验 ctx/model 配套性与
  权重尺寸、错误消息一律写 "ForwardToken"；`forwardBatch` 只返回末位 logits、positions
  重复/回退未校验；`forwardLinear` 的 `name` 参数未使用（-Wunused-parameter）。
- radix tree：移动后源对象 `terminal_count_` 残留（size 与实际不符）；`size()` 语义
  （不同序列数）未文档化。

备注：

- D2 属未定义行为，**红的数量可能随构建/内存布局浮动**（垃圾值温和时因 softmax 平移不变性侥幸通过）；以缺陷修复为准，不以红绿计数为准。
- `tests/normalize_test.cc` 顶部有一行 4 参 `rmsNormDispatch` 前置声明（绕过 D1 缺失形参以便测试 eps 语义），D1 修复后可删除。
- `LinearContractTest.ThrowsOnBatchedInput` 锁定"batch>1 拒绝"的现状契约；若后续支持 batch，需同步改写该用例与 `ops.h` 注释（当前注释写 `[batch, in]` 与实现不一致）。

## 7. 新增 / 维护用例指引

1. 确定测试项对应的语义契约（公式或异常约定），优先查本文档 §4 的契约行；
2. 选择测试方法：可手算的用 M1，公式类加 M2 oracle 对照，入口都要有 M3 负例，算子都要有 M7；
3. 容差按 §3 策略表选择，禁止"调大容差让用例通过"；
4. 用例命名按 §5 规范，放入对应套件；helper 放匿名命名空间；
5. 新算子 = 新建 `<模块>_test.cc` + 在根 `CMakeLists.txt` 测试段加目标（`add_executable` + `gtest_discover_tests`）；
6. 同步更新本文档：§1 映射表、§4 明细表、用例总数。
