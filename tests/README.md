# 测试说明（Test Specification）

本文档是 `tests/` 目录下全部单元测试的规格说明：**测什么（测试项）** 与 **怎么测（测试方法）**。
文档与 `tests/*_test.cc` 同步维护，新增/修改用例时须更新本文档。

| | |
|---|---|
| 测试框架 | GoogleTest（`libgtest-dev`），驱动方式 `ctest` |
| 语言标准 | C++17 |
| 用例总数 | **94**（5 个测试可执行文件） |
| 被测代码 | `include/mllama/`、`src/`（测试代码不修改被测代码） |

## 1. 被测对象与测试文件映射

| 测试文件 | CMake 目标 | 被测接口 | 被测实现 | 用例数 |
|---|---|---|---|---|
| `tests/tensor_test.cc` | `tensor_test` | `Tensor` 构造/查询/下标/工厂 | `include/mllama/tensor.h`、`src/tensor.cc` | 26 |
| `tests/matmul_test.cc` | `matmul_test` | `matmul`、`matmulDispatch` | `src/ops_impl/matmul_impl.cc` | 18 |
| `tests/linear_test.cc` | `linear_test` | `linear`、`linearDispatch` | `src/ops_impl/linear_impl.cc` | 19 |
| `tests/normalize_test.cc` | `normalize_test` | `rmsNorm`、`softmax` 及各自 Dispatch | `src/ops_impl/normalize_impl.cc` | 20 |
| `tests/element_wise_test.cc` | `element_wise_test` | `swiGlu`、`swiGluDispatch` | `src/ops_impl/element_wise.cc` | 11 |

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

> ⚠ 当前构建阻塞：`rmsNormDispatch` 头文件声明（3 参）与实现（4 参）不一致导致
> `undefined reference`，修复前所有测试目标无法链接（见 §6 缺陷 D1）。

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

**浮点容差策略**：

| 场景 | 断言 | 容差 |
|---|---|---|
| 整数结果、0 / 0.5 / 1 等精确二进制小数 | `EXPECT_FLOAT_EQ` | ≈ 4 ulp |
| 手算含 `sqrt`/`exp`（M1） | `EXPECT_NEAR` | 1e-6 |
| oracle 对照、概率和为 1（M2/M4） | `EXPECT_NEAR` | 1e-5（实现 float 累加 vs 参考 double） |
| 渐近性质（如 sigmoid(10)≈1） | `EXPECT_NEAR` | 1e-4 |
| 逐位一致性（模式/输入不变/对合） | `==`（vector 精确） | 0 |

**辅助设施**（各测试文件内匿名命名空间）：

- `makePatterned(shape)`：生成由位置决定取值（含负数）的确定性测试张量，免随机数、可复现；
- `makeMatrix(m, n, values)`：按行主序填充 2D 张量（`tensor_test`/`matmul_test`/`linear_test`）；
- `referenceXxx(...)`：M2 的 oracle 参考实现；
- `expectNearVector(actual, expected, tol)`：逐元素容差比较并打印下标。

## 4. 测试项明细

方法列中 `M1/M8` 表示该用例同时使用两种方法。

### 4.1 Tensor（tensor_test.cc，26 项）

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

## 5. 命名与组织规范

- **测试文件**：`tests/<模块>_test.cc`，与被测实现文件一一对应（`normalize_test.cc` 覆盖 rmsNorm+softmax 两个同文件算子）。
- **测试套件**：`<模块><类别>Test`，类别词固定为：
  `Construct`（构造）/ `Query`（查询）/ `Access`（访问）/ `Factory`（工厂）/
  `Value`（数值）/ `Oracle`（对照）/ `Shape`（形状）/ `Contract`（异常与副作用）/
  `Mode`（分发与模式）。
- **用例名**：PascalCase，动宾或性质描述（如 `ThrowsOnShapeMismatch`、`IsShiftInvariant`）。
- **同名套件约定**：`OpsModeTest` 在 matmul/linear 两个二进制中各自成立（gtest 套件名在进程内唯一即可）。
- **helper**：`makeXxx`（构造）、`referenceXxx`（oracle）、`expectXxx`（断言），放各文件匿名命名空间，不跨文件共享。

## 6. 当前已知失败与缺陷映射

红用例即缺陷定位（截至本文档编写时）：

| 缺陷 | 现象（红用例） | 位置 | 修法 |
|---|---|---|---|
| D1 `rmsNormDispatch` 签名不匹配（声明 3 参 / 定义 4 参） | 全部目标链接失败 `undefined reference` | `include/mllama/ops.h:27`、`src/ops_impl/normalize_impl.cc:44` | 头文件声明补 `float eps`；`ops.cc` 的 wrapper 调用同步加 `eps` |
| D2 softmax 用 `*std::max(begin,end)` 解引用 end()（UB，读到垃圾最大值） | `SoftmaxTest.IsNumericallyStableForLargeValues`、`SoftmaxTest.IsShiftInvariant`、`SoftmaxModeTest.AllModesProduceSameResult` | `src/ops_impl/normalize_impl.cc:28` | `std::max` → `std::max_element` |
| D3 swiGlu 的 sigmoid 符号反（`exp(x)` 应为 `exp(-x)`） | `SwiGluTest` 全部 5 个值类用例 | `src/ops_impl/element_wise.cc:10` | `std::exp(-gate)` |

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
