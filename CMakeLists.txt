cmake_minimum_required(VERSION 3.14)

project(mini_llama LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(MLLAMA_ENABLE_CUDA "Build the CUDA backend" ON)
# 自动收集源码
file(
    GLOB ML_SOURCES CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ops_impl/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/tokenizers_impl/*.cc
)
# main.cc 含 main()，单独编成可执行文件，避免混进库里和测试的 gtest_main 冲突
list(REMOVE_ITEM ML_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cc)

if(MLLAMA_ENABLE_CUDA)
    cmake_policy(SET CMP0104 NEW)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "87")   # 构建机没 GPU 时改成显式列表，如 80;90
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

add_library(mllama_core OBJECT ${ML_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/utf8proc/utf8proc.c
)

target_include_directories(mllama_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/utf8proc>
)

if(MLLAMA_ENABLE_CUDA)
    target_sources(
        mllama_core PRIVATE 
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/cuda_quant.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/cuda_ops.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/cuda_attention.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/cuda_forward.cu
    )
    target_compile_definitions(mllama_core PUBLIC MLLAMA_WITH_CUDA)
    target_link_libraries(mllama_core PUBLIC CUDA::cudart CUDA::cublas)
    set_target_properties(mllama_core PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
endif()

foreach(lib_type STATIC SHARED)
    add_library(mllama_${lib_type} ${lib_type}
        $<TARGET_OBJECTS:mllama_core>
    )
    set_target_properties(mllama_${lib_type} PROPERTIES
        OUTPUT_NAME mllama
    )
endforeach()

add_library(mllama::mllama ALIAS mllama_SHARED)

# 主可执行文件：GGUF 对话驱动
add_executable(mini_llama src/main.cc)
target_link_libraries(mini_llama PRIVATE mllama_core)
target_compile_options(mini_llama PRIVATE -Wall -Wextra)

# ---- 单元测试（gtest）
enable_testing()
find_package(GTest REQUIRED)
add_executable(tensor_test tests/tensor_test.cc)
target_link_libraries(tensor_test PRIVATE mllama_core GTest::gtest GTest::gtest_main)
target_compile_options(tensor_test PRIVATE -Wall -Wextra)
include(GoogleTest)
gtest_discover_tests(tensor_test)

# 矩阵乘法测试：tests/matmul_test.cc
# （注意：src/ops_impl/matmul_impl.cc 需要先被收集进库，否则链接失败——见 glob）
add_executable(matmul_test tests/matmul_test.cc)
target_link_libraries(matmul_test PRIVATE mllama_core GTest::gtest GTest::gtest_main)
target_compile_options(matmul_test PRIVATE -Wall -Wextra)
gtest_discover_tests(matmul_test)

# 线性层测试：tests/linear_test.cc
add_executable(linear_test tests/linear_test.cc)
target_link_libraries(linear_test PRIVATE mllama_core GTest::gtest GTest::gtest_main)
target_compile_options(linear_test PRIVATE -Wall -Wextra)
gtest_discover_tests(linear_test)

# 归一化算子测试：tests/normalize_test.cc（rmsNorm / softmax）
add_executable(normalize_test tests/normalize_test.cc)
target_link_libraries(normalize_test PRIVATE mllama_core GTest::gtest GTest::gtest_main)
target_compile_options(normalize_test PRIVATE -Wall -Wextra)
gtest_discover_tests(normalize_test)

# 逐元素算子测试：tests/element_wise_test.cc（swiGlu）
add_executable(element_wise_test tests/element_wise_test.cc)
target_link_libraries(element_wise_test PRIVATE mllama_core GTest::gtest GTest::gtest_main)
target_compile_options(element_wise_test PRIVATE -Wall -Wextra)
gtest_discover_tests(element_wise_test)

# 采样器测试：tests/sampler_test.cc
add_executable(sampler_test tests/sampler_test.cc)
target_link_libraries(sampler_test PRIVATE mllama_core GTest::gtest GTest::gtest_main)
target_compile_options(sampler_test PRIVATE -Wall -Wextra)
gtest_discover_tests(sampler_test)

# RadixTree 测试：tests/radix_tree_test.cc
add_executable(radix_tree_test tests/radix_tree_test.cc)
target_link_libraries(radix_tree_test PRIVATE mllama_core GTest::gtest GTest::gtest_main)
target_compile_options(radix_tree_test PRIVATE -Wall -Wextra)
gtest_discover_tests(radix_tree_test)

# 推理前向测试：tests/forward_test.cc
add_executable(forward_test tests/forward_test.cc)
target_link_libraries(forward_test PRIVATE mllama_core GTest::gtest GTest::gtest_main)
target_compile_options(forward_test PRIVATE -Wall -Wextra)
gtest_discover_tests(forward_test)

# Q8_0 量化测试：tests/quant_test.cc
add_executable(quant_test tests/quant_test.cc)
target_link_libraries(quant_test PRIVATE mllama_core GTest::gtest GTest::gtest_main)
target_compile_options(quant_test PRIVATE -Wall -Wextra)
gtest_discover_tests(quant_test)

# CUDA 运行时测试：tests/cuda_runtime_test.cc
# （注意：src/cuda/cuda_runtime.cc 目前不被 src/*.cc glob 收集，需先修复构建接线）
add_executable(cuda_runtime_test tests/cuda_runtime_test.cc)
target_link_libraries(cuda_runtime_test PRIVATE mllama_core GTest::gtest GTest::gtest_main)
target_compile_options(cuda_runtime_test PRIVATE -Wall -Wextra)
gtest_discover_tests(cuda_runtime_test)

# CUDA Q8_0 矩阵乘测试：tests/cuda_quant_test.cc
add_executable(cuda_quant_test tests/cuda_quant_test.cc)
target_link_libraries(cuda_quant_test PRIVATE mllama_core GTest::gtest GTest::gtest_main)
target_compile_options(cuda_quant_test PRIVATE -Wall -Wextra)
gtest_discover_tests(cuda_quant_test)

# CUDA 前向链路测试：tests/cuda_forward_test.cc
add_executable(cuda_forward_test tests/cuda_forward_test.cc)
target_link_libraries(cuda_forward_test PRIVATE mllama_core GTest::gtest GTest::gtest_main)
target_compile_options(cuda_forward_test PRIVATE -Wall -Wextra)
gtest_discover_tests(cuda_forward_test)

# 非单元测试：BPE 分词器编码/解码演示程序（不挂 gtest）
add_executable(bpe_tokenizer_demo tests/bpe_tokenizer_demo.cc)
target_link_libraries(bpe_tokenizer_demo PRIVATE mllama_core)
target_compile_options(bpe_tokenizer_demo PRIVATE -Wall -Wextra)

# 工具：GGUF 权重文件检查
add_executable(inspect_gguf tools/inspect_gguf.cc)
target_link_libraries(inspect_gguf PRIVATE mllama_core)
target_compile_options(inspect_gguf PRIVATE -Wall -Wextra)
