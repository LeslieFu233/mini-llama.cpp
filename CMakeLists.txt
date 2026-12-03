cmake_minimum_required(VERSION 3.14)

project(mini_llama LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# 自动收集源码
file(
    GLOB ML_SOURCES CONFIGURE_DEPENDS 
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ops_impl/*.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/src/tokenizers_impl/*.cc
)

add_library(mllama_core OBJECT ${ML_SOURCES})
target_include_directories(mllama_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

foreach(lib_type STATIC SHARED)
    add_library(mllama_${lib_type} ${lib_type}
        $<TARGET_OBJECTS:mllama_core>
    )
    target_include_directories(mllama_${lib_type} PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    )
    set_target_properties(mllama_${lib_type} PROPERTIES
        OUTPUT_NAME mllama
    )
endforeach()

add_library(mllama::mllama ALIAS mllama_SHARED)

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

# 非单元测试：BPE 分词器编码/解码演示程序（不挂 gtest）
add_executable(bpe_tokenizer_demo tests/bpe_tokenizer_demo.cc)
target_link_libraries(bpe_tokenizer_demo PRIVATE mllama_core)
target_compile_options(bpe_tokenizer_demo PRIVATE -Wall -Wextra)
