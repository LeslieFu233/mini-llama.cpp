Changelog
========

本文档记录了mini-llama.cpp开发过程，周期为日

2026-11-30
----------
**Done**
- 学习多维数组在内存中的线性平铺，tensor的表示方式及struct定义，提供1-4维tensor的便携接口
- 学习matmul, linear, rmsnorm, softmax, swiglu, rope算子（2种旋转方式）的原理
- 研究分发机制（公开接口->分发函数->实际执行路径）并实现以上算子cpu naive版本的实际执行逻辑
- 实现算子测试代码