Changelog
========

本文档记录了mini-llama.cpp开发过程，周期为日

2026-11-30
----------
**Done**
- 学习分词器的作用（文本->token id序列），学习并实现AsciiTokenizer, JsonVocabTokenizer, BpeTokenizer
- 研究并实现gpt2分词器策略，主要路径为: 
  编码->预分词(非打印字符需映射到0x0100~0x0143的可打印拉丁字符)->根据词表的merge rank匹配相邻字符串->按照词表生成编码
  解码->token id根据词表映射->打印字符->uint8_t类型的unicode字节->原始unicode字符
- 现代tokenizer已将词表，merge rank文件合并到tokenizer.json, 因此词表导入按照load(tokenizer_json)实现

2026-11-30
----------
**Done**
- 学习多维数组在内存中的线性平铺，tensor的表示方式及struct定义，提供1-4维tensor的便携接口
- 学习matmul, linear, rmsnorm, softmax, swiglu, rope算子（2种旋转方式）的原理
- 研究分发机制（公开接口->分发函数->实际执行路径）并实现以上算子cpu naive版本的实际执行逻辑
- 实现算子测试代码