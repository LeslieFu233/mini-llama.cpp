Changelog
========

本文档记录了mini-llama.cpp开发过程，周期为日

2026-12-24
----------
**Done**
- 回顾多头注意力的计算过程，设计block切分规则，按照 [q_head, seq_len / n_kv_splits_size] 维度将注意力按照上下文长度进行切分计算，以适应上下文长的场景，分块计算qk局部最大值，局部和和局部注意力值并缓存，最后通过 online-softmax 规约注意力向量（借鉴了split-kv）
- 实现注意力计算的 cuda 内核，补全各算子的host端调用函数和参数校验
- 设计cuda运行上下文CudaForwardState，管理kv cache，中间变量存储，rope三角函数表；设计 RAII 风格的 CudaStageScope类，记录作用域首尾的cudaEvent便于后续做host端和device端的耗时统计


2026-12-22
----------
**Done**
- 回顾 rope 旋转向量方法，实现 llama 与 qwen 风格的 rope kernel
- 整理 cuda 相关共用函数，避免重复调用，将cuda库函数封装到"cuda"命名空间（命名空间包裹在CUDA编译选项内，未开启编译选项无法编译），仅在该命名空间引入cuda_runtime_api，避免与cuda库函数的重名问题
- 实现 CudaKvCache 类

2026-12-21
----------
**Done**
- 编写Q8_0权重矩阵乘法内核
- 学习 Grid-stride loop 模型，理解其负载均衡思想，让每个线程在循环里以 stride 的方式领取任务，而不是静态地分一段连续区域，保证线程数不够/有余时不会有线程闲着，同时让相邻线程访问相邻数据
- 学习 float4加载和计算，在使用float4类型加载浮点时，可减少指令和地址计算次数
- 学习 wrap的访存合并事务，wrap会统计当前指令需要加载的内存，并按照128B大小进行load，比如如果wrap里每个lane都加载连续的float类型变量，wrap会合并成一次load指令(128B=4B*32)
- 学习 cuda编程中的element-wise和reduce模型，编写sigmoid, rmsnorm, 点积，查表的kernel

2026-12-14
----------
**Done**
- 完善模型上传cuda显存的逻辑，简化上传函数，按照原始Tensor和QuantizedTensor类型进行分流，量化向量根据type类别自行检查边界并进行cuda相关配置
- 抽取工具函数到utils.h,utils.cc中，如cudaNotBuildError异常抛出，张量维度检查等，避免重复编码
- 配置cuda编译环境及clangd环境，调试Q8_0权重矩阵乘法内核

2026-12-10
----------
**Done**
- 引入 cmake cuda 编译选项并通过 target_compile_definitions 传导到cpp宏
- 实现 cuda_runtime 相关逻辑，设计RAII原则的cuda内存封装类（CudaDeviceBuffer），并实现stub风格检查，在宏不支持cuda时抛出异常，实现内存的分配,释放，双向复制（表现为upload和download）方法
- 设计RAII原则的 cuda tensor 封装类（data为CudaDeviceBuffer）

2026-12-09
----------
**Done**
- 完成矩阵乘法的多线程卸载，neon优化，输出中各变量计算独立可并行，只会共享读输入张量和权重张量而不存在冲突写因此可并行
- 理解多轮对话中radix前缀树的作用，匹配历史对话token中的相同前缀部分，并复用相同前缀的kvcache避免重算，如果不匹配该历史，每轮对话需要刷新kvcache而无法复用
- 多线程及neon优化能提升3~4倍左右的token生成速度，release编译可提升速度
- 目前prefill阶段是串行执行decode，理论上说，prefill应是多维输入向量矩阵乘，而非linear，并行度更高计算更快，计划暂不优化，利用cuda提升生成速度后再进行优化

```
./build/mini_llama -p "你好" -n 64 --temperature 0.7 --top-k 40 --bench
GGUF config: vocab=151936 dim=896 layers=24 heads=14 kv_heads=2 head_dim=64 hidden_dim=4864 max_seq_len=32768
GGUF model loaded successfully from models/qwen2/Qwen2-0.5B-Instruct-Q8_0.gguf
你好！有什么我可以帮助你的吗？
benchmark: prefill=8249.03 ms (20 tok, 2.42 tok/s), decode=3282.86 ms (8 tok, 2.44 tok/s)
```

2026-12-08
----------
**Done**
- 回顾bpe_tokenizer方法，抽取公共实现（预分词->特殊token查询->字节映射到可打印字符->bpe合并->查表转tokenid），bpe_tokenizer与gguf_tokenizer共用bpe实现，区别在于读取和解析的文件类型
- 完成gguf vocab, merge, special_token提取，各层模型参数，embed层，final_norm, lm_head层参数校验和提取
- 学习Q8_0量化格式，完成量化和反量化逻辑，实现从gguf文件中导入Q8_0数据
- 记录benchmark：prefill,decode耗时以及两个阶段生成token的速度
- 利用目前已完成的 gguf_load -> tokenizer -> forward -> decode 链路实现了简单的对话程序，计算的逻辑均是单线程，量化数据统一转成f32计算的，加载的是Qwen2-0.5B-Instruct-Q8_0.gguf，速度较慢：
```
./build/mini_llama -p "nihao" -n 64 --temperature 0.7 --top-k 40 --bench
GGUF config: vocab=151936 dim=896 layers=24 heads=14 kv_heads=2 head_dim=64 hidden_dim=4864 max_seq_len=32768
GGUF model loaded successfully from models/qwen2/Qwen2-0.5B-Instruct-Q8_0.gguf
Hai! Bagaimana saya bisa membantu Anda hari ini?（不是乱码，查了下是印尼语）
benchmark: prefill=118540.64 ms (21 tok, 0.18 tok/s), decode=78903.80 ms (14 tok, 0.18 tok/s)
```

- 原有实现将q8_0数据整个转成f32后再进行计算，优化为逐块解量化计算，速度提升2倍左右:
```
Hello! How can I assist you today?
benchmark: prefill=63991.64 ms (21 tok, 0.33 tok/s), decode=27476.97 ms (9 tok, 0.33 tok/s)
```

2026-12-07
----------
**Done**
- 学习gguf格式规范，其主要组成部分为：文件头，元数据，张量信息，对齐填充，张量数据，使用小端存储
- gguf格式中，数据紧密排列，其中字符串的第一位uint64_t代表字符串长度，后接unicode字符串，无'\0'结尾，metadata与tensorinfo分别使用gguftype和ggmltype表征数据类型，用以按数据位数解析数据
- 实现load逻辑并完成数据长度校验，实现inspect_gguf打印gguf文件中的文件头，元数据，张量信息
- 了解常见metadata key名称的实际意义，为编写模型参数适配层做准备

2026-12-03
----------
**Done**
- 实现transformer 单层layer计算中的 attention计算（按q头拼接）-> 加输入残差 -> rmsnorm归一化 -> swiglu激活 -> 加注意力残差
- 理解sampler采样的作用（让输出尽可能多样化，而不是固定输入固定输出），研究并实现温度控制的top-k随机采样算法
- 研究并实现radix树，具有相同公共前缀的孩子挂载在同一节点上，体会插入元素时的节点分裂过程。实现radix树

2026-12-02
----------
**Done**
- 学习KV cache的作用，并理解其设计源于生成式模型无法看到未来token的状态，以及q不缓存的原因，实现kvcache类和相关函数
- 理解GQA分组查询注意力的设计，其中Q注意力头数大于K,V,后两者的token logits数也更少，在保证模型表现的情况下减少了内存占用和计算次数
- 理解prefill(批量处理token，用于初始化kvcache)和decode(处理单个token并更新kvcache)的作用和区别
- 实现transformer 单层layer计算中的 rmsnorm -> qkv投影 -> reshape多头 -> rope 部分

2026-12-01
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