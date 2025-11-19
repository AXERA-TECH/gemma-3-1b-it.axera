# 模型转换

## 大模型编译

```
pulsar2 llm_build --input_path ./gemma-3-1b-it --output_path ./gemma-3-1b-it_axmodel --hidden_state_type bf16 --prefill_len 128 --kv_cache_len 2559 --last_kv_cache_len 128 --last_kv_cache_len 256 --last_kv_cache_len 384 --last_kv_cache_len 512 --last_kv_cache_len 640 --last_kv_cache_len 768 --last_kv_cache_len 896 --last_kv_cache_len 1024  --chip AX650 -c 1 --parallel 1
```

使用上述命令编译大语言模型. 关于 `llm_build` 可以参考 [大模型编译文档](https://pulsar2-docs.readthedocs.io/zh-cn/latest/appendix/build_llm.html).