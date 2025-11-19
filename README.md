# gemma-3-1b-it.axera

> Google gemma-3-1b-it DEMO on Axera.

- 目前支持 `Python` 语言, `C++` 代码在开发中.
- 预编译模型可以从[百度网盘](https://pan.baidu.com/s/1epjBD-yufNx0ZpltHtoHzg?pwd=n6dm)下载.
- 如需自行编译 `LLM Layer` 模型请参考 [模型转换](/model_convert/README.md).

## 支持平台

- [x] AX650N
- [ ] AX630C

## Git Clone

首先使用如下命令 `clone` 本项目, 然后进入 `python` 文件夹:

```bash
$ git clone git@github.com:AXERA-TECH/gemma-3-1b-it.axera.git
$ cd gemma-3-1b-it.axera/python
```

之后在开发板上下载或安装以下支持库:

- 从 `huggingface` 下载 `gemma-3-1b-it` 模型:

    ```bash
    $ git clone https://huggingface.co/google/gemma-3-1b-it
    ```

- 在开发板上安装配置 `pyaxengine`, [点击跳转下载链接](https://github.com/AXERA-TECH/pyaxengine/releases). 注意板端 `SDK` 最低版本要求:

    - AX650 SDK >= 2.18
    - AX620E SDK >= 3.12
    - 执行 `pip3 install axengine-x.x.x-py3-none-any.whl` 安装

将下载后的预编译模型解压到当前文件夹[🔔可选], 默认文件夹排布如下:

```bash
root@ax650 ~/yongqiang/gemma-3-1b-it.axera/python # tree -L 2 .
.
├── gemma-3-1b-it
│   ├── added_tokens.json
│   ├── config.json
│   ├── generation_config.json
│   ├── model.safetensors
│   ├── README.md
│   ├── special_tokens_map.json
│   ├── tokenizer_config.json
│   ├── tokenizer.json
│   └── tokenizer.model
├── gemma-3-1b-it_axmodel
│   ├── gemma3_text_p128_l0_together.axmodel
│   ├── gemma3_text_p128_l10_together.axmodel
│   ├── gemma3_text_p128_l11_together.axmodel
│   ├── gemma3_text_p128_l12_together.axmodel
│   ├── gemma3_text_p128_l13_together.axmodel
│   ├── gemma3_text_p128_l14_together.axmodel
│   ├── gemma3_text_p128_l15_together.axmodel
│   ├── gemma3_text_p128_l16_together.axmodel
│   ├── gemma3_text_p128_l17_together.axmodel
│   ├── gemma3_text_p128_l18_together.axmodel
│   ├── gemma3_text_p128_l19_together.axmodel
│   ├── gemma3_text_p128_l1_together.axmodel
│   ├── gemma3_text_p128_l20_together.axmodel
│   ├── gemma3_text_p128_l21_together.axmodel
│   ├── gemma3_text_p128_l22_together.axmodel
│   ├── gemma3_text_p128_l23_together.axmodel
│   ├── gemma3_text_p128_l24_together.axmodel
│   ├── gemma3_text_p128_l25_together.axmodel
│   ├── gemma3_text_p128_l2_together.axmodel
│   ├── gemma3_text_p128_l3_together.axmodel
│   ├── gemma3_text_p128_l4_together.axmodel
│   ├── gemma3_text_p128_l5_together.axmodel
│   ├── gemma3_text_p128_l6_together.axmodel
│   ├── gemma3_text_p128_l7_together.axmodel
│   ├── gemma3_text_p128_l8_together.axmodel
│   ├── gemma3_text_p128_l9_together.axmodel
│   ├── gemma3_text_post.axmodel
│   ├── model.embed_tokens.weight.bfloat16.bin
│   ├── model.embed_tokens.weight.float32.bin # 暂时用不到, 从目录中删除
│   └── model.embed_tokens.weight.npy
├── infer_axmodel.py
├── infer_torch.py
├── modeling_gemma2.py
├── modeling_gemma3.py
├── modeling_qwen3.py
└── utils
    ├── infer_func.py
```

## 上板部署

- `AX650N` 的设备已预装 `Ubuntu 22.04`
- 以 `root` 权限登陆 `AX650N` 的板卡设备
- 接入互联网, 确保 `AX650N` 的设备能正常执行 `apt install`, `pip install` 等指令
- 已验证设备: `AX650N DEMO Board`、`爱芯派Pro(AX650N)`

### Python API 运行

#### Requirements

```bash
$ mkdir /opt/site-packages
$ cd python
$ pip3 install -r requirements.txt --prefix=/opt/site-packages
``` 

#### 添加环境变量

将以下两行添加到 `/root/.bashrc`(实际添加的路径需要自行检查)后, 重新连接终端或者执行 `source ~/.bashrc`

```bash
$ export PYTHONPATH=$PYTHONPATH:/opt/site-packages/local/lib/python3.10/dist-packages  
$ export PATH=$PATH:/opt/site-packages/local/bin
``` 

#### 运行

在 `Axera 开发板` 上运行以下命令开启对话功能:

```sh
$ cd gemma-3-1b-it.axera/python # 注意路径
$ python3 infer_axmodel.py -q "请用中文介绍一下自己"
```

```bash
$ python3 infer_axmodel.py -q "请用中文介绍一下自己"
...
Init InferenceSession: 100%|██████████████████████████████████████████████████████████| 26/26 [00:15<00:00,  1.64it/s]
[INFO] Using provider: AxEngineExecutionProvider
[INFO] Model type: 2 (triple core)
[INFO] Compiler version: 5.0-patch1-dirty 93949955-dirty
Model loaded successfully!
slice_indices: [0]
Slice prefill done: 0
answer >> 您好！我是一个大型语言模型，由 Google 训练。

简单来说，我可以帮你做很多事情，比如：

*   **回答你的问题：** 无论你问什么，我都会尽力用我所掌握的知识来回答。
*   **生成文本：** 我可以写诗歌、代码、剧本、音乐作品、电子邮件、信件等等，只要你告诉我需要什么类型的文本。
*   **翻译语言：** 我可以将一种语言翻译成另一种语言。
*   **总结文本：** 我可以帮你快速地阅读一段文字，并提取关键信息。
*   **进行创意写作：** 我们可以一起头脑风暴，一起创作故事、剧本等等。

我还在不断学习和进步，所以我的能力也在不断提升。

我是一个工具，可以帮助你完成各种任务，但请记住，我不能代替人类的思考和判断。

希望我能帮到你！ 你有什么想问的吗？ 😊

```

#### 文本对话·推理耗时统计

模型共有 `26` 层 `layer`, 具体耗时如下:

Model | Time |
---| ---|
Prefill TTFT | 2813.36 ms |
Decoder | 58.117 ms |

- `Prefill` 阶段, 各个子图耗时如下, 单层 `最大` 耗时 `107.578 ms`:

   ```sh
   g1: 4.981 ms
   g2: 6.501 ms
   g3: 8.379 ms
   g4: 10.083 ms
   g5: 11.995 ms
   g6: 13.739 ms
   g7: 15.439 ms
   g8: 17.404 ms
   g9: 19.056 ms
   ```

- `Decoder` 阶段, 每一层的 `llama_layer` 平均耗时 `1.607 ms`.
- `llama_post` 耗时 `16.335 ms`.

模型解码速度为: 1000 / 58.117 ms = 17.2 tokens/s.

## 技术讨论

- Github issues
- QQ 群: 139953715
