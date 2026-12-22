# llm.k

[![Pages](https://github.com/kense-labs/llm/actions/workflows/pages.yml/badge.svg)](https://github.com/kense-labs/llm/actions/workflows/pages.yml)

**[打开交互式源码导读 →](https://kense-labs.github.io/llm/)** · [数学实验室](https://kense-labs.github.io/llm/#math) · [数学基础](https://kense-labs.github.io/llm/#math-basics) · [参数与内存](https://kense-labs.github.io/llm/#explorer) · [训练记录](https://kense-labs.github.io/llm/#benchmarks)

用 [K 语言](https://kense-labs.github.io/klang/README.zh-CN.html) 从头实现 GPT-2。训练和采样只依赖 K 标准库，在 CPU 上即可运行。
实现参考 [llm.c 的 train_gpt2.c](https://github.com/karpathy/llm.c/blob/master/train_gpt2.c)，把前向传播、手写梯度和 AdamW 更新放在同一个 [llm.k](llm.k) 文件中。

## 在浏览器里跑一次 GPT-2

[19 节导读](https://kense-labs.github.io/llm/#walkthrough)按源码顺序组织。点代码行能读到对应的分段说明，点「公式与实验」可用当前样本重算这一节。每条推导都链接回对应源码。

1. 在[训练目标](https://kense-labs.github.io/llm/#math-overview)输入四位数字，切换排序或反转。点答案中的符号可以单独关闭它的监督。
2. 打开[因果注意力](https://kense-labs.github.io/llm/#math-att-fwd)，选一个头和矩阵中的一格，再对照[分数的梯度](https://kense-labs.github.io/llm/#math-att-bwd)。
3. 用[中心差分](https://kense-labs.github.io/llm/#math-model-backward)验证任意参数的导数，沿[反向路径](https://kense-labs.github.io/llm/#math-gradients)查看各层梯度，或按有效标签数[合并微批次](https://kense-labs.github.io/llm/#math-microbatch)。用 [AdamW](https://kense-labs.github.io/llm/#math-adamw) 预测下一步权重，点击「试训一步」核对。
4. 在[逐步生成](https://kense-labs.github.io/llm/#math-generation)中对比正确前缀与模型生成的前缀。到[检查点](https://kense-labs.github.io/llm/#math-checkpoint)下载当前权重，或重新载入同形状的四位数字模型。

网页通过 [lab.k](lab.k) 调用 [llm.k](llm.k)，用 WebAssembly 在本机计算，无需服务端。内置权重来自下面的 400 步训练，也可以从种子 42 随机初始化。单样本试训从零动量重新计步，每轮最多 100 步。更改输入会保留本轮权重，重置会回到所选起点。检查点只含配置和权重。命令行的 `sample` 用于字节模型，四位数字检查点可在网页中恢复。

## 快速开始

安装 K 0.8.3 或更高版本和本地 C 编译器。在仓库根目录运行以下命令。

```sh
k check main.k
k test -v
mkdir -p build
k build -O3 --lto --cpu=native -o build/llmk main.k
```

### 训练数字排序和反转

```sh
./build/llmk demo-digits --digits 4 --steps 400 --channels 32 --batch 16 --lr 0.008
```

`S` 表示升序排列，`R` 表示反转。训练时只计算答案和结束符的损失。下面两行来自固定种子 42 的一次实测。

```text
S3903=0339  (want 0339) OK
R9608=8069  (want 8069) OK
```

### 训练文本并加载权重

```sh
./build/llmk train --steps 400 --channels 32 --seq 64 --batch 8 --lr 0.01 --save build/demo.bin
./build/llmk sample --ckpt build/demo.bin --prompt "To be, or not " --tokens 90 --temp 0.0
```

`train` 默认使用内置英文片段。添加 `--text corpus.txt` 即可训练自己的语料。检查点保存配置和权重，用于推理，未保存优化器动量。使用 `--temp 0` 选择每步打分最高的符号。

在 Kaggle Notebook 中运行时，开启网络，复制[运行示例](https://kense-labs.github.io/llm/#kaggle)中的 **Kaggle Notebook** 命令到一个单元格。

### 本机文本补全

先用上面的 `train` 生成字节模型检查点。运行以下命令即可把模型接到同机 KStack 的文本补全试验场。

```sh
k build serve.k --offline --locked -O2 -o build/serve
./build/serve --ckpt build/demo.bin --model llmk --port 8081
```

在另一个终端调用模型。

```sh
curl -N http://127.0.0.1:8081/v1/completions -H 'Content-Type: application/json' -d '{"model":"llmk","prompt":"To be","max_tokens":32,"stream":true}'
```

服务仅监听本机回环地址，串行处理请求，适用于单机开发。它没有鉴权，请勿将端口发布到外网。KStack 的上游地址使用 `http://127.0.0.1:8081`，服务名与 `--model` 一致，健康检查路径为 `/health`。保留出站限制，仅在隔离环境按需允许回环主机。

每个词元为一个字节。提示词长度为 1 至检查点的上下文长度，`max_tokens` 范围为 1 至 256。默认温度为 0，正温度使用固定种子 42。省略 `stream` 时返回 JSON。流式请求使用 SSE，末尾给出用量和 `[DONE]`。输出中的无效 UTF-8 字节会替换为 U+FFFD。

构建 `build/llmk` 和 `build/serve` 后，运行 `python3 verify_completion.py`。测试重新训练字节模型，比较命令行、普通请求和流式请求的生成结果，检查无效参数、未知模型与端口释放。

## 阅读源码

- [llm.k](llm.k) 包含 16 组权重的布局、各算子的前向与反向传播、优化器、采样和检查点读写。
- [main.k](main.k) 负责生成训练样本、执行训练步和解析命令行参数。
- [llm_test.k](llm_test.k) 校验数值梯度、因果掩码、微批次累积、内存布局和检查点往返。
- [docs/site/loss.csv](docs/site/loss.csv) 记录上述两条训练命令在 K 0.8.5、macOS arm64 上运行的批次损失。不同硬件和编译器可能产生差异。

## 构建导读网站

本地可以直接用支持 WebAssembly 的浏览器打开 [docs/index.html](docs/index.html)。按 `⌘K` 或 `Ctrl K` 搜索数学概念、章节、函数和行号，在导读中按 `J` 或 `K` 前后切换章节。

```sh
python3 docs/build_site.py --check
```

生成器只用 Python 标准库。章节在 [guide.py](docs/guide.py)，[分段讲解](docs/notes.txt)与[数学推导](docs/formulas.txt)按同一顺序分组。每段从指定的行号起，到下一段前结束。构建时校验行首锚点、章节边界、张量字段、站内链接和渲染后的源码。页面脚本在 [docs/site](docs/site)，[docs/lab](docs/lab) 存放可复用的 WebAssembly、数字权重和内容摘要。

### 重建浏览器中的 K 程序

修改 `llm.k` 或 `lab.k` 后应重新编译。当前产物使用 K 0.8.5 和 WASI SDK 25。设置 `WASI_SDK_PATH` 指向本地 SDK 根目录。普通页面编辑可以跳过第一条命令。若要重新训练内置数字模型，给第一条命令添加 `--retrain`。

```sh
python3 docs/build_lab.py
python3 docs/build_site.py --check
mkdir -p build
k build -O3 -o build/lab-native lab.k
node docs/test_lab.cjs build/lab-native
```

测试会逐项对照原生程序和 WebAssembly 的六条数组、生成分数和符号，验证掩码、连续试训、上下文截取、微批次梯度及全部实验的渲染。提交网页修改时一并提交生成的 `docs/index.html`。

推送到 `main` 后，[Pages 工作流](.github/workflows/pages.yml) 会运行 K 测试、核对导读与源码、发布到 GitHub Pages，并比对线上页面与构建产物的 SHA-256。
