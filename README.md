# llm.k

[![Pages](https://github.com/kense-labs/llm/actions/workflows/pages.yml/badge.svg)](https://github.com/kense-labs/llm/actions/workflows/pages.yml)

**[打开交互式源码导读 →](https://kense-labs.github.io/llm/)** · [因果注意力](https://kense-labs.github.io/llm/#step-att-fwd) · [参数与内存](https://kense-labs.github.io/llm/#explorer) · [训练记录](https://kense-labs.github.io/llm/#benchmarks)

用 [K 语言](https://kense-labs.github.io/klang/README.zh-CN.html) 从头实现 GPT-2。训练和采样只依赖 K 标准库，在 CPU 上即可运行。
实现参考 [llm.c 的 train_gpt2.c](https://github.com/karpathy/llm.c/blob/master/train_gpt2.c)，把前向传播、手写梯度和 AdamW 更新放在同一个 [llm.k](llm.k) 文件中。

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

## 阅读源码

- [llm.k](llm.k) 包含 16 组权重的布局、各算子的前向与反向传播、优化器、采样和检查点读写。
- [main.k](main.k) 负责生成训练样本、执行训练步和解析命令行参数。
- [llm_test.k](llm_test.k) 校验数值梯度、因果掩码、微批次累积、内存布局和检查点往返。
- [docs/site/loss.csv](docs/site/loss.csv) 记录上述两条训练命令在 K 0.8.5、macOS arm64 上运行的批次损失。不同硬件和编译器可能产生差异。

## 构建导读网站

本地可以用浏览器直接打开 [docs/index.html](docs/index.html)。按 `⌘K` 或 `Ctrl K` 搜索章节、函数和行号，按 `J` 或 `K` 前后切换章节。

```sh
python3 docs/build_site.py --check
```

生成器只使用 Python 标准库。章节说明与源码锚点在 [docs/guide.py](docs/guide.py)，页面模板、样式、脚本和训练数据在 [docs/site](docs/site)。修改源码或网站后请一并提交重新生成的 `docs/index.html`。

推送到 `main` 后，[Pages 工作流](.github/workflows/pages.yml) 会运行 K 测试、核对导读与源码、发布到 GitHub Pages，并比对线上页面与构建产物的 SHA-256。
