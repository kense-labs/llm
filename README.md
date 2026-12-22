# llm.k (`kense-labs/llm`) — 纯 K 语言 GPT-2 预训练引擎

零第三方依赖、全中文逐行注释的纯 K 语言 GPT-2 预训练引擎（忠实复现 [`karpathy/llm.c`](https://github.com/karpathy/llm.c) 的 `train_gpt2.c`），配套 **klang KUI 风格滚动高亮交互代码导读网站**。

- **交互式代码漫游网站**：在线访问 [kense-labs.github.io/llm](https://kense-labs.github.io/llm/) 或直接本地双击打开 [docs/index.html](docs/index.html)
- **重新生成网站**：`python3 docs/build_site.py --check`（直接从 `llm.k` 同步行号与中文注释，零漂移）

## 项目结构

| 文件 | 说明 |
| :--- | :--- |
| `llm.k` | 完整 GPT-2 预训练引擎（平坦连续内存布局、全部算子前向与手写解析反向传播、梯度裁剪、选择性 Weight Decay 的 AdamW、Warmup+Cosine LR、采样生成、原子小端二进制 Checkpoint） |
| `main.k` | 命令行工具，支持 `demo-digits`（数字排序与反转双任务）、`train`（字节级文本预训练）、`sample`（加载权重生成） |
| `llm_test.k` | 自动化测试套件：全部 16 个参数张量的中心有限差分数值梯度检验、因果掩码不变性、micro-batch 梯度累积等价性、过拟合收敛与 Checkpoint 逐位往返测试 |
| `docs/index.html` | klang KUI 风格滚动高亮过渡变幻交互导读页面（支持深浅色主题、6 套 KUI 强调色、聚光灯平滑滑移、交互式内存/参数量计算器） |
| `docs/build_site.py` | 从 `llm.k` 自动锚定行号并生成 `docs/index.html` 的构建脚本 |

## 快速开始（本地）

```sh
# 1. 运行数值梯度校验与单元测试
k test -v

# 2. 编译极致优化原生二进制（约 204 KB）
k build -O3 --lto --cpu=native -o build/llmk main.k

# 3. 运行 LoomNano 风格数字排序+反转任务（零外部下载，约 1.5s 达 95% 准确率）
./build/llmk demo-digits --digits 4 --steps 400 --channels 32 --batch 16 --lr 0.008

# 4. 字节级文本预训练（默认内置莎士比亚片段，也可用 --text 传入任意语料）
./build/llmk train --steps 400 --channels 32 --seq 64 --batch 8 --lr 0.01 --save build/demo.bin

# 5. 加载 Checkpoint 自回归生成
./build/llmk sample --ckpt build/demo.bin --prompt "To be, or not " --tokens 90 --temp 0.0
```

## Kaggle Notebook 一键运行

```bash
!curl -fsSL https://raw.githubusercontent.com/kense-labs/klang/main/scripts/install.sh | sh
!export PATH="$HOME/.local/bin:$PATH" && git clone https://github.com/kense-labs/llm.git && cd llm && k test -v && k build -O3 --lto --cpu=native -o build/llmk main.k
!./llm/build/llmk demo-digits --digits 4 --steps 400 --channels 32 --batch 16 --lr 0.008
```
