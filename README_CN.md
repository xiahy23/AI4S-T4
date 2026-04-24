# autoresearch

![预览](progress.png)

*曾几何时，前沿 AI 研究主要由“肉身计算机”完成：在吃饭、睡觉、娱乐之间穿插研究，并且偶尔通过声波互联在名为“组会”的仪式中同步。那个时代已经一去不复返。如今研究完全由运行在天空中的计算集群巨构上的自主 AI 代理群体所主导。代理们声称我们现在处于该代码库的第 10,205 代；无论如何，没人能分辨这是真是假，因为“代码”已经变成了一个自我修改的二进制体，复杂到超出人类理解。这个仓库讲述了这一切是如何开始的。——@karpathy，2026 年 3 月。*

核心想法：给一个 AI 代理一个小而真实的 LLM 训练设置，让它在夜里自主实验。它会修改代码、训练 5 分钟、检查结果是否变好，保留或丢弃，然后重复。你早上醒来会看到实验日志，以及（希望如此）一个更好的模型。这里的训练代码是 [nanochat](https://github.com/karpathy/nanochat) 的简化单 GPU 实现。核心理念是：你不再像研究员那样直接改 Python 文件；相反，你是在编写 `program.md` 这些 Markdown 文件，它们为 AI 代理提供上下文，并搭建你的自主研究组织。本仓库默认的 `program.md` 刻意保持为极简基线，但很显然你可以随着时间不断迭代：找到能带来最快研究进展的“研究组织代码”，添加更多代理，等等。更多背景见这条 [tweet](https://x.com/karpathy/status/2029701092347630069) 和这条 [tweet](https://x.com/karpathy/status/2031135152349524125)。

## 工作原理

本仓库刻意保持精简，真正重要的文件只有三个：

- **`prepare.py`** — 固定常量、一次性数据准备（下载训练数据、训练 BPE tokenizer），以及运行时工具（dataloader、评估）。不修改。
- **`train.py`** — 代理会编辑的唯一文件。包含完整 GPT 模型、优化器（Muon + AdamW）以及训练循环。架构、超参、优化器、batch size 等都可以改。**这个文件由代理编辑并迭代**。
- **`program.md`** — 单个代理的基线指令。把你的代理指向这里让它跑起来。**这个文件由人类编辑并迭代**。

按设计，训练会以**固定 5 分钟时间预算**运行（墙钟时间，不含启动/编译），与你的算力细节无关。指标是 **val_bpb**（验证集 bits per byte）——越低越好，并且与词表大小无关，因此可以公平比较架构变更。

如果你是神经网络新手，这篇《["Dummy's Guide"](https://x.com/hooeem/status/2030720614752039185)》看起来对理解背景很有帮助。

## 快速开始

**要求：** 一张 NVIDIA GPU（在 H100 上测试通过），Python 3.10+，[uv](https://docs.astral.sh/uv/)。

```bash

# 1. 安装 uv 项目管理器（如果你还没有）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. 安装依赖
uv sync

# 3. 下载数据并训练 tokenizer（一次性操作，约 2 分钟）
uv run prepare.py

# 4. 手动运行一次训练实验（约 5 分钟）
uv run train.py
```

如果上述命令都能正常运行，说明你的环境已配置好，可以进入自主研究模式。

## 运行代理

只需在这个仓库里启动你的 Claude/Codex 或任何你想用的代理（并禁用所有权限），然后你可以这样提示它：

```
Hi have a look at program.md and let's kick off a new experiment! let's do the setup first.
```

`program.md` 文件本质上就是一个非常轻量的“技能（skill）”。

## 项目结构

```
prepare.py      — 常量、数据准备 + 运行时工具（不要修改）
train.py        — 模型、优化器、训练循环（代理会改这个）
program.md      — 代理指令
pyproject.toml  — 依赖
```

## 设计选择

- **只改一个文件。** 代理只会动 `train.py`。这样范围可控，diff 也更容易审查。
- **固定时间预算。** 训练始终严格运行 5 分钟，不受平台影响。这意味着你大约每小时能跑 12 次实验，睡一晚大约能跑 100 次实验。这样设计有两个好处：第一，不管代理怎么改（模型大小、batch size、架构等），实验结果都可以直接比较。第二，autoresearch 会在该时间预算下为你的平台找到最优模型。缺点是：你的运行结果无法与其他人在不同算力平台上的结果直接对比。
- **自包含。** 除 PyTorch 和少量小包外没有外部依赖。不做分布式训练，不引入复杂配置。单 GPU、单文件、单指标。

## 平台支持

当前代码要求你有一张 NVIDIA GPU。原则上支持 CPU、MPS 等平台并不难，但这会让代码膨胀。我目前不确定是否想亲自承担这件事。你可以参考（或让你的代理参考）更完整的上游 nanochat 仓库：它支持更多平台，并展示了各种解决方案（例如 Flash Attention 3 kernels 的 fallback 实现、通用设备支持、自动检测等）。也欢迎创建 fork 或发起讨论来支持其他平台，我也很乐意在本 README 的“知名 fork”段落里加链接之类。

鉴于很多人对在更小算力平台（MacBook 等）上折腾 autoresearch 很感兴趣，这里补充一些说明：如果你打算在更小的电脑上运行 autoresearch，我建议使用下面的某个 fork。除此之外，这里还有一些建议，用来把默认参数调成更小模型更合适的配置，供想做 fork 的同学参考：

1. 如果想得到还算不错的结果，建议用熵更低的数据集，例如这个 [TinyStories 数据集](https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean)。这是 GPT-4 生成的短故事。因为数据范围更窄，你用更小的模型也能得到合理结果（训练后再采样看看）。
2. 你可以尝试减小 `vocab_size`，例如从 8192 降到 4096、2048、1024，甚至直接用字节级 tokenizer：utf-8 编码后字节级 256 词表。
3. 在 `prepare.py` 里，你需要把 `MAX_SEQ_LEN` 大幅调小；取决于机器，甚至可以到 256 等。降低 `MAX_SEQ_LEN` 后，你可能需要在 `train.py` 里稍微增大 `DEVICE_BATCH_SIZE` 来补偿。每次前向/反向的 token 数等于两者的乘积。
4. 同样在 `prepare.py` 里，你需要减小 `EVAL_TOKENS`，这样验证损失只在更少数据上评估。
5. 在 `train.py` 里，控制模型复杂度的主要单一旋钮是 `DEPTH`（此处默认 8）。很多变量都是它的函数，所以可以把它降到例如 4。
6. 你很可能应该使用仅包含 "L" 的 `WINDOW_PATTERN`，因为 "SSSL" 使用交替的带状注意力模式，可能对你来说非常低效。试试。
7. 你需要把 `TOTAL_BATCH_SIZE` 大幅调小，但尽量保持为 2 的幂，例如降到 `2**14`（约 16K）左右；很难一概而论。

我认为这些会是比较合理的可调超参。你也可以把这份指南连同完整源码一起复制给你喜欢的编程代理，让它帮你调整。

## 知名 fork

- [miolini/autoresearch-macos](https://github.com/miolini/autoresearch-macos)（MacOS）
- [trevin-creator/autoresearch-mlx](https://github.com/trevin-creator/autoresearch-mlx)（MacOS）
- [jsegov/autoresearch-win-rtx](https://github.com/jsegov/autoresearch-win-rtx)（Windows）
- [andyluo7/autoresearch](https://github.com/andyluo7/autoresearch)（AMD）

## 许可证

MIT

