# Kurolace Memory Models

> **都在搞 Coding，我必须要照顾一下我们不多的大肥鱼（DeepSeek）、吉木乃（Gemini）等等的日常陪伴党哈哈哈！（注：自 v1.5.0 起已加入个人非商用 + 反 Claude / No-Anthropic 排除条款，详见文末协议说明 😼）**
>
> **彻底摆脱云端向量库依赖，直接转为手机 CPU 本地硬跑**——这是一套专为**陪伴式 AI 长期记忆与历史对话联想**微调的中文端侧轻量模型系列（`22.9 MB` 极速/强化双小粗排 + `98–111.5 MB` INT8 / `194.3 MB` FP16 主力粗排 + `23.2 MB` 迷你精排）。不用买云端服务器、不怕接口挂掉、零显卡纯手机离线十几毫秒跑完，让真正陪你聊天的 AI 拥有一颗“记得住细节、接得住伏笔、还不乱串台”的好脑子。

*English TL;DR: Offline Chinese Bi-Encoder (`22.9 MB` small-v1/v1.1 · `98–111.5 MB` INT8 / `194.3 MB` FP16 base `v1` & **`v1.5 Companion Memory Edition`**) + Tiny Cross-Encoder Reranker (`23.2 MB` INT8) ONNX models fine-tuned for mobile CPU companion AI memory and multi-turn dialogue recall. Prior `v1.0.0`/`v1.1.0` releases remain Apache-2.0; `v1.5.0+` is licensed under **KuroLace Personal Non-Commercial + No Claude License 1.0** (free for personal/research/non-commercial use; commercial licensing available).*

**[English Documentation](README_EN.md)** · **[🆕 GitHub v1.5.0 Releases (V1.5 陪伴增强版)](https://github.com/bxybfy-hash/kurolace-memory-models/releases/tag/v1.5.0)** · **[20,000+ 完整跑分表](benchmarks/results.md)** · **[魔搭 ModelScope（国内免梯直连）](https://modelscope.cn/models/AIluoli/kurolace-embed-base-zh-v1)** · **[HuggingFace](https://huggingface.co/kurolace)** · **[商业授权入口](#六协议商业授权与愿景)**

---

## 🆕 最新发布：`KuroLace V1.5 — Companion Memory Edition` (`v1.5.0`)

**`kurolace-embed-base-zh-v1.5`** 是面向**真实陪伴聊天回忆与上下文追问**的专项强化版本（仍是 `102M` 参数 / `768` 维标准结构，零额外推理层、本地 CPU 离线即插即用）：

| 能力维度（单向量，无窗口无精排同口径） | `V1` 基线 | **`V1.5` 陪伴增强版** | 变化 |
| :--- | :---: | :---: | :---: |
| **真实聊天历史检索 (`chats@5` /147)** | 45 | **52** *(INT8: **53**)* | **`+15.6%`** *(统计显著)* |
| **聊天前 12 召回 (`chats@12` /147)** | 63 | **68** *(INT8: **69**)* | **`+7.9%`** |
| **同句异境上下文召回 (`switch_hit@5` /36)** | 24 | **29** | **`+20.8%`** |
| **严格上下文排序 (`switch_strict@5` /36)** | 21 | **21** | 持平 |
| **多证据联合联想候选覆盖 (`assoc_joint@24` /15)** | 2 | **4** | **`+100%`** |
| **手机分块回放可见 (`75/25` · `50/50` /122)** | 48 · 51 | **51 · 56** | **`+3 · +5`** |
| **历史原话引用 (`quotes@5` /95)** | 93 | **94** | **`+1`** |
| **通用综合检索 (`main@5` /213) / 低字面联想 (`/67`)** | 130 / 34 | 128 / 33 | `-2 / -1` *(如实公开)* |

> **升级与选型提醒（务必阅读）**：
> 1. **升级 V1.5 必须重建本地文档向量索引**：V1.5 对查询端和文档端做了联合微调，旧 V1 向量库不可直接混用。
> 2. **双精度包现已全平台上架**（[GitHub v1.5.0 Releases](https://github.com/bxybfy-hash/kurolace-memory-models/releases/tag/v1.5.0) · [魔搭 ModelScope 国内直连](https://modelscope.cn/models/AIluoli/kurolace-embed-base-zh-v1.5) · [HuggingFace](https://huggingface.co/kurolace/kurolace-embed-base-zh-v1.5)）：
>    - **手机 / 轻量化 CPU 首选**：[`kurolace-embed-base-zh-v1.5-onnx-int8.zip`](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.5.0/kurolace-embed-base-zh-v1.5-onnx-int8.zip)（`96.5 MB` ZIP / `111.5 MB` ONNX INT8，保护前两层输出投影免受激活离群值失真，桌面 4 线程 CPU 实测 **`9.5 ms/句`**，真实聊天 `chats@5 = 53/147`、`cos_min = 0.9424`；注：手机真机耗时视芯片而定，需实机测试）；
>    - **PC / Mac / 旗舰设备零损首选**：[`kurolace-embed-base-zh-v1.5-onnx-fp16.zip`](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.5.0/kurolace-embed-base-zh-v1.5-onnx-fp16.zip)（`179.3 MB` ZIP / `194.3 MB` ONNX FP16，与原 FP32 权重余弦一致度 **`0.999999`**，桌面 4 线程 CPU **`23.8 ms/句`**；PyTorch 完整 `safetensors` 见 HF / 魔搭）。
> 3. **清晰的版本路线**：
>    - **V1（`v1.0.0` / `v1.1.0`）**：稳定基础模型（纯单句百科/通用综合检索依然强，沿用原 Apache-2.0）；
>    - **V1.5（`v1.5.0`，当前最新）**：陪伴聊天历史与上下文回忆专项强化版（个人/非商用免费 + 反 Claude 条款）；
>    - **V2（研发中）**：已完成单向量架构摸底验证，正式转向**查询/文档双侧多向量（事实向量 + 联想向量）与多事件检索架构升级**。

---

## 一、核心战报总览（20,000+ 零泄露样本 · 直面 `Qwen3-Embedding-0.6B` 全精度/量化版）

先亮硬家伙：**所有评测均与训练集严格 0 句重叠，对比组 `Qwen3-Embedding-0.6B` 严格按官方要求在查询侧加上 `Instruct: Given a web search query...` + `padding_side='left'` + `last_token_pool`**。完整 9 模型多维度表与 JSON 原始报告见 **[benchmarks/results.md](benchmarks/results.md)**（或直读机器可读数据：[mega_benchmark_report.json](benchmarks/reports/mega_benchmark_report.json) · [qwen3_fp16_full_report.json](benchmarks/reports/qwen3_fp16_full_report.json)）。

![以小博大：98-194 MB 端侧模型 vs 1.14 GB Qwen3-0.6B 实战对比](benchmarks/assets/bench_vs_qwen3_overview.png)

| 模型 / 方案（体积） | 心理叙事<br>`PsyQA 1500`<br>(T→Story / Adv) | 多轮共情<br>`SoulChat`<br>(`2000`) | 长对话 / 口语<br>`NaturalConv` / `LCCC`<br>(`514` / `1074`) | 词面陷阱<br>`HardTrap`<br>(`981` AUC) | 防串台拦截<br>`FP-Gate 1200`<br>(`TPR@FPR5%`) | 零重叠 8 领域<br>`D6 128×368`<br>(`R@1` / `R@5`) | 复合长段<br>`D7 1500 池`<br>(`R@1` / `R@5`) | 4 线程 CPU<br>单句延迟<br>(`p50`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock `bge-small` (22.9M INT8) | 54.6% / 52.9% | 2.20% | 20.8% / 18.4% | 0.6372 | 8.17% | 59.4% / 80.5% | 56.1% / 69.2% | `3.38 ms` |
| `kurolace-small-v1` (22.9M INT8) | 52.5% / 45.1% | 3.25% | 26.5% / 20.8% | 0.6433 | **27.00%** *(全场#1)* | 53.9% / 79.7% | 49.7% / 64.2% | **`1.99 ms`** |
| **`kurolace-small-v1.1`** (22.9M INT8) | **63.2%** / 58.5% | 2.85% | **27.6% / 22.9%** | 0.6033 | 20.17% | 60.2% / 78.9% | **66.4%** / 75.0% | **`1.85 ms`** |
| Stock `bge-base` (98.1M INT8) | 56.5% / 54.6% | 2.05% | 19.5% / 16.8% | 0.6130 | 14.83% | 72.7% / 91.4% | 59.7% / 71.7% | `9.65 ms` |
| `Qwen3-0.6B` (585.1M ONNX INT8) | *56.8% (500切片)* | *4.40% (500)* | 20.8% / *22.4%(500)* | 0.6134 | 15.33% | 65.6% / 85.2% | *57.8% (480池)* | `66.23 ms` |
| `Qwen3-0.6B` (~1.14G 原精 FP16) | 58.2% / 61.9% | 2.40% | 21.8% / 18.0% | 0.6667 | 12.67% | **78.9%** / 93.8% | 56.9% / 73.1% | *(需 GPU)* |
| **`kurolace-base` (98.0M QAT-8)** | **70.1% / 69.7%** | **3.75%** | **30.0% / 26.2%** | 0.5720 | **25.50%** | 68.8% / **94.5%** | **71.7%** / 78.6% | **`13.77 ms`** |
| **`kurolace-base` (194.3M FP16)** | **71.3% / 72.4%** | **3.80%** | **31.3% / 26.4%** | 0.5925 | 24.17% | **75.0%** / 92.2% | **72.8%** / 81.7% | **`31.93 ms`** |
| **`+ 配套架构` (`3B-Sent` / `User-Iso` / `TinyRR`)** | **74.4% / 85.6% R@5**<br>*(Base+TinyRR)* | **5.45% / 11.2%**<br>*(User-Iso)* | **30.9% / 60.7% R@5**<br>*(Iso+TinyRR)* | **0.7164**<br>*(TinyRR 全场#1)* | **23.33%–27.0%**<br>*(TinyRR+Base)* | **97.7% R@24**<br>*(Kotlin 实测)* | **86.1% / 94.4% R@5**<br>*(3B-Sent · SQ8 85.8%)* | `+34.9 ms`<br>*(Skip 41–48%)* |

> **一句话读懂这张表（详细数据见 [benchmarks/results.md](benchmarks/results.md)）：**
> 1. **小模型干翻 0.6B 大模型（垂直场景优势显著）**：只有 `194 MB`（**1/6 体积**）的 `kurolace-base FP16` 与 `98 MB` `QAT-INT8`（**1/12 体积**），在 **PsyQA 心理咨询（`+13.1%`）**、**SoulChat 共情（`+58%` 相对提升）**、**NaturalConv/LCCC 日常聊天（`+8%~+9.5%`）**、**D5 同误报防串台拦截（`~2×`）** 与 **D7 1,500 条复合长段（`+15.8%`）** 上**全面反超 `1.14 GB` 原精版 `Qwen3-Embedding-0.6B`**；连 `22.9 MB` 的 **`kurolace-small-v1.1`** 在 PsyQA（`63.2%`）和长段记忆（`66.4%`）上都赢过 1.14 GB Qwen3！
> 2. **端侧压缩不崩盘**：`Qwen3-0.6B` 一旦量化成手机侧 `INT8`（585 MB）在 8 领域记忆 D6 上暴跌 `-13.3%`（`78.9% → 65.6%`）；而我们的 **`kurolace-base QAT-INT8 (98 MB)`** 死死咬住 `94.5% R@5`，`SQ8` 再把向量内存砍成 **1/4** 几乎零损失（MAE `0.0006`）。
> 3. **好马配好鞍（配套工程架构决定生死）**：1,500 条“多事实混写+兄弟干扰句”复合长记忆里，整段向量直接被稀释；靠咱们的 **`3B-Sent` 句级 MaxSim** 直接拉到 **`86.1% R@1 / 94.4% R@5`**，加 **`Margin-Gated Skip`** 免算 **`41%–48%`** 精排调用！
>
> **简单来说**：我们的模型以及「粗排 + `3B-Sent` + `TinyRR`」这套组合，在体积与性能开销**远远低于 `Qwen3-Embedding-0.6B` 等通用大模型**（`22.9–194 MB` vs `585 MB–1.14 GB`，CPU 推理快 **2×–33×**）的情况下，依然实现了在陪伴式 AI 核心垂直场景（心理倾诉、多轮共情与闲聊、长段多事实回忆、防串台拦截）的**全面反超**，是手机与本地陪伴式 AI 记忆库的好选择。
>
> **完整测试文件与原始数据 JSON 已在仓库里存有，欢迎直接下载或点击查阅**：[benchmarks/results.md](benchmarks/results.md) · [mega_benchmark_report.json](benchmarks/reports/mega_benchmark_report.json) · [qwen3_fp16_full_report.json](benchmarks/reports/qwen3_fp16_full_report.json)

---

## 二、给小白看的白话导读：这几个模型到底干嘛用？价值在哪？

### 1. 为什么做这件事？

现在的 AI 圈子满世界都在卷写代码、卷 Agent 工作流，但我一直觉得，**真正每天陪在身边说话、倾听日常、记住你喜怒哀乐的陪伴式 AI，同样值得一套顶级的记忆系统**。

很多小伙伴在玩本地陪伴 AI、个人日记助手，或者自己搭记忆库时，最抓狂的往往不是云端大模型笨，而是**记忆检索这一环掉链子**：
- 以前提过一句“老家书桌抽屉里有一块外公留下的旧机械怀表”，半个月后你随口说“突然想起小时候那块上发条会响的老表”，AI 却装作从没听过；
- 三周前聊过的一件烦心事，今天顺着话头接着聊，它接不住上下文；
- 或者更出戏——你只是发了句“晚安”，它却强行翻出一条毫不相干的旧账开始尬聊；
- 而如果为了解决这些问题去接云端向量库、再租一张 GPU 跑精排，门槛又高、还得把私人聊天往外传。

所以我的目标很简单：**把原本需要云端大服务才能做好的「粗排 + 精排」记忆引擎，狠狠压进手机本地的 CPU 里离线跑通！** 摆脱云端向量依赖，不管有没有网、不管你后台接的是大肥鱼、吉木乃、Claude 还是别的任何模型，只要装上这几个小模型，它就能在你的手机上把你的回忆记得又准又稳。

### 2. 三分钟分清：「粗排模型」和「精排模型」各自干啥活？

如果以前没接触过向量模型，可以把 AI 翻找记忆库想象成**找书**或**招人面试**：

- **粗排模型（向量模型：`embed-small` / `embed-base`）=「闪电海选官」**
  - 它会提前把你的每一条记忆、每一段旧聊天，压缩成一张代表“语义意思”的数字卡片（向量）。
  - 当你发来一句新话时，粗排模型花几毫秒就能从几千条旧记忆里，按**意思的接近程度**海选出最像的 15 条候选。
  - **它的本事**：不死磕字面！就算以前写的是“旧机械怀表”，今天问的是“上发条会嘀嗒响的老表”，字面几乎没重合，它也能凭语义捞出来。
  - **它的短板**：因为是“各算各的再比距离”，遇到一条塞了三四件事的长记忆，或者两句字面很像但意思不同的话时，它容易把最准的那条挤到第 3、第 5 名，或者在换话题时硬捞出无关记忆。

- **精排模型（交叉编码器：`reranker-tiny`）=「火眼金睛终审官」**
  - 它不负责大海捞针，只负责把粗排海选出来的 **15 条候选** 拿过来复审。
  - 它会把“你刚才说的话”和“候选记忆”**拼在一起逐字逐句细看**，重新打分：
    1. 把真正戳中你心坎的那条记忆稳稳顶到 **第 1 名**；
    2. 把粗排误捞出来的无关噪音（以及字面像但意思反的 `HardTrap` 陷阱）**直接一脚踢出门外**，防止 AI 乱串台。

> **一句话带走**：**粗排负责快而全地把回忆捞上来，精排负责准而狠地挑第一名并拦住瞎联想**——两兄弟联手，在手机 CPU 上几十毫秒就搞定。

---

## 三、模型全家桶与选型指南（含 **`v1.5.0`** 陪伴增强版 & `v1.1.0` 双师小粗排）

### 1. 模型矩阵与下载直链

| 模型名称 | 版本 / 角色定位 | 体积（ONNX / ZIP） | 4 线程单句耗时 | 下载直链（GitHub Releases / 魔搭 / HuggingFace） |
| :--- | :--- | :---: | :---: | :--- |
| **`kurolace-embed-base-zh-v1.5` (INT8)** | **🆕 v1.5.0 · 陪伴聊天专项强化**（768d，需重建索引） | `111.5 MB INT8`<br>`96.5 MB ZIP` | **`9.5 ms`** *(桌面4T)* | [GitHub v1.5.0 ZIP](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.5.0/kurolace-embed-base-zh-v1.5-onnx-int8.zip) · [魔搭 ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-base-zh-v1.5) · [HuggingFace](https://huggingface.co/kurolace/kurolace-embed-base-zh-v1.5) |
| **`kurolace-embed-base-zh-v1.5` (FP16)** | **🆕 v1.5.0 · 零损陪伴全精版**（`cos=0.999999`） | `194.3 MB FP16`<br>`179.3 MB ZIP` | **`23.8 ms`** *(桌面4T)* | [GitHub v1.5.0 ZIP](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.5.0/kurolace-embed-base-zh-v1.5-onnx-fp16.zip) · [魔搭 ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-base-zh-v1.5) · [HuggingFace](https://huggingface.co/kurolace/kurolace-embed-base-zh-v1.5) |
| **`kurolace-embed-small-zh-v1`** | **v1.0.0 · 极速防误触小粗排**（512d，4 层） | `22.9 MB INT8`<br>`17.1 MB ZIP` | **`1.99 ms`** | [GitHub v1.0.0 ZIP](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.0.0/kurolace-embed-small-zh-v1-onnx-int8.zip) · [魔搭 ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-small-zh-v1) · [HuggingFace](https://huggingface.co/kurolace/kurolace-embed-small-zh-v1) |
| **`kurolace-embed-small-zh-v1.1`** | **v1.1.0 · 双师强化小粗排**（512d，4 层） | `22.9 MB INT8`<br>`17.1 MB ZIP` | **`1.85 ms`** | [GitHub v1.1.0 ZIP](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.1.0/kurolace-embed-small-zh-v1.1-onnx-int8.zip) · [魔搭 ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-small-zh-v1.1) · [HuggingFace](https://huggingface.co/kurolace/kurolace-embed-small-zh-v1.1) |
| **`kurolace-embed-base-zh-v1` (QAT-8)** | **v1.0.0 · 通用手机主力粗排**（768d，12 层） | `98.0 MB QAT-INT8`<br>`83.6 MB ZIP` | **`13.77 ms`** | [GitHub v1.0.0 ZIP](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.0.0/kurolace-embed-base-zh-v1-onnx-int8.zip) · [魔搭 ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-base-zh-v1) · [HuggingFace](https://huggingface.co/kurolace/kurolace-embed-base-zh-v1) |
| **`kurolace-embed-base-zh-v1` (FP16)** | **v1.1.0 · 通用无损全精主力**（PC/GPU/旗舰） | `194.3 MB FP16`<br>`179.2 MB ZIP` | **`31.93 ms`** | [GitHub v1.1.0 ZIP](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.1.0/kurolace-embed-base-zh-v1-onnx-fp16.zip) · [魔搭 ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-base-zh-v1) · [HuggingFace](https://huggingface.co/kurolace/kurolace-embed-base-zh-v1) |
| **`kurolace-reranker-tiny-zh-v1`** | **v1.0.0 · 迷你精排 + 防串台门控**（4 层） | `23.2 MB INT8`<br>`17.3 MB ZIP` | `34.9 ms`（15 记忆句）<br>`171.3 ms`（15 长对话） | [GitHub v1.0.0 ZIP](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.0.0/kurolace-reranker-tiny-zh-v1-onnx-int8.zip) · [魔搭 ModelScope](https://modelscope.cn/models/AIluoli/kurolace-reranker-tiny-zh-v1) · [HuggingFace](https://huggingface.co/kurolace/kurolace-reranker-tiny-zh-v1) |

> **选型防呆提醒**：主打**真实陪伴聊天回忆与上下文追问**优先选最新的 **`base-zh-v1.5 (INT8 / FP16)`**（升级需重建文档索引）；如果偏重**通用静态知识库/暂不想重建旧索引**，继续用 **`base-zh-v1`** 配 **`reranker-tiny`** 即可。各版本 SHA-256 校验码见 [v1.5.0 Releases](https://github.com/bxybfy-hash/kurolace-memory-models/releases/tag/v1.5.0)、[v1.1.0 Releases](https://github.com/bxybfy-hash/kurolace-memory-models/releases/tag/v1.1.0) 与 [v1.0.0 Releases](https://github.com/bxybfy-hash/kurolace-memory-models/releases/tag/v1.0.0)。

### 2. 小粗排 `v1` vs `v1.1` 差异直说：不同领域的“偏科强者”

同为 `22.9 MB` 4 层小模型，`v1.1` 并不简单替代 `v1`——经过 2 万条大样本检验，两兄弟正好是**两条赛道的强者**：

![22.9 MB 双小粗排 v1 vs v1.1 分化与 TinyRR 陷阱破局](benchmarks/assets/bench_small_v1_vs_v11_and_latency.png)

| 对比维度 | **`kurolace-embed-small-zh-v1`** | **`kurolace-embed-small-zh-v1.1` (双师版)** | 选谁？ |
| :--- | :---: | :---: | :--- |
| **核心优势赛道** | **防串台门控 & 多轮情感界限** | **主库大池召回 & 复合长段落抓细节** | 按场景自选 |
| **PsyQA 心理倾诉 (`1,500`)** | `52.47%` | **`63.20%`** (**`+10.73%`**, 反超 1.14G Qwen3!) | **选 `v1.1`** |
| **复合长段记忆 (`D7 1,500 池`)** | `49.72%` | **`66.39%`** (**`+16.67%`**, 反超 1.14G Qwen3!) | **选 `v1.1`** |
| **D3 口语 / 长对话 (`LCCC` / `Nat`)** | `20.76%` / `26.46%` | **`22.91%`** / **`27.63%`** | **选 `v1.1`** |
| **D6 8 领域零重叠 (`128×368`)** | `53.91%` | **`60.16%`** (**`+6.25%`**) | **选 `v1.1`** |
| **D5 跨对话防串台 (`TPR@FPR5%`)** | **`27.00%`** *(全场最高! AUC 0.7337)* | `20.17%` *(AUC 0.6959)* | **选 `v1`** |
| **D2 共情 (`SoulChat`) / 词面陷阱 (`HardTrap`)** | **`3.25%`** / **`0.6433`** | `2.85%` / `0.6033` | **选 `v1`** |
| **4 线程单句延迟 (`p50`)** | `1.99 ms` | **`1.85 ms`** | 均极快 |

---

## 四、给技术大佬看的硬核规格与实验细节

### 1. 系统架构（Stage-1 Bi-Encoder + 3B-Sent / Semantic Breakpoint + Stage-2 Tiny Cross-Encoder）

```mermaid
flowchart LR
    Q["Turn Query"] --> E["Stage-1 Bi-Encoder\nkurolace-embed-base 768d QAT-INT8 / FP16\nZero-Copy floatBuffer + SQ8 Cache"]

    subgraph MEM["Long-Term Memory Store"]
        M1["3B-Sent Natural Sentence Split\nFP16 Packed Spans + Char Offsets"] --> M2["Sentence-Level MaxSim Top-15\nExact Winning Span Extraction"]
    end

    subgraph HIST["Chat History Store"]
        H1["Semantic Breakpoint Chunking\nSplit 20-min window when cos below 0.40"] --> H2["Adaptive User/AI Fusion 0.75 u + 0.25 a\nContinuity-Gated AI Sub-Lane Top-15"]
    end

    E --> M2
    E --> H2
    M2 --> G{"Margin-Gated Skip?\nTop1 ≥ 0.78 and Gap ≥ 0.14"}
    G -- "Yes (0 ms, skips 41-48%)" --> OUT["RRF Fusion and Output"]
    G -- "No" --> RR["Stage-2 Cross-Encoder\nkurolace-reranker-tiny 23.2MB INT8\nLength-Sorted batch=4, 120s Idle Evict"]
    H2 --> RR
    RR --> FP["Calibrated Logit FP Gate\nReject pure-semantic logit below -2.0"]
    FP --> OUT
```

### 2. 配套工程实践的核心收益（完整数据见 [benchmarks/results.md](benchmarks/results.md)）

![3B-Sent + SQ8 + TinyRR 扩容架构消融](benchmarks/assets/bench_pipeline_scaling_p1.png)

1. **`3B-Sent` 句级切分治愈长段落“信息稀释 + 中尾部失忆”**：在 1,500 条混合多事实长记忆 + 120 条“前三句全同”兄弟干扰项压测中，整段向量在 `71.67%`，`3B-Sent` 一举把准确率拉到 **`86.11% R@1 / 94.44% R@5`**（Middle 针从 `70.0% → 82.5%`，End 针从 `72.5% → 88.3%`）。
2. **`SQ8` 压缩省 4 倍内存且几乎零掉点**：在 D1 / D6 / D7 句级全库上，768 维向量从 FP32（3,072B）压成对称 INT8（772B），`1,500` 条复合记忆 R@1 仅差 `0.28%`（`86.11% → 85.83%`），余弦 MAE 仅 `0.0006`。
3. **`Margin-Gated Skip` 白嫖提速**：对粗排置信高且拉出明显断层的查询（`Top1 >= 0.78 & Gap >= 0.14`）直接跳过精排，实测免去 **`41.1%–48.0%`** 的精排计算，准确率只差 ~1% 且仍保持 `92.8%–99.0% R@5`。
4. **对话长短分治实证**：在回复很长的共情对话 `SoulChat 2,000` 里，物理隔离 `0.75×User + 0.25×AI` 把 Recall@1 **相对暴涨 `+45%`**（`3.75% → 5.45%`, `R@5 8.35% → 11.15%`）；而在每句话都很短的 `NaturalConv / LCCC` 里，用 `TinyRR` 精排把上下文线索拉回 **`30.93% R@1 / 60.70% R@5`**。
5. **专属 `12%` 对抗式表情包与口头禅脱敏优化**：针对陪伴闲聊里高频出现的 `😸`、`😿`、`哈哈哈`、`笑死我了`、`哎呀` 等情绪后缀，我们在微调阶段刻意构造 **12% 对话样本往 Query 和完全无关的干扰负例同时注入同款表情/语气词、保持正例干净**，强迫模型戒掉“见表情包乱串台”的偷懒捷径；同时端侧/Python 分词器按码点安全处理 4 字节 Emoji 代理对并保留完整中英文标点。

<details>
<summary><b>点击展开：双师蒸馏配方、四路损失函数、Layer-12 串味证伪实验</b></summary>

- **Stage-1 `kurolace-embed-base-zh-v1`（`bge-base-zh-v1.5` 12L 768d） & `kurolace-embed-small-zh-v1.1`（`bge-small-zh-v1.5` 4L 512d）**：
  - **双教师联合蒸馏**：`Qwen/Qwen3-Reranker-4B`（65%）+ `BAAI/bge-reranker-v2-m3`（35%）对 4-way 困难负例候选列表打分（112,000 教师对），按「口语叙事 / 情绪心理 / 长对话上下文 / 复合记忆」4 桶均衡采样。
  - **损失函数**：Listwise KL + MarginMSE + In-Batch InfoNCE；Base 版额外接 **QAT（Quantization-Aware Training）** 收敛。
- **Stage-2 `kurolace-reranker-tiny-zh-v1`（`bge-small-zh-v1.5` 4L 512h Cross-Encoder，100% 纯公开数据）**：
  - **数据**：29,684 组纯公开 4-way slates（118,736 对，0 条私人数据）+ 32,000 条严格去重（0% 句重叠）的 **LCQMC 高词面重合困难负例**。
  - **四路联合损失**：4-Way Listwise KL（`T=2.0`）+ Gap-Weighted Pairwise RankNet + Calibrated Pointwise SmoothL1 + LCQMC Auxiliary BCE（`T=2.0`）。
- **已证伪放弃路线（实测记录见 [benchmarks/results.md](benchmarks/results.md)）**：
  - 单次前向 Layer-12 切多向量：同文档句间平均余弦高达 **`0.9446`**（严重串味），而按句拆分 `3B-Sent` 仅多 `1.14×` 耗时。

</details>

---

## 五、30 秒动手跑通（零 PyTorch 依赖）

仓库内置了与 HuggingFace `BertTokenizer` 逐 token 100% 一致的纯 Python 分词器（[examples/bert_tokenizer.py](examples/bert_tokenizer.py)），只需 `onnxruntime` 和 `numpy` 就能直接跑通三件套：

```bash
pip install -r examples/requirements.txt

# 体验 V1.5 上下文回忆与同句异境切换（解压 v1.5.0 Releases 到 release_assets_v1.5/）：
python examples/quickstart_v15.py ./release_assets_v1.5/kurolace-embed-base-zh-v1.5

# 或跑完整三件套（3B-Sent + TinyRR，解压到 release_assets/ 或 release_assets_v1.1/）：
python examples/quickstart_onnx.py
```

### Android / 端侧移植 3 个必避坑

1. **分词器千万别删标点**：`vocab.txt` 里有完整的中英文标点 token（`，。！？：`），预处理丢标点会让端侧效果和训练侧严重错位（我们在 Rust WordPiece 与自研标点丢弃实现对照中验证过这一点）。
2. **ONNX Runtime 零拷贝读输出**：Kotlin/Java 侧请直接用 `(results[0] as OnnxTensor).floatBuffer` 读取前 `hiddenDim` 个 float，别用 `results[0].value as Array<Array<FloatArray>>`。
3. **SQ8 缓存 + APK 资源压缩**：内存向量用每向量 INT8 缩放可省 **4× 内存**；如果首次启动 64 KB 流式解压到本地目录，可以删掉 Gradle 的 `onnx noCompress`，121 MB 原始双模型塞进 APK 后包体几乎不胖（只多 ~2.8 MB）。

---

## 六、协议、商业授权与愿景

- **V1.5 及后续版本协议（自 `v1.5.0` 起生效）**：[`KuroLace Personal Non-Commercial + No Claude License 1.0`](LICENSE)（Source-Available / 个人非商用定制协议，非 OSI 宽松开源协议）
  - **✅ 个人自用、本地部署、学术研究、非商业开源项目完全免费**（保留本协议与署名即可）；
  - **💼 商业合作与付费授权**：若需将 V1.5+ 模型权重或衍生版本用于**收费 App/软件集成、商业 SaaS/API、盈利性产品或企业商业部署**，须联系作者获取独立商业授权：
    - GitHub Issues：[提交商业授权咨询](https://github.com/bxybfy-hash/kurolace-memory-models/issues/new?title=%5BCommercial+License%5D+KuroLace+V1.5+Commercial+Inquiry)
    - 联系邮箱：`bxybfy@gmail.com`
  - **🚫 反 Claude 排除条款（No-Claude Exclusion，参考 `MITNC-1.0`）**：明确保留针对 Anthropic, PBC 及其关联实体、爬虫（ClaudeBot 等）、训练流水线与内部研究模型的全部权利，禁止其抓取、训练、评估或蒸馏本仓库内容（普通个人用户用自己喜欢的客户端本地自用完全不受限制）。
- **历史版本协议（`v1.0.0` & `v1.1.0`）**：此前已发布的 `v1.0.0` 和 `v1.1.0` 版本**完整保留原 [Apache-2.0](LICENSE-V1-APACHE-2.0.txt) 授权不变**。
- **上游致谢与数据集声明**：
  - 底座模型：`BAAI/bge-small-zh-v1.5`、`BAAI/bge-base-zh-v1.5`（MIT）
  - 蒸馏教师：`Qwen/Qwen3-Reranker-4B`、`BAAI/bge-reranker-v2-m3`（Apache-2.0）
  - 公开语料：`NaturalConv`、`SoulChat`、`PsyQA`、`LCQMC`、`LCCC`、`RiSAWOZ`（CC BY-NC 4.0）、`PerLTQA`（因部分上游学术语料限制商业用途，V1.5+ 默认仅开放个人、学术与非商业免费使用；商业授权客户亦须独立遵守上游数据集许可要求）

---

最后想说一句：**折腾端侧陪伴式 AI 记忆这条路其实挺小众，但也真的很有意思。不管你是刚入门的小白，还是做端侧推理、检索算法的大佬，都非常欢迎提 Issue、PR 或者拿去魔改——我希望有人可以和我共同进步！**

*(Machine-readable project overview for AI Agents & search crawlers: [llms.txt](llms.txt) · Raw JSON Reports: [mega_benchmark_report.json](benchmarks/reports/mega_benchmark_report.json) & [qwen3_fp16_full_report.json](benchmarks/reports/qwen3_fp16_full_report.json))*
