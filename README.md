# Kurolace Memory Models

> **都在搞 Coding，我必须要照顾一下我们不多的大肥鱼（DeepSeek）、吉木乃（Gemini）还有 Claude 等等哈哈哈！**
>
> **彻底摆脱云端向量库依赖，直接转为手机 CPU 本地硬跑**——这是一套专为**陪伴式 AI 长期记忆与历史对话联想**微调的中文端侧轻量模型三件套（23 MB 轻量粗排 + 98 MB 主力粗排 + 23 MB 迷你精排，全 INT8 ONNX）。不用买云端服务器、不怕接口挂掉、零显卡纯手机离线几十毫秒跑完，让真正陪你聊天的 AI 拥有一颗“记得住细节、接得住伏笔、还不乱串台”的好脑子。

*English TL;DR: Lightweight offline Chinese Bi-Encoder (`23 MB` / `98 MB` QAT-INT8) + Tiny Cross-Encoder Reranker (`23 MB` INT8) ONNX models fine-tuned for on-device mobile CPU companion AI long-term memory and multi-turn dialogue recall.*

---

## 一、给小白看的白话导读：这几个模型到底干嘛用？价值在哪？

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
    2. 把粗排误捞出来的无关噪音**直接一脚踢出门外**，防止 AI 乱串台。

> **一句话带走**：**粗排负责快而全地把回忆捞上来，精排负责准而狠地挑第一名并拦住瞎联想**——两兄弟联手，在手机 CPU 上几十毫秒就搞定。

---

## 二、我们的实操：手机轻量化运行下，微调 + 流程优化如何盘活陪伴式 AI 记忆库？

光下个通用开源模型直接硬套，在陪伴式 AI 里其实很容易水土不服（通用模型大多为百科问答、网页搜索训练，不懂日常碎碎念和情绪隐喻）。在手机算力和内存都极其有限的前提下，我们靠**「针对性微调」+「贴合聊天的检索流程」**双管齐下，让记忆库的实战表现上了一个大台阶。

### 1. 三件套模型怎么选？（全 INT8 ONNX，手机/电脑 CPU 直接跑）

| 模型名称 | 角色定位 | 体积（INT8 / ZIP） | 桌面 4 线程耗时 | 下载直链（v1.0.0） |
| :--- | :--- | :---: | :---: | :---: |
| **`kurolace-embed-small-zh-v1`** | 初版极速轻量粗排（512 维） | `22.9 MB` / `17.1 MB` | `~1.8 ms / 句` | [GitHub ZIP](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.0.0/kurolace-embed-small-zh-v1-onnx-int8.zip) · [HuggingFace](https://huggingface.co/kurolace/kurolace-embed-small-zh-v1) |
| **`kurolace-embed-base-zh-v1`** | **主力高精度粗排**（768 维 QAT-8） | `98.0 MB` / `83.6 MB` | `~10.0 ms / 句` | [GitHub ZIP](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.0.0/kurolace-embed-base-zh-v1-onnx-int8.zip) · [HuggingFace](https://huggingface.co/kurolace/kurolace-embed-base-zh-v1) |
| **`kurolace-reranker-tiny-zh-v1`** | **迷你精排 + 防误触门控**（4 层） | `23.2 MB` / `17.3 MB` | `42.7 ms`（15 记忆句）<br>`68.2 ms`（15 对话段） | [GitHub ZIP](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.0.0/kurolace-reranker-tiny-zh-v1-onnx-int8.zip) · [HuggingFace](https://huggingface.co/kurolace/kurolace-reranker-tiny-zh-v1) |

> - **手机端 / 轻量 INT8 压缩包**：托管在 [GitHub Releases v1.0.0](https://github.com/bxybfy-hash/kurolace-memory-models/releases/tag/v1.0.0)（附 [SHA256SUMS.txt](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.0.0/SHA256SUMS.txt) 校验码）。
> - **完整 PyTorch `safetensors` + ONNX FP16 + ONNX INT8**：均已托管至 [HuggingFace (`kurolace`)](https://huggingface.co/kurolace)，支持 `sentence-transformers` / `transformers` 一行代码直接加载！

### 2. 专为陪伴式 AI 打磨的实操精排方案

1. **长期记忆：按自然句拆向量 + 精排只看命中的那一句**
   - 陪伴式 AI 整理出来的长期记忆，经常一条里挤着三四件完全不同的事（过敏史、作息、旧物件、近期计划）。整段压成一个向量，谁都被冲淡。
   - **实操做法**：只在自然标点（`。！？；\n!?`）处拆成句级向量（绝不切碎语义，短句自动合并）。检索时先按每句取最高分锁定那一句，**再只把命中的那一句喂给 23 MB 精排复核**。
   - **立竿见影的效果**：101 条含复合长记忆的盲测 Top-1 从原版 `5/10` 直接拉满到 **`10/10` 满分（MRR `1.0000`）**，同时精排输入缩短 5 倍、在手机 CPU 上快到飞起。

2. **历史聊天联想：用户和 AI 物理分离 + 20 分钟内话题突变自动切开**
   - 陪伴式聊天里经常是“用户发 20 字吐槽，AI 回 300 字长篇安慰”。拼在一起算向量，用户原意直接被淹没。
   - **实操做法**：用户发言和 AI 回复**分开编码，按 `0.75 用户 + 0.25 助手` 融合**；同时在 20 分钟场景窗口里检测相邻用户发言，发现无共用词且话题突变就自动断开，不再把两件事糊成一团。
   - **立竿见影的效果**：未来全新对话的联想命中率（带上下文 Top-1）从原版 `46.2%` 跃升至 **`61.5%`**（Top-5 达到 **`84.6%`**）。

3. **死磕手机端轻量化：快、省内存、还不拖慢聊天**
   - **高置信 0 耗时跳过**：粗排第一名已经遥遥领先（`>= 0.78` 且领先第二名 `>= 0.14`）时，直接放行、跳过精排；
   - **长度排序 `batch=4` + 闲置 120 秒自动卸载**：精排模型按需懒加载、2 分钟没人用自动释放常驻内存；
   - **SQ8 内存压缩**：常驻向量压成 INT8，内存直接降到 **1/4**（5,000 段聊天向量仅占 ~3.8 MB）；
   - **高精度防误触闸门**：纯语义命中但精排分数低于 `-2.0` 的直接拦截，换话题误召回拦截 ROC-AUC 从 `0.8859` 提至 **`0.9426`**。

### 3. 改造前后一目了然（统一 CPU ONNX INT8 盲测）

| 考察场景 | 最初原版 (`bge-small`) | 仅换主力粗排 (`embed-base`) | **完整方案（主力粗排 + 流程优化 + 23MB 精排）** |
| :--- | :---: | :---: | :---: |
| **长期记忆 Top-1**（101 条含复合长记忆） | `5/10` | `5/10`（Top-3 `8/10`） | **`10/10` 满分（MRR `1.0000`）** |
| **未来新对话联想（带上下文 Top-1 / Top-5）** | `46.2%` / `73.1%` | `53.8%` / `80.8%` | **`61.5%` / `84.6%`** |
| **公开多轮闲聊（NaturalConv Top-1）** | `21.0%` | `34.3%` | **`37.0%`** |
| **公开共情陪伴（SoulChat Top-1）** | `11.7%` | `16.0%` | **`20.0%`**（接近翻倍） |
| **公开心理倾诉（PsyQA Top-1）** | `70.3%` | `80.7%` | **`84.3%`** |
| **换话题误触拦截（ROC-AUC）** | `0.8859` | `0.9107` | **`0.9426`** |

---

## 三、给技术大佬看的硬核规格与实验细节

<details>
<summary><b>点击展开：双阶段架构图、双师蒸馏配方、四路损失函数、Layer-12 串味证伪实验</b></summary>

### 1. 系统架构（Stage-1 Bi-Encoder + 3B-Sent / #2 Breakpoint + Stage-2 Tiny Cross-Encoder）

```mermaid
flowchart LR
    Q["Turn Query"] --> E["Stage-1 Bi-Encoder<br/>kurolace-embed-base (12L, 768d, QAT-INT8)<br/>Zero-Copy floatBuffer + SQ8 Cache"]

    subgraph MEM["Long-Term Memory Store"]
        M1["3B-Sent Natural Sentence Split<br/>FP16 Packed Spans + Char Offsets"] --> M2["Sentence-Level MaxSim Top-15<br/>Exact Winning Span Extraction"]
    end

    subgraph HIST["Chat History Store"]
        H1["#2 Semantic Breakpoint Chunking<br/>Split inside 20-min window on cos < 0.40"] --> H2["Physically Isolated 0.75*v_u + 0.25*v_a<br/>+ Continuity-Gated AI Sub-Lane Top-15"]
    end

    E --> M2
    E --> H2
    M2 --> G{"Margin-Gated Skip?<br/>Top1 >= 0.78 & Gap >= 0.14"}
    G -- "Yes (0 ms)" --> OUT["RRF Fusion & Output"]
    G -- "No" --> RR["Stage-2 Cross-Encoder<br/>kurolace-reranker-tiny (4L, 23.2MB INT8)<br/>Length-Sorted micro-batch=4, 120s Idle Evict"]
    H2 --> RR
    RR --> FP["Calibrated Logit FP Gate<br/>Drop pure-semantic logit < -2.0"]
    FP --> OUT
```

### 2. 训练与蒸馏配方（Training Recipe）

- **Stage-1 `kurolace-embed-base-zh-v1`（`bge-base-zh-v1.5` 12L 768d）**：
  - **双教师联合蒸馏**：`Qwen/Qwen3-Reranker-4B`（65%）+ `BAAI/bge-reranker-v2-m3`（35%）对 4-way 困难负例候选列表打分（112,000 教师对），按「口语叙事 / 情绪心理 / 长对话上下文 / 复合记忆」4 桶均衡采样。
  - **损失函数**：Listwise KL + MarginMSE + In-Batch InfoNCE，后接 **QAT（Quantization-Aware Training）** 收敛，per-channel INT8 全面优于 Naive PTQ INT8（NaturalConv `34.3%` vs `31.3%`）。
- **Stage-2 `kurolace-reranker-tiny-zh-v1`（`bge-small-zh-v1.5` 4L 512h Cross-Encoder，100% 纯公开数据）**：
  - **数据**：29,684 组纯公开 4-way slates（118,736 对，0 条私人数据）+ 32,000 条严格去重（0% 句重叠）的 **LCQMC 高词面重合困难负例**。
  - **四路联合损失**：4-Way Listwise KL（`T=2.0`）+ Gap-Weighted Pairwise RankNet + Calibrated Pointwise SmoothL1（保留 `[-6, +6]` 绝对刻度用于 FP Gate）+ LCQMC Auxiliary BCE（`T=2.0`）。
  - **融合权重（z-norm 域内）**：长期记忆 `3B-Sent` 推荐 `0.40 * z(Bi) + 0.60 * z(RR)`；历史对话推荐 `0.45 * z(Bi) + 0.55 * z(RR)`。

### 3. 我们亲手证伪放弃的路线（Ablation & Red-Team Findings）

- **单次前向 Layer-12 切多向量不可行（Intra-Doc Bleed）**：实测 12 层双向自注意力末层同文档句间平均余弦高达 **`0.9446`**（Layer-10 仍有 `0.8553`），隐藏态严重串味。
- **单次 User+AI 拼接的注意力淹没**：64 字 User + 304 字 AI 单次前向使 Exam 1 Ctx MRR 从 `0.6839` 暴跌至 **`0.4994`**（`-0.1845`）；物理分离 `0.75*v_u + 0.25*v_a` 实际墙钟耗时仅 `1.34×`。
- **$O(L^2)$ 墙钟物理红利**：长记忆按句拆开独立编码（`3B-Sent`），在 101 条真实记忆上实测仅带来 **`1.14×`** 墙钟开销（`44.8 ms` vs `39.4 ms/mem`），却把 Stage-1 MRR 从 `0.6783` 推至 `0.8833`（配合 23 MB TinyRR 达 **`1.0000`**）。

完整评测与延迟实测见 [benchmarks/results.md](benchmarks/results.md)。

</details>

---

## 四、30 秒动手跑通（零 PyTorch 依赖）

仓库内置了与 HuggingFace `BertTokenizer` 逐 token 100% 一致的纯 Python 分词器（[examples/bert_tokenizer.py](examples/bert_tokenizer.py)），只需 `onnxruntime` 和 `numpy` 就能直接跑通三件套：

```bash
pip install -r examples/requirements.txt

# 将 GitHub Releases 中的模型解压到 release_assets/ 下，然后运行：
python examples/quickstart_onnx.py
```

### Android / 端侧移植 3 个必避坑

1. **分词器千万别删标点**：`vocab.txt` 里有完整的中英文标点 token（`，。！？：`），预处理丢标点会让端侧效果和训练侧严重错位，对精排伤害尤其大。
2. **ONNX Runtime 零拷贝读输出**：Kotlin/Java 侧请直接用 `(results[0] as OnnxTensor).floatBuffer` 读取前 `hiddenDim` 个 float，别用 `results[0].value as Array<Array<FloatArray>>`（每轮拆箱制造 ~1.5 MB GC 垃圾）。
3. **SQ8 缓存 + APK 资源压缩**：内存向量用每向量 INT8 缩放可省 **4× 内存**；如果首次启动 64 KB 流式解压到本地目录，可以删掉 Gradle 的 `onnx noCompress`，121 MB 原始双模型塞进 APK 后包体几乎不胖（只多 ~2.8 MB）。

---

## 五、协议、致谢与愿景

- **代码与文档协议**：[Apache-2.0](LICENSE)
- **上游致谢**：
  - 底座模型：`BAAI/bge-small-zh-v1.5`、`BAAI/bge-base-zh-v1.5`（MIT）
  - 蒸馏教师：`Qwen/Qwen3-Reranker-4B`、`BAAI/bge-reranker-v2-m3`（Apache-2.0）
  - 公开语料：`NaturalConv`、`SoulChat`、`PsyQA`、`LCQMC`、`LCCC`（模型权重仅供学习、研究与个人项目交流；如需商业部署请自行核验上游数据集许可）

---

最后想说一句：**折腾端侧陪伴式 AI 记忆这条路其实挺小众，但也真的很有意思。不管你是刚入门的小白，还是做端侧推理、检索算法的大佬，都非常欢迎提 Issue、PR 或者拿去魔改——我希望有人可以和我共同进步！**

*(Machine-readable project overview for AI Agents & search crawlers: [llms.txt](llms.txt))*
