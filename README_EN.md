# Kurolace Memory Models (English Overview)

> **Offline, zero-cloud Chinese embedding (`22.9 MB` / `98–112.4 MiB` INT8 / `194–196 MiB` FP16, now including `v1.6.0 Associative Recall Suite`) & `23.2–26.2 MiB` Tiny Cross-Encoder Reranker (`v1` & `v1.6`) ONNX suite built specifically for mobile CPU companion AI long-term memory and multi-turn dialogue recall.**
>
> **[中文主页 (README.md)](README.md)** · **[🆕 Releases v1.6.0](https://github.com/bxybfy-hash/kurolace-memory-models/releases/tag/v1.6.0)** · **[Releases v1.5.0](https://github.com/bxybfy-hash/kurolace-memory-models/releases/tag/v1.5.0)** · **[Full 20,000+ Benchmarks](benchmarks/results.md)** · **[V1.6 Blind JSON](benchmarks/reports/v16_blind_acceptance_report.json)** · **[HuggingFace](https://huggingface.co/kurolace)** · **[License & Commercial Inquiries](#license--commercial-licensing)**

![KuroLace V1.6 Sealed Blind & Real Companion Benchmarks](benchmarks/assets/bench_v16_blind_and_chats.svg)

---

## 🆕 What's New in `v1.6.0` — KuroLace V1.6 (Associative Recall & TinyRR v1.6 Suite)

`v1.6.0` is the **first full two-stage companion suite upgrade since `v1.0.0`**, shipping BOTH **`kurolace-embed-base-zh-v1.6`** (dual-head `2Q-1D` trained backbone deployed as a **`1×` document index**, returning `[query_embedding, doc_embedding]` in one pass) AND **`kurolace-reranker-tiny-zh-v1.6`** (4L Cross-Encoder, 100% drop-in compatible with `reranker-tiny-zh-v1`), paired with a 3-mode memory gating recipe (`tool_search` / `explicit_recall` / `auto_ambient`):

| Sealed Blind & Real Companion Suite (`K=15`) | `V1` (`+T17`) | `V1.5` (`+T17`) | **`V1.6` FP32/FP16 (`+RR v1.6`)** | **`V1.6` ONNX INT8** | Honest Delta vs `V1.5` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Blind Low-Overlap Association (`/120`) | 55.0% | 54.2% | **64.2%** | **61.7%** | **`+10.0pp`** *(primary leap)* |
| Blind Refusal Separation `AUC` (`315 vs 60`) | 67.0% | 62.9% | **74.2%** *(FP16 `74.6%`)* | **73.6%** | **`+11.3pp`** |
| Blind Overall Top-5 (`/315`, un-gated) | 64.8% | 63.8% | **67.9%** | **67.6%** | **`+4.1pp`** *(K15 `81.6%`)* |
| Real Human-AI Chat History Search (`/147`) | 37.4% | 39.5% | **43.5%** *(3-seed `64±0`)* | **43.5%** | **`+4.1pp`** *(`+6.1pp` vs V1)* |
| Blind Quiet-Chat Rate (`1 - FP`, `/60`) | 45.0% | 33.3% | **41.7%** *(FP16 `43.3%`)* | 40.0% | **`+8.4pp`** |
| Mobile Chunk Chat Replay `0.75@5` (`/122`) | 59.0% | 59.8% | **63.1%** | **64.8%** | **`+3.3pp`** *(visible `+0.8pp`)* |
| Blind Auto-Gated Top-5 (`/315`, ambient) | 56.8% | 58.4% | **59.0%** | **59.0%** | `+0.6pp` *(honest modest gain)* |
| Blind Multi-Evidence Joint (`/25`) · Switch (`/34`) | 56.0% · 20.6% | 56.0% · **26.5%** | 52.0% · 20.6% | — | `-4.0pp` · `-5.9pp` *(V2.0 target)* |

- **Download `v1.6.0`** ([GitHub v1.6.0 Releases](https://github.com/bxybfy-hash/kurolace-memory-models/releases/tag/v1.6.0) · Quickstart: [`examples/quickstart_v16.py`](examples/quickstart_v16.py)):
  - **Bi-Encoder INT8 / FP16** (rebuild local index on upgrade; outputs `query_embedding` & `doc_embedding`): [`embed-v1.6-int8.zip`](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.6.0/kurolace-embed-base-zh-v1.6-onnx-int8.zip) (`97.2 MiB` ZIP / `112.4 MiB` ONNX, **`12.8 ms`** desktop 4T CPU, `cos_min = 0.9572`) · [`embed-v1.6-fp16.zip`](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.6.0/kurolace-embed-base-zh-v1.6-onnx-fp16.zip) (`180.8 MiB` ZIP / `195.8 MiB` ONNX, `cos_min = 0.9997`)
  - **Reranker Tiny v1.6 INT8 / FP16** (100% drop-in with `v1`): [`reranker-v1.6-int8.zip`](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.6.0/kurolace-reranker-tiny-zh-v1.6-onnx-int8.zip) (`20.3 MiB` ZIP / `26.2 MiB` ONNX, **`45.1 ms`** for 15 cands `b4`, **`~57.9 ms`** full two-stage CPU!) · [`reranker-v1.6-fp16.zip`](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.6.0/kurolace-reranker-tiny-zh-v1.6-onnx-fp16.zip) (`42.4 MiB` ZIP / `45.8 MiB` ONNX, `MAE 0.0006`)
- **Roadmap**: `V1` (Apache-2.0 foundation) → `V1.5` (chat specialization) → **`V1.6`** (two-stage associative recall & refusal separation upgrade on 1× index) → `V2.0` (next-gen architecture targeting multi-evidence joint, strict context-switch, multi-event set-level reranking, and contextual intent-aware gating).

---

## Previous Release: `v1.5.0` — KuroLace V1.5 (Companion Memory Edition)

`kurolace-embed-base-zh-v1.5` (same 102M / 768d standard BGE architecture, zero extra inference layers) targets real multi-turn companion chat history and context-dependent follow-ups (**upgrading from V1 requires rebuilding your local document vector index**):

| Metric (Single-Vector, No Reranker) | `V1` Base | **`V1.5` Companion Edition** | Delta |
| :--- | :---: | :---: | :---: |
| Real Chat History Recall (`chats@5` /147) | 45 | **52** *(INT8: **53**)* | **`+15.6%`** |
| Real Chat Top-12 (`chats@12` /147) | 63 | **68** *(INT8: **69**)* | **`+7.9%`** |
| Same-Utterance Context Switch (`switch_hit@5` /36) | 24 | **29** | **`+20.8%`** |
| Multi-Evidence Joint Coverage (`assoc_joint@24` /15) | 2 | **4** | **`+100%`** |
| Mobile Chunk Replay Visible (`75/25` · `50/50` /122) | 48 · 51 | **51 · 56** | **`+3 · +5`** |
| Historical Quote Recall (`quotes@5` /95) | 93 | **94** | `+1` |
| General Retrieval (`main@5` /213) / Low-Overlap (`/67`) | 130 / 34 | 128 / 33 | `-2 / -1` |

- **Download `v1.5.0`** (also mirrored with full PyTorch `safetensors` on [HuggingFace](https://huggingface.co/kurolace/kurolace-embed-base-zh-v1.5) & [ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-base-zh-v1.5)):
  - **INT8 ONNX (Mobile / Fast CPU)**: [`kurolace-embed-base-zh-v1.5-onnx-int8.zip`](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.5.0/kurolace-embed-base-zh-v1.5-onnx-int8.zip) (`96.5 MB` ZIP / `111.5 MB` ONNX, **`9.5 ms`** desktop 4T CPU median, `chats@5 = 53/147`; mobile SoC latency should be benchmarked on-device)
  - **FP16 ONNX (Zero-Loss PC/Server/Flagship)**: [`kurolace-embed-base-zh-v1.5-onnx-fp16.zip`](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.5.0/kurolace-embed-base-zh-v1.5-onnx-fp16.zip) (`179.3 MB` ZIP / `194.3 MB` ONNX, **`cos = 0.999999`** vs FP32, `23.8 ms` desktop 4T CPU median)
- **Roadmap**: `V1` (stable general foundation, Apache-2.0) → **`V1.5`** (companion dialogue specialization, Personal Non-Commercial + No Claude) → `V2` (dual-side multi-vector Fact + Association architecture, in research).

---

## Why This Exists (Beating `1.14 GB` General Models at `1/6`–`1/50` Size)

General multilingual embedding models (`Qwen3-Embedding-0.6B` FP16 `~1.14 GB` / INT8 `585 MB`, stock `bge-base-zh-v1.5`) are trained mostly on Wikipedia/web-search retrieval — they struggle with messy companion-AI reality:
- **Multi-fact long memories** (e.g., allergies + jogging routine + childhood heirloom in one note dilute whole-paragraph pooling);
- **User vs. long AI reply domination** (e.g., `SoulChat` empathetic counseling where verbose AI comforting drowns the user's actual core intent);
- **High-overlap adversarial traps & topic-switch false positives** (replying *"good night"* triggers an embarrassing off-topic memory recall);
- **Emoji & catchphrase shortcuts** (matching two unrelated chats just because both say `😸`, `😿`, or `"哈哈哈"`).

Our fine-tuned models + on-device pipeline (`3B-Sent` sentence-level MaxSim + `SQ8` INT8 cache + adaptive `0.75 u + 0.25 a` dialogue separation + `23.2 MB` `TinyRR` + `Margin-Gated Skip`) outperform **`1.14 GB` `Qwen3-Embedding-0.6B` (with official `Instruct:` enabled)** across psychological counseling (`PsyQA`), conversational recall (`NaturalConv`, `LCCC`, `SoulChat`), `D5` cross-topic FP rejection, `D4` lexical-trap `HardTrap`, and `1,500`-memory composite needle retrieval — running offline on 4-thread CPU in milliseconds.

## Models (`v1.0.0`, `v1.1.0`, `v1.5.0` & `v1.6.0`)

| Model | Role | ONNX Size | 4T CPU Latency (`p50`) | Links |
| :--- | :--- | :---: | :---: | :--- |
| **`kurolace-embed-base-zh-v1.6` (INT8 / FP16)** | **🆕 Associative Recall & Chat Suite (`+10pp` assoc, `1×` index, rebuild index)** | `112.4 / 195.8 MiB` | **`12.8 / 32.0 ms`** *(desktop 4T)* | [GitHub v1.6.0 INT8](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.6.0/kurolace-embed-base-zh-v1.6-onnx-int8.zip) · [FP16](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.6.0/kurolace-embed-base-zh-v1.6-onnx-fp16.zip) |
| **`kurolace-reranker-tiny-zh-v1.6` (INT8 / FP16)** | **🆕 Upgraded 4L Cross-Encoder (drop-in w/ v1, `+11.3pp` refusal AUC)** | `26.2 / 45.8 MiB` | **`45.1 / 108.4 ms`** *(15 cands b4)* | [GitHub v1.6.0 INT8](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.6.0/kurolace-reranker-tiny-zh-v1.6-onnx-int8.zip) · [FP16](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.6.0/kurolace-reranker-tiny-zh-v1.6-onnx-fp16.zip) |
| **`kurolace-embed-base-zh-v1.5` (INT8)** | **Companion Chat & Context Switch Edition** (`chats@5 53/147`, rebuild index) | `111.5 MB INT8` | **`9.5 ms`** *(desktop 4T)* | [GitHub v1.5.0](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.5.0/kurolace-embed-base-zh-v1.5-onnx-int8.zip) · [ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-base-zh-v1.5) · [HF](https://huggingface.co/kurolace/kurolace-embed-base-zh-v1.5) |
| **`kurolace-embed-base-zh-v1.5` (FP16)** | **🆕 Zero-Loss Companion FP16** (`cos = 0.999999` vs FP32, rebuild index) | `194.3 MB FP16` | **`23.8 ms`** *(desktop 4T)* | [GitHub v1.5.0](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.5.0/kurolace-embed-base-zh-v1.5-onnx-fp16.zip) · [ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-base-zh-v1.5) · [HF](https://huggingface.co/kurolace/kurolace-embed-base-zh-v1.5) |
| `kurolace-embed-small-zh-v1` | Ultra-fast + **#1 Cross-Topic FP-Gate (`27.0% TPR@FPR5%`)** | `22.9 MB INT8` | `1.99 ms` | [GitHub v1.0.0](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.0.0/kurolace-embed-small-zh-v1-onnx-int8.zip) · [ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-small-zh-v1) · [HF](https://huggingface.co/kurolace/kurolace-embed-small-zh-v1) |
| **`kurolace-embed-small-zh-v1.1`** | **Dual-Teacher 23MB upgrade** (`PsyQA 63.2%`, `D7 66.4%`, beats 1.14G Qwen3!) | `22.9 MB INT8` | **`1.85 ms`** | [GitHub v1.1.0](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.1.0/kurolace-embed-small-zh-v1.1-onnx-int8.zip) · [ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-small-zh-v1.1) · [HF](https://huggingface.co/kurolace/kurolace-embed-small-zh-v1.1) |
| **`kurolace-embed-base-zh-v1` (QAT-INT8)** | Primary mobile CPU workhorse (`94.5% R@5` on 8-domain D6) | `98.0 MB QAT-8` | **`13.77 ms`** | [GitHub v1.0.0](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.0.0/kurolace-embed-base-zh-v1-onnx-int8.zip) · [ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-base-zh-v1) · [HF](https://huggingface.co/kurolace/kurolace-embed-base-zh-v1) |
| **`kurolace-embed-base-zh-v1` (FP16)** | Zero-loss PC/Mac/server/flagship (`cos = 0.999999` vs PyTorch) | `194.3 MB FP16` | **`31.93 ms`** | [GitHub v1.1.0](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.1.0/kurolace-embed-base-zh-v1-onnx-fp16.zip) · [ModelScope](https://modelscope.cn/models/AIluoli/kurolace-embed-base-zh-v1) · [HF](https://huggingface.co/kurolace/kurolace-embed-base-zh-v1) |
| **`kurolace-reranker-tiny-zh-v1`** | Stage-2 4L Cross-Encoder (**#1 `HardTrap 981` `0.7164 AUC`**, `41–48% Skip`) | `23.2 MB INT8` | `34.9 ms` (`15x45ch`, `b4`) | [GitHub v1.0.0](https://github.com/bxybfy-hash/kurolace-memory-models/releases/download/v1.0.0/kurolace-reranker-tiny-zh-v1-onnx-int8.zip) · [ModelScope](https://modelscope.cn/models/AIluoli/kurolace-reranker-tiny-zh-v1) · [HF](https://huggingface.co/kurolace/kurolace-reranker-tiny-zh-v1) |

![Pipeline Scaling N=100 to 1500](benchmarks/assets/bench_pipeline_scaling_p1.png)

![Small v1 vs v1.1 & Latency](benchmarks/assets/bench_small_v1_vs_v11_and_latency.png)

## Key Technical Innovations

1. **Dual Cross-Encoder Distillation (`Qwen3-Reranker-4B` 65% + `bge-reranker-v2-m3` 35%)** across 4 balanced companion-AI buckets + **QAT (Quantization-Aware Training)** preventing mobile INT8 collapse (where `Qwen3-0.6B INT8` drops `-13.3%` on `D6`, `kurolace-base QAT` hits `94.53% R@5`).
2. **Emoji & Catchphrase Desensitization (`12%` Adversarial Training)**: Paired injection of emojis (`😸`, `😿`) and modal fillers (`哈哈哈`, `笑死我了`, `哎呀`) into query + unrelated decoy negatives (keeping true positives clean), plus codepoint-safe Unicode surrogate & punctuation-preserving tokenizers ([examples/bert_tokenizer.py](examples/bert_tokenizer.py)).
3. **`3B-Sent` + `Margin-Gated Skip` + `SQ8` 4× RAM Compression**: Beats Layer-12 intra-doc bleed (where intra-doc cosine hit `0.9446`) with only `1.14×` encoding cost while lifting `1,500`-memory composite recall from `71.67%` to **`86.11% R@1 / 94.44% R@5`**, skipping **`41.1%–48.0%`** rerank calls via confidence margins, and preserving `85.83%` under 4× smaller `SQ8` quantization.

All V1 numbers are verifiable offline via [benchmarks/reports/mega_benchmark_report.json](benchmarks/reports/mega_benchmark_report.json) and [benchmarks/reports/qwen3_fp16_full_report.json](benchmarks/reports/qwen3_fp16_full_report.json).

## License & Commercial Licensing

- **`v1.5.0` and future releases**: Licensed under **[KuroLace Personal Non-Commercial + No Claude License 1.0](LICENSE)** (Source-Available, not an OSI-approved permissive open-source license):
  - **Free** for personal self-hosting, hobbyist companion AI, academic research, and non-commercial projects.
  - **Commercial use requires a paid commercial license**: contact via [GitHub Issues](https://github.com/bxybfy-hash/kurolace-memory-models/issues/new?title=%5BCommercial+License%5D+KuroLace+V1.5+Commercial+Inquiry) or `bxybfy@gmail.com`.
  - **No-Claude Exclusion Clause (inspired by `MITNC-1.0`)**: Explicitly reserves all rights against Anthropic, PBC, its affiliates, crawlers (`ClaudeBot`), training pipelines, and internal research models (independent personal users remain free to run locally with any frontend they choose).
- **Prior releases (`v1.0.0` & `v1.1.0`)**: Remain licensed under their original **[Apache-2.0 License](LICENSE-V1-APACHE-2.0.txt)**.
