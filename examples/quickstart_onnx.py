"""Quickstart demo for all 3 Kurolace on-device ONNX models (zero PyTorch/Transformers needed!).

Demonstrates:
  1. Stage-1 Bi-Encoder (`kurolace-embed-base-zh-v1` or `kurolace-embed-small-zh-v1`)
  2. `3B-Sent` sentence-level MaxSim over long composite memories (prevents needle dilution!)
  3. Stage-2 `kurolace-reranker-tiny-zh-v1` (23 MB, length-sorted micro-batch=4) + false-positive gate

Usage:
  1. Download & unpack the 3 models from GitHub Releases into `./release_assets/` (or pass --models-dir)
  2. pip install -r examples/requirements.txt
  3. python examples/quickstart_onnx.py
"""
from __future__ import annotations

import argparse
import os
import time
from typing import List, Tuple

import numpy as np
import onnxruntime as ort

from bert_tokenizer import BertWordPieceTokenizer
from sentence_splitter import split_sentences


def znorm(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6)


class KurolaceBiEncoder:
    def __init__(self, model_dir: str, threads: int = 4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        onnx_path = os.path.join(model_dir, "model_quantized.onnx")
        if not os.path.isfile(onnx_path):
            onnx_path = os.path.join(model_dir, "model_fp16.onnx")
        self.sess = ort.InferenceSession(
            onnx_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.tok = BertWordPieceTokenizer(os.path.join(model_dir, "vocab.txt"))

    def encode(self, texts: List[str], max_length: int = 384) -> np.ndarray:
        vecs = []
        for t in texts:
            ids, mask, types = self.tok.encode(t, max_length=max_length)
            feed = {
                "input_ids": np.array([ids], dtype=np.int64),
                "attention_mask": np.array([mask], dtype=np.int64),
                "token_type_ids": np.array([types], dtype=np.int64),
            }
            cls = self.sess.run(None, feed)[0][0, 0].astype(np.float32)
            norm = float(np.linalg.norm(cls))
            vecs.append(cls / max(norm, 1e-12))
        return np.stack(vecs, axis=0)


class KurolaceTinyReranker:
    def __init__(self, model_dir: str, threads: int = 4):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            os.path.join(model_dir, "model_quantized.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.tok = BertWordPieceTokenizer(os.path.join(model_dir, "vocab.txt"))

    def score(
        self, query: str, docs: List[str], max_length: int = 384, micro_batch: int = 4
    ) -> np.ndarray:
        if not docs:
            return np.empty(0, dtype=np.float32)
        encoded = [self.tok.encode_pair(query, d, max_length=max_length) for d in docs]
        order = sorted(range(len(docs)), key=lambda i: len(encoded[i][0]))
        out = np.empty(len(docs), dtype=np.float32)
        pad_id = self.tok.pad_id

        for s in range(0, len(docs), micro_batch):
            idxs = order[s : s + micro_batch]
            max_seq = max(len(encoded[i][0]) for i in idxs)
            bs = len(idxs)
            flat_ids = np.full((bs, max_seq), pad_id, dtype=np.int64)
            flat_mask = np.zeros((bs, max_seq), dtype=np.int64)
            flat_types = np.zeros((bs, max_seq), dtype=np.int64)
            for b, idx in enumerate(idxs):
                ids, mask, types = encoded[idx]
                L = len(ids)
                flat_ids[b, :L] = ids
                flat_mask[b, :L] = mask
                flat_types[b, :L] = types
            logits = self.sess.run(
                None,
                {
                    "input_ids": flat_ids,
                    "attention_mask": flat_mask,
                    "token_type_ids": flat_types,
                },
            )[0].reshape(-1)
            for b, idx in enumerate(idxs):
                out[idx] = float(logits[b])
        return out


def demo_composite_memory_retrieval(bi: KurolaceBiEncoder, rr: KurolaceTinyReranker, label: str):
    # Completely fictional composite long-term memories for clean public demonstration
    memories = [
        "用户对花生和芒果过敏，平时点外卖会备注不要坚果。每周三晚上习惯去滨江绿道夜跑五公里。"
        "老家书桌抽屉里收藏了一块外公留下的旧机械怀表，上满发条还会嘀嗒响。最近在准备下个月的驾照科目二考试。",
        "用户最喜欢的饮品是半糖去冰茉莉奶绿，晚上喝咖啡容易失眠。平时喜欢在阳台上养多肉植物和迷迭香。",
        "家里养了一只橘猫叫团子，特别贪吃冻干。周末偶尔会去城南的旧书市淘推理小说和二手胶片相机。",
        "最近工作项目排期很紧，经常加班到九点半。打算等年假批下来去大理洱海边放空几天，顺便学冲浪。",
    ]

    # Build 3B-Sent sentence sub-vectors once at write/index time
    mem_spans: List[List[Tuple[str, np.ndarray]]] = []
    for m in memories:
        spans = split_sentences(m)
        vecs = bi.encode([sp.text for sp in spans], max_length=256)
        mem_spans.append([(sp.text, vecs[i]) for i, sp in enumerate(spans)])

    query = "突然想起小时候家里那块转起发条会嘀嗒走的老表"
    t0 = time.perf_counter()
    q_vec = bi.encode([query], max_length=256)[0]

    # Stage 1: 3B-Sent MaxSim finds both best score and the exact winning sentence!
    stage1_cos = np.zeros(len(memories), dtype=np.float32)
    winning_sents: List[str] = []
    for i, sp_list in enumerate(mem_spans):
        sims = [float(np.dot(q_vec, v)) for _, v in sp_list]
        best_j = int(np.argmax(sims))
        stage1_cos[i] = sims[best_j]
        winning_sents.append(sp_list[best_j][0])

    # Stage 2: Feed ONLY the winning sentence into 23MB Tiny Reranker (0.40 Bi + 0.60 RR)
    rr_logits = rr.score(query, winning_sents, max_length=256, micro_batch=4)
    blended = 0.40 * znorm(stage1_cos) + 0.60 * znorm(rr_logits)
    order = np.argsort(-blended)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"\n=== [{label}] Composite Memory Recall (`3B-Sent + TinyRR`) | {elapsed_ms:.1f} ms ===")
    print(f"Query: {query}")
    for rk, idx in enumerate(order, 1):
        print(
            f"  #{rk} hybrid={blended[idx]:+.2f} | cos={stage1_cos[idx]:.3f} | rr_logit={rr_logits[idx]:+.2f} | "
            f"winning_span: {winning_sents[idx]}"
        )
    assert int(order[0]) == 0, f"Expected memory #0 (pocket watch) to rank #1, got #{order[0]}"

    # False-Positive Rejection Gate Demo (unrelated greeting / topic shift)
    fp_query = "今天天气真好呀，午饭打算去楼下吃碗牛肉面"
    fp_logits = rr.score(fp_query, winning_sents, max_length=256, micro_batch=4)
    print(f"  [FP Gate Check] Unrelated query max rr_logit = {float(fp_logits.max()):+.2f} (threshold -2.0)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models-dir",
        default=os.path.join(os.path.dirname(__file__), "..", "release_assets"),
        help="Directory containing unpacked model subdirectories.",
    )
    args = parser.parse_args()
    base_dir = os.path.abspath(args.models_dir)
    v11_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "release_assets_v1.1"))
    v15_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "release_assets_v1.5"))

    rr = KurolaceTinyReranker(os.path.join(base_dir, "kurolace-reranker-tiny-zh-v1"))
    for emb_name in (
        "kurolace-embed-small-zh-v1",
        "kurolace-embed-small-zh-v1.1",
        "kurolace-embed-base-zh-v1",
        "kurolace-embed-base-zh-v1.5",
    ):
        candidates = [
            os.path.join(base_dir, emb_name),
            os.path.join(v15_dir, emb_name),
            os.path.join(v11_dir, emb_name),
        ]
        emb_dir = next(
            (
                d
                for d in candidates
                if os.path.isfile(os.path.join(d, "model_quantized.onnx")) or os.path.isfile(os.path.join(d, "model_fp16.onnx"))
            ),
            None,
        )
        if emb_dir is not None:
            bi = KurolaceBiEncoder(emb_dir)
            demo_composite_memory_retrieval(bi, rr, emb_name)
        else:
            print(f"[SKIP] {emb_name} not found — unpack model_quantized.onnx or model_fp16.onnx from Releases first.")


if __name__ == "__main__":
    main()
