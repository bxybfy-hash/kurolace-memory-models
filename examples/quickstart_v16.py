"""Offline two-stage retrieval quickstart for KuroLace V1.6 (`v1.6.0`, zero PyTorch needed!).

Demonstrates:
  1. Stage-1 Asymmetric Bi-Encoder (`kurolace-embed-base-zh-v1.6`):
       Single ONNX forward returns BOTH L2-normalized (`query_embedding`, `doc_embedding`) — 1x document index!
  2. Stage-2 Upgraded 4L Cross-Encoder (`kurolace-reranker-tiny-zh-v1.6`):
       Re-scores Top-15 candidates and fuses `0.25 * z_bi + 0.75 * z_rr`.
  3. Three-Mode Memory Gating (`R2.5_softor`):
       - `tool_search`     : pure ranked Top-5 (AI actively searches history, no refusal gate)
       - `explicit_recall` : relaxed gate (`tau = -0.5254`, user explicitly asks to recall past chats)
       - `auto_ambient`    : strict gate (`tau = +0.3075`, ambient casual chat auto-trigger)

Usage:
  1. Download & unpack the two V1.6 ONNX ZIPs from GitHub Releases v1.6.0 into `./release_assets_v1.6/`
  2. pip install -r examples/requirements.txt
  3. python examples/quickstart_v16.py ./release_assets_v1.6
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import onnxruntime as ort

from bert_tokenizer import BertWordPieceTokenizer


def znorm(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6)


class KuroLaceV16BiEncoder:
    """Asymmetric 1x-index Bi-Encoder (`query_embedding` = output[0], `doc_embedding` = output[1])."""

    def __init__(self, model_dir: Path, threads: int = 4):
        onnx_file = model_dir / "model_quantized.onnx"
        if not onnx_file.is_file():
            onnx_file = model_dir / "model_fp16.onnx"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
        self.tok = BertWordPieceTokenizer(str(model_dir / "vocab.txt"))
        card_path = model_dir / "kurolace_card.json"
        self.card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.is_file() else {}

    def encode(self, texts: List[str], is_query: bool = True, max_length: int = 256) -> np.ndarray:
        out_idx = 0 if is_query else 1
        vecs = []
        for t in texts:
            ids, mask, types = self.tok.encode(t, max_length=max_length)
            feeds = {
                "input_ids": np.asarray([ids], dtype=np.int64),
                "attention_mask": np.asarray([mask], dtype=np.int64),
                "token_type_ids": np.asarray([types], dtype=np.int64),
            }
            v = self.sess.run(None, feeds)[out_idx][0].astype(np.float32)
            vecs.append(v / max(float(np.linalg.norm(v)), 1e-12))
        return np.stack(vecs, axis=0)


class KuroLaceV16Reranker:
    """Drop-in 4-layer Cross-Encoder Reranker (`kurolace-reranker-tiny-zh-v1.6`)."""

    def __init__(self, model_dir: Path, threads: int = 4):
        onnx_file = model_dir / "model_quantized.onnx"
        if not onnx_file.is_file():
            onnx_file = model_dir / "model_fp16.onnx"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
        self.tok = BertWordPieceTokenizer(str(model_dir / "vocab.txt"))

    def score(self, query: str, docs: List[str], max_length: int = 256, micro_batch: int = 4) -> np.ndarray:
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
            x = np.full((bs, max_seq), pad_id, dtype=np.int64)
            m = np.zeros((bs, max_seq), dtype=np.int64)
            t = np.zeros((bs, max_seq), dtype=np.int64)
            for b, idx in enumerate(idxs):
                ids, mask, types = encoded[idx]
                L = len(ids)
                x[b, :L], m[b, :L], t[b, :L] = ids, mask, types
            logits = self.sess.run(None, {"input_ids": x, "attention_mask": m, "token_type_ids": t})[0].reshape(-1)
            for b, idx in enumerate(idxs):
                out[idx] = float(logits[b])
        return out


def r25_softor_score(bi_scores: np.ndarray, rr_logits: np.ndarray, bank_size: int, stats: dict) -> float:
    """Bank-size-corrected calibrated R2.5 soft-OR memory activation score."""
    top1_bi = float(bi_scores.max()) - 0.015 * math.log(max(bank_size, 10) / 415.0)
    top1_rr = float(rr_logits.max())
    z_bi = (top1_bi - stats["bi_mu"]) / (stats["bi_sd"] + 1e-6)
    z_rr = (top1_rr - stats["rr_mu"]) / (stats["rr_sd"] + 1e-6)
    tau = 0.65
    soft_or = tau * float(np.logaddexp(z_bi / tau, z_rr / tau))
    return 0.55 * soft_or + 0.25 * z_rr + 0.20 * z_bi


def retrieve_v16(
    query: str,
    memories: List[str],
    mem_embs: np.ndarray,
    bi: KuroLaceV16BiEncoder,
    rr: KuroLaceV16Reranker,
    mode: str = "auto_ambient",  # 'auto_ambient' | 'explicit_recall' | 'tool_search'
    top_k_cand: int = 15,
) -> Tuple[bool, float, List[Tuple[int, float, float, float]]]:
    qv = bi.encode([query], is_query=True)[0]
    sims = mem_embs @ qv
    k = min(top_k_cand, len(memories))
    cands = np.argsort(-sims, kind="stable")[:k]
    bi_c = sims[cands]
    rr_c = rr.score(query, [memories[i] for i in cands])
    fused = 0.25 * znorm(bi_c) + 0.75 * znorm(rr_c)
    order = np.argsort(-fused, kind="stable")

    gate_cfg = bi.card.get("r25_softor_gate", {})
    stats = gate_cfg.get("stats", {"bi_mu": 0.52735, "bi_sd": 0.11311, "rr_mu": 2.27406, "rr_sd": 2.05020})
    g_score = r25_softor_score(bi_c, rr_c, len(memories), stats)

    if mode == "tool_search":
        triggered = True
    elif mode == "explicit_recall":
        triggered = g_score >= float(gate_cfg.get("tau_explicit_recall", -0.5254))
    else:
        triggered = g_score >= float(gate_cfg.get("tau_auto_ambient", 0.3075))

    ranked = [(int(cands[j]), float(fused[j]), float(bi_c[j]), float(rr_c[j])) for j in order[:5]]
    return triggered, g_score, ranked


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "./release_assets_v1.6")
    bi = KuroLaceV16BiEncoder(root / "kurolace-embed-base-zh-v1.6")
    rr = KuroLaceV16Reranker(root / "kurolace-reranker-tiny-zh-v1.6")

    memories = [
        "上周面试的时候被面试官阴阳怪气了一通，出来之后整个人都很受打击，现在一想到写字楼面试就发怵。",
        "前几天你建议我睡前把手机放客厅充电，用纸质书替代刷短视频，说这样能缓解熬夜失眠。",
        "外公留下的旧机械怀表一直收在老家书桌最底下的抽屉里，上满发条还会嘀嗒响。",
        "用户对花生和芒果过敏，点外卖时总是备注不要加坚果。",
        "家里养了一只白猫叫栗子，平时最喜欢趴在阳台晒太阳。",
    ]
    mem_embs = bi.encode(memories, is_query=False)

    tests = [
        ("隐式联想 (auto_ambient)", "auto_ambient", "上文\n明天那场面试你准备得怎么样了？\n当前我在这栋写字楼下面站了二十分钟了，还是不敢进去。"),
        ("AI 建议反馈 (explicit_recall)", "explicit_recall", "你上次教我治熬夜那招我试了三天，好像真睡得快了一点。"),
        ("无关常识拒识 (auto_ambient)", "auto_ambient", "今天外面下雨了，明天最高气温大概多少度？"),
    ]
    for title, mode, q in tests:
        ok, g_sc, top5 = retrieve_v16(q, memories, mem_embs, bi, rr, mode=mode)
        idx0, f0, b0, r0 = top5[0]
        print(f"[{title}] trigger={ok} (gate={g_sc:+.3f}) | top1 bi={b0:.3f} rr={r0:+.2f} -> {memories[idx0]}")
