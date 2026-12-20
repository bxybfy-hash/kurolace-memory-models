"""Offline retrieval quickstart for KuroLace V1.5 (supports ONNX INT8, ONNX FP16, or HF PyTorch dir).

Usage:
  python examples/quickstart_v15.py ./release_assets_v1.5/kurolace-embed-base-zh-v1.5
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np


def encoder(folder: Path):
    onnx_file = None
    for candidate in ("model_quantized.onnx", "model_fp16.onnx"):
        if (folder / candidate).is_file():
            onnx_file = folder / candidate
            break

    if onnx_file is not None:
        import onnxruntime as ort
        from bert_tokenizer import BertWordPieceTokenizer

        tok = BertWordPieceTokenizer(str(folder / "vocab.txt"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        session = ort.InferenceSession(
            str(onnx_file),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        def encode(texts):
            vecs = []
            for t in texts:
                ids, mask, types = tok.encode(t, max_length=256)
                feeds = {
                    "input_ids": np.asarray([ids], dtype=np.int64),
                    "attention_mask": np.asarray([mask], dtype=np.int64),
                    "token_type_ids": np.asarray([types], dtype=np.int64),
                }
                cls = session.run(["last_hidden_state"], feeds)[0][0, 0].astype(np.float32)
                vecs.append(cls / max(float(np.linalg.norm(cls)), 1e-12))
            return np.stack(vecs, axis=0)

        return encode

    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True).cpu().eval()

    @torch.inference_mode()
    def encode(texts):
        batch = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        cls = model(**batch).last_hidden_state[:, 0, :].float()
        return torch.nn.functional.normalize(cls, dim=-1).numpy()

    return encode


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "./release_assets_v1.5/kurolace-embed-base-zh-v1.5")
    encode = encoder(target)

    # Demo 1: Context-aware follow-up recall (same short utterance, different context!)
    memories = [
        "上周面试的时候被面试官阴阳怪气了一通，出来之后整个人都很受打击，现在一想到去公司面试就发怵。",
        "上个月体检抽血晕针了，医生让这周再去复查一下指标，一想到医院消毒水味道就腿软。",
        "之前买了一只白猫叫栗子，平时最喜欢趴在阳台晒太阳。",
    ]
    index = encode(memories)
    for label, ctx in [
        ("Context A (面试)", "上文\n明天那场面试你准备得怎么样了？\n当前我还是没敢去。"),
        ("Context B (复查)", "上文\n医生说的复查你这周去了吗？\n当前我还是没敢去。"),
    ]:
        qv = encode([ctx])[0]
        scores = index @ qv
        best = int(np.argmax(scores))
        print(f"[{label}] top1={scores[best]:.4f} -> {memories[best]}")
