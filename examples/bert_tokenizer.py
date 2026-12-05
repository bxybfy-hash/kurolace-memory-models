"""Zero-dependency pure-Python BERT WordPiece tokenizer matching HuggingFace `BertTokenizer`
token-for-token for `kurolace-embed-*` and `kurolace-reranker-tiny-zh-v1`.

Preserves all Chinese & ASCII punctuation tokens (never dropping `，。！？：` etc.) and supports
both single-sequence encoding and `[CLS] query [SEP] doc [SEP]` pair encoding with `longest_first`
truncation.
"""
from __future__ import annotations

import unicodedata
from typing import Dict, List, Tuple


def _is_whitespace(ch: str) -> bool:
    if ch in (" ", "\t", "\n", "\r"):
        return True
    return unicodedata.category(ch) == "Zs"


def _is_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(ch).startswith("C")


def _is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(ch).startswith("P")


def _is_chinese_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
    )


class BertWordPieceTokenizer:
    def __init__(self, vocab_path: str):
        self.vocab: Dict[str, int] = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                tok = line.rstrip("\r\n")
                if tok:
                    self.vocab[tok] = idx
        self.pad_id = self.vocab.get("[PAD]", 0)
        self.unk_id = self.vocab["[UNK]"]
        self.cls_id = self.vocab["[CLS]"]
        self.sep_id = self.vocab["[SEP]"]

    def _clean_and_isolate_cjk(self, text: str) -> str:
        out: List[str] = []
        for ch in text:
            cp = ord(ch)
            if cp == 0 or cp == 0xFFFD or _is_control(ch):
                continue
            if _is_whitespace(ch):
                out.append(" ")
            elif _is_chinese_char(ch):
                out.append(" ")
                out.append(ch)
                out.append(" ")
            else:
                out.append(ch)
        return "".join(out)

    def _strip_accents(self, token: str) -> str:
        decomposed = unicodedata.normalize("NFD", token)
        return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")

    def _split_punc(self, token: str) -> List[str]:
        out: List[str] = []
        buf: List[str] = []
        for ch in token:
            if _is_punctuation(ch):
                if buf:
                    out.append("".join(buf))
                    buf.clear()
                out.append(ch)
            else:
                buf.append(ch)
        if buf:
            out.append("".join(buf))
        return out

    def _wordpiece(self, word: str) -> List[int]:
        if len(word) > 100:
            return [self.unk_id]
        if word in self.vocab:
            return [self.vocab[word]]
        ids: List[int] = []
        start = 0
        while start < len(word):
            end = len(word)
            matched = None
            while end > start:
                sub = word[start:end]
                piece = f"##{sub}" if start > 0 else sub
                if piece in self.vocab:
                    matched = self.vocab[piece]
                    break
                end -= 1
            if matched is None:
                return [self.unk_id]
            ids.append(matched)
            start = end
        return ids

    def tokenize_to_ids(self, text: str) -> List[int]:
        cleaned = self._clean_and_isolate_cjk(text)
        ids: List[int] = []
        for raw_tok in cleaned.split():
            lowered = self._strip_accents(raw_tok.lower())
            for sub in self._split_punc(lowered):
                ids.extend(self._wordpiece(sub))
        return ids

    def encode(self, text: str, max_length: int = 512) -> Tuple[List[int], List[int], List[int]]:
        body = self.tokenize_to_ids(text)[: max_length - 2]
        input_ids = [self.cls_id] + body + [self.sep_id]
        attention_mask = [1] * len(input_ids)
        token_type_ids = [0] * len(input_ids)
        return input_ids, attention_mask, token_type_ids

    def encode_pair(
        self, query: str, doc: str, max_length: int = 384
    ) -> Tuple[List[int], List[int], List[int]]:
        q_ids = self.tokenize_to_ids(query)
        d_ids = self.tokenize_to_ids(doc)
        budget = max_length - 3
        while len(q_ids) + len(d_ids) > budget:
            if len(q_ids) > len(d_ids):
                q_ids.pop()
            else:
                d_ids.pop()
        input_ids = [self.cls_id] + q_ids + [self.sep_id] + d_ids + [self.sep_id]
        attention_mask = [1] * len(input_ids)
        token_type_ids = [0] * (len(q_ids) + 2) + [1] * (len(d_ids) + 1)
        return input_ids, attention_mask, token_type_ids
