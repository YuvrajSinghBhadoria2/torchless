"""Byte-level BPE tokenizer read from GGUF tokenizer metadata.

No HF tokenizers / tokenizers package dependency. The GPT-2 style byte
encoder maps each byte to a char; merges are stored as the concatenated
token text, e.g. ['<','<','|','e','n','d',...] style merges as strings.
"""

from __future__ import annotations

import regex as rx

from gguf import GGUF

_B2U = (
    [chr(b) if (0x21 <= b <= 0x7E or 0xA1 <= b <= 0xAC or 0xAE <= b <= 0xFF) else chr(256 + b) for b in range(256)]
)
_B2U_INV = {v: k for k, v in enumerate(_B2U)}


def pretokenize(text: str, pre: str = "gpt2") -> list[str]:
    pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)"
    return [m.group(0) for m in rx.finditer(pat, text)]


def _bpe(word: list[str], ranks: dict[str, int]) -> list[str]:
    if len(word) < 2:
        return word
    while True:
        best_rank = None
        best_i = -1
        for i in range(len(word) - 1):
            merged = word[i] + word[i + 1]
            r = ranks.get(merged)
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_i = i
        if best_i < 0:
            return word
        word[best_i] = word[best_i] + word[best_i + 1]
        del word[best_i + 1]


class Tokenizer:
    def __init__(self, g: GGUF):
        toks = g.metadata["tokenizer.ggml.tokens"]
        self.tokens = [t for t in toks]
        self.token_to_id = {t: i for i, t in enumerate(self.tokens)}
        merges = g.metadata["tokenizer.ggml.merges"] or []
        self.ranks = {m: i for i, m in enumerate(merges)}
        self.pre = str(g.metadata.get("tokenizer.ggml.pre") or "gpt2")
        self.bos = int(g.metadata.get("tokenizer.ggml.bos_token_id") or 0)
        self.eos = int(g.metadata.get("tokenizer.ggml.eos_token_id") or 0)
        self.add_bos = bool(g.metadata.get("tokenizer.ggml.add_bos_token", False))

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in pretokenize(text, self.pre):
            word = [_B2U[b] for b in piece.encode("utf-8")]
            word = _bpe(word, self.ranks)
            for t in word:
                tid = self.token_to_id.get(t)
                if tid is None:
                    raise KeyError(f"token not in vocab: {t!r}")
                out.append(tid)
        if self.add_bos:
            out.insert(0, self.bos)
        return out

    def decode(self, ids: list[int]) -> str:
        parts: list[str] = []
        for i in ids:
            t = self.tokens[i]
            b = bytes(_B2U_INV[c] for c in t)
            parts.append(b.decode("utf-8", errors="replace"))
        return "".join(parts)
