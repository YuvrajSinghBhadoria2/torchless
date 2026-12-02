"""Greedy generation using only the numpy GGUF engine."""

from __future__ import annotations

import numpy as np

from gguf import GGUF
from model import Model
from tokenizer import Tokenizer


class Generator:
    def __init__(self, path: str, ctx_len: int = 4096):
        self.g = GGUF(path)
        self.model = Model(path, ctx_len=ctx_len)
        self.tok = Tokenizer(self.g)

    def tokenize(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def generate(self, prompt: str, n: int) -> tuple[list[int], list[int]]:
        ids = self.tok.encode(prompt)
        self.model.reset_cache()
        logits = self.model.forward(ids, use_cache=True)
        out: list[int] = []
        for _ in range(n):
            nxt = int(np.argmax(logits))
            out.append(nxt)
            ids.append(nxt)
            logits = self.model.forward([nxt], use_cache=True)
        return ids, out

    def generate_from_ids(self, ids: list[int], n: int) -> list[int]:
        cur = list(ids)
        self.model.reset_cache()
        logits = self.model.forward(cur, use_cache=True)
        for _ in range(n):
            nxt = int(np.argmax(logits))
            cur.append(nxt)
            logits = self.model.forward([nxt], use_cache=True)
        return cur[len(cur) - n :]
