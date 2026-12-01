#!/usr/bin/env python3
"""Tokenizer parity fixture: HF tokenizers lib (transformers backend) vs Rust BPE."""
import json, sys, os
sys.path.insert(0, "/tmp/pylibs")
from tokenizers import Tokenizer

CKPT = sys.argv[1] if len(sys.argv) > 1 else "checkpoint"
OUT = sys.argv[2] if len(sys.argv) > 2 else "fixtures"
SENTENCES = [
    "a calm piano melody",
    "Hello world, this is a test!",
    "Nhạc piano nhẹ nhàng buổi sáng",
    "don't stop believin' in 2026",
    "Hello   spaces   and\ttabs",
    "Numbers 1234567 and 42",
    "Rock & roll: loud guitars, fast drums!",
    "<|endoftext|>special token test",
    "naïve café résumé",
    "  leading and trailing  ",
]
result = {}
for name in ["Qwen3-Embedding-0.6B", "acestep-5Hz-lm-0.6B"]:
    tok = Tokenizer.from_file(os.path.join(CKPT, name, "tokenizer.json"))
    result[name] = {s: tok.encode(s).ids for s in SENTENCES}
json.dump(result, open(os.path.join(OUT, "tokenizer_fixture.json"), "w"), ensure_ascii=False, indent=1)
print("tokenizer fixture written")
