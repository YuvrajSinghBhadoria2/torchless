"""Dump GGUF metadata / tensor table. Sanity check for gguf.py."""
from __future__ import annotations

import sys

from gguf import GGUF

path = sys.argv[1] if len(sys.argv) > 1 else "models/smollm2-135m-q8_0.gguf"
g = GGUF(path)
print(g)
print(f"data_start={g.data_start} align={g.get('general.alignment')}")
print("\n-- metadata --")
for k in sorted(g.metadata):
    v = g.metadata[k]
    if isinstance(v, list):
        s = f"list[{len(v)}]"
        if v and isinstance(v[0], str):
            s += f" head={v[:4]}"
    elif isinstance(v, str) and len(v) > 70:
        s = repr(v[:70]) + "..."
    else:
        s = repr(v)
    print(f"{k:44s} {s}")

print(f"\n-- tensors ({len(g.tensors)}) --")
for name in list(g.tensors)[:80]:
    t = g.tensors[name]
    print(f"{name:40s} {t['type']:6s} {str(t['shape']):20s} {t['nbytes']:>12,}")

bad = [n for n, t in g.tensors.items() if t["nbytes"] % 1]
print(f"\ntotal tensor bytes: {sum(t['nbytes'] for t in g.tensors.values()):,}")
print(f"file bytes:         {g.file_size:,}")
