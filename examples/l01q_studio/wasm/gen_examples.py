#!/usr/bin/env python3
"""Generate static examples.json containing all .l01q files and inline consteval kernels."""
import json
import os
import re
import sys
from pathlib import Path

repo_root = Path(sys.argv[1]).resolve()
out_path = Path(sys.argv[2]).resolve()
examples_dir = repo_root / "examples"

files = []
inline = []

for p in sorted(examples_dir.rglob("*.l01q")):
    rel = p.relative_to(examples_dir).as_posix()
    files.append({"path": rel, "source": p.read_text(encoding="utf-8")})

marker = 'l01q::compile<R"('
for ext in ("*.h", "*.hpp", "*.cpp"):
    for p in sorted(examples_dir.rglob(ext)):
        if "l01q_studio" in p.parts:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        pos = 0
        while True:
            idx = text.find(marker, pos)
            if idx < 0:
                break
            start = idx + len(marker)
            end = text.find(')">', start)
            if end < 0:
                break
            src = text[start:end].strip("\r\n ")
            m = re.search(r"\bfn\s+([A-Za-z0-9_]+)\s*\(", src)
            fn_name = m.group(1) if m else "kernel"
            rel = p.relative_to(examples_dir).as_posix()
            inline.append({
                "id": f"inline:{rel}#{fn_name}",
                "label": f"{fn_name}  ({p.parent.name})",
                "file": rel,
                "source": src,
            })
            pos = end + 3

inline.sort(key=lambda k: k["label"])
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps({"files": files, "inline": inline}, indent=2), encoding="utf-8")
print(f"Generated {out_path}: {len(files)} .l01q files, {len(inline)} inline kernels")
