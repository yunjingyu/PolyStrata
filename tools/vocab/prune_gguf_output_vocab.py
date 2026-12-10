"""Copy a GGUF model keeping only some tokens' rows of its output matrix, so those tokens can never be generated.

The part that holds ``output.weight`` is written again: the same metadata, every tensor byte for byte, except that
``output.weight`` keeps only the rows of the listed tokens (in token order, stored type unchanged) and the metadata
gets ``<arch>.output_token_ids``, the token id of each kept row, and ``<arch>.output_guard``, the text of the keep list's
guard (``<x>.guard.txt`` beside ``<x>.ids.txt``, from build_vocab_script_mask.py: what keeps the kept tokens from
spelling a dropped letter a byte at a time).  The other parts of a split file are hard-linked (their tensor count does
not change: the ids and the guard are metadata, not tensors).  Reading the token table, the n-gram table and the
whole model's computation are unchanged; only the choice of the next token is limited.  Strata reads this through
``upload_head()``; a runtime without it rejects the file (its output has fewer rows than the vocabulary).

usage: prune_gguf_output_vocab.py --gguf FIRST_PART.gguf --keep IDS.txt --out-dir DIR [--name NAME] [--guard G.txt]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import List

import numpy as np


def log(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}, ensure_ascii=False), flush=True)


def parts_of(first: Path) -> List[Path]:
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", str(first))
    if not m:
        return [first]
    return [Path(f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf") for i in range(1, int(m.group(2)) + 1)]


def read_ids(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        ids = np.flatnonzero(np.load(path))
    else:
        ids = np.array([int(v) for v in path.read_text(encoding="ascii").split()], dtype=np.int64)
    ids = np.unique(ids)
    if ids.size == 0 or ids[0] < 0:
        raise SystemExit(f"{path}: no token ids, or a negative one")
    return ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gguf", type=Path, required=True, help="the model's GGUF, or its first part")
    ap.add_argument("--keep", type=Path, required=True, help="token ids to keep: .ids.txt (white space) or .npy (bool)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", help="file name stem of the output (default: the input's, with -VK<n>)")
    ap.add_argument("--guard", type=Path, help="the keep list's guard (default: <x>.guard.txt beside <x>.ids.txt)")
    ap.add_argument("--no-guard", action="store_true", help="write no guard")
    args = ap.parse_args()

    import gguf

    t0 = time.time()
    parts = parts_of(args.gguf)
    keep = read_ids(args.keep)
    guard_path = args.guard
    if guard_path is None and not args.no_guard and args.keep.name.endswith(".ids.txt"):
        guard_path = args.keep.with_name(args.keep.name[:-len(".ids.txt")] + ".guard.txt")
        if not guard_path.exists():
            raise SystemExit(f"{guard_path} is missing: build it with build_vocab_script_mask.py, or pass --no-guard")
    guard = None if args.no_guard or guard_path is None else guard_path.read_text(encoding="ascii")
    readers = [gguf.GGUFReader(str(p)) for p in parts]
    home = next((i for i, r in enumerate(readers) if any(t.name == "output.weight" for t in r.tensors)), None)
    if home is None:
        raise SystemExit("no part holds output.weight (a model whose output is tied to the token table needs its own"
                         " output.weight first)")
    reader = readers[home]
    arch_f = readers[0].fields["general.architecture"]
    arch = bytes(arch_f.parts[arch_f.data[0]]).decode("utf-8")
    key = f"{arch}.output_token_ids"
    if key in reader.fields:
        raise SystemExit(f"{parts[home]} already has {key}: prune the unpruned file")
    out_t = next(t for t in reader.tensors if t.name == "output.weight")
    rows = int(out_t.shape[1])
    if keep[-1] >= rows:
        raise SystemExit(f"token {keep[-1]} is past output.weight's {rows} rows")
    row_bytes = int(out_t.n_bytes) // rows
    stem = args.name or re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", parts[0].name) + f"-VK{keep.size}"
    names = ([f"{stem}-{i + 1:05d}-of-{len(parts):05d}.gguf" for i in range(len(parts))] if len(parts) > 1
             else [f"{stem}.gguf"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log("plan", parts=[str(p) for p in parts], output_part=home + 1, rows=rows, kept=int(keep.size),
        output_bytes=int(out_t.n_bytes), kept_bytes=int(keep.size) * row_bytes, out=[str(args.out_dir / n) for n in names])

    w = gguf.GGUFWriter(str(args.out_dir / names[home]), arch)
    for name, field in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        if name == "general.alignment":
            w.add_custom_alignment(int(field.contents()))
            continue
        vtype = field.types[0]
        sub = field.types[1] if vtype == gguf.GGUFValueType.ARRAY and len(field.types) > 1 else None
        w.add_key_value(name, field.contents(), vtype, sub)
    w.add_key_value(key, [int(v) for v in keep], gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32)
    if guard is not None:
        w.add_key_value(f"{arch}.output_guard", guard, gguf.GGUFValueType.STRING)
    for t in reader.tensors:
        ne = [int(v) for v in t.shape]
        nbytes = int(t.n_bytes)
        if t.name == "output.weight":
            ne = ne[:-1] + [int(keep.size)]
            nbytes = int(keep.size) * row_bytes
        qtype = gguf.GGMLQuantizationType(int(t.tensor_type))
        block, size = gguf.GGML_QUANT_SIZES[qtype]
        byte_shape = list(reversed(ne))
        byte_shape[-1] = byte_shape[-1] // block * size
        w.add_tensor_info(t.name, byte_shape, np.dtype(np.uint8), nbytes, raw_dtype=qtype)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for t in reader.tensors:
        data = np.asarray(t.data).view(np.uint8).reshape(-1)
        if t.name == "output.weight":
            data = np.ascontiguousarray(data.reshape(rows, row_bytes)[keep]).reshape(-1)
        w.write_tensor_data(data)
    w.close()
    for i, p in enumerate(parts):
        if i != home:
            dst = args.out_dir / names[i]
            if dst.exists():
                dst.unlink()
            try:
                os.link(p, dst)
            except OSError:
                shutil.copyfile(p, dst)
    digest = hashlib.sha256(keep.astype("<i4").tobytes()).hexdigest()[:16]
    summary = {"source": [str(p) for p in parts], "keep_file": str(args.keep), "keep_sha256_16": digest,
               "kept_tokens": int(keep.size), "head_rows": rows, "files": names,
               "guard_file": None if guard is None else str(guard_path),
               "guard_sha256_16": None if guard is None else hashlib.sha256(guard.encode()).hexdigest()[:16],
               "output_bytes_before": int(out_t.n_bytes), "output_bytes_after": int(keep.size) * row_bytes,
               "seconds": round(time.time() - t0, 1)}
    (args.out_dir / f"{stem}.prune.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log("written", **summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
