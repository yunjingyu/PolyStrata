"""Decide, for every row of a model's output head, whether the token may be generated under a set of allowed scripts.

A token is read as the bytes it stands for (byte-level BPE).  Its letters (Unicode categories L* and M*) must all
belong to an allowed script; digits, punctuation, symbols (emoji included) and white space are always allowed.
Special and added tokens are always kept.  Bytes that do not form whole characters are judged by the code points they
could still become: a trailing partial sequence is dropped only if every character it could start is a disallowed
letter, and a token made of continuation bytes alone (which any script can end with) is kept.  Head rows past the
tokenizer's vocabulary (padding) are dropped.

Writes ``<out>.json`` (the rule, counts per script, the kept ids), ``<out>.npy`` (a bool array, one per head row) and
``<out>.ids.txt`` (the kept ids, one a line: Strata's ``--vocab-keep``).

usage: build_vocab_script_mask.py --tokenizer DIR --head-rows 248320 --allow hangul,latin-ascii,russian --out PATH
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


def _hangul(cp: int) -> bool:
    return (0xAC00 <= cp <= 0xD7A3 or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F
            or 0xA960 <= cp <= 0xA97F or 0xD7B0 <= cp <= 0xD7FF)


SCRIPTS: Dict[str, Callable[[int], bool]] = {
    "hangul": _hangul,
    "latin-ascii": lambda cp: 0x41 <= cp <= 0x5A or 0x61 <= cp <= 0x7A,
    "latin-extended": lambda cp: 0xC0 <= cp <= 0x24F or 0x1E00 <= cp <= 0x1EFF,
    "russian": lambda cp: 0x410 <= cp <= 0x44F or cp in (0x401, 0x451),
    "cyrillic": lambda cp: 0x400 <= cp <= 0x52F,
    "kana": lambda cp: 0x3040 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF,
    "cjk": lambda cp: 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0xF900 <= cp <= 0xFAFF,
}
# Names used only to report what a dropped token was.
REPORT_RANGES: List[Tuple[str, int, int]] = [
    ("latin-extended", 0xC0, 0x24F), ("greek", 0x370, 0x3FF), ("cyrillic", 0x400, 0x52F),
    ("armenian", 0x530, 0x58F), ("hebrew", 0x590, 0x5FF), ("arabic", 0x600, 0x6FF), ("arabic", 0x750, 0x77F),
    ("indic", 0x900, 0xDFF), ("thai", 0xE00, 0xE7F), ("lao", 0xE80, 0xEFF), ("tibetan", 0xF00, 0xFFF),
    ("myanmar", 0x1000, 0x109F), ("georgian", 0x10A0, 0x10FF), ("ethiopic", 0x1200, 0x139F),
    ("khmer", 0x1780, 0x17FF), ("latin-extended", 0x1E00, 0x1EFF), ("greek", 0x1F00, 0x1FFF),
    ("kana", 0x3040, 0x30FF), ("cjk", 0x3400, 0x4DBF), ("cjk", 0x4E00, 0x9FFF), ("cjk", 0xF900, 0xFAFF),
    ("fullwidth", 0xFF00, 0xFFEF),
]


def bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def report_name(cp: int) -> str:
    for name, lo, hi in REPORT_RANGES:
        if lo <= cp <= hi:
            return name
    return f"other-U+{cp >> 8:02X}xx"


class Judge:
    def __init__(self, allow: List[str]):
        unknown = [a for a in allow if a not in SCRIPTS]
        if unknown:
            raise SystemExit(f"unknown scripts {unknown}; known: {sorted(SCRIPTS)}")
        self.tests = [SCRIPTS[a] for a in allow]

    def char_ok(self, cp: int) -> bool:
        cat = unicodedata.category(chr(cp))
        if cat[0] not in "LM":
            return True
        return any(t(cp) for t in self.tests)

    @staticmethod
    def prefix_range(data: bytes) -> Tuple[int, int]:
        lead = data[0]
        width, cp = (4, lead & 0x07) if lead >= 0xF0 else (3, lead & 0x0F) if lead >= 0xE0 else (2, lead & 0x1F)
        for b in data[1:]:
            cp = (cp << 6) | (b & 0x3F)
        free = width - len(data)
        return cp << (6 * free), min(((cp + 1) << (6 * free)) - 1, 0x10FFFF)

    def prefix_low(self, data: bytes) -> int:
        return self.prefix_range(data)[0]

    def prefix_ok(self, data: bytes) -> bool:
        """Whether some character starting with these (incomplete) UTF-8 bytes is allowed."""
        lo, hi = self.prefix_range(data)
        return any(self.char_ok(c) for c in range(lo, hi + 1))

    def judge(self, data: bytes) -> Tuple[bool, Optional[str]]:
        i = 0
        while i < len(data) and 0x80 <= data[i] < 0xC0:
            i += 1  # continuation bytes that end a character begun in an earlier token
        while i < len(data):
            b = data[i]
            width = 1 if b < 0x80 else 2 if b < 0xE0 else 3 if b < 0xF0 else 4
            chunk = data[i:i + width]
            if len(chunk) < width:
                return (True, None) if self.prefix_ok(chunk) else (False, "partial:" + report_name(
                    self.prefix_low(chunk)))
            try:
                cp = ord(chunk.decode("utf-8"))
            except UnicodeDecodeError:
                return True, None
            if not self.char_ok(cp):
                return False, report_name(cp)
            i += width
        return True, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tokenizer", type=Path, required=True, help="folder with tokenizer.json")
    ap.add_argument("--head-rows", type=int, required=True, help="rows of the model's output head")
    ap.add_argument("--allow", required=True, help="comma list of: " + ", ".join(sorted(SCRIPTS)))
    ap.add_argument("--out", type=Path, required=True, help="output path without extension")
    args = ap.parse_args()

    spec = json.loads((args.tokenizer / "tokenizer.json").read_text(encoding="utf-8"))
    if spec["model"]["type"] != "BPE" or (spec.get("decoder") or {}).get("type") != "ByteLevel":
        raise SystemExit("only byte-level BPE tokenizers are handled")
    allow = [a.strip() for a in args.allow.split(",") if a.strip()]
    judge = Judge(allow)
    to_byte = {c: b for b, c in bytes_to_unicode().items()}
    keep = np.zeros(args.head_rows, dtype=bool)
    dropped = Counter()
    kept = Counter()
    examples: Dict[str, List[str]] = {}
    special = {int(t["id"]) for t in spec["added_tokens"]}
    for text, tid in spec["model"]["vocab"].items():
        tid = int(tid)
        if tid >= args.head_rows:
            raise SystemExit(f"token {tid} is past the {args.head_rows} head rows")
        if tid in special:
            continue
        data = bytes(to_byte[c] for c in text)
        ok, why = judge.judge(data)
        keep[tid] = ok
        if ok:
            kept["tokens"] += 1
        else:
            dropped[why] += 1
            if len(examples.setdefault(why, [])) < 8:
                examples[why].append(data.decode("utf-8", "replace"))
    for tid in special:
        keep[tid] = True
    known = set(int(v) for v in spec["model"]["vocab"].values()) | special
    padding = [i for i in range(args.head_rows) if i not in known]
    summary = {
        "tokenizer": str(args.tokenizer), "allow": allow, "head_rows": args.head_rows,
        "kept_rows": int(keep.sum()), "dropped_rows": int(args.head_rows - keep.sum()),
        "special_kept": len(special), "padding_rows_dropped": len(padding),
        "dropped_by_script": dict(dropped.most_common()), "dropped_examples": examples,
        "rule": "letters must be in an allowed script; digits, punctuation, symbols, spaces always kept; "
                "special tokens kept; padding rows dropped",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out.with_suffix(".npy"), keep)
    # Strata's --vocab-keep reads token ids apart by white space
    args.out.with_suffix(".ids.txt").write_text("\n".join(str(int(i)) for i in np.flatnonzero(keep)) + "\n",
                                                encoding="ascii")
    summary["kept_ids"] = [int(i) for i in np.flatnonzero(keep)]
    args.out.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    shown = {k: v for k, v in summary.items() if k != "kept_ids"}
    shown["dropped_by_script"] = dict(list(dropped.most_common())[:15])
    shown["dropped_examples"] = {k: examples[k][:5] for k in list(shown["dropped_by_script"])[:8]}
    print(json.dumps(shown, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
