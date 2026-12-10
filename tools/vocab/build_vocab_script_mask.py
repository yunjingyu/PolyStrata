"""Decide, for every row of a model's output head, whether the token may be generated under a set of allowed scripts.

A token is read as the bytes it stands for (byte-level BPE).  Its letters and marks (Unicode categories L* and M*)
must all belong to an allowed script.  Digits, punctuation, symbols and white space are allowed only where they belong
to no script: ASCII, Latin-1, the general punctuation and symbol blocks, CJK punctuation, emoji, and the blocks of the
allowed scripts.  A Thai digit, a Devanagari danda, a Kangxi radical or a circled ideograph belongs to its script and
is dropped with it.  Emoji variation selectors, the keycap mark and tag characters are kept.  Special and added tokens
are always kept.  Bytes that do not form whole characters are judged by the assigned characters they could still
become: a trailing partial sequence is kept only if one of them is allowed (unassigned and private-use code points do
not count), and a token made of continuation bytes alone is kept, since it can only finish a character whose start
was allowed.  Head rows past the tokenizer's vocabulary (padding) are dropped.

Writes ``<out>.json`` (the rule, counts per script, the kept ids), ``<out>.npy`` (a bool array, one per head row) and
``<out>.ids.txt`` (the kept ids, one a line: Strata's ``--vocab-keep``) and ``<out>.guard.txt`` (Strata's guard of
characters written a byte at a time, below).

The guard.  A byte-level vocabulary has a token for each lone byte, and every letter can be written as its bytes.
Some lead bytes start both allowed and dropped letters (e3 starts Hangul compatibility jamo and CJK extension A, ea
starts Hangul syllables and Yi), so they cannot be dropped, and the kept tokens can still spell a dropped letter.  The
guard closes that at run time: once the text so far ends in an unfinished character, the next token may not go on
with bytes that make a character no allowed one starts with.  It lists, for each such unfinished state, the tokens that
lead into it and the tokens it forbids:
    S <k> <hex>             state k: the text ends in these bytes of an unfinished character
    T <k> <id> ...          tokens that leave the text in state k, whatever came before them
    X <j> <k> <id> ...      tokens of continuation bytes alone that take state j to state k
    F <k> <id> ...          tokens never picked in state k
Every other token leaves the text in no state.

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
# Blocks whose digits, punctuation and symbols belong to no script.
NEUTRAL_BLOCKS: List[Tuple[int, int]] = [
    (0x0000, 0x00FF),    # ASCII, Latin-1 (« » ° × used in Russian and English text)
    (0x2000, 0x2BFF),    # general punctuation .. miscellaneous symbols and arrows (№ ℃ ① → ★ ✓)
    (0x2E00, 0x2E7F),    # supplemental punctuation
    (0x3000, 0x303F),    # CJK punctuation used in Korean (「」『』〈〉)
    (0x3200, 0x33FF),    # enclosed and squared letters (㈜ ㎏ ㎡), ideographic and kana ones excluded by name
    (0xFE10, 0xFE1F), (0xFE30, 0xFE6F),  # vertical, compatibility and small forms
    (0xFF00, 0xFF65), (0xFFE0, 0xFFEF),  # fullwidth punctuation and signs
    (0x1F000, 0x1FBFF),  # emoji and other pictographs, regional indicators
]
# Marks and formats that carry no script: emoji variation selectors, keycap, tags.
NEUTRAL_MARKS: List[Tuple[int, int]] = [(0x20D0, 0x20FF), (0xFE00, 0xFE0F), (0xE0000, 0xE007F), (0xE0100, 0xE01EF)]
# A symbol in a neutral block that still writes a script (circled ideograph, squared katakana).
SCRIPT_WORDS = ("IDEOGRAPH", "KATAKANA", "HIRAGANA", "BOPOMOFO", "KANGXI", "CJK STROKE")
# The blocks of each allowed script, where its own digits and signs are kept.
SCRIPT_BLOCKS: Dict[str, List[Tuple[int, int]]] = {
    "hangul": [(0x1100, 0x11FF), (0x3130, 0x318F), (0xA960, 0xA97F), (0xAC00, 0xD7FF)],
    "latin-ascii": [],
    "latin-extended": [(0x100, 0x24F), (0x1E00, 0x1EFF)],
    "russian": [(0x400, 0x4FF)],
    "cyrillic": [(0x400, 0x52F)],
    "kana": [(0x3040, 0x30FF), (0x31F0, 0x31FF), (0xFF66, 0xFF9F)],
    "cjk": [(0x2E80, 0x2FDF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF)],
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
        self.own_blocks = [r for a in allow for r in SCRIPT_BLOCKS[a]]

    @staticmethod
    def _within(cp: int, ranges: List[Tuple[int, int]]) -> bool:
        return any(lo <= cp <= hi for lo, hi in ranges)

    def char_ok(self, cp: int) -> bool:
        cat = unicodedata.category(chr(cp))
        if cat in ("Cn", "Co", "Cs"):
            return False  # unassigned, private use, surrogate: nothing a model should write
        if cat[0] in "LM":
            return any(t(cp) for t in self.tests) or (cat[0] == "M" and self._within(cp, NEUTRAL_MARKS))
        if self._within(cp, self.own_blocks) or self._within(cp, NEUTRAL_MARKS):
            return True
        if not self._within(cp, NEUTRAL_BLOCKS):
            return False  # a digit, sign or punctuation of another script
        name = unicodedata.name(chr(cp), "")
        return not any(w in name for w in SCRIPT_WORDS)

    @staticmethod
    def prefix_range(data: bytes) -> Tuple[int, int]:
        lead = data[0]
        width, cp = (4, lead & 0x07) if lead >= 0xF0 else (3, lead & 0x0F) if lead >= 0xE0 else (2, lead & 0x1F)
        for b in data[1:]:
            cp = (cp << 6) | (b & 0x3F)
        free = width - len(data)
        lowest = {2: 0x80, 3: 0x800, 4: 0x10000}[width]  # shorter forms are not valid UTF-8
        return max(cp << (6 * free), lowest), min(((cp + 1) << (6 * free)) - 1, 0x10FFFF)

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


def _width(lead: int) -> int:
    return 2 if lead < 0xE0 else 3 if lead < 0xF0 else 4 if lead < 0xF8 else 0


def build_guard(judge: Judge, token_bytes: Dict[int, bytes]) -> Tuple[str, Dict[str, int]]:
    """The guard's text (see the module's doc) for the kept tokens token_bytes."""
    def is_cont(b: int) -> bool:
        return 0x80 <= b < 0xC0

    def tail(data: bytes) -> Optional[bytes]:
        j = len(data) - 1
        while j >= 0 and is_cont(data[j]) and len(data) - j <= 3:
            j -= 1
        if j < 0 or data[j] < 0xC0:
            return None
        w = _width(data[j])
        return data[j:] if w and len(data) - j < w else None

    def finishes(state: bytes, conts: bytes) -> Optional[int]:
        """The character state + conts completes, if it is one."""
        q = state + conts[:_width(state[0]) - len(state)]
        try:
            return ord(q.decode("utf-8"))
        except UnicodeDecodeError:
            return None   # overlong or surrogate: the text is broken there, no letter

    tails: Dict[bytes, List[int]] = {}
    conts_lead: List[Tuple[int, bytes, bool]] = []   # (token, its leading continuation bytes, whether that is all)
    for tid, data in token_bytes.items():
        k = 0
        while k < len(data) and is_cont(data[k]):
            k += 1
        if k:
            conts_lead.append((tid, data[:k], k == len(data)))
        if k < len(data):
            t = tail(data)
            if t is not None:
                tails.setdefault(t, []).append(tid)
    states = list(tails)
    seen = set(states)
    forbid: Dict[bytes, List[int]] = {}
    moves: Dict[bytes, Dict[bytes, List[int]]] = {}
    i = 0
    while i < len(states):
        p = states[i]
        i += 1
        need = _width(p[0]) - len(p)
        bad = forbid.setdefault(p, [])
        for tid, c, whole in conts_lead:
            if len(c) >= need:
                cp = finishes(p, c)
                if cp is not None and not judge.char_ok(cp):
                    bad.append(tid)
            elif whole:   # still unfinished after it
                q = p + c
                if not judge.prefix_ok(q):
                    bad.append(tid)
                else:
                    moves.setdefault(p, {}).setdefault(q, []).append(tid)
                    if q not in seen:
                        seen.add(q)
                        states.append(q)
            # continuation bytes, then another character: the unfinished one is broken, nothing is written
    # keep the states that forbid something, themselves or through the states they lead to
    risky = {p for p in states if forbid.get(p)}
    grew = True
    while grew:
        grew = False
        for p, to in moves.items():
            if p not in risky and any(q in risky for q in to):
                risky.add(p)
                grew = True
    order = sorted(risky, key=lambda b: (len(b), b))
    num = {p: k + 1 for k, p in enumerate(order)}
    lines = ["# strata vocab guard v1: S state bytes, T tokens into a state, X j k moves, F forbidden"]
    lines += [f"S {num[p]} {p.hex()}" for p in order]
    lines += [f"T {num[p]} " + " ".join(map(str, sorted(tails[p]))) for p in order if tails.get(p)]
    for p in order:
        for q, ids in sorted(moves.get(p, {}).items()):
            if q in risky:
                lines.append(f"X {num[p]} {num[q]} " + " ".join(map(str, sorted(ids))))
    lines += [f"F {num[p]} " + " ".join(map(str, sorted(forbid[p]))) for p in order if forbid.get(p)]
    counts = {"states": len(order), "forbidden_pairs": sum(len(forbid.get(p, [])) for p in order),
              "tokens_into_states": sum(len(tails.get(p, [])) for p in order)}
    return "\n".join(lines) + "\n", counts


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
        "rule": "letters and marks must be in an allowed script; digits, punctuation, symbols and spaces only "
                "where they belong to no script or to an allowed one; partial bytes kept only if an assigned allowed "
                "character can follow; special tokens kept; padding rows dropped",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out.with_suffix(".npy"), keep)
    # Strata's --vocab-keep reads token ids apart by white space
    args.out.with_suffix(".ids.txt").write_text("\n".join(str(int(i)) for i in np.flatnonzero(keep)) + "\n",
                                                encoding="ascii")
    kept_bytes = {int(tid): bytes(to_byte[c] for c in text) for text, tid in spec["model"]["vocab"].items()
                  if keep[int(tid)] and int(tid) not in special}
    guard, guard_counts = build_guard(judge, kept_bytes)
    args.out.with_suffix(".guard.txt").write_text(guard, encoding="ascii")
    summary["guard"] = guard_counts
    summary["kept_ids"] = [int(i) for i in np.flatnonzero(keep)]
    args.out.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    shown = {k: v for k, v in summary.items() if k != "kept_ids"}
    shown["dropped_by_script"] = dict(list(dropped.most_common())[:15])
    shown["dropped_examples"] = {k: examples[k][:5] for k in list(shown["dropped_by_script"])[:8]}
    print(json.dumps(shown, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
