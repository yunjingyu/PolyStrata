# Keeping Qwen4's output to a few languages

Qwen4 sometimes writes a word of another script into an answer, such as a Thai or Vietnamese word in the middle of a
Korean sentence. This branch lets `strata-poly` give only the tokens you allow. The model still reads every language:
the limit is on what it can write.

There are two ways to use it.

- **At run time**, on any Qwen4 GGUF: `--vocab-keep FILE`, where FILE lists the token ids to keep.
- **In the file**: a GGUF whose output head holds only the kept rows. It is smaller, and the limit cannot be turned off.

Both put only the kept rows of the output matrix on the card. Every other token's score is set to minus infinity,
so neither greedy picks, sampling nor the MTP draft can choose it.

Cutting rows alone is not enough. Qwen4's vocabulary is byte-level, so any letter can also be written one byte at a
time, and some lead bytes are shared: `e3` starts both Hangul compatibility jamo (ㄱ) and rare Han (CJK extension A),
`ea` starts both Hangul syllables and Yi. Those pieces must stay. A **guard** closes the gap at run time: when the
text so far ends in an unfinished character, the engine forbids the next tokens that would finish it as a letter
outside the allowed scripts. Both ways load the guard with the list.

## Build

The branch builds as the main branch does. See [BACKENDS.md](BACKENDS.md). It is CUDA-only for now: on Metal,
`--vocab-keep` and pruned files stop with an error.

## 1. Make a list of tokens to keep

`tools/vocab/build_vocab_script_mask.py` sorts the tokenizer's tokens by the scripts of their letters:

```
python tools/vocab/build_vocab_script_mask.py \
    --tokenizer path/to/Qwen4-35B-A3B \
    --head-rows 248320 \
    --allow hangul,latin-ascii,russian \
    --out masks/ko-en-ru
```

It keeps:

- every token whose letters and marks are all in the allowed scripts
- every token whose other characters (digits, punctuation, symbols, emoji, whitespace) belong to no script, or to an
  allowed one: ASCII, Latin-1, the general punctuation and symbol blocks, CJK punctuation, emoji. A Thai digit, a
  Devanagari danda or a circled ideograph belongs to its script and goes with it.
- the special tokens

A piece that starts a character (its first bytes) is kept if some assigned character it could become is allowed. A
piece that only ends a character begun in an earlier token is kept; the guard decides at run time whether it may
follow. Rows past the tokenizer's vocabulary (padding) are dropped. The tool writes four files:

- `ko-en-ru.ids.txt`: one id per line, for `--vocab-keep`
- `ko-en-ru.guard.txt`: the guard (below)
- `ko-en-ru.npy`: one true/false per row
- `ko-en-ru.json`: counts per script and examples of what was dropped

The scripts it knows are `hangul`, `latin-ascii`, `latin-extended`, `russian`, `cyrillic`, `kana` and `cjk`. For
Qwen4's 248,320 rows, `hangul,latin-ascii,russian` keeps 153,927 rows. Greek letters and accented Latin (é, ü) are
dropped by that choice. Add `latin-extended` if you need them.

## 2a. Use the list at run time

```
strata-poly --serve --model Qwen4-35B-A3B-QB2-Mixed-00001-of-00002.gguf --vocab-keep masks/ko-en-ru.ids.txt
```

At load the engine prints:

```
strata-poly: the vocab guard (masks/ko-en-ru.guard.txt): 63 states, 4333 tokens they forbid
strata-poly: the output gives 153927 of 248320 tokens (--vocab-keep)
```

The guard beside the list (`<x>.guard.txt` for `<x>.ids.txt`) is read with it. `--vocab-guard FILE` names another,
and `--vocab-guard none` runs without one.

## 2b. Or cut the head in the file

`tools/vocab/prune_gguf_output_vocab.py` rewrites the split that holds `output.weight` with the kept rows only. The
rows keep their type and bytes. It hard-links the other splits, so the copy takes only the first split's space.

```
python tools/vocab/prune_gguf_output_vocab.py \
    --gguf Qwen4-35B-A3B-QB2-Mixed-00001-of-00002.gguf \
    --keep masks/ko-en-ru.ids.txt \
    --out-dir Qwen4-35B-A3B-QB2-Mixed-KoEnRu \
    --name Qwen4-35B-A3B-QB2-Mixed-KoEnRu
```

The kept ids go into the file's metadata as `<arch>.output_token_ids` (an INT32 array, in rising order), the guard
beside the list as `<arch>.output_guard` (a string), and `split.tensors.count` stays the same. A pruned file loads
with no option:

```
strata-poly: the vocab guard (output_guard): 63 states, 4333 tokens they forbid
strata-poly: the output gives 153927 of 248320 tokens (output_token_ids)
```

`--vocab-keep` on a pruned file keeps the tokens that are in both.

## The guard

`ko-en-ru.guard.txt` is a small text file (26 KB for ko/en/ru). Each line is one of:

```
S <k> <hex>          state k: the text ends in these bytes of an unfinished character
T <k> <id> ...       tokens that leave the text in state k, whatever came before them
X <j> <k> <id> ...   tokens of continuation bytes alone that take state j to state k
F <k> <id> ...       tokens never picked in state k
```

Any other token leaves the text in no state. For ko/en/ru there are 63 states and 4,333 forbidden (state, token)
pairs. The tool checks every assigned code point. With the list alone, kept pieces can still spell 94,835 letters
of other scripts byte by byte. With the guard, they can spell none, and every allowed character still has a path.

## What changed in the engine

- `Engine::upload_head()` reads `output_token_ids` or `--vocab-keep` and uploads only the kept rows of the output matrix.
- `Engine::head_lin()` multiplies the hidden state by those rows into a scratch buffer. The `head_spread` kernel then
  writes the scores into a full-vocabulary row and fills the rest with minus infinity. Everything that reads logits
  works unchanged.
- The MTP draft heads and DFlash2's head use the kept rows below their own row limit, and their picks map back to
  token ids.
- The GGUF reader keeps every entry of `*.output_token_ids`. Other numeric arrays over 1,024 entries are still sampled
  to 64.
- The guard: each sequence keeps its state, updated as its tokens are read (`eval`, `read`, `keep` after a
  window, `step` and `keep_step`). It is reset by `reset` and `load_state`, and copied by `copy_seq`. Before the
  scores are picked, each row's state goes to the card, and the `guard_mask` kernel sets the forbidden tokens of
  that state to minus infinity. The kernel's grid is fixed, so the one-token output graph replays it. The draft
  blocks are not guarded; a draft they make goes through the guarded check.

## Measured

RTX 5060 Ti 16 GB, Qwen4-35B-A3B QB2-Mixed, pruned to Korean, English and Russian:

- The head on the card went from 397.9 to 246.6 MiB, room the expert cache takes.
- Decode speed was the same as the full head within run-to-run spread (30 prompts, MTP on).
