# Qwen4: three speed switches

This branch (`qwen4-up`) follows PolyStrata's main branch and adds a few Qwen4 changes. Three environment switches
add 6% with greedy decoding and 4% with sampling on top of MTP and the doorbell (the doorbell is on by default here).

Qwen4-35B-A3B QB2-NVFP4 with its separate MTP file, RTX 5060 Ti 16 GB, three hard prompts, 1,024 tokens an answer,
27 answers for each number:

| | MTP + doorbell | + the three switches | Gain |
|---|---|---|---|
| Greedy | 171 tok/s | 182 tok/s | +6% |
| Sampling (temperature 1.0, top-p 0.95, top-k 20) | 156 tok/s | 162 tok/s | +4% |

A sampled answer's speed moves with what it draws, so the sampling row is good to about one and a half points.

## The switches

Set them before starting `strata-poly` (or the server that starts it):

```
STRATA_POLY_CARD_PICKS=1
STRATA_POLY_LM_HEAD_SM120=1
STRATA_QWEN4_DRAFT_HEAD2=1
```

- `STRATA_POLY_CARD_PICKS=1` (added in this branch). Without it, a model with an MTP block copies the scores of every
  token of every row of a verify pass to the host, 4 MB for four rows of Qwen4's 248,320 tokens, and the host searches
  them. With it the GPU picks the next token itself when decoding is greedy. With sampling it sends each row's highest
  scores only (128 tokens or more, every token within a whole number of logits of the row's highest), and the sampler
  draws from those the token it would have drawn from the full row: same top-k, top-p, min-p, temperature, and the
  repeat, frequency and presence penalties. If a list cannot settle a row, the host fetches that row's scores; in the
  runs above that never happened. A logit bias, top-k 0 or top-k over 64, or a penalty that raises a score keeps the
  full copy.
- `STRATA_POLY_LM_HEAD_SM120=1` (PolyStrata's own). The bit-plane output head for RTX 50 cards. It gives the most
  likely token only, so it works for greedy decoding and needs the switch above when the model has an MTP block.
  278 MiB of VRAM. With `--vocab-keep` it holds the kept tokens' rows only (172 MiB for 153,927 tokens) and leaves out
  on the card the tokens the vocab guard forbids.
- `STRATA_QWEN4_DRAFT_HEAD2=1` (PolyStrata's own; changed here to work with a separate MTP file, `--draft-model`). A
  2-bit copy of the output matrix for the MTP block's guesses, so a guess can be any token and not only one of the
  first 131,072. Greedy and sampling. 152 MiB of VRAM. It reads a Q6_K output matrix, or a Q8_0 one as Unsloth's files
  have it, and with `--vocab-keep` the kept tokens' rows (94 MiB for 153,927 tokens). Korean needs it most: in a Korean
  paragraph 69 of 116 tokens were past the first 131,072, in an English one none.

The two copies of the output matrix take about 430 MiB, so a 16 GB card keeps about 250 fewer experts in VRAM
(7,053 to about 6,800 with QB2-NVFP4). The numbers above include that.

## A fourth switch: the MTP block's guesses recorded

```
STRATA_QWEN4_DRAFT_GRAPH=1
```

A guess of Qwen4's MTP block is some forty kernels of a few microseconds each, and the host handed them to the GPU
one by one, slower than the GPU ran them. With the switch a guess is three recordings (up to the router, the shared
expert, after the routed experts with the 2-bit head's pick), replayed with one call each, as a decode pass records a
layer the host routes. Greedy and sampling; no VRAM.

Also in this branch, with no switch: the hyper-connection's norm kernel loads its norm weights while it waits for the
kernel before it (`STRATA_QWEN4_GR_NORM_AHEAD=0` turns that off). The results are the same bit for bit.

Both together, with the three switches above already on (same card, model and prompts, greedy, 27 answers each, one
executable with the two turned off and on):

| | Off | On | Change |
|---|---|---|---|
| A decode step | 16.04 ms | 15.74 ms | -1.9% |
| Speed | 179.9 tok/s | 182.5 tok/s | +1.5% |

A guess went from 901 to 813 microseconds and the norm kernel from 7.2 to 5.5. Which guesses are right changes from
run to run, so the time of a step is the steadier of the two rows.

## Everything on: a run config

The server (`terminal/serve/server.py`) hands the engine a config's `"args"` and `"env"`. With the four switches, a
separate MTP file and the output limited to Korean, English and Russian, the model's `strata-<model>.json` holds:

```json
"args": ["--model", "QB2-NVFP4/Qwen4-35B-A3B-QB2-NVFP4-00001-of-00002.gguf",
         "--draft-model", "MTP/mtp-Qwen4-35B-A3B-QB2-4Q.gguf",
         "--vocab-keep", "vocab/ko-en-ru.ids.txt",
         "--max-context", "38836", "--kv", "fp16", "--window", "6",
         "--expert-profile", "expert-use.txt", "--conversation-cache-mib", "auto"],
"env": {"STRATA_POLY_CARD_PICKS": "1", "STRATA_POLY_LM_HEAD_SM120": "1",
        "STRATA_QWEN4_DRAFT_HEAD2": "1", "STRATA_QWEN4_DRAFT_GRAPH": "1"}
```

The files are in [BaireDon/Qwen4-35B-A3B-QB2-GGUF](https://huggingface.co/BaireDon/Qwen4-35B-A3B-QB2-GGUF). The
doorbell needs no switch. One Korean chat question with thinking on, sampled (temperature 0.7, top-p 0.8, top-k 20),
three answers a model, RTX 5060 Ti 16 GB, this config:

| Model | Tokens/s | MTP acceptance |
|---|---|---|
| QB2-NVFP4 | 146.5 | 0.54 |
| GSQ IQ3_XXS (its own MTP block) | 165.4 | 0.56 |
| Unsloth UD-Q4_K_M (Unsloth's MTP file) | 119.2 | 0.62 |

## What else this branch carries

- `--vocab-keep FILE` and its guard: limit the output to the tokens listed in a file. The four switches stay on with
  it: the bit-plane head and the 2-bit head are made of the kept rows, and the guard's forbidden tokens are left out
  on the card.
- `STRATA_POLY_BELL_ROWS`: the doorbell's row limit for batch MTP.
- `STRATA_POLY_MAIN_VRAM_LIMIT_MIB`: a VRAM budget set by a host application.
- `STRATA_POLY_BELL_QUERY_EVERY=N`: for profiling only. The doorbell's wait loop asks the GPU whether the pass is
  done on every spin, some 400,000 times a second, and Nsight Systems drops kernel records under that many API
  calls; `4096` keeps a whole answer's trace. It makes a step about 5% longer.

## Where the time went

One decode step of QB2-NVFP4 on the RTX 5060 Ti (MTP, doorbell, about 3.4 rows a pass) took 17.8 ms, measured with
Nsight Systems. About 2 ms of it had no kernel running. A quarter of that was the copy of the rows' scores to the
host and the host's search of them, which is what the first switch removes.
