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
  278 MiB of VRAM.
- `STRATA_QWEN4_DRAFT_HEAD2=1` (PolyStrata's own; changed here to work with a separate MTP file, `--draft-model`). A
  2-bit copy of the output matrix for the MTP block's guesses, so a guess can be any token and not only one of the
  first 131,072. Greedy and sampling. 152 MiB of VRAM.

The two copies of the output matrix take about 430 MiB, so a 16 GB card keeps about 250 fewer experts in VRAM
(7,053 to about 6,800 with QB2-NVFP4). The numbers above include that.

## What else this branch carries

- `--vocab-keep FILE` and its guard: limit the output to the tokens listed in a file.
- `STRATA_POLY_BELL_ROWS`: the doorbell's row limit for batch MTP.
- `STRATA_POLY_MAIN_VRAM_LIMIT_MIB`: a VRAM budget set by a host application.

## Where the time went

One decode step of QB2-NVFP4 on the RTX 5060 Ti (MTP, doorbell, about 3.4 rows a pass) took 17.8 ms, measured with
Nsight Systems. About 2 ms of it had no kernel running. A quarter of that was the copy of the rows' scores to the
host and the host's search of them, which is what the first switch removes.
