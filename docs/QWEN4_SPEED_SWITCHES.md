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

- `STRATA_POLY_CARD_PICKS=1` enables GPU token selection for greedy decoding and sampling. The host still handles a full row if needed, for example with logit bias, top-k 0 or top-k above 64.
- `STRATA_POLY_LM_HEAD_SM120=1` enables PolyStrata’s optimized greedy output head on RTX 50 series cards. Use it with the first switch. It supports `--vocab-keep`.
- `STRATA_QWEN4_DRAFT_HEAD2=1` enables PolyStrata’s alternate draft head. This branch adds support for separate MTP files and filtered vocabularies. It works with greedy decoding and sampling.

Allow about 430 MiB of extra VRAM for the two optional heads. The benchmarks above include that cost.

## A fourth switch: the MTP block's guesses recorded

```
STRATA_QWEN4_DRAFT_GRAPH=1
```

Set the fourth switch to replay the MTP draft with CUDA graphs. Both greedy decoding and sampling are supported.

A separate normalization optimization is on by default. Set `STRATA_QWEN4_GR_NORM_AHEAD=0` to turn it off.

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

- `--vocab-keep FILE` restricts output to the listed vocabulary. Keep the matching guard beside the file. All four switches work with this option.
- `STRATA_POLY_BELL_ROWS`: the doorbell's row limit for batch MTP.
- `STRATA_POLY_MAIN_VRAM_LIMIT_MIB`: a VRAM budget set by a host application.
- `STRATA_POLY_BELL_QUERY_EVERY=N` is for profiling. A value of `4096` allowed tracing a full answer in Nsight Systems but added about 5% to step time.

## Where the time went

A Qwen4 QB2-NVFP4 decode step on RTX 5060 Ti included about 2 ms with no GPU kernel running. Host-side token selection and transfers accounted for about a quarter of that gap.
