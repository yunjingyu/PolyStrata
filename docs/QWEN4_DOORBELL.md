# The doorbell for Qwen4, including MTP verify

## What it fixes

On a single GPU with some experts offloaded, Qwen4 could spend more than 2 ms per token waiting for routing. The delay also affected the multi-token windows used to verify MTP drafts.

## What this branch changes

- `STRATA_QWEN4_BELL=1` enables Qwen4 support for PolyStrata’s doorbell.
- `STRATA_POLY_BELL_WINDOW=1` extends it to verification windows of up to eight tokens on a single GPU.
- The engine reports the active mode when loading the model.

Both switches are off by default, so the default path is unchanged.

This branch is built on `qwen4-vocab-keep`, so it also has `--vocab-keep` and loads files with a cut output head
(see [QWEN4_VOCAB_KEEP.md](QWEN4_VOCAB_KEEP.md)).

## Use

```
set STRATA_QWEN4_BELL=1
set STRATA_POLY_BELL_WINDOW=1
strata-poly --serve --model Qwen4-35B-A3B-QB2-Mixed-00001-of-00002.gguf --max-context 77672
```

On Linux, `STRATA_QWEN4_BELL=1 STRATA_POLY_BELL_WINDOW=1 strata-poly ...`. At load you should see:

```
strata-poly: the doorbell: a token or a window of up to 8 routed on the card, the host computing the experts outside VRAM it lacks
```

and the end-of-answer line shows `router wait` near 0.1 ms/token instead of about 2 ms.

## Measured

Qwen4-35B-A3B `QB2-Mixed-KoEnRu` ([model card](https://huggingface.co/BaireDon/Qwen4-35B-A3B-QB2-GGUF)). MTP on, thinking off, up to 1,024 new tokens. One `--serve` engine stays up for the whole run. A
first pass over the prompts warms the expert cache and is not counted.

| | RTX 5060 Ti 16 GB | RTX 3090 24 GB |
|---|---|---|
| Official sampling (temperature 1.0, top_k 20, top_p 0.95), at MTP acceptance 0.70: stock → doorbell | 140 → 149 tok/s | 152 → 170 tok/s |
| Greedy, 5 prompts: stock → doorbell | 119.5 → 128.0 tok/s | 152.0 → 173.1 tok/s |
| Best single answer with the doorbell | 167 tok/s | 196 tok/s |

A lower temperature such as 0.7 usually raises MTP acceptance over the official 1.0, so speeds sit closer to the top of
these numbers. MTP acceptance moves with the text, and the speed with it (about 1 ms per token for each 0.1 of acceptance), so the
official-sampling row reads each run's line of speed against acceptance at 0.70. Each official-sampling run is 5
prompts, 6 counted passes with their own seeds.

The router wait goes from about 2.1–2.5 to 0.1–0.3 ms per token. Turning the doorbell on for single tokens only gave
nothing (112.1 vs 112.4 tokens/s), because the verify windows were still routed on the host.

Greedy outputs can diverge at near-ties. Over 30
greedy prompts the MTP acceptance was 0.658 without and 0.639 with the doorbell, within the spread between prompts
(on the two prompts whose answers stayed identical: 0.684 and 0.695). Quality was not measured separately.

Not tested: AMD (HIP), long contexts, thinking mode, `--batch`.
