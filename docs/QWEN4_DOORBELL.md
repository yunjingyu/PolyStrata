# The doorbell for Qwen4, including MTP verify

## What it fixes

When some of Qwen4's routed experts are not in VRAM, stock `strata-poly` routes every MoE layer on the CPU. The GPU
copies the router's scores to the host. The host waits for them, picks the experts and launches them. That is 40
round trips per forward pass, and the GPU sits idle during each one. It also means a token's layers cannot be one CUDA
graph.

The engine already has a "doorbell" for this, written for Inkling 2:

- The GPU routes by itself and runs the experts it holds.
- It rings the host only with the experts it lacks.
- The host's threads compute those while the GPU goes on.
- The GPU adds their sum before the layer's tail.

Two things kept Qwen4 from using it:

- `bells()` was false for Qwen4.
- `bell_on()` took a window of several tokens only with a second GPU (`--expert-gpu`). Verifying MTP drafts is such a
  window, and with MTP most of the model's passes are verify passes.

## What this branch changes

- `Qwen4::bells()` returns true when `STRATA_QWEN4_BELL=1`.
- `bell_on()` takes a window of up to 8 tokens when `STRATA_POLY_BELL_WINDOW=1`. The host computes the missing experts
  of every row, as it already did for the second GPU (the ring and `bell_job()` were written for several rows).
- In `run()`, a window that rings the doorbell runs whole on the GPU. It does not use the halves path or the host's
  routing of its rows.
- At load the engine prints which mode is on.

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

Qwen4-35B-A3B `QB2-Mixed-KoEnRu` ([model card](https://huggingface.co/BaireDon/Qwen4-35B-A3B-QB2-GGUF)), Ryzen 9 9950X,
DDR5-5400, Windows, MTP on, thinking off, up to 1,024 new tokens. One `--serve` engine stays up for the whole run: a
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

On the 5060 Ti about 5% of the expert lookups still go to the CPU, and the card waits for their sum at each layer; that
is most of what is left. On the 3090 nearly every expert is in VRAM.

Answers are not bit-identical to the stock engine's. The GPU routes with its own `expf`, and the doorbell's buffers take
a few expert slots of VRAM, so a few experts run on the other side. Greedy answers part at near-ties. Over 30
greedy prompts the MTP acceptance was 0.658 without and 0.639 with the doorbell, within the spread between prompts
(on the two prompts whose answers stayed identical: 0.684 and 0.695). Quality was not measured separately.

Not tested: AMD (HIP), long contexts, thinking mode, `--batch`.
