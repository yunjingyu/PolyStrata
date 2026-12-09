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

RTX 5060 Ti 16 GB, Ryzen 9 9950X, Windows. Qwen4-35B-A3B QB2 builds, 8 Korean/English/Russian prompts, greedy, up to
512 tokens, MTP on. Each run's speed is evened out to an MTP acceptance of 0.693: one line per run of milliseconds per
token against acceptance, with a shared slope.

| Model | stock | doorbell | gain |
|---|---|---|---|
| QB2-NVFP4 | 114.0 | 132.6 | +16% |
| QB2-Mixed | 114.8 | 135.7 | +18% |
| QB2-Mixed-KoEnRu | 113.9 | 142.5 | +25% |

The router wait went from about 2.1–2.3 to 0.2–0.3 ms per token. Turning it on for single tokens only gave nothing (112.1 vs
112.4 tokens/s, not evened out), because the verify windows were still routed on the host.

Answers are not bit-identical to the stock engine's. The GPU routes with its own `expf`, and the doorbell's buffers take
a few expert slots of VRAM, so a few experts run on the other side. Greedy answers part at near-ties. In our runs the
text stayed equally fluent, and the quality was not measured separately.

Not tested: AMD (HIP), long contexts, thinking mode, `--batch`.
