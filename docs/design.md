# Design, measurements and validation

This document holds the detail behind the README: what each option does and costs, how the
engine works, how the code is laid out, and how it was validated. All measurements are from one
machine, an M5 Max with 128 GB.

## Measurements

All figures were measured on this machine. They vary by 10–20% with how warm the machine is:
the GPU slows under sustained load.

**Baseline** (no options), measured on 2026-12-20 against llama.cpp build `f863e4313`
(`llama-server`, all layers on the GPU) and against v0.2.0 of this server: a chat prompt of
source code, then 160 greedy tokens, the programs run one after the other on each file with
40-second pauses. llama.cpp loads Q4_K_XL directly and Q8_K_XL through the converted copy
described under Validation.

| File, prompt | Prompt processing | v0.2.0 | llama.cpp | Generation afterwards | v0.2.0 | llama.cpp |
|---|---|---|---|---|---|---|
| Q8_K_XL, 2.4K tokens | 4,490–4,680 tok/s | 3,070–3,140 | 760–780 | 92 tok/s | 92 | 40–41 |
| Q8_K_XL, 40K tokens | 3,610 tok/s | 2,590 | 372 | 73 tok/s | 73 | 30–32 |
| Q8_K_XL, 100K tokens | 2,215 tok/s | 1,720 | 236 | 51–53 tok/s | 50–53 | 21–23 |
| Q4_K_XL, 2.4K tokens | 4,630–4,730 tok/s | 3,090–3,140 | 740–790 | 93 tok/s | 92 | 46–48 |
| Q4_K_XL, 40K tokens | 3,630 tok/s | 2,600 | 375 | 74 tok/s | 73 | 33–36 |
| Q4_K_XL, 100K tokens | 2,220 tok/s | 1,720 | 238 | 51–53 tok/s | 50–54 | 23–25 |

With `--precise` (Q8_K_XL) prompts run at 3,300–3,340 tok/s at 2.4K tokens and 2,760 at 40K,
and generation at 70 and 58 tok/s. With `--low-mem` (Q4_K_XL) prompts run at 2,320–2,340 and
2,300 tok/s; generation is as in the table. A 17.6K-token prompt runs at 4,250–4,380 tok/s
(v0.2.0: 3,010–3,070).

A follow-up turn that adds ~200 tokens to a cached 40K-token conversation takes 0.23–0.25 s
before the first token (v0.2.0: 0.34 s; `--precise` 0.31 s; `--low-mem` 0.62 s); 100 new tokens
on a short conversation take about 0.17 s and 40 tokens 0.12–0.14 s. Sending the same prompt
again takes a few milliseconds.

**Generation slows as the context grows**, because 8 of the 48 block evaluations per token use
full attention and read the cached keys and values of every position. In real agent sessions it
ran at about 83 tok/s at 15K tokens, 51–54 at 100K and 42–46 at 120–155K. `--draft-model` and
`--kv8` both attack that; see below.

## Model files and memory

Memory is the process footprint after a 2.4K-token request; generation and prompt speed are from
the same request (no draft model):

| File | Generation | Prompt, 2.4K tokens | Memory | with `--low-mem` | with `--precise` |
|---|---|---|---|---|---|
| UD-Q8_K_XL | 92 tok/s | 4,520–4,610 tok/s | 47 GB | 32 GB | 63 GB |
| UD-Q4_K_XL | 91–92 tok/s | 4,510–4,590 tok/s | 47 GB | 25 GB | 63 GB |
| UD-Q4_K_M | 92 tok/s | 4,600–4,620 tok/s | 47 GB | 30 GB | 63 GB |
| Uncensored-AD-Q4_K | 88–89 tok/s | 4,450–4,640 tok/s | 46 GB | 24 GB | 67 GB |
| UD-Q2_K_XL | 92–93 tok/s | 4,530–4,650 tok/s | 39 GB | 18 GB | 60 GB |

- **The smaller files are not faster.** Prompt processing uses 8-bit (or 16-bit) copies of the
  weights whatever the file holds, and at generation the experts are only about half of what is
  read per token; the rest is attention weights and the output head, which generation reads as
  8-bit copies with every file. What the smaller files save is disk space and, with `--low-mem`,
  memory.
- **By mode:** `--low-mem` prompts run at 2,290–2,390 tok/s with every file and generation is
  unchanged; `--precise` prompts run at 3,220–3,320 tok/s and generation at 69–73 tok/s.
- **Context** adds about 5 GB at 100K tokens (52 GB with Q4_K_XL, where v0.2.0 took 74 GB).
- The server warns at start-up when the Mac has less than 60 GB (80 GB with `--precise`) and
  `--low-mem` was not given, or less than 30 GB with it.

## Running the server

Endpoints: `/v1/chat/completions` (streaming, tools, `reasoning_content`), `/v1/completions`,
`/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/apply-template`. One request runs at a
time; others queue. Each request is logged with its prompt and generation speed.

The server listens on localhost only by default. `--api-key` adds a bearer-token check, but it
is a plain HTTP server meant for local use: put it behind a proxy before exposing it to a network.

`./run.sh [options]` rebuilds if sources changed and then starts the server. Without `--model`
the server looks at `$INKLING_MODEL`, then for `Inkling-2-Mini-UD-Q8_K_XL.gguf` in `./models/`
or next to this folder.

## Images

Start the server with the model's image encoder (`--mmproj models/Inkling-2-Mini-mmproj-BF16.gguf`,
0.6 GB; the Q8_0 and F16 variants load too) and send images as base64 `data:` URLs in the usual
OpenAI form:

```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
  {"type": "text", "text": "What is in this picture?"}]}
```

Anthropic-style parts (`{"type": "image", "source": {"type": "base64", "data": "..."}}`) are
accepted as well. Any format macOS can decode works (JPEG, PNG, HEIC, WebP, …). An image costs
one token per 40 × 40 pixels, so 208 tokens for 640 × 488; images above `--image-max-tokens`
(default 1024, about 1280 × 1280) are scaled down first. Encoding takes 22 ms for 208 tokens and
about 0.2 s for 1,000; after that the image is part of the cached conversation, so follow-up
turns do not pay for it again.

## Options in detail

### The three ways to process a prompt

| | Weights used for prompts | Prompt speed, 2.4K / 40K tokens | Output |
|---|---|---|---|
| default | 8-bit copies of experts and attention projections, kept | 4,500–4,700 / 3,600 tok/s | approximate, see below |
| `--precise` | 16-bit copies of the experts, kept (49 GB) | 3,300 / 2,750 tok/s | exact arithmetic |
| `--low-mem` | 16-bit, each layer's packed experts expanded into a 2 GB scratch buffer right before the layer runs, 48 times per batch | 2,330 / 2,300 tok/s | same logits as `--precise` to rounding |

- **Default.** v0.2.0 kept the 16-bit copies by default; this version keeps 8-bit ones instead,
  which are faster to multiply and about 22 GB smaller. The accuracy cost is described
  below ("What the 8-bit default affects") and under Validation. `INK_FP16_PREFILL=1` selects the
  16-bit copies without the other effect of `--precise`.
- **`--precise`** also makes generation use 16-bit weights instead of 8-bit copies (see below),
  which slows it by about 25% with every file.
- **`--low-mem`** costs prompt speed and follow-up latency: a follow-up turn that adds ~200
  tokens takes 0.62 s instead of 0.24 s, because the expansion costs the same however small the
  batch is. `--batch 8192` wins back a few percent on long prompts. Q8_K_XL keeps 16-bit copies
  of its last four expert layers (they are 16-bit in the file), hence its higher memory figure.
  Generation speed is unchanged.
- **What the 8-bit default affects:** the attention cache that a prompt leaves behind is
  slightly different from the exact one, and everything generated afterwards reads it.
  Generation itself uses the weights it always did. Against v0.2.0, over 64 teacher-forced
  steps after a 2.4K-token prompt and 128 after a 17.6K-token one (Q4_K_XL), the mean KL
  divergence of the next-token distribution was 0.010, and the most likely token changed in 1
  and in 6 of those steps. Against llama.cpp (Q8_K_XL, 2.4K tokens) logits are 6.3% RMS from its
  Metal back end and 2.6% from its CPU back end, inside the distance between those two; the
  table under Validation has the other modes.
- **Against v0.2.0 in speed:** prompt processing is 1.3–1.5x faster by default (v0.2.0: 3,070–
  3,140 tok/s at 2.4K tokens, 2,600 at 40K, 1,720 at 100K). Generation without a draft model is
  unchanged: it never used the weights that prompt processing uses.
- **macOS 27 is required in every mode:** all kernels are compiled as Metal 4.1. v0.2.0 is the
  last version that runs on macOS 26.
- No mode is bit-identical to v0.2.0: the attention inside a batch now runs on the matrix
  multiply primitive. Against v0.2.0 the two 16-bit modes differ by a mean KL of 0.005–0.007
  over teacher-forced steps, the size of difference that flipped expert choices at near-ties
  produce in this model.

### `--draft-model ../Inkling-2-Mini-dspark-Q8_0.gguf`

The DSpark draft model is a 3-block companion model. It guesses up to 7 next tokens from the main
model's hidden states, and one multi-token pass of the main model checks them. A drafted token is
used only if it is the token the sampler picks from the main model's own logits, so the output
distribution is unchanged for any sampling settings.

| Test (Q4_K_XL, `--low-mem`, greedy, 400 tokens) | No drafting | `--kv8` | `--draft-model` |
|---|---|---|---|
| 12.5K-token file, explain + write a helper | 86 tok/s | — | 96–107 tok/s |
| 12.5K-token file, rewrite a function | 86 tok/s | — | 119–125 tok/s |
| 119K tokens of source, explain + write a helper | 48–49 tok/s | 61 tok/s | 64 tok/s |
| 119K tokens of source, rewrite a function | 50 tok/s | 62 tok/s | 96 tok/s |

v0.2.0 on the same requests: 86 and 49–50 tok/s without drafting, 61–62 with `--kv8`, and 107–111,
119–123, 69 and 81 tok/s with the draft model. Runs differ by 10–15% with the text, which is
not the same from run to run; on one identical prompt the two versions gave 107 and 107 tok/s
(explain) and 123 and 125 (rewrite).

- The gain depends on how predictable the output is. Repeating code is the best case; free
  reasoning text gains least. It grows with context.
- With default sampling (temperature 1) the two 12.5K requests ran at 88 and 124 tok/s.
- About half of all drafted tokens were accepted (49%), the same rate llama.cpp gets from this
  draft model on the same requests (48%).
- Costs: about 2 GB more memory at 116K tokens, prompt processing about 1% slower.
- Combining it with `--kv8` gave no further gain: the multi-token pass reads the 16-bit cache.
- Logits from a multi-token pass differ from the single-token path at noise level (mean KL about
  1e-4, the top token changed in up to 3 of 200 steps), so output is not bit-identical to
  generation without drafting.
- `dspark-Inkling-2-Mini-BF16.gguf` is an older layout and is rejected.

Cost model: a multi-token pass takes about 11.5 ms plus 3.9 ms per token (a single token takes
11 ms at short context), a draft run about 6.5 ms. Drafts are kept only while the draft model's
joint confidence in the block stays above 0.5.

`--draft N` without a draft model copies drafts from earlier context instead. It works, but such
drafts were accepted only 30–55% of the time on a coding request and gain little. With a draft
model the same lookup is used only for long matches (the last 6 tokens repeat an earlier
stretch), where it saves the 6.5 ms draft run. On two prompts that end inside a source file,
so that the model continues text of a kind it has seen, this version generated at 86 and 72
tok/s against 68 and 64 for v0.2.0 (2.4K and 17.6K tokens); the lookup and the cheaper draft
kernels both contribute to that.

### `--kv8`

Generation reads an 8-bit copy of the full-attention cache (one scale per position and head)
instead of the 16-bit one; prompt processing keeps using the 16-bit cache.

| Context | Generation | with `--kv8` |
|---|---|---|
| 2.4K tokens | 90 tok/s | 90 tok/s |
| 40K tokens | 72 tok/s | 78 tok/s |
| 100K tokens | 54 tok/s | 64 tok/s |
| ~155K tokens (real session) | 42–44 tok/s | 50–53 tok/s |

It is an approximation: against exact generation the mean KL over 100 teacher-forced steps was
about 1e-3 (one top-token change in 100 steps at 17.6K tokens, none at 100K). It adds half again
to the cache memory, about 2 GB at 100K tokens.

### `--precise`

By default generation reads the attention weights and the output head (and, with Q8_K_XL, the
last four expert layers, which that file stores as 16-bit) as 8-bit copies. Rows that are Q8_0
in the file are used as they are; the others are rounded to 8 bits, the error level of a Q8_0
GGUF and measured smaller than the difference between llama.cpp's own Metal and CPU backends.
`--precise` turns the copies off and reads those weights at 16 bits: generation drops to 69–73
tok/s at short context with every file tested (57 tok/s after a 40K prompt with Q8_K_XL), and
memory rises to 60–67 GB. Where the file's rows are Q8_0 already, that buys no accuracy.

## Limitations in detail

- One model architecture, one request at a time. Text and images only: no audio or video.
- Images must be sent inline (base64); remote URLs are refused. EXIF rotation is not applied.
  Very large settings of `--image-max-tokens` are slow to encode (4 s for 4,000 tokens).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- Default prompt processing uses 8-bit copies of the weights and is not exact
  ([details](#the-three-ways-to-process-a-prompt)), and default generation uses 8-bit copies
  of the tensors a file stores as 16-bit; `--precise` turns both off. `--kv8` is an
  approximation. Drafted generation matches non-drafted generation only to rounding noise,
  though its sampling distribution is the same.
- The older `dspark-Inkling-2-Mini-BF16.gguf` draft model layout is rejected.
- Not done: combining drafting with the 8-bit cache, and a cheaper draft run.

## How it works

The model has 24 blocks, of which 12 run three times per token (48 block evaluations), with
128-expert MoE layers, sliding-window attention on 5 of every 6 blocks and full attention on the
rest.

- **Prompt processing** is compute-bound, so it runs on the Metal Performance Primitives matrix
  multiply: dense multiplies for the attention projections, per-expert multiplies over tokens
  sorted by expert, and attention itself as multiplies of queries by keys and of weights by
  values. The weights come in one of three forms:
  - *8 bits (default).* At load the attention projections and every expert get a copy whose rows
    are rotated by a Hadamard transform, which spreads large weights over their neighbours, and
    rounded to 8-bit integers with a scale per row. The inputs of a batch are rotated and
    rounded the same way with a scale per token, and the product is the int8 × int8 → int32
    multiply that Metal 4.1 added. Routing, norms, the activation function and attention stay
    in floating point.
  - *16 bits, kept (`--precise`).* FP16 copies of all experts (49 GB), as v0.2.0 did by default.
  - *16 bits, per layer (`--low-mem`).* Each layer's packed experts are expanded to FP16 in a
    2 GB scratch buffer right before the layer runs.
- **Single-token generation** is bound by memory bandwidth (about 500 GB/s) and per-step latency.
  It uses fused mat-vec kernels that read each weight once per token straight from the packed
  data, in one GPU command buffer per token with no CPU round trips. Expert tensors in NVFP4,
  Q4_K, Q5_0, Q2_0 and (gate/up) IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S are read in place; other
  formats fall back to 8-bit copies.
- **Multi-token generation passes** (drafting) run the same computation for up to 8 tokens with a
  low fixed cost: wide per-token kernels, mat-vecs with one right-hand side per token, one read
  of the attention cache for all tokens, and each distinct expert decoded once for all tokens
  that selected it. Matrices held as 8-bit rows go to the matrix multiply primitive as they are
  stored, together with the 16-bit inputs of all tokens of the pass. The convolution state is
  kept for every prefix of the pass, so the state of the accepted tokens can be committed
  afterwards.
- **The draft model** attends to keys and values derived from the main model's hidden states at
  four depths for every context position; these are written during prompt processing and
  generation. A recurrent head then picks the drafted tokens one after the other on the GPU.
  Its query, key and value projections are fused into one matrix.
- **Copying from the context.** The engine keeps a hash of the token sequences it has seen. When
  the last 6 tokens repeat an earlier stretch and at least 4 tokens followed there, those tokens
  become the drafts of the pass and the draft model is not run.
- All paths share one KV cache and convolution state.
- **The image encoder** (`--mmproj`) is a separate 23-block vision transformer (width 1024,
  20-pixel patches, 2-D rotary position embedding, 2 × 2 patch merge, two-layer projector) that
  runs in one GPU command buffer per image on the same matmul primitive, with FP16 weights. Its
  output rows take the place of token embeddings: the engine addresses them through negative
  token ids, unique per distinct image, so the prompt cache treats an image like any other run of
  tokens. The server keeps the most recently used encoded images (keyed by a hash of the file
  bytes), so a conversation that is resent does not encode its images again.

## Code layout

| Path | Contents |
|---|---|
| `src/engine.mm` | The engine: loading, prompt processing, generation, drafting, prompt cache |
| `src/kernels.metal` | Kernels for prompt processing and single-token generation |
| `src/kernels_quant.metal` | In-place readers for the low-bit GGUF formats, low-memory expansion, the 8-bit cache, the multi-token pass |
| `src/kernels_dspark.metal` | Kernels of the DSpark draft model |
| `src/quant_tables.*`, `tools/gen_quant_tables.py` | Codebooks of the GGUF IQ formats, generated from ggml's format header (the one place data from ggml is used) |
| `src/vision.*`, `src/kernels_vision.metal` | Image decoding (ImageIO), resizing, and the image encoder |
| `src/gguf.*`, `src/tokenizer.*` | GGUF reader, BPE tokenizer |
| `src/chat.*`, `src/sampler.*`, `src/server.*`, `src/main.cpp` | Template, sampling, HTTP API |
| `src/ink_test.cpp`, `src/vision_test.cpp` | Developer tools: timing, logit and embedding comparison, cache tests (`build/ink-test`, `build/vision-test`, built by `make`) |
| `tests/` | Tokenizer, chat-template and server tests |
| `tools/convert_ud_to_ref.py`, `ref/` | Builds a llama.cpp-loadable copy of Q8_K_XL and reference logits for validation |
| `bench/` | The GPU micro-benchmarks that drove the kernel design |

`INK_PROF=1` prints a per-stage time breakdown (it forces GPU syncs, so totals are inflated).
`--verbose` prints, at exit, how many drafts were made and accepted. `INK_VPROF=1` does the same
for the image encoder.

## Validation

- **Q8_K_XL:** logits compared against llama.cpp (Metal and CPU) at 27, 2.4K and 17.6K tokens.
  Greedy continuations are identical, and the remaining logit differences are the same size as
  those between llama.cpp's two backends.
- **Q4_K_XL, Q4_K_M:** identical greedy continuations at 27 tokens. At 2.4K they part at a near
  tie (34% vs 29%), with logits 2.5% RMS from llama.cpp's Metal backend, whose own distance to
  its CPU backend on that prompt is 4.0%.
- **Uncensored AD-Q4_K:** greedy continuations identical to llama.cpp at 27 and 2.4K tokens.
- **Q2_K_XL:** at 2.4K tokens logits are 6.5% RMS from llama.cpp's Metal backend, whose own
  distance to its CPU backend is 19%; greedy output parts from llama.cpp at near ties. Each
  in-place kernel was also compared with the 16-bit kernel on every layer (agreement to rounding
  level).
- **Prompt modes** (this version). `--low-mem` and `--precise` give the same logits to
  rounding. Against v0.2.0 over teacher-forced steps (Q4_K_XL; 64 steps after a 2.4K-token
  prompt, 128 after 17.6K): default mean KL 0.0098 and 0.0105, the most likely token changed in
  1 and 6 steps; 16-bit modes 0.005 and 0.0067, 0 and 4 steps. Against llama.cpp at 2.4K tokens
  (Q8_K_XL), logit difference to its Metal / CPU back end:

  | | after the prompt | after 16 greedy tokens |
  |---|---|---|
  | v0.2.0 | 1.8% / 5.7% RMS | 2.7% / 1.8% |
  | default (8-bit) | 6.3% / 2.6% | 3.8% / 2.8% |
  | `--precise` | 4.9% / 1.9% | 2.0% / 3.2% |
  | `--low-mem` | 4.9% / 1.9% | 2.4% / 3.6% |

  At 17.6K tokens (Metal reference): 2.3% (v0.2.0), 2.8% (default), 3.2% (16-bit modes). The
  greedy continuations (16 and 8 tokens) were the reference's in every case. In v0.2.0
  `--low-mem` was bit-identical to the default mode.
- **Drafting:** against single-token generation, mean KL 5e-5 to 4e-4 over 200–300 teacher-forced
  steps on four model files; draft acceptance equal to llama.cpp's with the same draft model.
- **Image encoder:** output embeddings compared with llama.cpp's (`libmtmd`) for five image sizes
  from 117 to 4,015 tokens, including the scaled-down case, and for the BF16, Q8_0 and
  Uncensored F16 encoder files: 0.4–0.8% RMS difference. A 232-token image prompt gives the same
  48-token greedy continuation as llama.cpp on Q4_K_M, with logits 0.5–1% RMS apart.
- **Prompt cache:** bit-identical to fresh evaluation for a repeated prompt, an extended prompt,
  an edited tail and a deep edit, with and without drafting, in the default and `--low-mem`
  modes.
- **Tokenizer:** identical ids to `llama-tokenize` on 3.8M tokens. **Chat template:** identical
  to a jinja2 reference on 3,184 cases. **Server:** 28 end-to-end tests against a mock engine.

The local llama.cpp loads every file except Q8_K_XL directly. For Q8_K_XL, regenerate a
loadable copy first (23 GB, about a minute):

```sh
cd .. && python3 inkling-2-mini-metal/tools/convert_ud_to_ref.py Inkling-2-Mini-UD-Q8_K_XL.gguf inkling-2-mini-metal/ref/ud-ref.gguf
```
