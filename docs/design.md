# Design, measurements and validation

This document holds the detail behind the README: what each option does and costs, how the
engine works, how the code is laid out, and how it was validated. All measurements are from one
machine, an M5 Max with 128 GB.

## Measurements

All figures were measured on this machine. They vary by 10–20% with how warm the machine is:
the GPU slows under sustained load.

**Method.** Measured on 2026-12-23: a chat prompt of source code (llama.cpp's own, at
`f863e4313`) with one of two requests, then 160 greedy tokens, one server after the other with
20–40-second pauses. Prompt speeds are those of the first request, whose prompt is evaluated whole; at
40K and 100K the second one reuses the first one's cache. Each case of the README tables was run once
with the final defaults; earlier runs of the same day without the 8-bit attention cache gave the same
prompt speeds within 6%. The llama.cpp figures (build `f863e4313`,
`llama-server`, all layers on the GPU) are from 2026-12-20 for Q8_K_XL and Q4_K_XL, and from
2026-12-23 for Q2_K_XL and for its draft-model runs (`--spec-type draft-dspark` with the same draft
file). llama.cpp loads Q8_K_XL through the converted copy described under Validation. The tables are
in the [README](../README.md#speed).

**Against v0.3.0** without options (2.4K and 40K tokens run again on 2026-12-23, 100K on 2026-12-20):

| File, prompt | Prompt processing | v0.3.0 | Generation afterwards | v0.3.0 |
|---|---|---|---|---|
| Q8_K_XL, 2.4K tokens | 5,100–5,390 tok/s | 4,690 | 94 tok/s | 93 |
| Q8_K_XL, 40K tokens | 4,590–4,640 tok/s | 3,650 | 83 tok/s | 74 |
| Q8_K_XL, 100K tokens | 3,270–3,320 tok/s | 2,215 | 70 tok/s | 51–53 |
| Q4_K_XL, 2.4K tokens | 5,360–5,380 tok/s | 4,700 | 94 tok/s | 93 |
| Q4_K_XL, 40K tokens | 4,570–4,620 tok/s | 3,630 | 82 tok/s | 74 |
| Q4_K_XL, 100K tokens | 3,180–3,350 tok/s | 2,220 | 69–70 tok/s | 51–53 |

Prompts are 1.1x as fast at 2.4K tokens, 1.3x at 40K and 1.4–1.5x at 100K; generation is 1.1x as fast at
40K and 1.3–1.4x at 100K, mostly because v0.3.0 read the 16-bit attention cache by default. In later runs that followed
other work closely, 40K-token prompts ran at 4,150 tok/s (v0.3.0: 3,320).

With `--precise` prompts run at 3,380 tok/s at 2.4K tokens and 2,790 at 40K (Q8_K_XL), and
generation at 70 and 61 tok/s. With `--low-mem` (Q4_K_XL) prompts run at 2,850 and 2,840 tok/s
(v0.3.0: 2,330 and 2,300); generation is as in the table.

A follow-up turn that adds ~200 tokens to a cached 40K-token conversation takes 0.21 s before the
first token (v0.3.0: 0.22 s; `--precise` 0.29 s; `--low-mem` 0.51–0.53 s, was 0.62 s), and 0.16–0.19 s
on a short conversation. Sending the same prompt again takes a few milliseconds.

**Generation slows as the context grows**, because 8 of the 48 block evaluations per token use
full attention and read the cached keys and values of every position. In real agent sessions with
the 16-bit cache it ran at about 83 tok/s at 15K tokens, 51–54 at 100K and 42–46 at 120–155K. `--draft-model` and
the 8-bit cache (`--kv8`, the default) both attack that; see below.

## Model files and memory

Memory is the process footprint after a 2.4K-token request; generation and prompt speed are from
the same request (no draft model):

| File | Generation | Prompt, 2.4K tokens | Memory | with `--low-mem` | with `--precise` |
|---|---|---|---|---|---|
| UD-Q8_K_XL | 94 tok/s | 5,100 tok/s | 47 GB | 23 GB | 64 GB |
| UD-Q4_K_XL | 94 tok/s | 5,380 tok/s | 47 GB | 23 GB | 64 GB |
| UD-Q4_K_M | 94–95 tok/s | 5,370 tok/s | 46 GB | 22 GB | 66 GB |
| Uncensored-AD-Q4_K | 91–92 tok/s | 5,370 tok/s | 46 GB | 23 GB | 67 GB |
| UD-Q2_K_XL | 95 tok/s | 5,350 tok/s | 39 GB | 16 GB | 60 GB |

- **The smaller files are not faster.** Prompt processing uses 8-bit (or 16-bit) copies of the
  weights whatever the file holds, and at generation the experts are only about half of what is
  read per token; the rest is attention weights and the output head, which generation reads as
  8-bit copies with every file. What the smaller files save is disk space and, with `--low-mem`,
  memory.
- **By mode:** `--low-mem` prompts run at 2,690–2,880 tok/s with every file and generation is
  unchanged; `--precise` prompts run at 3,200–3,450 tok/s and generation at 70–75 tok/s.
- **Context** adds 12–13 GB at 100K tokens (59 GB with Q8_K_XL and Q4_K_XL, 52 GB with Q2_K_XL,
  including a short conversation set aside), and 3 GB more with the draft model.
- **Conversations set aside** (see [How it works](#how-it-works)) add up to 12 GB, 6 GB or 3 GB
  depending on the Mac and the mode.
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
| default | 8-bit copies of experts and attention projections, kept | 5,100–5,390 / 4,640 tok/s | approximate, see below |
| `--low-mem` | the same 8-bit copies, but those of the experts are made in a 1 GB scratch buffer right before each layer runs, only for the experts the batch selected | 2,690–2,880 / 2,840 tok/s | as the default |
| `--precise` | 16-bit copies of the experts, kept (49 GB) | 3,380 / 2,790 tok/s | exact arithmetic |

- **`--low-mem --precise`** expands each layer's experts to 16 bits in a 2 GB scratch buffer: the
  accuracy of `--precise` without its memory. Up to v0.3.0 `--low-mem` alone worked at 16 bits.
  `INK_FP16_PREFILL=1` selects 16-bit prompts without the other effect of `--precise`.
- **`--precise`** also makes generation use 16-bit weights instead of 8-bit copies (see below),
  which slows it by about 25% with every file.
- **`--low-mem`** costs prompt speed and follow-up latency: a follow-up turn that adds ~200
  tokens takes 0.52 s instead of 0.21 s. It keeps no 16-bit weights at all; tensors that a file
  stores as 16-bit (the last four expert layers of Q8_K_XL) are held as 8-bit copies. Generation
  speed is unchanged.
- **What the 8-bit default affects:** the attention cache that a prompt leaves behind is
  slightly different from the exact one, and everything generated afterwards reads it.
  Generation itself uses the weights it always did. The table is the mean KL divergence of the
  next-token distribution from a 16-bit reference (v0.3.0 with `--low-mem --precise`, Q4_K_XL) over 128
  teacher-forced steps, and in brackets the steps in which the most likely token changed:

  | | after 2.4K tokens | after 17.6K tokens |
  |---|---|---|
  | `--no-kv8` | 0.0063 (3) | 0.0115 (4) |
  | `--low-mem --no-kv8` | 0.0063 (3) | 0.0114 (4) |
  | `--low-mem --precise` | 0.0035 (2) | 0.0057 (3) |
  | `--low-mem` (the default has the same accuracy) | 0.0067 (3) | 0.0106 (4) |
  | `--low-mem --gen4 --no-kv8` | 0.0148 (6) | 0.0182 (6) |
  | v0.3.0 default | 0.0058 (3) | 0.0088 (4) |

  The 16-bit row is not zero because the attention kernel changed: tiny differences flip expert
  choices at near-ties, which costs about this much in this model. Its distance from llama.cpp is the
  same as v0.3.0's (see Validation).
- **macOS 27 is required in every mode:** all kernels are compiled as Metal 4.1. v0.2.0 is the
  last version that runs on macOS 26.
- No mode is bit-identical to v0.3.0.

### `--draft-model ../Inkling-2-Mini-dspark-Q8_0.gguf`

The DSpark draft model is a 3-block companion model. It guesses up to 7 next tokens from the main
model's hidden states, and one multi-token pass of the main model checks them. A drafted token is
used only if it is the token the sampler picks from the main model's own logits, so the output
distribution is unchanged for any sampling settings.

| Test (Q4_K_XL, greedy, 400 tokens, one run each) | `--no-kv8` | default | `--draft-model --no-kv8` | `--draft-model` |
|---|---|---|---|---|
| 12.5K-token file, explain + write a helper | 87 tok/s | 89 tok/s | 93 tok/s | 109 tok/s |
| 12.5K-token file, rewrite a function | 87 tok/s | 91 tok/s | 133 tok/s | 142 tok/s |
| 119K tokens of source, explain + write a helper | 50 tok/s | 61 tok/s | 68 tok/s | 81 tok/s |
| 119K tokens of source, rewrite a function | 52 tok/s | 66 tok/s | 97 tok/s | 116 tok/s |

v0.3.0 with the draft model gave 94 and 118 tok/s on the 12.5K-token requests (2026-12-23) and 64 and
96 on the 119K-token ones (2026-12-20). Runs differ by 10–15% with the text, which is not the same
from run to run. Printing a whole 2.4K-token file back ran at 124 tok/s (v0.3.0: 113).

- The gain depends on how predictable the output is. Repeating code is the best case; free
  reasoning text gains least. It grows with context.
- About 70% of drafted tokens were accepted on these requests; llama.cpp accepts 58–79% from this
  draft model on the requests of the README tables.
- The draft model's output matrices are held in 4 bits, which only affects which tokens are
  guessed (`INK_DS_Q8=1` selects 8 bits). Drafting stops early on the GPU once the joint confidence is
  too low.
- Costs: about 2 GB more memory at 116K tokens, prompt processing about 1% slower.
- With the 8-bit attention cache, the multi-token pass and the draft model's full-attention block then read
  8-bit copies too.
- Logits from a multi-token pass differ from the single-token path at noise level (mean KL
  4e-5 to 2e-4; 4e-4 to 7e-4 with the 8-bit cache; the top token changed in at most 1 of 128 steps), so output is not bit-identical to
  generation without drafting.
- `dspark-Inkling-2-Mini-BF16.gguf` is an older layout and is rejected.

Cost model: a multi-token pass takes about 11.5 ms plus 3.9 ms per token (a single token takes
11 ms at short context), a draft run about 6.5 ms. Drafts are kept only while the draft model's
joint confidence in the block stays above 0.5.

`--draft N` without a draft model copies drafts from earlier context instead. It works, but such
drafts were accepted only 30–55% of the time on a coding request and gain little. With a draft
model the same lookup is used only for long matches (the last 6 tokens repeat an earlier
stretch), where it saves the 6.5 ms draft run. In v0.3.0, on two prompts that end inside a source file,
so that the model continues text of a kind it has seen, it generated at 86 and 72
tok/s against 68 and 64 for v0.2.0 (2.4K and 17.6K tokens); the lookup and the cheaper draft
kernels both contribute to that.

### `--kv8` and `--no-kv8`

Generation reads an 8-bit copy of the full-attention cache (one scale per position and head)
instead of the 16-bit one; prompt processing keeps using the 16-bit cache. This is the default, except
with `--precise`. `--no-kv8` turns it off.

| Context (Q4_K_XL) | `--no-kv8` | default |
|---|---|---|
| 2.4K tokens | 94 tok/s | 94 tok/s |
| 12.5K tokens | 87 tok/s | 89–91 tok/s |
| 40K tokens | 76 tok/s | 82 tok/s |
| 100K tokens | 55–57 tok/s | 69–70 tok/s |
| 119K tokens | 50–52 tok/s | 61–66 tok/s |

It is an approximation: against generation from the 16-bit cache the mean KL over 128 teacher-forced
steps was 6e-4 at 17.6K tokens, with one top-token change, and 1.3e-3 at 100K tokens with three. That
is well below the error of 8-bit prompt processing. It adds half again
to the cache memory, about 2 GB at 100K tokens.

### `--gen4`

Generation reads the attention projections as 4-bit copies (a scale and an offset per 32 weights);
the output head stays at 8 bits and prompt processing is unchanged. Generation rises from 94 to 102
tok/s at 2.4K tokens and from 76 to 80 at 40K. Against the 8-bit copies the mean KL at 17.6K tokens
was 0.013, with the most likely token changed in 9 of 128 steps: about as large an error as that of
8-bit prompt processing, on top of it. Off by default. `--precise` overrides it.

### `--precise`

By default generation reads the attention weights and the output head (and, with Q8_K_XL, the
last four expert layers, which that file stores as 16-bit) as 8-bit copies. Rows that are Q8_0
in the file are used as they are; the others are rounded to 8 bits, the error level of a Q8_0
GGUF and measured smaller than the difference between llama.cpp's own Metal and CPU backends.
`--precise` turns the copies off and reads those weights at 16 bits: generation drops to 70–75
tok/s at short context with every file tested (61 tok/s after a 40K prompt with Q8_K_XL), and
memory rises to 60–67 GB. Where the file's rows are Q8_0 already, that buys no accuracy.

## Limitations in detail

- One model architecture, one request at a time. Text and images only: no audio or video.
- Images must be sent inline (base64); remote URLs are refused. EXIF rotation is not applied.
  Very large settings of `--image-max-tokens` are slow to encode (4 s for 4,000 tokens).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- Default prompt processing uses 8-bit copies of the weights and is not exact
  ([details](#the-three-ways-to-process-a-prompt)), and default generation uses 8-bit copies
  of the tensors a file stores as 16-bit; `--precise` turns both off. The 8-bit attention cache
  (`--no-kv8` turns it off) and `--gen4` are approximations. Drafted generation matches non-drafted generation only to rounding noise,
  though its sampling distribution is the same.
- The older `dspark-Inkling-2-Mini-BF16.gguf` draft model layout is rejected.
- A conversation is set aside only if it fits: 12 GB on Macs with 96 GB of memory or more (128 GB with
  `--precise`), 6 GB on smaller ones, 3 GB with `--low-mem`. With the draft model one takes 2.7 GB at 20K
  tokens, 5.3 GB at 60K and 10 GB at 100K. Caches double in size, so by size 12 GB is enough up to about
  128K tokens, 6 GB up to 65K and 3 GB up to 32K; beyond that, an unrelated request makes the server
  evaluate the conversation again.
- An unrelated request that shares a long beginning with the conversation (4,096 tokens or more, such as
  the same system prompt) rewinds the conversation instead of setting it aside.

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
  - *16 bits, kept (`--precise`).* FP16 copies of all experts (49 GB).
  - *Per layer (`--low-mem`).* The 8-bit copies of the experts a batch selected are made from the
    packed weights right before the layer runs, in a 1 GB scratch buffer (16 bits and 2 GB with
    `--precise`).
- **Scheduling of prompts and multi-token passes.** Tokens are sorted by expert on the GPU, which also
  writes the dispatch sizes, so a batch runs without a round trip to the CPU. Kernels that do not
  depend on each other overlap, with explicit barriers between those that do; `INK_SERIAL=1` turns
  that off. Command buffers are committed every four block evaluations (`INK_COMMIT=N`), so the GPU
  starts while the rest is being encoded.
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
- **Conversations set aside.** When a prompt cannot reuse the current conversation, its caches and
  checkpoints are kept (up to two conversations, within a memory limit) and restored when a later prompt continues it.
  That adds 14–16 ms to the unrelated request; coming back to a 60K-token conversation takes 35 ms.
  One that is over the limit is dropped without displacing the others.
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
- **Prompt modes.** KL against a 16-bit reference is under
  [The three ways to process a prompt](#the-three-ways-to-process-a-prompt). Against llama.cpp at 2.4K
  tokens (Q8_K_XL), logit difference to its Metal / CPU back end:

  | | after the prompt | after 16 greedy tokens |
  |---|---|---|
  | `--low-mem` (8-bit) | 2.7% / 5.3% RMS | 4.1% / 3.0% |
  | `--low-mem --precise` | 4.5% / 2.0% | 3.2% / 2.4% |
  | v0.3.0, 8-bit | 6.3% / 2.6% | 3.8% / 2.8% |
  | v0.3.0, 16-bit | 4.9% / 1.9% | 2.0% / 3.2% |

  At 17.6K tokens (Metal reference): 6.6% at 8 bits and 2.2% at 16 bits (v0.3.0: 2.8% and 3.2%). The
  greedy continuations (16 and 8 tokens) were the reference's in every case.
- **Overlapping kernels:** logits of 64 generated steps after a 2.4K-token prompt are bit-identical with
  `INK_SERIAL=1 INK_COMMIT=0`.
- **Drafting:** against single-token generation, mean KL 4e-5 and 2e-4 over 128 teacher-forced steps
  after 2.4K and 17.6K tokens (Q4_K_XL).
- **Image encoder:** output embeddings compared with llama.cpp's (`libmtmd`) for five image sizes
  from 117 to 4,015 tokens, including the scaled-down case, and for the BF16, Q8_0 and
  Uncensored F16 encoder files: 0.4–0.8% RMS difference. A 232-token image prompt gives the same
  48-token greedy continuation as llama.cpp on Q4_K_M, with logits 0.5–1% RMS apart.
- **Prompt cache:** bit-identical to fresh evaluation for a repeated prompt, an extended prompt,
  an edited tail and a deep edit, in the default, `--low-mem` and `--precise`
  modes and with drafting, `--kv8` and `--gen4`. A conversation that was set aside and restored gives
  the logits and greedy tokens of a fresh one. Prompt tails of 8 tokens or fewer go through the
  generation kernels and differ from a fresh evaluation by 2–4% RMS.
- **Tokenizer:** identical ids to `llama-tokenize` on 3.8M tokens. **Chat template:** identical
  to a jinja2 reference on 3,184 cases. **Server:** 28 end-to-end tests against a mock engine.

The local llama.cpp loads every file except Q8_K_XL directly. For Q8_K_XL, regenerate a
loadable copy first (23 GB, about a minute):

```sh
cd .. && python3 inkling-2-mini-metal/tools/convert_ud_to_ref.py Inkling-2-Mini-UD-Q8_K_XL.gguf inkling-2-mini-metal/ref/ud-ref.gguf
```
