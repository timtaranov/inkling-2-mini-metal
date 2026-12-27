# Design, measurements and validation

This document holds the detail behind the README: what each option does and costs, how the
engine works, how the code is laid out, and how it was validated. All measurements are from one
machine, an M5 Max with 128 GB.

## Measurements

All figures were measured on this machine. They vary by 10–20% with how warm the machine is:
the GPU slows under sustained load. Prompts of 40K tokens vary most, by up to 34% between runs of the same build.

**Method.** Measured on 2026-12-25: a chat prompt of source code (llama.cpp's own, at
`f863e4313`) with one of two requests, then 160 greedy tokens, one server after the other with
pauses. The 2.4K-token requests were run twice, the longer ones once. Prompt speeds at 2.4K and 40K tokens were
measured separately: medians over four server sessions per file (two for `--low-mem` and
`--precise`), in alternating order, each with eight different prompts of 2.4K tokens, four of 12K and two of 40K,
without a draft model. At 100K they are single runs. The llama.cpp figures (build `f863e4313`,
`llama-server`, all layers on the GPU) are from 2026-12-20 for Q8_K_XL and Q4_K_XL, and from
2026-12-23 for Q2_K_XL and for its draft-model runs (`--spec-type draft-dspark` with the same draft
file). llama.cpp loads Q8_K_XL through the converted copy described under Validation. The tables are
in the [README](../README.md#speed). The generation tables with the draft model and with `--fast`
were measured earlier the same day, before the last changes to prompt processing, which do not touch
generation.

**Against v0.4.0**, both run on 2026-12-25 with Q4_K_XL; prompt speeds are medians, with the range in brackets:

| | v0.4.0 | now |
|---|---|---|
| Prompt, 2.4K tokens, first after a start | 5,310 (5,200–5,410) tok/s | 4,840 (4,830–4,850) tok/s |
| Prompt, 2.4K tokens, later ones | 4,820 (4,510–5,030) tok/s | 4,720 (4,420–4,930) tok/s |
| Prompt, 12K tokens | 5,310 (4,560–5,510) tok/s | 5,280 (4,380–5,560) tok/s |
| Prompt, 40K tokens | 3,940 (3,650–4,540) tok/s | 3,910 (3,480–4,660) tok/s |
| Generation, 2.4K / 40K tokens | 93–94 / 82 tok/s | 92–94 / 82 tok/s |
| Generation with the draft model, 2.4K / 40K | 109–118 / 107–123 tok/s | 104–140 / 112–127 tok/s |
| Memory after 2.4K tokens | 48 GB | 34 GB |

Prompt speed is the same within the variation between runs, except that the first short prompt after a start is
about 9% slower. The gain is memory: 14 GB less, because the expert layers that run once per token no longer
have kept 8-bit copies.

**By mode and file**, medians in tok/s:

| | 2.4K tokens | 12K tokens | 40K tokens |
|---|---|---|---|
| UD-Q8_K_XL | 4,770 | 5,500 | 4,380 |
| UD-Q4_K_XL | 4,730 | 5,280 | 3,910 |
| UD-Q2_K_XL | 4,780 | 5,500 | 4,230 |
| UD-Q4_K_XL, `--low-mem` | 3,810 | 4,720 | 3,720 |
| UD-Q4_K_XL, `--precise` | 3,550 | 3,850 | 2,940 |

The differences between the files are not significant. `--low-mem` does not change generation;
`--precise` generates at 74 / 62 tok/s after 2.4K / 40K tokens.

A follow-up turn that adds 70 tokens to a cached 41K-token conversation takes 0.17 s before the
first token, in every mode; 400 tokens at 102K take 0.34 s. Sending the same prompt again takes a few
milliseconds.

**Generation slows as the context grows**, because 8 of the 48 block evaluations per token use
full attention and read the cached keys and values of every position. In real agent sessions with
the 16-bit cache it ran at about 83 tok/s at 15K tokens, 51–54 at 100K and 42–46 at 120–155K. `--draft-model` and
the 8-bit cache (`--kv8`, the default) both attack that; see below.

## Model files and memory

Memory is the process footprint after 2.4K-token requests, without a draft model:

| File | Default | `--fast` | `--low-mem` | `--precise` | Default, after 100K tokens |
|---|---|---|---|---|---|
| UD-Q8_K_XL | 34 GB | 33 GB | 22 GB | 25 GB | 46 GB |
| UD-Q4_K_XL | 34 GB | 33 GB | 23 GB | 22 GB | 46 GB |
| UD-Q2_K_XL | 27 GB | 26 GB | 15 GB | 14 GB | 39 GB |

- **The smaller files are not faster.** At generation the experts are only about half of what is
  read per token; the rest is attention weights and the output head, which generation reads as
  8-bit (or, with `--fast`, 4-bit) copies with every file. What the smaller files save is disk space and memory.
- **Every expert tensor is stored once,** in the packed form that generation reads. On top of that the default
  keeps 8-bit copies of the experts of the 12 blocks that run three times per token (12 GB).
- **The draft model** adds 1–2 GB at short context and 3–4 GB at 100K tokens.
- **More conversations** come on top: about 1.5 GB for each further one on the GPU, however short, and up to 32 GB for those set aside on a 128 GB Mac
  ([limits](#several-conversations)). With `--low-mem`, four short ones took UD-Q4_K_XL to 27 GB.
- The server warns at start-up when the Mac has less than 48 GB and neither `--low-mem` nor
  `--precise` was given, or less than 28 GB in any mode.

## Running the server

Endpoints: `/v1/chat/completions` (streaming, tools, `reasoning_content`), `/v1/completions`,
`/v1/models`, `/health`, `/tokenize`, `/detokenize`, `/apply-template`. Up to eight requests are
answered together ([details](#several-conversations)). Each request is logged with its prompt and generation speed.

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

| | Experts in prompts | Prompt speed, 2.4K / 40K tokens (Q4_K_XL) | Output |
|---|---|---|---|
| default | 8-bit copies, kept for the 12 blocks that run three times, made in a 1 GB scratch buffer for the other 12 | 4,730 / 3,910 tok/s | approximate, see below |
| `--low-mem` | 8-bit copies, made in the scratch buffer for every block | 3,810 / 3,720 tok/s | as the default |
| `--precise` | the packed weights, unpacked to 16 bits inside the multiply | 3,550 / 2,940 tok/s | 16-bit arithmetic |

- **The attention projections** are kept as 8-bit copies in the first two modes and as 16-bit ones with `--precise`.
- **Short batches use 16-bit experts in every mode:** below 768 tokens for blocks with kept copies and
  below 1,536 for the others. So the same tokens can give slightly different logits depending on how many arrive
  together: a 300-token extension of a 2.4K-token prompt differs from evaluating the whole prompt at once
  (same next token).
- **`--precise`** also makes generation use the file's own or 16-bit weights instead of 8-bit copies (see below),
  which slows it by 20–30%. `INK_FP16_PREFILL=1` selects 16-bit prompts without that,
  `INK_MOE_FP16=1` 16-bit experts only.
- **What the 8-bit default affects:** the attention cache that a prompt leaves behind is
  slightly different from the exact one, and everything generated afterwards reads it. The table is the mean
  KL divergence of the next-token distribution from a 16-bit reference (v0.4.0 with
  `--low-mem --precise`, Q4_K_XL) over 128 teacher-forced steps, and in brackets the steps in which the
  most likely token changed:

  | | after 2.4K tokens | after 17.6K tokens |
  |---|---|---|
  | default | 0.0060 (1) | 0.0172 (9) |
  | `--low-mem` | 0.0060 (1) | 0.0235 (10) |
  | `--precise` | 0.0045 (2) | 0.0110 (5) |
  | `--fast` | 0.0155 (3) | 0.0382 (14) |
  | v0.4.0 default | 0.0071 (0) | 0.0149 (7) |

  The `--precise` row is not zero because the kernels changed: tiny differences flip expert
  choices at near-ties, which costs about this much in this model. For the same reason the 17.6K figures move by
  up to half between versions that differ only in rounding; only `--fast` stands out from that.
- **macOS 27 is required in every mode:** all kernels are compiled as Metal 4.1. v0.2.0 is the
  last version that runs on macOS 26.
- No mode is bit-identical to v0.4.0.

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
- When drafts keep being rejected, the draft model is skipped for the next 4 to 8 tokens.
- Costs: 3–4 GB more memory at 100K tokens, prompt processing about 1% slower.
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

### `--fast`

Generation reads the attention projections and the output head as 4-bit copies (a scale and an offset
per 32 weights). The experts and prompt processing are unchanged, except that the last few tokens of a prompt can go
through the generation kernels.

| | 2.4K tokens | 40K tokens | 100K tokens |
|---|---|---|---|
| Default, no draft model | 92–95 tok/s | 82–83 tok/s | 69–71 tok/s |
| `--fast`, no draft model | 103–107 tok/s | 91–92 tok/s | 75–78 tok/s |
| Default, draft model | 98–134 tok/s | 106–127 tok/s | 88–122 tok/s |
| `--fast`, draft model | 106–125 tok/s | 95–124 tok/s | 94–117 tok/s |

- Without a draft model it is 10–15% faster. With one there is no clear gain: the multi-token passes
  depend less on how many weight bytes are read, and different text means different drafts.
- Its error is about twice the default's (table [above](#the-three-ways-to-process-a-prompt)).
- It replaces v0.4.0's `--gen4`, which kept the output head at 8 bits.

### `--precise`

By default generation reads the attention weights and the output head (and, with Q8_K_XL, the
last four expert layers, which that file stores as 16-bit) as 8-bit copies. Rows that are Q8_0
in the file are used as they are; the others are rounded to 8 bits, the error level of a Q8_0
GGUF and measured smaller than the difference between llama.cpp's own Metal and CPU backends.
`--precise` turns the copies off: generation drops to 72–74 tok/s at short context and 60–62 after a
40K-token prompt. Where the file's rows are Q8_0 already, that buys no accuracy. Memory is about that of
`--low-mem`, because no 8-bit expert copies are made.

## Several conversations

The engine has up to eight slots on the GPU, each with its own conversation: attention caches, convolution state, checkpoints and the
draft model's caches. `-np N` sets their number, 1 to 8; `auto`, the default, is 8 on Macs with 96 GB of memory or more, 6 with 64 GB, and 4 below that or with
`--low-mem`. Requests beyond that wait in a first-come, first-served queue; one whose client goes away leaves it. One thread runs the engine.

- **Generating together.** With one request running, generation works as described [below](#how-it-works), with drafting. With two or more, each
  pass evaluates one token of every running answer, without drafting. The weights are read once per pass for all of them, which is
  where the gain comes from. The draft model's caches are kept up to date, so drafting resumes when one request is left.
- **Prompts** are processed one at a time, ahead of generation. Running answers pause meanwhile, and several waiting prompts
  are processed one after the other before they go on.
- **Choosing a slot.** A request that continues an idle conversation uses its slot as it is. Otherwise it gets an empty slot, or
  the slot of an idle conversation, which is then set aside: first of those whose last answer ended normally, then the
  least recently used. At most eight are set aside, within 32 GB on Macs with 128 GB of memory, 20 GB with 96 GB, 12 GB with 64 GB,
  6 GB below that and 3 GB with `--low-mem`. Conversations in the slots do not count towards this limit.
- **Memory of a slot.** The caches of the sliding-window layers have a fixed size, about 1.3 GB per slot, so a short conversation takes about 1.5 GB.
- **Expiry.** A conversation is dropped after some time without use, in a slot or set aside, the latest one included: 2 minutes when its last
  answer ended normally (`INK_STASH_STOP_TTL_S`, in seconds), so that finished subagents free their memory soon, and 5 minutes when it ended in a tool
  call or at the token limit (`INK_STASH_TTL_S`). 0 turns either off. The server cannot tell a subagent from a chat waiting for its user.
- **Shared beginnings.** A request that branches off a cached conversation gets a copy of the shared part, and the original stays
  as it is. When a new prompt shares at least 512 tokens with a cached or waiting one beyond the last checkpoint, a
  checkpoint is made where they part, so the requests after it can start there.
- **Status line.** While it is working, the server prints speeds, running requests and memory use every 3 seconds;
  `INK_STATS_INTERVAL_S` changes that, 0 turns it off.

Measured on 2026-12-27. Distinct 2.6K-token prompts sent at once, 300 greedy tokens each, all answers added up, two runs each (v0.5.0: one).
"Generation" leaves out the time the prompts took:

| | 1 request | 2 requests | 4 requests | 8 requests |
|---|---|---|---|---|
| UD-Q4_K_XL, generation | 90 tok/s | 118–119 | 150–153 | 167–179 |
| UD-Q4_K_XL with the draft model, generation | 83–94 tok/s | 107–113 | 139–143 | 169–170 |
| UD-Q8_K_XL, generation | | | 132–143 | 154–155 |
| UD-Q2_K_XL, generation | | | 141–153 | 160 |
| UD-Q4_K_XL, with prompts | 77–79 tok/s | 96–99 | 117–121 | 127–136 |
| v0.5.0 (one after the other), with prompts | 78 tok/s | | 78 | 78 |

Against llama.cpp (`llama-server -np 8 -c 65536`, build of 2026-12-19, all layers on the GPU), similar requests streamed to both. This counts the
tokens that arrive while all requests are generating; the last column is all answers divided by the time for the whole set, prompts included. Two
runs each, one with the draft model:

| File | Server | 8 requests | 8 requests, with prompts |
|---|---|---|---|
| UD-Q8_K_XL | default | 156–158 tok/s | 115–117 |
| | `--fast` | 163 tok/s | 121–123 |
| | llama.cpp | 119–122 tok/s | 49–50 |
| UD-Q4_K_XL | default | 165–166 tok/s | 123–125 |
| | `--fast` | 160–161 tok/s | 119 |
| | llama.cpp | 120–122 tok/s | 46–47 |
| | llama.cpp, `draft-dspark` | 90 tok/s | 44 |
| UD-Q2_K_XL | default | 158 tok/s | 118–120 |
| | `--fast` | 159–160 tok/s | 120–121 |
| | llama.cpp | 128–129 tok/s | 50 |

Do not pass `-fa on` to llama.cpp with this model: it has no Metal version of flash attention for it, runs that part on the CPU and drops to 19 tok/s for one request.

With UD-Q4_K_XL, no draft model unless noted:

| | Result |
|---|---|
| Single request | same tokens and probabilities as v0.5.0 |
| Eight answers generated together, against each alone | same first 4–235 of 300 tokens, then another near-tie; log-probabilities up to there differ by at most 0.013 on average, as they do with the draft model |
| The same with four 13.5K-token prompts | 0.001–0.007; with `--precise` 0.003–0.011 |
| 2,200-token answer with three short requests during it | 87 instead of 93 tok/s |
| Those short requests, from sending to complete answer | 1.4–1.9 s (v0.5.0: 5–6 s) |
| Pause of a running answer while a 41K-token prompt is processed | 11 s |
| Four subagents at once with 12K tokens in common, first turn | 12,453, 4,283, 499 and 514 tokens evaluated |
| Their second turn | 15–173 tokens evaluated, 0.1–0.2 s each |
| Return to a 60K-token conversation after an unrelated request | 0.1 s (16 s to evaluate it) |
| Edit in the middle of a 41K-token conversation whose answer had finished | all of it evaluated again, 12.0 s (v0.5.0: 24,821 tokens, 5.9 s) |
| Memory after eight short conversations and more set aside | 48 GB, 50 GB with the draft model (v0.5.0: 37 and 38 GB) |

## Limitations in detail

- One model architecture; answers are generated together, prompts are processed one at a time. Text and images only: no audio or video.
- Images must be sent inline (base64); remote URLs are refused. EXIF rotation is not applied.
  Very large settings of `--image-max-tokens` are slow to encode (4 s for 4,000 tokens).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- Default prompt processing uses 8-bit copies of the weights and is not exact
  ([details](#the-three-ways-to-process-a-prompt)), and default generation uses 8-bit copies
  of the tensors a file stores as 16-bit; `--precise` turns both off. The 8-bit attention cache
  (`--no-kv8` turns it off) and `--fast` are approximations. Drafted generation matches non-drafted generation only to rounding noise,
  though its sampling distribution is the same. The same goes for answers generated together.
- An edit in the middle of a conversation re-processes from the nearest earlier checkpoint. After an answer that ended normally few are left, so
  such an edit often re-processes everything.
- The older `dspark-Inkling-2-Mini-BF16.gguf` draft model layout is rejected.

## How it works

The model has 24 blocks, of which 12 run three times per token (48 block evaluations), with
128-expert MoE layers, sliding-window attention on 5 of every 6 blocks and full attention on the
rest.

- **Prompt processing** is compute-bound, so it runs on the Metal Performance Primitives matrix
  multiply: dense multiplies for the attention projections, per-expert multiplies over tokens
  sorted by expert, and attention itself as multiplies of queries by keys and of weights by
  values. The weights come in one of two forms:
  - *8 bits (default and `--low-mem`).* The rows of a matrix
    are rotated by a Hadamard transform, which spreads large weights over their neighbours, and
    rounded to 8-bit integers with a scale per row. The inputs of a batch are rotated and
    rounded the same way with a scale per token, and the product is the int8 × int8 → int32
    multiply that Metal 4.1 added. Routing, norms, the activation function and attention stay
    in floating point. The attention projections are converted at load, and so are the experts of the 12 blocks that run
    three times. The other experts (all of them with `--low-mem`) are converted from the packed
    weights in a 1 GB scratch buffer while the attention of the same block runs.
  - *16 bits (`--precise`, and short batches).* Each tile of the expert multiply unpacks the rows it
    needs to 16-bit floats in threadgroup memory. This needs no copies.
  - Values passed between the small per-token kernels (normalized block states, their mixes, the loop
    controllers' inputs) are 16-bit floats; the residual stream is 32-bit. The kernels that prepare the 8-bit inputs
    mix, normalize, rotate and round a token in one go, without writing it to memory in between.
  - The 8-bit expert multiply, the attention kernel and the convolution are compiled with strict floating
    point, and the branches of the attention kernel add up in the same order. In the last two, a token's
    result would otherwise depend on where its batch starts, so that extending a prompt with `--precise`
    would no longer equal evaluating it whole. In the expert multiply the compiler might otherwise order the
    scale products differently from one element to the next, and because the order of tokens
    within an expert varies, the same prompt gave different logits from run to run (v0.4.0 did this as well).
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
- **Conversations set aside** keep their 16-bit caches and a few checkpoints. The 8-bit copy of the attention cache is
  not kept but computed again on the GPU on return. Caches double in size up to 16K tokens, then grow in steps of 8K, and of 16K above 64K.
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
| `src/kernels_quant.metal` | In-place readers for the low-bit GGUF formats, 8-bit expansion and 16-bit multiply of the experts, the 8-bit cache, the multi-token pass |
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
  | v0.4.0, `--low-mem` (8-bit) | 2.7% / 5.3% RMS | 4.1% / 3.0% |
  | v0.4.0, `--low-mem --precise` | 4.5% / 2.0% | 3.2% / 2.4% |
  | v0.3.0, 8-bit | 6.3% / 2.6% | 3.8% / 2.8% |
  | v0.3.0, 16-bit | 4.9% / 1.9% | 2.0% / 3.2% |

  At 17.6K tokens (v0.4.0, Metal reference): 6.6% at 8 bits and 2.2% at 16 bits (v0.3.0: 2.8% and 3.2%). The
  greedy continuations (16 and 8 tokens) were the reference's in every case.
- **Overlapping kernels:** logits of 64 generated steps after a 2.4K-token prompt are bit-identical with
  `INK_SERIAL=1 INK_COMMIT=0` (default, `--fast` and `--low-mem`).
- **Drafting:** against single-token generation, mean KL 1.5e-4 and 3.5e-4 over 128 teacher-forced steps
  after 2.4K and 17.6K tokens (Q4_K_XL); 2e-5 and 2e-4 with `--fast`.
- **Image encoder:** output embeddings compared with llama.cpp's (`libmtmd`) for five image sizes
  from 117 to 4,015 tokens, including the scaled-down case, and for the BF16, Q8_0 and
  Uncensored F16 encoder files: 0.4–0.8% RMS difference. A 232-token image prompt gives the same
  48-token greedy continuation as llama.cpp on Q4_K_M, with logits 0.5–1% RMS apart.
- **Prompt cache:** a repeated prompt, an edited tail and a deep edit are bit-identical to a fresh evaluation in the
  default, `--low-mem`, `--precise` and `--fast` modes, and an extended prompt in `--precise`; in the other modes a
  short extension uses 16-bit experts where a fresh evaluation uses 8-bit ones. A conversation that was set aside and restored gives
  the logits and greedy tokens of a fresh one. Prompt tails of 8 tokens or fewer go through the
  generation kernels and differ from a fresh evaluation by 2–4% RMS.
- **Tokenizer:** identical ids to `llama-tokenize` on 3.8M tokens. **Chat template:** identical
  to a jinja2 reference on 3,184 cases. **Server:** 28 end-to-end tests against a mock engine.

The local llama.cpp loads every file except Q8_K_XL directly. For Q8_K_XL, regenerate a
loadable copy first (23 GB, about a minute):

```sh
cd .. && python3 inkling-2-mini-metal/tools/convert_ud_to_ref.py Inkling-2-Mini-UD-Q8_K_XL.gguf inkling-2-mini-metal/ref/ud-ref.gguf
```
