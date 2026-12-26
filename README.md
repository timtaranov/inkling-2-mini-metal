# inkling-2-mini-metal

A single-model inference server for [Inkling 2 Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
on Apple silicon, with an OpenAI-compatible API. It is written from scratch for this one model
and for Metal: it does not link llama.cpp or ggml.

On the machine it was built on (M5 Max, 128 GB) it processes prompts at 3,380–5,500 tokens per
second and generates at 69–95 tokens per second, or 88–134 with the model's draft model, depending
on context length. On the same weights llama.cpp does 236–790 and 21–51.

![Speed on an M5 Max by model file, with llama.cpp below. UD-Q8_K_XL: prompt processing 3,380–5,500 tok/s (236–780), generation 70–121 (21–65). UD-Q4_K_XL: 3,410–5,280 (238–790), 69–134 (23–76). UD-Q2_K_XL: 3,400–5,500 (238–720), 71–123 (24–79). The upper generation values are with the draft model.](docs/speed.png)

*Lowest to highest figure over 2.4K–100K tokens of context. For generation, the low end is without a
draft model and the high end with one, for both; llama.cpp with a draft model was measured up to 40K.
The full tables are under [Speed](#speed).*

> **Experimental.** It runs one model architecture only, and has only ever been run on one
> machine, an M5 Max. Other Apple silicon Macs should work but are untested, and the kernels are
> tuned for that GPU.

## Requirements

- An Apple silicon Mac with macOS 27 or later: the kernels are built for Metal 4.1, which older
  systems do not have.
- Xcode command-line tools (`clang++`, `make`) and `python3`.
- Memory: 27–34 GB depending on the model file (15–23 GB with `--low-mem`), plus the context cache
  ([by file](docs/design.md#model-files-and-memory)) and [other cached conversations](#several-chats-and-subagents).
- A GGUF file of Inkling 2 Mini.

## Quick start

```sh
git clone https://github.com/timtaranov/inkling-2-mini-metal && cd inkling-2-mini-metal
make                                              # builds ./inkling-server

mkdir -p models                                   # put these files here:
#   Inkling-2-Mini-UD-Q8_K_XL.gguf     the model   (https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
#   Inkling-2-Mini-dspark-Q8_0.gguf    its DSpark draft model, 0.5 GB
#   Inkling-2-Mini-mmproj-BF16.gguf    its image encoder, 0.6 GB

./inkling-server --verbose --model models/Inkling-2-Mini-UD-Q8_K_XL.gguf \
                 --draft-model models/Inkling-2-Mini-dspark-Q8_0.gguf \
                 --mmproj models/Inkling-2-Mini-mmproj-BF16.gguf
```

The draft model is optional but recommended: it makes generation 1.1–1.8x as fast (most on output
that repeats code and at long context) without changing the output distribution. Leave
`--draft-model` out to run without it, and consider `--fast` then: 10–15% faster generation, less exact. The image encoder is optional too: `--mmproj` lets chat
requests carry images, sent as base64 `data:` URLs in the usual OpenAI form (see
[docs/design.md](docs/design.md#images)); without it the server is text-only.

```sh
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "Hello"}],
  "reasoning_effort": "low", "stream": true}'
```

Any OpenAI-compatible client works with base URL `http://127.0.0.1:8080/v1` and any API key.
[docs/design.md](docs/design.md#running-the-server) lists the endpoints and the other ways to
start the server.

## Model files

All of these are the same model; they differ in how the weights are stored.

| File | Size on disk |
|---|---|
| `Inkling-2-Mini-UD-Q8_K_XL.gguf` | 22.9 GB |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf`, `…UD-Q4_K_M.gguf` | 17.6 / 16.6 GB |
| `Inkling-2-Mini-UD-Q2_K_XL.gguf` | 9.1 GB |

The `UD-*` files come from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF).
Other quantizations of the same model should load too; a conventional Q4_K / Q5_0 file was
tested. The smaller files are not faster, they only save disk space and memory.

Supported tensor formats: F32, F16, BF16, NVFP4, MXFP4, Q8_0, Q6_K, Q5_K, Q4_K, Q5_0, Q4_0, Q2_0,
IQ4_XS, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S. A file that uses any other format is refused.
[docs/design.md](docs/design.md#model-files-and-memory) has memory use by file and mode.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--model PATH` | see above | Model file |
| `--draft-model PATH` | none | DSpark draft model (recommended): faster generation through verified drafts, same output distribution |
| `--draft N` | 7 with a draft model, else 0 | Max tokens drafted per pass (0–7) |
| `--no-kv8` | | Generate from the 16-bit attention cache instead of an 8-bit copy: slower at long context, slightly more accurate |
| `--fast` | off | Generate from 4-bit copies of the attention projections and the output head: 10–15% faster without a draft model, no clear gain with one, and [less exact](docs/design.md#--fast). Prompt processing is unchanged. Turns `--precise` off |
| `--low-mem` | off | 12 GB less memory (15–23 GB in all): the 8-bit expert copies for prompts are made while a prompt runs instead of being kept. Prompts are about 20% slower at 2.4K tokens and 5–15% at 40K; generation is unchanged |
| `--mmproj PATH` | none | Image encoder of the model: accept images in chat requests |
| `--image-max-tokens N` | 1024 | Scale larger images down to N tokens (1–4096); more tokens keep more detail |
| `--precise` | off | 16-bit arithmetic for prompts and the file's own weights for generation, instead of 8-bit copies: prompts and generation 20–30% slower, 14–25 GB of memory. Implies `--no-kv8`, turns `--fast` off |
| `--ctx N` | 262144 | Context limit in tokens |
| `--batch N` | 4096 | Prompt-processing batch size |
| `--host`, `--port` | 127.0.0.1, 8080 | Listen address |
| `--alias`, `--api-key`, `--verbose` | | Model id in the API, required bearer token, engine logging |
| `--keep-warm S`, `--keep-wired S` | 600, 1800 | Keep the GPU awake / its memory wired after a request |

Which options to use:

- **Less than 48 GB of memory:** `--low-mem`.
- **Always, if you have it:** `--draft-model` with the DSpark draft model for Inkling 2 Mini
  (`Inkling-2-Mini-dspark-Q8_0.gguf`, 0.5 GB). It gives the largest generation speed-up, most
  of all in long conversations and coding agents, and does not change the output distribution.
- **Without a draft model:** `--fast`, if speed matters more than accuracy.

Thinking is on by default at high effort, so a short `max_tokens` can be used up before any
answer text. Pass `reasoning_effort` (`"low"` … `"high"`) in the request to control it.

## Speed

Measured on an M5 Max against llama.cpp on the same weights: a chat prompt of source code of the
given length, then 160 tokens of greedy generation. Expect less on smaller chips, and 10–20%
variation with how warm the machine is (up to 30% for prompts of 40K tokens). [docs/design.md](docs/design.md#measurements) has the
method, the comparison with earlier versions and what each option costs.

Prompt processing, by prompt length in tokens (median of repeated runs; single runs at 100K;
llama.cpp was not measured at 12K):

| File | 2.4K context | llama.cpp | 12K context | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **4,770 tok/s** | 760–780 tok/s | **5,500 tok/s** | **4,380 tok/s** | 372 tok/s | **3,380 tok/s** | 236 tok/s |
| `UD-Q4_K_XL` | **4,730 tok/s** | 740–790 tok/s | **5,280 tok/s** | **3,910 tok/s** | 375 tok/s | **3,410 tok/s** | 238 tok/s |
| `UD-Q2_K_XL` | **4,780 tok/s** | 610–720 tok/s | **5,500 tok/s** | **4,230 tok/s** | 388 tok/s | **3,400 tok/s** | 238 tok/s |

The same by mode, with `UD-Q4_K_XL`:

| Mode | 2.4K context | 12K context | 40K context |
|---|---|---|---|
| default | **4,730 tok/s** | **5,280 tok/s** | **3,910 tok/s** |
| `--low-mem` | 3,810 tok/s | 4,720 tok/s | 3,720 tok/s |
| `--precise` | 3,550 tok/s | 3,850 tok/s | 2,940 tok/s |

Generation after that prompt, without a draft model (range over two requests):

| File | 2.4K context | llama.cpp | 40K context | llama.cpp | 100K context | llama.cpp |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **94–95 tok/s** | 40–41 tok/s | **83 tok/s** | 30–32 tok/s | **70 tok/s** | 21–23 tok/s |
| `UD-Q4_K_XL` | **92–94 tok/s** | 46–48 tok/s | **82 tok/s** | 33–36 tok/s | **69–70 tok/s** | 23–25 tok/s |
| `UD-Q2_K_XL` | **95 tok/s** | 49–51 tok/s | **83 tok/s** | 34–37 tok/s | **71 tok/s** | 24–25 tok/s |

The same with the DSpark draft model on both sides (llama.cpp was not measured at 100K):

| File | 2.4K context | llama.cpp | 40K context | llama.cpp | 100K context |
|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **103–115 tok/s** | 60–65 tok/s | **118–121 tok/s** | 49–56 tok/s | **104–114 tok/s** |
| `UD-Q4_K_XL` | **104–134 tok/s** | 72–76 tok/s | **112–127 tok/s** | 53–58 tok/s | **88–122 tok/s** |
| `UD-Q2_K_XL` | **98–111 tok/s** | 76–79 tok/s | **106–123 tok/s** | 58–62 tok/s | **90–111 tok/s** |

With `--fast`, generation on the same requests (prompts run at the speeds above):

| File | 2.4K context | with draft model | 40K context | with draft model | 100K context | with draft model |
|---|---|---|---|---|---|---|
| `UD-Q8_K_XL` | **106–107 tok/s** | 107–119 tok/s | **92 tok/s** | 104–124 tok/s | **77 tok/s** | 97–117 tok/s |
| `UD-Q4_K_XL` | **103–106 tok/s** | 110–114 tok/s | **91–92 tok/s** | 95–120 tok/s | **75–77 tok/s** | 94–113 tok/s |
| `UD-Q2_K_XL` | **105–107 tok/s** | 106–125 tok/s | **91–92 tok/s** | 100–120 tok/s | **78 tok/s** | 96–116 tok/s |

- **Prompt processing is about 6x llama.cpp on short prompts and 10–14x on long ones.** The
  differences between the model files are within the variation between runs. It uses
  8-bit copies of the weights, which is not exact; `--precise` selects 16 bits at 2,940–3,850 tok/s
  ([details](docs/design.md#the-three-ways-to-process-a-prompt)).
- **Generation is 1.9–3.2x llama.cpp without a draft model and 1.3–2.3x with one.** The model file
  makes almost no difference to speed here.
- **`--fast` is worth it only without the draft model.** With one, the differences are within the
  variation between requests. Its error is about twice the default's
  ([details](docs/design.md#--fast)).
- **Generation reads an 8-bit copy of the attention cache**, which is slightly approximate: at 100K
  tokens it changed the most likely next token in 3 of 128 steps. `--no-kv8` turns it off, which makes
  generation about 20% slower at that length ([details](docs/design.md#--kv8-and---no-kv8)).
- **Follow-up turns:** adding 70 tokens to a cached 41K-token conversation takes 0.17 s
  before the first token, 400 tokens at 102K take 0.34 s.

## Several chats and subagents

The model answers one request at a time, but clients can send several at once:

- **Requests take turns.** They run first come, first served. A long answer pauses for waiting requests after
  at least 512 tokens and 6 seconds, then continues where it stopped, so a short request waits seconds,
  not minutes. Processing a prompt is not paused.
- **Up to eight other conversations stay cached,** so switching between them re-processes only what is new:
  returning to a 60K-token conversation takes 0.2 s.
- **Subagents share a common beginning,** such as the same system prompt and files, instead of each
  processing it again.
- **Memory is bounded.** On a 128 GB Mac the cached conversations take up to 32 GB on top of the figures above
  (less on smaller ones, 3 GB with `--low-mem`). Each is dropped after 5 minutes without use; the current one is kept.

[docs/design.md](docs/design.md#several-conversations) has the measurements and the details.

## Limitations

- One model architecture. Requests share one engine and take turns; they do not run in parallel.
- Text and images only; images must be sent inline (base64).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- Prompts are processed with 8-bit copies of the weights by default, which is not exact
  (`--precise` selects 16 bits); the 8-bit attention cache (`--no-kv8` turns it off) and `--fast` are
  approximations too.
- The older `dspark-Inkling-2-Mini-BF16.gguf` draft model layout is rejected.

[docs/design.md](docs/design.md#limitations-in-detail) has the details and the measurements.

## More

- [docs/design.md](docs/design.md): what each option costs, how the engine works, code layout,
  and how it was validated against llama.cpp.
- Tests, all of which need a model file for its vocabulary (`INKLING_MODEL=path`, or a file in
  `./models/`):
  - `sh tests/build_server_mock.sh && python3 tests/server_test.py` runs the API tests against a
    mock engine, with no GPU work.
  - `tests/tok_compare.sh` compares the tokenizer with llama.cpp's and so also needs a built
    llama.cpp checkout (`LLAMA_DIR`) and a model file llama.cpp can load (any except Q8_K_XL).
  - `build/vision-test MMPROJ IMAGE` (built by `make`) runs the image encoder alone and can
    compare its output with a dump made by `ref/tools/ref_mtmd.cpp`.
  - `build/ink-test` (built by `make`) times the engine and compares logits with reference
    dumps made by `ref/tools/ref_logits.cpp`, which links llama.cpp.

## License

MIT, see [LICENSE](LICENSE). Third-party components and data are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model files are not part of this
repository and have their own license.
