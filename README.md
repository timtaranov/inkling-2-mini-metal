# inkling-2-mini-metal

A single-model inference server for [Inkling 2 Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
on Apple silicon, with an OpenAI-compatible API. It is written from scratch for this one model
and for Metal: it does not link llama.cpp or ggml.

On the machine it was built on (M5 Max, 128 GB) it processes prompts at 2,200–4,700 tokens per
second and generates at 50–125 tokens per second depending on context length and options. On the
same weights llama.cpp does 235–790 and 21–48.

> **Experimental.** It runs one model architecture only, and has only ever been run on one
> machine, an M5 Max. Other Apple silicon Macs should work but are untested, and the kernels are
> tuned for that GPU.

## Requirements

- An Apple silicon Mac with macOS 27 or later: the kernels are built for Metal 4.1, which older
  systems do not have.
- Xcode command-line tools (`clang++`, `make`) and `python3`.
- Memory: 39–47 GB depending on the model file, 18–32 GB with `--low-mem`, plus the context
  cache ([by file](docs/design.md#model-files-and-memory)).
- A GGUF file of Inkling 2 Mini.

## Quick start

```sh
git clone https://github.com/timtaranov/inkling-2-mini-metal && cd inkling-2-mini-metal
make                                              # builds ./inkling-server

mkdir -p models                                   # put these files here:
#   Inkling-2-Mini-UD-Q8_K_XL.gguf     the model   (https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)
#   Inkling-2-Mini-dspark-Q8_0.gguf    its DSpark draft model, 0.5 GB
#   Inkling-2-Mini-mmproj-BF16.gguf    its image encoder, 0.6 GB

# --low-mem keeps memory at about 34 GB; leave it out for prompts twice as fast (about 50 GB)
./inkling-server --verbose --model models/Inkling-2-Mini-UD-Q8_K_XL.gguf --low-mem \
                 --draft-model models/Inkling-2-Mini-dspark-Q8_0.gguf \
                 --mmproj models/Inkling-2-Mini-mmproj-BF16.gguf
```

The draft model is optional but recommended: it makes generation 1.2–1.6x faster (more on output
that repeats code, and more at long context) without changing the output distribution. Leave
`--draft-model` out to run without it. The image encoder is optional too: `--mmproj` lets chat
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
| `--low-mem` | off | Least memory. Prompts are processed at 16 bits, one layer's weights expanded at a time: about half as fast as the default |
| `--draft-model PATH` | none | DSpark draft model (recommended): faster generation through verified drafts, same output distribution |
| `--draft N` | 7 with a draft model, else 0 | Max tokens drafted per pass (0–7) |
| `--kv8` | off | 8-bit attention cache for generation: faster at long context, slightly approximate |
| `--mmproj PATH` | none | Image encoder of the model: accept images in chat requests |
| `--image-max-tokens N` | 1024 | Scale larger images down to N tokens (1–4096); more tokens keep more detail |
| `--precise` | off | 16-bit weights everywhere instead of 8-bit copies: prompts about 30% slower, generation about 25% slower, and the most memory (60–67 GB) |
| `--ctx N` | 262144 | Context limit in tokens |
| `--batch N` | 4096 | Prompt-processing batch size |
| `--host`, `--port` | 127.0.0.1, 8080 | Listen address |
| `--alias`, `--api-key`, `--verbose` | | Model id in the API, required bearer token, engine logging |
| `--keep-warm S`, `--keep-wired S` | 600, 1800 | Keep the GPU awake / its memory wired after a request |

Which options to use:

- **Less than 64 GB of memory:** `--low-mem`.
- **Always, if you have it:** `--draft-model` with the DSpark draft model for Inkling 2 Mini
  (`Inkling-2-Mini-dspark-Q8_0.gguf`, 0.5 GB). It gives the largest generation speed-up, most
  of all in long conversations and coding agents, and does not change the output distribution.
- **No draft model at hand:** `--kv8` helps at long context, at a small cost in exactness.

Thinking is on by default at high effort, so a short `max_tokens` can be used up before any
answer text. Pass `reasoning_effort` (`"low"` … `"high"`) in the request to control it.

## Speed

Measured on an M5 Max against llama.cpp on the same weights: a chat prompt of source code of
the given length, then 160 tokens of greedy generation. Expect less on smaller chips, and
10–20% variation with how warm the machine is. [docs/design.md](docs/design.md) has the method,
the comparison with earlier versions and what each option costs.

Prompt processing and generation with default options (Q8_K_XL and Q4_K_XL are within 3% of
each other on this server; the llama.cpp columns span both):

| Prompt | Prompt processing | llama.cpp | Generation afterwards | llama.cpp |
|---|---|---|---|---|
| 2.4K tokens | **4,500–4,700 tok/s** | 740–790 tok/s | **92 tok/s** | 40–48 tok/s |
| 40K tokens | **3,600 tok/s** | 370–375 tok/s | **73 tok/s** | 30–36 tok/s |
| 100K tokens | **2,200 tok/s** | 236–238 tok/s | **51–53 tok/s** | 21–25 tok/s |

Generation with the long-context options, on coding requests of 400 tokens (Q4_K_XL,
`--low-mem`, greedy):

| Test | No options | `--kv8` | `--draft-model` |
|---|---|---|---|
| 12.5K-token file, explain + write a helper | 86 tok/s | — | 96–107 tok/s |
| 12.5K-token file, rewrite a function | 86 tok/s | — | 119–125 tok/s |
| 119K tokens of source, explain + write a helper | 48–49 tok/s | 61 tok/s | 64 tok/s |
| 119K tokens of source, rewrite a function | 50 tok/s | 62 tok/s | 96 tok/s |

A follow-up turn that adds ~200 tokens to a cached 40K-token conversation takes about 0.25 s
before the first token (0.6 s with `--low-mem`).

## Limitations

- One model architecture, one conversation, one request at a time.
- Text and images only; images must be sent inline (base64).
- No grammar-constrained output; `tool_choice: "required"` behaves like `"auto"`.
- Prompts are processed with 8-bit copies of the weights by default, which is not exact
  (`--precise` selects 16 bits); `--kv8` is an approximation too.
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
