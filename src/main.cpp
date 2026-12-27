// inkling-server: OpenAI-compatible HTTP server for Inkling 2 Mini.
#include "engine.h"
#include "gguf.h"
#include "server.h"
#include "vision.h"
#include "tokenizer.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <sys/sysctl.h>
#endif
#include <unistd.h>

namespace {

const char * DEFAULT_MODEL_NAME = "Inkling-2-Mini-UD-Q8_K_XL.gguf";

// Directory containing the running executable ("." if it cannot be determined).
std::string executable_dir(const char * argv0) {
    char raw[PATH_MAX] = {0};
#if defined(__APPLE__)
    uint32_t size = sizeof(raw);
    if (_NSGetExecutablePath(raw, &size) != 0) raw[0] = 0;
#endif
    if (!raw[0] && argv0) snprintf(raw, sizeof(raw), "%s", argv0);
    char resolved[PATH_MAX];
    std::string path = realpath(raw, resolved) ? resolved : raw;
    size_t slash = path.rfind('/');
    return slash == std::string::npos ? "." : path.substr(0, slash);
}

const char * MODEL_HINT =
    "Model files (GGUF): https://huggingface.co/unsloth/Inkling-2-Mini-GGUF\n"
    "Pass one with --model PATH, or set INKLING_MODEL, or put Inkling-2-Mini-UD-Q8_K_XL.gguf\n"
    "in ./models/ or next to this folder.\n";

void usage(const char * prog, const std::string & default_model) {
    printf("usage: %s --model PATH [options]\n\n"
           "  --model PATH     GGUF model file of Inkling 2 Mini.  Without it: $INKLING_MODEL, then\n"
           "                   %s in ./models/ or next to this folder\n"
           "  --host HOST      address to listen on (default: 127.0.0.1)\n"
           "  --port N         port to listen on, 0 = any free port (default: 8080)\n"
           "  --ctx N          maximum context length in tokens (default: engine default)\n"
           "  --batch N        prompt-processing batch size (default: engine default)\n"
           "  -np N, --parallel N\n"
           "                   requests answered at the same time, 1-8, or auto (default: auto = 8 with 96 GB of\n"
           "                   memory or more, 6 with 64 GB, 4 below that or with --low-mem).  Further requests\n"
           "                   wait in line; each conversation held takes memory\n"
           "  --precise        16-bit arithmetic for prompts and the file's own weights for generation, instead of\n"
           "                   8-bit copies: both 20-30%% slower, 14-25 GB of memory.  Implies --no-kv8 unless\n"
           "                   --kv8 is given\n"
           "  --fast           generate from 4-bit copies of the attention projections and the output head:\n"
           "                   10-15%% faster without a draft model, no clear gain with one, less exact\n"
           "                   (--fast and --precise exclude each other, the last one wins)\n"
           "  --low-mem        make the 8-bit expert copies for prompts while a prompt runs instead of keeping\n"
           "                   them: 12 GB less memory (15-23 GB), prompts 5-20%% slower (short ones most);\n"
           "                   generation is unchanged\n"
           "  --no-kv8         generate from the 16-bit attention cache instead of an 8-bit copy of it: slower\n"
           "                   at long context (tens of thousands of tokens), slightly more accurate\n"
           "  --kv8            use the 8-bit copy: the default, except with --precise\n"
           "  --draft-model PATH, -md PATH\n"
           "                   DSpark draft model (e.g. ../Inkling-2-Mini-dspark-Q8_0.gguf): it drafts the next\n"
           "                   tokens and one multi-token pass verifies them.  Faster generation, most of all\n"
           "                   at long context and on output that repeats code; same output distribution\n"
           "  --draft N        max tokens drafted per pass, 0-7 (default 7 with --draft-model, else 0).  Without\n"
           "                   a draft model, drafts are copied from the context (experimental, little gain)\n"
           "  --mmproj PATH    image encoder of the model (e.g. Inkling-2-Mini-mmproj-BF16.gguf): accept images in\n"
           "                   chat requests.  Without it: $INKLING_MMPROJ, else image input is refused\n"
           "  --image-max-tokens N\n"
           "                   larger images are scaled down to at most N tokens, 1-4096 (default 1024; one token\n"
           "                   covers 40 x 40 pixels)\n"
           "  --keep-wired S   keep GPU memory wired for S seconds after the last request, 0 = forever\n"
           "                   (default: 1800; the first request after that pays ~0.5 s to re-map)\n"
           "  --keep-warm S    keep the GPU out of its idle power state for S seconds after the last\n"
           "                   request (default: 600, 0 = off; avoids ~0.3 s of latency after idling)\n"
           "  --alias NAME     model id reported by the API (default: inkling-2-mini)\n"
           "  --api-key KEY    require 'Authorization: Bearer KEY'\n"
           "  --verbose        verbose engine logging\n"
           "  --help           show this help\n",
           prog, default_model.c_str());
}

bool parse_int(const char * s, int & out) {
    char * end = nullptr;
    long v = strtol(s, &end, 10);
    if (!*s || *end || v < 0 || v > INT_MAX) return false;
    out = (int) v;
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string default_model = DEFAULT_MODEL_NAME;
    const std::string exe_dir = executable_dir(argv[0]);
    std::string model;
    bool draft_given = false;   // --draft N was passed (so --draft 0 with a draft model means no drafting)
    bool kv8_given = false;     // --kv8 or --no-kv8 was passed (without either, --precise turns it off)
    ink::EngineOptions eopt;
    ink::ServerOptions sopt;
    ink::VisionOptions vopt;
    std::string mmproj;

    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        auto value = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s requires a value\n", arg.c_str());
                exit(2);
            }
            return argv[++i];
        };
        auto int_value = [&](int & out, int min) {
            const char * v = value();
            if (!parse_int(v, out) || out < min) {
                fprintf(stderr, "error: invalid value for %s: %s\n", arg.c_str(), v);
                exit(2);
            }
        };
        if (arg == "--help" || arg == "-h") {
            usage(argv[0], default_model);
            return 0;
        } else if (arg == "--model" || arg == "-m") {
            model = value();
        } else if (arg == "--host") {
            sopt.host = value();
        } else if (arg == "--port") {
            int_value(sopt.port, 0);
            if (sopt.port > 65535) {
                fprintf(stderr, "error: invalid port\n");
                return 2;
            }
        } else if (arg == "--ctx" || arg == "-c") {
            int_value(eopt.max_ctx, 1);
        } else if (arg == "--batch" || arg == "-b") {
            int_value(eopt.batch, 1);
        } else if (arg == "--parallel" || arg == "-np" || arg == "--np") {
            const std::string v = value();
            if (v == "auto" || v == "-1") {
                eopt.parallel = 0;
            } else if (!parse_int(v.c_str(), eopt.parallel) || eopt.parallel < 1 || eopt.parallel > ink::EngineOptions::kMaxParallel) {
                fprintf(stderr, "error: %s must be auto or 1-%d\n", arg.c_str(), ink::EngineOptions::kMaxParallel);
                return 2;
            }
        } else if (arg == "--keep-wired") {
            int_value(eopt.keep_wired_s, 0);
        } else if (arg == "--keep-warm") {
            int_value(eopt.keep_warm_s, 0);
        } else if (arg == "--low-mem") {
            eopt.low_mem = true;
        } else if (arg == "--kv8") {
            eopt.kv8 = kv8_given = true;
        } else if (arg == "--no-kv8") {
            eopt.kv8 = false;
            kv8_given = true;
        } else if (arg == "--draft-model" || arg == "-md") {
            eopt.draft_model = value();
        } else if (arg == "--draft") {
            int_value(eopt.draft, 0);
            if (eopt.draft > 7) eopt.draft = 7;
            draft_given = true;
        } else if (arg == "--mmproj") {
            mmproj = value();
        } else if (arg == "--image-max-tokens") {
            int_value(vopt.max_tokens, 1);
            if (vopt.max_tokens > 4096) vopt.max_tokens = 4096;
        } else if (arg == "--precise") {
            eopt.precise = true;
            eopt.fast = false;
        } else if (arg == "--fast") {
            eopt.fast = true;
            eopt.precise = false;
        } else if (arg == "--alias") {
            sopt.alias = value();
        } else if (arg == "--api-key") {
            sopt.api_key = value();
        } else if (arg == "--verbose" || arg == "-v") {
            eopt.verbose = true;
            sopt.verbose = true;
            vopt.verbose = true;
        } else {
            fprintf(stderr, "error: unknown argument: %s\n\n", arg.c_str());
            usage(argv[0], default_model);
            return 2;
        }
    }

    if (!eopt.draft_model.empty() && !draft_given) eopt.draft = 7;
    if (eopt.precise && !kv8_given) eopt.kv8 = false;

    // no --model: the environment, then the default file in the usual places
    if (model.empty()) {
        const char * env = getenv("INKLING_MODEL");
        if (env && *env) model = env;
    }
    if (model.empty()) {
        for (const char * dir : {"/models/", "/../", "/"}) {
            const std::string cand = exe_dir + dir + DEFAULT_MODEL_NAME;
            if (access(cand.c_str(), R_OK) == 0) { model = cand; break; }
        }
    }
    if (model.empty() || access(model.c_str(), R_OK) != 0) {
        if (model.empty()) fprintf(stderr, "error: no model file given\n\n%s", MODEL_HINT);
        else fprintf(stderr, "error: cannot read model file %s\n\n%s", model.c_str(), MODEL_HINT);
        return 1;
    }
    if (mmproj.empty()) {
        const char * env = getenv("INKLING_MMPROJ");
        if (env && *env) mmproj = env;
    }
    if (!mmproj.empty() && access(mmproj.c_str(), R_OK) != 0) {
        fprintf(stderr, "error: cannot read image encoder file %s\n", mmproj.c_str());
        return 1;
    }
    if (!eopt.draft_model.empty() && access(eopt.draft_model.c_str(), R_OK) != 0) {
        fprintf(stderr, "error: cannot read draft model file %s\n", eopt.draft_model.c_str());
        return 1;
    }
    // memory check
    {
        uint64_t mem = 0;
        size_t len = sizeof(mem);
        if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0) {
            const double gb = (double) mem / (1ull << 30);
            if (!eopt.low_mem && !eopt.precise && gb < 48)
                fprintf(stderr, "warning: this Mac has %.0f GB of memory; without --low-mem the server needs 27-34 GB.\n"
                                "         Consider --low-mem (15-23 GB, prompts 5-20%% slower).\n", gb);
            else if (gb < 28)
                fprintf(stderr, "warning: this Mac has %.0f GB of memory; the server needs 14-25 GB depending on the model file.\n", gb);
        }
    }

    try {
        char resolved[PATH_MAX];
        if (realpath(model.c_str(), resolved)) model = resolved;
        fprintf(stderr, "loading %s\n", model.c_str());
        ink::GGUF gguf(model);
        {
            const std::string arch = gguf.str("general.architecture", "");
            if (arch != "inkling2" && arch != "inkling2_loop") {
                fprintf(stderr, "error: this server only runs Inkling 2 Mini; %s is a '%s' model\n\n%s", model.c_str(), arch.c_str(), MODEL_HINT);
                return 1;
            }
        }
        ink::Tokenizer tokenizer(gguf);
        std::unique_ptr<ink::Engine> engine = ink::Engine::create(gguf, eopt);
        std::unique_ptr<ink::Vision> vision;
        if (!mmproj.empty()) {
            vision = ink::Vision::create(mmproj, vopt);
            if (vision->dim() != engine->n_embd()) {
                fprintf(stderr, "error: the image encoder %s does not match this model (width %d, model %d)\n", mmproj.c_str(), vision->dim(), engine->n_embd());
                return 1;
            }
        }
        fprintf(stderr, "model ready: vocab %d, context %d tokens, up to %d requests at once%s\n", engine->n_vocab(), engine->max_ctx(), engine->max_slots(), vision ? ", image input on" : "");
        return ink::run_server(*engine, tokenizer, gguf, sopt, vision.get());
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
