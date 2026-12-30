#pragma once
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

[[noreturn]] static void die(const std::string & s) { fprintf(stderr, "error: %s\n", s.c_str()); exit(1); }

// the 3B model with one adapter, and a running position
struct Model {
    static constexpr int D = 1536;
    llama_model * m; llama_context * x; const llama_vocab * vo; int pos = 0;

    Model(const char * path, const char * lora, int n_ctx, bool embeddings) {
        llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stderr); }, nullptr);
        llama_backend_init();
        auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
        m = llama_model_load_from_file(path, mp); if (!m) die(std::string("cannot load ") + path);
        if (llama_model_n_embd(m) != D) die("this is not the 3B model");
        auto cp = llama_context_default_params(); cp.n_ctx = n_ctx; cp.n_batch = 2048; cp.n_ubatch = 512;
        cp.embeddings = embeddings; cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        x = llama_init_from_model(m, cp); if (!x) die("cannot create a context");
        auto * a = llama_adapter_lora_init(m, lora); if (!a) die(std::string("cannot load ") + lora);
        llama_set_adapter_lora(x, a, 1.f);
        vo = llama_model_get_vocab(m);
    }
    std::vector<llama_token> tokenize(const std::string & s, bool special) const {
        std::vector<llama_token> t(s.size() + 8);
        const int n = llama_tokenize(vo, s.data(), s.size(), t.data(), t.size(), false, special);
        if (n < 0) die("tokenization failed");
        t.resize(n); return t;
    }
    std::string piece(llama_token t) const {
        char s[256]; const int n = llama_token_to_piece(vo, t, s, sizeof s, 0, false);
        return std::string(s, std::max(n, 0));
    }
    // n tokens, or n embedding rows if e is given; logits for the last one
    void feed(const llama_token * t, const float * e, int n) {
        auto b = llama_batch_init(n, e ? D : 0, 1); b.n_tokens = n;
        if (e) memcpy(b.embd, e, sizeof(float) * n * D); else memcpy(b.token, t, sizeof(llama_token) * n);
        for (int i = 0; i < n; i++) { b.pos[i] = pos++; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i + 1 == n; }
        if (llama_decode(x, b)) die("decoding failed (context full?)");
        llama_batch_free(b);
    }
    void feed(const std::vector<llama_token> & t) { if (!t.empty()) feed(t.data(), nullptr, (int) t.size()); }
};
