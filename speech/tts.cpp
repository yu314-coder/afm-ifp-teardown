// Text -> audio tokens (12.5 per second of sound) with the 3B model and a voice adapter.
// Audio ids start at 264192. Their 64,000 int4 rows sit directly before the text embedding in main-h16g.odix; they are the
// input embeddings of the audio tokens and, tied, the readout for the audio logits.
// usage: afm-tts model.gguf voice.lora.gguf main-h16g.odix codes-offset scales-offset locale voice out-tokens.txt max-tokens temp seed < text
#include "common.h"
#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cmath>
#include <iostream>
#include <iterator>
#include <numeric>
#include <random>

static const int D = Model::D, NA = 64000, A0 = 264192, TOPK = 50;

static std::vector<float> audio_rows(const char * path, size_t codes, size_t scales) {
    const int fd = open(path, O_RDONLY); struct stat st;
    if (fd < 0 || fstat(fd, &st)) die(std::string("cannot open ") + path);
    if (codes + (size_t) NA * D / 2 > (size_t) st.st_size || scales + 2 * NA > (size_t) st.st_size) die("audio table outside the file");
    auto * d = (const uint8_t *) mmap(0, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0); if (d == MAP_FAILED) die("mmap failed");
    std::vector<float> E((size_t) NA * D); const auto * S = (const __fp16 *) (d + scales);
    for (int t = 0; t < NA; t++) for (int j = 0; j < D; j++) {         // 8 rows interleaved: per dimension 4 bytes, low nibble first
        int n = d[codes + (size_t) (t / 8) * D * 4 + j * 4 + (t % 8) / 2];
        n = t & 1 ? n >> 4 : n & 15; if (n > 7) n -= 16;
        E[(size_t) t * D + j] = n * (float) S[t];
    }
    munmap((void *) d, st.st_size); close(fd); return E;
}

int main(int c, char ** v) {
    if (c != 12) die("run this through afm_speech.py");
    const std::string locale = v[6], voice = v[7]; const int max_tokens = atoi(v[9]); const double temp = atof(v[10]);
    const std::string text((std::istreambuf_iterator<char>(std::cin)), {});
    const auto E = audio_rows(v[3], strtoull(v[4], 0, 0), strtoull(v[5], 0, 0));

    const std::string head = "<bos><start_of_turn>system\n<end_of_turn>\n<start_of_turn>developer\nThe user's locale is " + locale +
        ".\n\nmodalities: text audio\n\nvoice: " + voice + ".\n\nA narration of text using natural-sounding voice with proper tone.\n"
        "<end_of_turn>\n<start_of_turn>user\n";
    Model M(v[1], v[2], max_tokens + (int) text.size() + 512, true);
    auto prompt = M.tokenize(head, true);                              // control tokens written in the text itself stay plain text
    for (auto t : M.tokenize(text, false)) prompt.push_back(t);
    for (auto t : M.tokenize("<end_of_turn>\n<start_of_turn>model\n", true)) prompt.push_back(t);
    for (size_t i = 0; i < prompt.size(); i += 512) M.feed(prompt.data() + i, nullptr, (int) std::min<size_t>(512, prompt.size() - i));

    const int NV = llama_vocab_n_tokens(M.vo); std::vector<float> L(NV + NA); std::vector<int> id(L.size()), audio;
    std::mt19937 rng((unsigned) atoi(v[11])); bool done = false; const auto t0 = ggml_time_us();
    for (int k = 0; k < max_tokens && !done; k++) {
        memcpy(L.data(), llama_get_logits_ith(M.x, -1), NV * sizeof(float));
        cblas_sgemv(CblasRowMajor, CblasNoTrans, NA, D, 1.f, E.data(), D, llama_get_embeddings_ith(M.x, -1), 1, 0.f, L.data() + NV, 1);
        int p = (int) (std::max_element(L.begin(), L.end()) - L.begin());
        if (temp > 0) {
            std::iota(id.begin(), id.end(), 0);
            std::partial_sort(id.begin(), id.begin() + TOPK, id.end(), [&](int a, int b) { return L[a] > L[b]; });
            std::vector<double> w(TOPK); for (int i = 0; i < TOPK; i++) w[i] = std::exp((L[id[i]] - L[id[0]]) / temp);
            p = id[std::discrete_distribution<int>(w.begin(), w.end())(rng)];
        }
        if (p >= NV) { audio.push_back(p - NV); M.feed(nullptr, &E[(size_t) (p - NV) * D], 1); }
        else if (llama_vocab_is_eog(M.vo, p)) done = true;
        else { const llama_token t = p; M.feed(&t, nullptr, 1); }
    }
    if (audio.empty()) die("the model produced no audio");
    FILE * f = fopen(v[8], "w"); if (!f) die(std::string("cannot write ") + v[8]);
    for (int a : audio) fprintf(f, "%d\n", a);
    fclose(f);
    fprintf(stderr, "%zu audio tokens, %.1f s of sound in %.1f s\n", audio.size(), audio.size() / 12.5, (ggml_time_us() - t0) / 1e6);
    if (!done) fprintf(stderr, "warning: stopped at --max-tokens; the speech is cut off\n");
    fflush(stderr); _exit(0);
}
