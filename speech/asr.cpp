// Speech -> text with the 3B model and the dictation adapter.
// 16 kHz sound -> log-mel features -> the speech encoder that macOS ships (run through Accelerate's public BNNS Graph API)
// -> 8 embeddings per 0.64 s, interleaved with the text the model writes.
// usage: afm-asr model.gguf asr_natural_dictation_speech.lora.gguf model.bnnsir sound.wav   (16 kHz, 16-bit, mono)
#include "common.h"
#include <Accelerate/Accelerate.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cmath>
#include <fstream>
#include <iterator>

static const int D = Model::D, NM = 80, CHUNK = 64, NE = 8;            // mel bands; frames and embeddings per encoder step
enum { VOICE_MODE_START = 256016, SWITCH_A1 = 256018, SWITCH_T1 = 256019 };

// per-band mean and deviation of the features: the two 80-float tables in SpeechEngine's constants
static void norm_tables(std::vector<float> & mean, std::vector<float> & dev) {
    if (!dlopen("/System/Library/PrivateFrameworks/SpeechEngine.framework/SpeechEngine", RTLD_LAZY)) die("SpeechEngine is not on this Mac");
    const mach_header_64 * h = nullptr;
    for (uint32_t i = 0; i < _dyld_image_count(); i++)
        if (strstr(_dyld_get_image_name(i), "/SpeechEngine.framework/")) h = (const mach_header_64 *) _dyld_get_image_header(i);
    if (!h) die("SpeechEngine is not loaded");
    std::vector<std::vector<float>> found;
    for (const char * seg : { "__AUTH_CONST", "__DATA_CONST", "__TEXT" }) {
        unsigned long n = 0; const auto * p = (const float *) getsectiondata(h, seg, "__const", &n); n /= 4;
        for (unsigned long i = 0, s = 0; p && i <= n; i++) {
            if (i < n && p[i] > 1 && p[i] < 14) continue;
            if (i - s == NM) found.emplace_back(p + s, p + i);
            s = i + 1;
        }
    }
    if (found.size() != 2) die("feature normalisation tables not found in this macOS version");
    const auto avg = [](const std::vector<float> & a) { float s = 0; for (float x : a) s += x; return s / a.size(); };
    const bool sw = avg(found[0]) < avg(found[1]); mean = found[sw]; dev = found[!sw];
}

static std::vector<float> read_wav(const char * path) {
    std::ifstream f(path, std::ios::binary); const std::string s((std::istreambuf_iterator<char>(f)), {});
    const auto u32 = [&](size_t o) { uint32_t x; memcpy(&x, s.data() + o, 4); return x; };
    const auto u16 = [&](size_t o) { uint16_t x; memcpy(&x, s.data() + o, 2); return x; };
    if (s.size() < 12 || s.compare(0, 4, "RIFF") || s.compare(8, 4, "WAVE")) die("not a WAV file");
    bool ok = false;
    for (size_t o = 12; o + 8 <= s.size(); ) {
        const size_t n = u32(o + 4), b = o + 8;
        if (!s.compare(o, 4, "fmt ") && b + 16 <= s.size()) ok = u16(b + 2) == 1 && u32(b + 4) == 16000 && u16(b + 14) == 16;
        if (!s.compare(o, 4, "data")) {
            if (!ok) die("the WAV file must be 16 kHz, 16-bit, mono");
            const size_t k = std::min(n, s.size() - b) / 2; std::vector<int16_t> q(k); memcpy(q.data(), s.data() + b, k * 2);
            return std::vector<float>(q.begin(), q.end());
        }
        o = b + n + (n & 1);
    }
    die("no sound in the WAV file");
}

// 80 HTK mel bands (125-7600 Hz) every 10 ms: pre-emphasis 0.97, 25 ms Hann window, 512-point magnitude, log, normalised
static std::vector<float> features(const std::vector<float> & x) {
    std::vector<float> mean, dev, win(400), bank(NM * 257, 0.f), F; norm_tables(mean, dev);
    for (int i = 0; i < 400; i++) win[i] = .5f - .5f * cosf(2 * M_PI * i / 399);
    const auto mel = [](double hz) { return 1127.0 * log(1 + hz / 700); };
    const double lo = mel(125), st = (mel(7600) - lo) / (NM + 1);
    for (int b = 0; b < NM; b++) for (int k = 0; k < 257; k++) {
        const double w = 1 - fabs((mel(k * 31.25) - lo) / st - (b + 1)); if (w > 0) bank[b * 257 + k] = w;
    }
    auto dft = vDSP_DFT_zop_CreateSetup(NULL, 512, vDSP_DFT_FORWARD); std::vector<float> r(512), z(512), R(512), I(512), mag(257), e(NM);
    for (size_t o = 0; o + 401 <= x.size(); o += 160) {
        std::fill(r.begin(), r.end(), 0.f);
        for (int i = 0; i < 400; i++) r[i] = (x[o + i + 1] - .97f * x[o + i]) * win[i];
        vDSP_DFT_Execute(dft, r.data(), z.data(), R.data(), I.data());
        for (int k = 0; k < 257; k++) mag[k] = hypotf(R[k], I[k]);
        cblas_sgemv(CblasRowMajor, CblasNoTrans, NM, 257, 1.f, bank.data(), 257, mag.data(), 1, 0.f, e.data(), 1);
        for (int b = 0; b < NM; b++) F.push_back((logf(std::max(e[b], 1.f)) - mean[b]) / dev[b]);
    }
    vDSP_DFT_DestroySetup(dft); return F;
}

// streaming encoder: its caches are updated in place, `timestep` is fed back by hand
static std::vector<float> encode(const char * path, const std::vector<float> & F) {
    const int fd = open(path, O_RDONLY); struct stat s; if (fd < 0 || fstat(fd, &s)) die(std::string("cannot open ") + path);
    void * p = mmap(0, s.st_size, PROT_READ, MAP_PRIVATE, fd, 0); if (p == MAP_FAILED) die("mmap failed");
    bnns_graph_t g = { p, (size_t) s.st_size }; auto c = BNNSGraphContextMake(g); if (!c.data) die("cannot load the speech encoder");
    BNNSGraphContextSetArgumentType(c, BNNSGraphArgumentTypePointer);
    const size_t n = BNNSGraphGetArgumentCount(g, NULL); std::vector<const char *> name(n); BNNSGraphGetArgumentNames(g, NULL, n, name.data());
    std::vector<std::vector<char>> buf(n); std::vector<bnns_graph_argument_t> arg(n); int ix = -1, ie = -1, it = -1, in = -1;
    for (size_t i = 0; i < n; i++) {
        BNNSTensor t = {}; BNNSGraphContextGetTensor(c, NULL, name[i], true, &t);
        size_t z = 2; for (int k = 0; k < t.rank; k++) z *= t.shape[k];
        buf[i].assign(z, 0); arg[i].data_ptr = buf[i].data(); arg[i].data_ptr_size = z;
        const std::string a = name[i]; if (a == "x") ix = i; if (a == "audio_embeddings") ie = i; if (a == "timestep") it = i; if (a == "new_timestep") in = i;
    }
    if (ix < 0 || ie < 0 || it < 0 || in < 0 || buf[ix].size() < 2 * CHUNK * NM || buf[ie].size() < 2 * NE * D) die("unexpected speech encoder interface");
    const size_t wz = BNNSGraphContextGetWorkspaceSize(c, NULL); char * W; if (posix_memalign((void **) &W, 16384, wz)) die("out of memory");
    std::vector<float> E;
    for (size_t o = 0; o < F.size(); o += CHUNK * NM) {
        auto * x = (__fp16 *) buf[ix].data(); for (int i = 0; i < CHUNK * NM; i++) x[i] = o + i < F.size() ? F[o + i] : 0.f;
        if (BNNSGraphContextExecute(c, NULL, n, arg.data(), wz, W)) die("the speech encoder failed");
        const auto * e = (const __fp16 *) buf[ie].data(); E.insert(E.end(), e, e + NE * D);
        memcpy(buf[it].data(), buf[in].data(), 2);
    }
    free(W); BNNSGraphContextDestroy(c); munmap(p, s.st_size); close(fd); return E;
}

int main(int c, char ** v) {
    if (c != 5) die("run this through afm_speech.py");
    auto pcm = read_wav(v[4]); pcm.insert(pcm.end(), 48000, 0.f);      // the text lags the sound: 3 s of silence flush it
    const auto E = encode(v[3], features(pcm)); const int T = (int) (E.size() / D);
    Model M(v[1], v[2], T * 3 + 512, false);
    M.feed(M.tokenize("<bos><start_of_turn>system\n<end_of_turn>\n<start_of_turn>developer\nmodalities: text audio\nTranscribe continuously "
                      "the user audio into text step-by-step as it streams. Follow the a1t1 interleaving format, processing audio in chunks of "
                      "8 tokens at a time.<end_of_turn>\n", true));
    M.feed({ VOICE_MODE_START });
    const int NV = llama_vocab_n_tokens(M.vo); std::string out;
    for (int a = 0; a < T; a += NE) {
        M.feed(nullptr, &E[(size_t) a * D], NE); M.feed({ SWITCH_T1 });
        for (int k = 0; k < 24; k++) {
            const float * l = llama_get_logits_ith(M.x, -1); const auto t = (llama_token) (std::max_element(l, l + NV) - l);
            M.feed({ t }); if (t == SWITCH_A1 || llama_vocab_is_eog(M.vo, t)) break;
            out += M.piece(t);
        }
    }
    const size_t s = out.find_first_not_of(" \n"); puts(s == std::string::npos ? "" : out.c_str() + s);
    fflush(stdout); _exit(0);
}
