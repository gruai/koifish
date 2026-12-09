/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  \brief
 *  \author Yingshi Chen
 */

#include "./GoPT_strata.hpp"

#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../CLI_params.hpp"
#include "../Infer/GoPT.hpp"
#include "../Manifold/Optimizer.hpp"
#include "../Shoal/Fish.hpp"
#include "../TokenSet/Dictionary.hpp"
#include "../Utils/GST_Serialize.hpp"
#include "Batch.hpp"

namespace fs = std::filesystem;

QWen38_strata::QWen38_strata(const std::string& nam_, struct CLI_params params, MODEL_ROLE role, int flag) : QWen(nam_, params, role, flag) {
    // also support QWen2.5 model
    assert(arch == MODEL_ARCH::NTP_QWEN38_STRATA);
    dBase = config.model.sCardPath;
    // InitModel(0x0); //only for debug
    string sPack;
    config.ARG<std::filesystem::path>("pack_folder", dPackFolder);
    config.ARG<std::filesystem::path>("mtp_folder", dMTPFolder);
}
QWen38_strata::~QWen38_strata() {}

static const char* kQuants[] = {"Q2_0", "IQ2_XS", "IQ3_XXS", "IQ3_S"};  // the sizes setup.py offers for this repo
void QWen38_strata::InitModel(int flag) {
    _INFO("QWen38_strata::%s: init model\n", __func__);
    if (std::find(std::begin(kQuants), std::end(kQuants), tpQuant) == std::end(kQuants)) {
        std::cerr << "unknown --quant " << tpQuant << "\n";
        return;
    }
    int nShards       = 2;
    bool isDownloaded = true;
    for (int i = 1; i <= nShards; ++i) {
        string name = _sLOG("Qwen3.8-Flash-Next-GSQ-RCO-%s-%05d-of-%05d.gguf", tpQuant.c_str(), i, nShards);
        fPath fgguf = dBase / name;
        if (!std::filesystem::exists(fgguf)) {
            isDownloaded = false;
        }
        gguf_files.push_back(tpQuant + "/" + name);  // name should match that in fetch_meta(www, kRepo);
    }
    if (isDownloaded) {
    } else {
        DownloadGGUF("ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", gguf_files, tpQuant, dBase);
    }

    // NLP_AutoRegressive::InitModel(flag);
}

JSON _strata_jconfig_(int flag = 0x0) {
    JSON j = JSON::parse(
        R"({"model": {
                    "arch": "strata_qwen38",
                    "vocab_size": 248320,
                    "parameter": {
                        "Layer": 48,
                        "transformer": {
                            "Ctx": 1024,"Embed": 1024,"Ffn": 3072,"Head": 24,"KVHead": 2,"head_dim": 256
                        },
                        "tie_word_embeddings": false,
                        "max_pos_embeddings": 32768
                    },
                    "backbone": {
                        "embed_tokens": {"Embedding": []},
                        "output": {"CLASIFY": []}
                    }
                }                
                }           )");
    return j;
}

bool QWen38_strata::Build(int flag) {
    if (!BeforeBuild())
        return false;

    int iRet         = 0x0;
    bool isInitParam = false;
    // , isJModel = !config.jModel.empty();    assert(isJModel);
    isSymbolicAnalysis = true;

    InitInput(ctx_build, true, flag);
    //  isInitParam = true;     // would init param online, not here
    hForwTG = std::make_shared<TGraph>(this, "J_model", ctx_build, true);
    jToGraph(ctx_build, false, flag);
    assert(hCLS != nullptr);
    BuildLoss(ctx_build, hCLS->preLogits);
    iRet = BuildComputeGraph(0, ctx_build, 0x0);
    assert(iRet == 0x0);

    // Statistic(0x0);
    // if (!AfterBuild(false))   //isInitParam = false;
    //     return false;

    Dump(0x0);
    isSymbolicAnalysis = false;
    return true;
}

/**

 */
TOKEN_ID GOPT_strata::Sample(hBATCH hB, bool is_resampling) {
    TOKENS answers;
    hTokenizer tokenizer = fish_0->GetTokenizer();
    // strcpy(
    //     context_buffer,
    //     "248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 830, 11553, 13, 5044, 1683, 15060, 1472, 279, 3274, 11, 9307, 1328, 30800, 11, 2814, 47675, "
    //     "25605, 11, 321, 60445, 55404, 11, 27224, 11, 321, 30246, 303, 279, 1534, 4087, 13, 248046, 198, 248045, 846, 198, 14556, 248046, 198, 248045, 74455,
    //     " "198, 248068, 198");
    TOKENS prompt_tokens = hBatch_->curTokens(BATCH_INPUT::F_PROMPT_LEN);
    // context_buffer[0]    = '\0';
    // for (auto token : prompt_tokens) {
    //     snprintf(context_buffer + strlen(context_buffer), KOIFISH_CHAT_LIMIT64, "%d,", token);
    // }
    // int nChar = strlen(context_buffer);
    // assert(nChar <= KOIFISH_CHAT_LIMIT64);
    fish_0->ForwardOnRLS(0, 0);

    string cur_answer = tokenizer->Decode(answers);

    return answers[0];
}

// Blocks until the answer ends. on_token runs for each token id. Returns the DONE line.
// One call at a time. on_token must not throw.
std::string Strata_PIPE::generate(const std::vector<int>& prompt, int max_new, TOKENS& answer, int flag) {
    if(!isRun()){
        _ERROR("[strata] the engine is not started or empty!\n");
        return "";
    }
    std::string cmd = "GEN " + std::to_string(max_new) + " ";
    for (size_t i = 0; i < prompt.size(); ++i) cmd += (i ? "," : "") + std::to_string(prompt[i]);
    send(cmd);
    std::string line;
    while (read_line(line)) {
        if (line.rfind("T ", 0) == 0) {
            TOKEN_ID t = std::stoi(line.substr(2));
            answer.push_back(t);
            // on_token(std::stoi(line.substr(2)));
        }

        else if (line.rfind("DONE", 0) == 0)
            return line;
        else if (line.rfind("ERR", 0) == 0)
            throw std::runtime_error(line);
        // PP, RESUME and other lines: progress and notes
    }
    _ERROR("[strata] the engine stopped during the request!\n");
}

int QWen38_strata::ForwardOnRLS(int iter, int flag) {
    try {
        hBATCH hBatch           = curBatch(0x0);
        hTokenizer tokenizer    = GetTokenizer();
        TOKENS prompt_tokens    = hBatch->curTokens(BATCH_INPUT::F_PROMPT_LEN), tAnswer;
        std::vector<int> prompt = std::vector<int>(prompt_tokens.begin(), prompt_tokens.end());  // replace with your tokenizer's output
        const std::string done  = strata_.generate(prompt, 256, tAnswer);
        gopt_->cur_answer       = tokenizer->Decode(tAnswer);
        // dprintf(strata_.app_fd(), "%s\n", done.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return -1;
    }
    return 0x0;
}

int QWen38_strata::Chat(int iter, int flag) {
    int seq_len = curChatLen(), user_turn = 1, next, token, nRound = 0;  // pos = 0,
    hTokenizer tokenizer = GetTokenizer();
    double start_time = 0, eval = 0;
    string rendered_prompt;
    hChater gopt = GetGenerator();
    gopt->InitRandomState();
    curTokenSet        = gopt->tsChat_;
    Head4Token* header = GetNeuron<Head4Token>("Head4Token", 0);
    // g_dump_level          = -1;

    gopt->OnPrompt(iter, nullptr);
    start_time = GST_ms();
    SUM::tX1 = 0.0, SUM::tQKV_forw = 0.0, SUM::tFFN = 0.0, SUM::tPreLogits = 0.0;
    // token = gopt->Sample(nullptr);
    strata_.Start({});
    ForwardOnRLS(0, 0);
    string cur_answer = gopt_->cur_answer;

    double tSample = (double)(GST_ms() - start_time) / 1000.0;
    gopt->DisplayAnswer(gopt->cur_answer, 0x0);
    gopt->AfterSample(iter, tSample);

    return 0x0;
}
int QWen38_strata::ChatOnCoral(hDataToken coral, int flag) {
    assert(coral != nullptr);

    // InitProbers("prelogits", -1);
    // assert(arrPicker.size() == 1);
    int nEvalTokens = 0, seq_len = curChatLen(LIMIT), next, token, logits0 = 0, logits1 = 1;
    assert(curTokenSet == nullptr);
    curTokenSet          = coral;
    DEBUG.Time_most      = 60 * 1000;
    hSampNanny hNany     = coral->loader;
    hTokenizer tokenizer = GetTokenizer();
    assert(isAtPhase({P_EVAL_CHAT}));
    hBATCH hBatch  = hNany->GetCurBatch();
    gopt_->hBatch_ = hBatch;

    strata_.Start({});

    bool isOnly1Token = true;   // DEBUG.cmd_p1;  // true of false
    bool isDump       = false;  // iBatch % DEBUG.dump_Eval_each == 0;
    SUM::tX1 = 0.0, SUM::tQKV_forw = 0.0, SUM::tFFN = 0.0, SUM::tPreLogits = 0.0;
    double tic = GST_ms(), tps, tRemain = 0.0, tpi = 0, relax = 0.9, dt, tCur, tLast;
    int nB = 0, step = hNany->StepOfEvaluate(), nMost = CEIL_DIV(hNany->num_batches, step);
    for (int iBatch = 0; iBatch < nMost; iBatch++) {
        // if (i < 50) {  // only for debug
        //     Next();
        //     continue;
        // }
        hBatch->tok_pos = 0;
        if (hNany->CollateBatch(min(iBatch * step, hNany->num_batches), this) == 0)
            continue;
        gopt_->curSamps   = hBatch->curSamps;
        double start_time = GST_ms(), eval = 0;
        gopt_->cur_answer = "";  //"\n[" + std::to_string(iBatch) + "] ";
        ForwardOnRLS(iBatch, 0x0);
        // gopt->OnPrompt(iBatch, nullptr);
        // token         = gopt->Sample(nullptr);  //"true": 1802,"false": 3721,"True": 2434,"False": 3913,"TRUE": 19986,"FALSE": 29362,
        gopt_->tPrefill_ = 0.0, gopt_->tSample_ = (double)(GST_ms() - start_time) / 1000.0;
        gopt_->DisplayAnswer(gopt_->cur_answer, 0x0);
        gopt_->AfterSample(iBatch + 1, 0.0, iBatch + 1 == nMost);
        SetPhase(P_EVAL_CHAT);

        nEvalTokens += hBatch->nFillTokens(), nB++;
        tCur = GST_ms(), dt = tCur - tLast, tLast = tCur;
        tpi = tpi * (1.0 - relax) + dt * relax, tRemain = (nMost - iBatch) * tpi;  //  ms

        if (isDump /*&& tRemain > 60 * 1000*/) {
            _INFO("\r\t%d/%d %.4gk/s ...\t", iBatch, nMost, nEvalTokens / (tCur - tic));
            _TIME_INFO("remain=", tRemain), _INFO("        ");
        }
        if ((tCur - tic) / 1.0e3 > DEBUG.Time_most) {
            _WARN("\n \t%d/%d SampNanny::Evaluate Out of time(%.3gs)\n", iBatch, nMost, DEBUG.Time_most);
            break;
        }
    }
    strata_.stop();
    curTokenSet = nullptr;

    return 0x0;
}

#ifdef _USE_STRATA_
int strta_cli(std::vector<int64_t>& produced, int argc, char** argv);
#else
int strta_cli(std::vector<int64_t>& produced, int argc, char** argv) { return 0x0; }
#endif

Strata_PIPE::Strata_PIPE() : Engine_PIPE(0x0) {}

bool Strata_PIPE::Start(std::vector<std::string> ex_args, int flag) {
    args_ = {"--pack",
             "/home/cys/Github/infer/Strata-data/packs/iq3_s",
             "--native",
             "/all_datasets/strata-data/qwen/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
             "--expert-profile",
             "/home/cys/rnd/lic/assets/expert-profile.bin",
             "--ple-gguf",
             "/all_datasets/strata-data/qwen/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf",
             "--mtp",
             "/home/cys/Github/infer/Strata-data/mtp/rt",
             "--expert-cache",
             "auto",
             "--prefill",
             "auto",
             "--spec",
             "4",
             "--max-context",
             "65536",
             "--kv",
             "int8",
             "--vision",
             "--spec-min-p",
             "0.70",
             "--pcie-frac",
             "0.20",
             "--serve"};
    if (!ex_args.empty())
        args_.insert(args_.end(), ex_args.begin(), ex_args.end());
    std::vector<char*> argv;

    argv.push_back((char*)"exec_name");
    // argv.push_back((char*)"--tokens");
    // argv.push_back(tokens);
    for (auto& s : args_) argv.push_back(s.data());  // C++17: char* from std::string
    argv.push_back(nullptr);
    engine_thread_ = std::thread([this, argv]() mutable {
        strta_cli(produced_, (int)argv.size() - 1, argv.data());
        std::fflush(stdout);
        dup2(saved_out_, 1);  // closes the pipe: our reader sees EOF
    });

    std::string line;
    while (read_line(line)) {
        if (line.rfind("READY", 0) == 0) {
            isStart_ = true;
            return true;
        }
    }
    shutdown();
    throw std::runtime_error("the engine stopped before READY (see stderr)");
    return false;
};
/*
// Runs the strata engine as a child process (Linux) and reads layer outputs from its shared memory.
// One GEN at a time, from one thread (stop() may be called from another).
#pragma once
#include <spawn.h>
#include <sys/wait.h>
#include <atomic>
#include <csignal>
#include <cstdio>
#include <functional>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "strata/serve/shm_tap.hpp"   // from engine/include
extern char** environ;

// A copy of one result: values[i * n_embd + j] is element j of layer layers[i].
struct LayerOutputs {
    int n_embd = 0;
    long long position = -1;
    int token = -1;
    std::vector<int> layers;
    std::vector<float> values;
};

class StrataProcess {
public:
    // exe: the strata binary.  args: model options ("--serve" is added).  layers: e.g. "5,15,25".
    StrataProcess(const std::string& exe, std::vector<std::string> args, const std::string& layers) {
        static std::atomic<int> count{0};
        const std::string shm = "/strata_taps_" + std::to_string(getpid()) + "_" + std::to_string(count++);
        args.insert(args.begin(), {exe, "--serve"});
        std::vector<std::string> env;
        for (char** e = environ; *e != nullptr; ++e)
            if (std::string(*e).rfind("STRATA_SHM_", 0) != 0) env.push_back(*e);
        env.push_back("STRATA_SHM_NAME=" + shm);
        env.push_back("STRATA_SHM_LAYERS=" + layers);
        std::vector<char*> argv, envp;
        for (auto& a : args) argv.push_back(a.data());
        for (auto& e : env) envp.push_back(e.data());
        argv.push_back(nullptr);
        envp.push_back(nullptr);

        std::signal(SIGPIPE, SIG_IGN);              // a write to a dead engine returns an error
        int in[2], out[2];
        if (pipe2(in, O_CLOEXEC) != 0) throw std::runtime_error("pipe failed");
        if (pipe2(out, O_CLOEXEC) != 0) { close(in[0]); close(in[1]); throw std::runtime_error("pipe failed"); }
        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_adddup2(&fa, in[0], 0);
        posix_spawn_file_actions_adddup2(&fa, out[1], 1);   // stderr stays yours: the engine's log
        const int rc = posix_spawn(&pid_, exe.c_str(), &fa, nullptr, argv.data(), envp.data());
        posix_spawn_file_actions_destroy(&fa);
        close(in[0]);
        close(out[1]);
        to_ = in[1];
        from_ = fdopen(out[0], "r");
        if (rc != 0) { pid_ = -1; shutdown(); throw std::runtime_error("cannot start " + exe); }

        try {
            std::string line;
            while (read_line(line)) {
                if (line.rfind("TAPS ", 0) == 0) map_shm(line);
                else if (line.rfind("ERR", 0) == 0) throw std::runtime_error(line);
                else if (line.rfind("READY", 0) == 0) {
                    if (h_ == nullptr) throw std::runtime_error("no TAPS line: is this engine built with the change?");
                    return;
                }
            }
            throw std::runtime_error("the engine stopped before READY (see its log)");
        } catch (...) { shutdown(); throw; }
    }
    ~StrataProcess() { shutdown(); }
    StrataProcess(const StrataProcess&) = delete;

    // Blocks until DONE and returns that line.  on_taps runs once, before the first on_token.
    // The callbacks must not throw or call generate().
    std::string generate(const std::vector<int>& prompt, int max_new,
                         const std::function<void(const LayerOutputs&)>& on_taps,
                         const std::function<void(int)>& on_token) {
        std::string cmd = "GEN " + std::to_string(max_new) + " ";
        for (size_t i = 0; i < prompt.size(); ++i) cmd += (i ? "," : "") + std::to_string(prompt[i]);
        send(cmd);
        std::string line;
        while (read_line(line)) {
            if (line.rfind("TAP ", 0) == 0) on_taps(copy_taps(std::stoull(line.substr(4))));
            else if (line.rfind("T ", 0) == 0) on_token(std::stoi(line.substr(2)));
            else if (line.rfind("DONE", 0) == 0) return line;
            else if (line.rfind("ERR", 0) == 0) throw std::runtime_error(line);
        }
        throw std::runtime_error("the engine stopped during the request");
    }
    void stop() { send("STOP"); }

private:
    void map_shm(const std::string& line) {
        std::istringstream is(line);
        std::string tag, name;
        size_t nl = 0, ne = 0;
        if (!(is >> tag >> name >> nl >> ne)) throw std::runtime_error("bad TAPS line: " + line);
        bytes_ = sizeof(strata::serve::ShmTapHeader) + nl * ne * sizeof(float);
        const int fd = shm_open(name.c_str(), O_RDONLY, 0);
        if (fd < 0) throw std::runtime_error("cannot open shared memory " + name);
        void* p = mmap(nullptr, bytes_, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) throw std::runtime_error("cannot map shared memory " + name);
        h_ = static_cast<const strata::serve::ShmTapHeader*>(p);
        shm_unlink(name.c_str());   // both sides have it mapped: nothing is left behind after a crash
        if (h_->magic != strata::serve::kShmTapMagic || h_->n_layers != nl || h_->n_embd != ne)
            throw std::runtime_error("unexpected shared memory contents");
    }
    LayerOutputs copy_taps(unsigned long long seq) const {
        if (h_->seq != seq) throw std::runtime_error("shared memory is out of step with the engine");
        LayerOutputs r;
        r.n_embd = (int) h_->n_embd;
        r.position = h_->position;
        r.token = h_->token;
        r.layers.assign(h_->layers, h_->layers + h_->n_layers);
        const float* d = reinterpret_cast<const float*>(h_ + 1);
        r.values.assign(d, d + (size_t) h_->n_layers * h_->n_embd);
        return r;
    }
    void send(std::string s) {
        s += '\n';
        std::lock_guard<std::mutex> lock(mu_);
        for (size_t done = 0; done < s.size();) {
            const ssize_t n = write(to_, s.data() + done, s.size() - done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) throw std::runtime_error("cannot write to the engine");
            done += (size_t) n;
        }
    }
    bool read_line(std::string& line) {
        line.clear();
        for (int c; (c = std::fgetc(from_)) != EOF;) {
            if (c == '\n') return true;
            line += (char) c;
        }
        return false;
    }
    void shutdown() {
        if (pid_ > 0) { try { send("QUIT"); } catch (...) {} }
        if (to_ >= 0) { close(to_); to_ = -1; }
        if (from_ != nullptr) {
            std::string line;
            while (read_line(line)) {}          // drain, so the engine cannot block on a full pipe
            std::fclose(from_);
            from_ = nullptr;
        }
        if (pid_ > 0) { waitpid(pid_, nullptr, 0); pid_ = -1; }
        if (h_ != nullptr) { munmap(const_cast<strata::serve::ShmTapHeader*>(h_), bytes_); h_ = nullptr; }
    }
    pid_t pid_ = -1;
    int to_ = -1;
    FILE* from_ = nullptr;
    const strata::serve::ShmTapHeader* h_ = nullptr;
    size_t bytes_ = 0;
    std::mutex mu_;
};*/