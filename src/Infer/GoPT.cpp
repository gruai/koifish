/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  \brief Generate some nonsense on Prompt
 *  \author Yingshi Chen
 */
#include "./GoPT.hpp"

#include <filesystem>
#include <iostream>
#include <string>

#include "../Device/Pipe.hpp"
#include "../Shoal/gLLM.hpp"
#include "../Utils/GST_rander.hpp"
#include "Optimizer.hpp"
#include "TokenSet.hpp"

namespace fs = std::filesystem;
/**
 * 1. endless repetition occurs
 * If the model learns that a certain phrase or token(may assign very high probability to recently used words) has high probability in the current context, it
 * may keep selecting it again and again. model does not explicitly “remember” that it already said something; it only conditions on recent context.
 */

double WIKI::InductLogits(const CLI_params& config, int nSampInBatch, std::vector<TOKEN_ID>& tok_ids, struct ggml_tensor* target_label, int flag) {
    if (!isInduct())
        return -1.0;

    Reset();  // Timing bottleneck!!! for the crazy design of llama.cpp
    Decode(tok_ids, 0, 0x0, true);
    const float *all_logits = GetLogits(n_vocab, tok_ids.size(), 0), *logit;
    size_t k, j, i;                                                // exLogits->ne[0];
    int n_ctx = config.n_ctx(), n_dialect = mapT2T.size(), token;  // target_label->ne[1],
    double a1, a2, nrm = 0;
    float *p = teach == WIKI::_TARGET ? new float[n_vocab] : nullptr, *target = nullptr;
    if (flag < 0) {  // CHILD_0909_WIKIS
        {
            target = exLogits + nSampInBatch * n_ctx * n_vocab;
            memcpy((void*)target, (void*)all_logits, sizeof(float) * n_ctx * n_vocab);  // memcpy(g->data+off,(void*)(logits),ld2);
        }
    } else {
#ifdef __USE_GGML__
        for (k = 0; k < nSampInBatch; ++k) {
            const float* from = all_logits + k * n_vocab;
            a1                = NRM_2_((float*)(from), n_ctx * n_vocab);
            nrm               = max(nrm, a1 / n_vocab);
            if (teach == WIKI::_TARGET) {
                assert(exLogits == nullptr);
                for (j = 0; j < n_ctx; j++) {
                    logit  = from + j * n_vocab;
                    target = (float*)target_label->data + (k * n_ctx + j) * n_vocab;
                    //  SOFT_MAX_minus(n_vocab,target,logit);
                    // SOFT_MAX(n_vocab,p,logit);
                    for (a1 = 0, a2 = 0, i = 0; i < n_vocab; i++) {
                        a1 += target[i];
                        a2 += p[i];
                        target[i] -= p[i];
                    }
                    // SOFT_MAX(n_vocab,p,target);     //  !!!No converge!!!   @home/cys/rnd/lic/log/eval/08_21_wiki_target_no_converge.info
                    memcpy(target, p, sizeof(float) * n_vocab);
                    // todo - cys 20240821: MSE loss
                }
            } else {
                assert(exLogits != nullptr);
                if (exLogits != from) {
                    // target = (float*)exLogits->data+k*n_ctx*n_vocab;
                    target = (float*)exLogits + k * n_ctx * n_vocab;
                    memcpy((void*)target, (void*)from, sizeof(float) * n_ctx * n_vocab);
                }
            }
        }
#endif
    }
    delete[] p;
    return nrm;
}

static GRander rand_gopt(42 * 666);
int Sample_CDF_T(int n, floatLogits* logits, float minp, float temperature, uint64_t* rng_seed, int flag = 0x0) {
    float coin = rand_gopt.NextFloat_01();
    // find max logit; we will use this to derive minp cutoff (in log space), since minp is scale-invariant (wrt softmax)
    float max_logit = -FLT_MAX;
    for (int i = 0; i < n; i++) {
        float a   = T2Float(logits + i);
        max_logit = a > max_logit ? a : max_logit;
    }

    // exp(logit / temp) <= exp(max_logit / temp) * minp -> logit <= max_logit + log(minp) * temp
    float logit_cutoff = max_logit + logf(minp) * temperature;

    // convert from logits to probabilities in-place while simultaneously doing (unscaled) softmax; we'll rescale later
    floatLogits* probs    = logits;
    int fallback          = 0;
    float cumulative_prob = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = T2Float(logits + i);  // logits[i];
        if (a >= logit_cutoff) {
            probs[i] = (floatLogits)expf((a - max_logit) / temperature);
            cumulative_prob += (float)(probs[i]);
            fallback = i;  // for fallback due to rounding errors
        } else {
            probs[i] = (floatLogits)0.0f;
        }
    }

    // sample from the truncated list
    float r   = coin * cumulative_prob;
    float cdf = 0.0f;
    for (int i = 0; i < n; i++) {
        cdf += (float)(probs[i]);
        if (r < cdf) {
            return i;
        }
    }
    return fallback;  // in case of rounding errors
}

int Sample_CDF(int n, float* preP, uint64_t* rng_seed, int flag = 0x0) {
    float sum = 0, cdf = 0, pMin, pMax, a;
    int j, next_token  = -1;
    for (pMin = FLT_MAX, pMax = -FLT_MAX, j = 0; j < n; j++) {
        a    = (float)(preP[j]);
        pMin = min(a, pMin);
        pMax = max(a, pMax);
    }
    for (sum = 0, j = 0; j < n; j++) {
        a       = (float)(preP[j]);
        preP[j] = exp(a - pMax);
        sum += a;
    }
    assert(sum > 0 && sum < FLT_MAX);
    float coin = rand_gopt.NextFloat_01();
    for (cdf = 0, j = 0; j < n; j++) {
        cdf += (float)(preP[j]);
        if (coin < cdf / sum) {
            next_token = j;
            break;
        }
    }
    return next_token;
}

int run_caml(const char* prompt, int flag);

int fish_1(CLI_params& config) {
    auto param_1 = config, param_2 = config;
    param_1.tpWiki         = "logits";
    param_1.common.n_batch = 1;
    param_2.tpWiki         = "";
    param_2.common.n_batch = 1;  //
    hFISH fish_0           = Fish::MakeInstance("BIG_", param_1, {}, MODEL_ROLE::COMMON, 0x0);
    hFISH fish_1           = Fish::MakeInstance("local_", param_2, fish_0.get(), 0x110);
    fish_0->Dump(0x0);
    fish_1->Dump(0x0);

    vector<float> logits;
    vector<TOKEN_ID> piffle;
    // Need piffle to samploader
    fish_0->LocalFeeling(nullptr, logits);
    fish_1->CopyWeight(fish_0.get());
    fish_1->LocalFeeling(nullptr, logits);
    return 666;
}

hGENERATOR GeneratOnPrompt::MakeInstance(hDataToken coral, arrHWIKI& wikis, Fish* fish_0, int flag) {
    hGENERATOR gopt = nullptr;

    switch (fish_0->config.chat_sampler->mode) {
        case CHATML_ASSIST:
        case CHATML_THINK: {
            if (fish_0->isModel({MD_QWEN, MD_AR_QWEN})) {  // GOPT_Diffusion,GeneratOnPrompt
                gopt = std::make_shared<GOPT_Diffusion>(coral, wikis, fish_0, 0x0);
                // gopt = std::make_shared<GeneratOnPrompt>(nullptr, wikis, fish_0, 0x0);
            } else if (fish_0->isModel({NTP_QWEN38_STRATA})) {  // GOPT_Diffusion,GeneratOnPrompt
                gopt = std::make_shared<GOPT_strata>(coral, wikis, fish_0, 0x0);
            } else
                gopt = std::make_shared<GeneratOnPrompt>(coral, wikis, fish_0, 0x0);

        } break;
        case CHAT_SMOKE: {
            gopt = std::make_shared<GOPT_Metropolis>(coral, wikis, fish_0, 0x0);
            if (gopt != nullptr && gopt->Init_0(fish_0->config.prompt)) {
                // gopt->Generate(0); //only for debug
            } else {
                gopt.reset();
                gopt = nullptr;
            }
            const char* promt              = "when the smoke is going down,";
            std::vector<TOKEN_ID> some_inp = {9493, 279, 16603, 374, 2133, 1523, 11};  // const char* promt = "when the smoke is going down,";
        } break;
        default:
            NOT_IMPLEMENTED;
    }
    gopt->Dump(0x0);
    // wiki->Decode(embd_inp,0,0x0);
    // wiki->Answer(embd_inp);      //only for debug
    return gopt;
}

std::string GeneratOnPrompt::GetRawPrompt(int flag) { return config_.prompt; }

/*
    1.   prompt=>embd_inp
    2.  =>batch@Decode  =>batch@llama_decode
    3.  =>ubatch    then llama_build_graph
*/
void GeneratOnPrompt::InitInput(int flag) {
    // if (params.chatml) {
    //     GetPrompt() = "<|im_start|>system\n" + GetPrompt() + "<|im_end|>";
    // }
    _INFO("[GPT] tokenize the prompt\n");
    hGTensor input = fish_1 != nullptr ? fish_1->Input() : nullptr;
    TOKEN_ID bo    = -1;
    if (input != nullptr)
        dialogs->InitOneSamp(config_.prompt, input, nullptr, 0x110);
    switch (_arch) {
        case NLP_GPT2_char:

            // embd_inp.clear();
            // embd_inp.push_back(0);
            // for(int i=0;i<GetPrompt().length();i++){
            //     int id = (int)(GetPrompt()[i]);
            //     embd_inp.push_back(id);
            // }
            break;

        default: {
            int iRet = wiki0->STR2T(GetRawPrompt(), embd_inp);
            // const bool add_bos = llama_add_bos_token(model);
            // embd_inp = ::llama_tokenize(ctx, GetPrompt(), add_bos, true);
            bo = embd_inp[0];
        } break;
    }

    return;
}

void GeneratOnPrompt::Clear() {
    // write_logfile(ctx, params, model, input_tokens, output_ss.str(), output_tokens);
}

// only for debug
GeneratOnPrompt::GeneratOnPrompt(hDataToken coral, arrHWIKI& wiki_, Fish* hG_, int flag) : config_(hG_->config), fish_0(hG_), wikis(wiki_) {
    if (fish_0 != nullptr) {
        samp_params_ = *(config_.chat_sampler);
        switch (samp_params_.tpZhuomo) {
            case CHAT_SAMPLER::MD_DILATE:
                fResult = "./output/gopt/dilate_";
                break;
            default:
                fResult = "./output/gopt/gopt_" + fish_0->Name() + "_";
                break;
        }
        if (!samp_params_.prompt.empty()) {
            some_prompts = {samp_params_.prompt};
        } else {
            some_prompts = DEBUG.prompts;
        }

        auto gang_param   = config_;
        gang_param.tpWiki = "off";
        assert(gang_param.tpWiki == "off");
        gang_param.common.n_batch = 1;
        fish_1                    = (Fish*)fish_0;
        // fish_1 = Fish::MakeInstance("4GPT_",gang_param,wikis,MODEL_ROLE::SWARM_FOLLOWER,0x110);        //  isLocalInfer = flag==0x110;
        // fish_1->Dump(0x0);
        int n_vocab     = fish_1->nClass();
        nCanTopK_       = (samp_params_.top_k < n_vocab) ? samp_params_.top_k : n_vocab;
        Head4Token* cls = ((Fish*)fish_0)->GetNeuron<Head4Token>("Head4Token", 0);
        hClsLogits_     = cls->preLogits;

        InitRandomState();
        if (hG_->isAtPhase(P_CHAT_N)) {
        } else {
            candLogit.push_back(std::make_shared<LogitsInfo>(0, hG_, hClsLogits_, rand_coin.NextFloat_01(), 0x0));
            // cpuLogits.Init(n_vocab, cls->preLogits, 0x0);
        }

        if (!samp_params_.isSampleCPU) {
            assert(0);  // [todo]
            // gpuLogits.Init(n_vocab, cls->preLogits, 0x0);
        }
        _arch = fish_0->arch;
        if (coral != nullptr) {
            tsChat_ = coral;
        } else {
            InitCoral("Write a quick sort algorithm in c++.", fish_0);
        }

    } else {
        _arch = config_.ModelArch();
    }
    if (!wikis.empty())
        wiki0 = wikis[0];
}

void GeneratOnPrompt::Dump(int type, int flag) {
    _INFO("\n======== GeneratOnPrompt\n");

    samp_params_.Dump(type);
    _INFO("======== \n");
}

void GeneratOnPrompt::InitRandomState(int rng_state, int flag) {
    // rng_state = 20251021;
    rand_coin.Init(rng_state);
    if (planner_ != nullptr) {
        //  hPickRander = std::make_shared<GRanderTorch>(803);
        planner_->hPickRander->Init(803);
        //  int mask_seed = 20260713;
        planner_->hMaskRander->Init(20260713);
    }
}

#include "../Manifold/HotPicker.hpp"
void GeneratOnPrompt::OnPrompt(int iter, hBATCH hB, int flag) {
    // assert(hBatch == nullptr);   //may be called many times in training
    if (hB != nullptr)
        hBatch_ = hB;

    int num_prompt_tokens = 0;
    hBatch_->BeforeCollate(iter);
    if (!some_prompts.empty()) {
        hBatch_->FillPrompt(fish_0, some_prompts, some_answers, 0);  //  [19, 48, 57, 58, 59,  2, 16, 48, 59, 48, 65, 44, 53, 11,  1, 15]
    } else {                                                         // hBatch is filled in other place (like SAMP_JEV::ToTokens
    }
    int nFill = hBatch_->nTokens(BATCH_INPUT::F_PROMPT_LEN);
    tokens.clear();
    tokens = hBatch_->curTokens(BATCH_INPUT::F_IGNORE_PAD);
    assert(!tokens.empty());
    if (some_prompts.empty()) {
        string a = tsChat_->hDict->Decode(tokens, true);
        _INFO("\n[PROMPT] %d=\"%s\"", iter, a.c_str());
    }
    if (fish_0->isAtPhase(P_CHAT_N)) {
        int B = hClsLogits_->ne[0], T = hClsLogits_->ne[1], nMostToken = hBatch_->nTokens();
        assert(nMostToken == B * T || nMostToken == T);
        originLogits.clear();
        //  MaskAR: When training: Add noise to x[i], but predict x[i+1](like AR-style)
        // int shift = fish_0->config.model.isMaskAR ? -1 : 0;
        int shift = fish_0->config.model.isShiftLabel ? -1 : 0;
        for (int i = nFill + shift; i < nMostToken + shift; i++) {  // hBatch->nPrefill
            float T_coin = rand_coin.NextFloat_01();
            auto hLogit  = std::make_shared<LogitsInfo>(i, fish_0, hClsLogits_, T_coin, 0x0);
            originLogits.push_back(hLogit);
            hLogit->posOfTarget = hLogit->posInBatch - shift;
        }
        // hBatch->hHuaPLAN->InitAllTrainsitions(hBatch->nPrefill, hBatch->nPrefill + 1);
    }
    // assert(hBatch->nPrefill > 0);
}

bool GeneratOnPrompt::InitCoral(const std::string& prompt_, Fish* hG_, int flag) {
    tsChat_ = std::make_shared<PromptTokenset>((string) "Prompt", hG_->GetTokenizer());
    // tsEval.push_back(hTokenset);
    tsChat_->Init(hG_, flag);
    tsChat_->InitSampNanny(hG_, DT_CHAT, flag);

    int seq_len = hG_->curChatLen(CHAT_LENGTH_TYPE::LIMIT);
    hBatch_     = tsChat_->loader->GetCurBatch();
    assert(hBatch_->hostToken->ne[0] >= seq_len);
    // int num_prompt_tokens = hBatch->FillPrompt(hG_, some_prompts, {}, 0);  // DEBUG.prompts

    return true;
}
bool GeneratOnPrompt::Init_0(const std::string& prompt_, int flag) {
    // std::tie(model, ctx) = llama_init_from_gpt_params(params);
    int n_vocab = 0;
    if (fish_1 != nullptr) {
        /*  may deprecated*/
        dialogs = std::make_shared<SampNanny>(fish_1, "gpt", true);
        dialogs->Prepare(fish_1->hOPT.get(), fish_1->tsEval[0]);
        dialogs->isRecycle = false;
        dialogs->type      = DT_EVAL;
        n_vocab            = fish_1->nClass();
    }
    // cpuLogits.Init(n_vocab, nullptr);
    assert(0);
    if (wikis.empty()) {
        CHILD_0909_WIKIS
        // n_ctx = config.n_ctx();

        // _logits = new floatLogits[n_vocab];

        InitInput();
        return true;
    } else {
        // n_ctx   = wiki0->nCTX();
        n_vocab = wiki0->n_vocab;
    }
    //_logits = new floatLogits[n_vocab];
    /* _INFO("n_ctx: %d(%d)\n", n_ctx, n_ctx_train);
    if (n_ctx > n_ctx_train) {
        _INFO("%s: warning: model was trained on only %d context tokens (%d specified)\n", __func__, n_ctx_train, n_ctx);
    }*/
    _INFO("\n");

    // prompt = prompt_;
    if (GetRawPrompt() != "") {
        // GetPrompt() = prompt;
        Tokenize(flag);
    }

    // ga_n = params.grp_attn_n;               ga_w = params.grp_attn_w;
    // if (ga_n != 1)    {
    //     assert(ga_n > 0 && "grp_attn_n must be positive");                         // NOLINT
    //     assert(ga_w % ga_n == 0 && "grp_attn_w must be a multiple of grp_attn_n"); // NOLINT
    //                                                                                     // assert(n_ctx_train % ga_w == 0     && "n_ctx_train must be a
    //                                                                                     multiple of grp_attn_w");    // NOLINT
    //     // assert(n_ctx >= n_ctx_train * ga_n && "n_ctx must be at least n_ctx_train * grp_attn_n"); // NOLINT
    //     _INFO("self-extend: n_ctx_train = %d, grp_attn_n = %d, grp_attn_w = %d\n", n_ctx_train, ga_n, ga_w);
    // }
    // _INFO("\n\n");

    return true;
}

void GeneratOnPrompt::DisplayEmbd(bool input_echo, int n_consumed, int flag) {
    NLP_AutoRegressive* dolphin = dynamic_cast<NLP_AutoRegressive*>(fish_1);
    std::string token_str;
    if (input_echo && display) {
        for (auto id : tokens) {
            // switch(_arch)    {
            // case NLP_GPT2_char:
            //     token_str = (char)(id);
            //     break;
            // default:
            //     token_str = llama_token_to_piece(ctx, id);
            //     break;
            // }

            if (tokens.size() > 1) {
                input_tokens.push_back(id);
            } else {
                output_tokens.push_back(id);
                output_ss << token_str;
            }
        }
        if (dolphin != nullptr) {
            _INFO("[Generate]_%d {%s}%s", tokens.size(), dialogs->sentence.c_str(), token_str.c_str());
        } else {
            // token_str = llama_token_to_piece(ctx, tokens[0]);
            printf("%s", token_str.c_str());
        }

        fflush(stdout);
    }
    // reset colour to default if there is no pending user input
    if (input_echo && (int)embd_inp.size() == n_consumed) {
        // console::set_display(console::reset);
        display = true;
    }
}

/*
    when the smoke is going down, that's when it's like, 'Abby, you really need to go to the doctor,' this was not the case with me or my son.
        We were between his second and third birthday and it was time to go to the doctor and not go to the doctor--and that was the reason he was going to the
   doctor and not going to the doctor. On the two sides of the age there was a lot of room for two oth
*/
TOKEN_ID GOPT_Metropolis::Sample(hBATCH hBatch, bool is_resampling) {
    int j, nVocab = fish_1 == nullptr ? wiki0->n_vocab : fish_1->nClass();  //, j;
    hSAMP samp              = (dialogs == nullptr || dialogs->empty()) ? nullptr : dialogs->SampAt(0);
    float* _logits          = (float*)(candLogit[0]->logits);
    hWIKI wiki              = wikis.size() > 0 ? wikis[0] : nullptr;
    WIKI::INDUCT_MODE teach = wiki == nullptr ? WIKI::_OFF : wiki->teach;
    // assert(idx == -1);
    const float* wLog = nullptr;
    float l1 = 0, sum1 = 0, l2 = 0, delta, a;
    if (teach == WIKI::_OFF) {
    } else {
        wLog = wiki->GetLogits(nVocab, 1);
        for (l2 = 0, j = 0; j < nVocab; j++) {  //  -8.23 -1.1958
            a = wLog[j];
            l2 += a * a;
            _logits[j] = a;
            // pMin = min(a,pMin);     pMax = max(a,pMax);
        }
    }

    if (fish_1 != nullptr) {  // time bottleneck, so share wiki to reduce time & memory
        assert(0);
        /*assert(x_logits.size() == nVocab);
        // SOFT_MAX(x_logits);
        switch (teach) {
            case WIKI::_OFF:
                for (j = 0; j < nVocab; j++) {
                    a = x_logits[j];
                    sum1 += a;
                    l1 += a * a;
                    _logits[j] = a;
                }
                break;
            case WIKI::_LOGITS:
                for (j = 0; j < nTokens; j++    ) {
                    a = x_logits[j];                    l1+=a*a;
                    _logits[j] = a;
                }
                delta = l2==0 ? 0 : sqrt(l1)/sqrt(l2)-1.0;
            break;
            case WIKI::_TARGET:
                SOFT_MAX(nVocab, _logits, wLog);
                for (j = 0; j < nVocab; j++) {
                    a = x_logits[j];
                    l1 += a * a;
                    _logits[j] += a;
                }
                delta = l2 == 0 ? 0 : sqrt(l1) / sqrt(l2) - 1.0;
                break;
            case WIKI::_LOGITS_SCALE:
                for (j = 0; j < nVocab; j++) {
                    a = x_logits[j];
                    sum1 += a,                    l1 += a * a;
                    l2 += _logits[j] * _logits[j];
                    // a = max(a,0.f);      relu
                    _logits[j] *= a;
                }
                delta = l2 == 0 ? 0 : sqrt(l1) / sqrt(l2);
                break;
            default:  //  WIKI::_LOGITS:
                for (j = 0; j < nVocab; j++) {
                    a = x_logits[j];
                    sum1 += a;
                    l1 += a * a;
                    l2 += _logits[j] * _logits[j];
                    _logits[j] += a;
                }
                delta = l2 == 0 ? 0 : sqrt(l1) / sqrt(l2);
                // assert(fabs(sum1-1.0)<0.001);       //softmax->logits
        }
        delta_a += delta;
        delta_max = max(delta_max, delta);*/
    }
    int next_token = Sample_CDF(nVocab, _logits, &rng_state);
    return next_token;
}

/**  only for debug
static inline unsigned int random_u32(uint64_t* state) {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
static inline float random_f32(uint64_t* state) { return (random_u32(state) >> 8) / 16777216.0f; }*/

static inline int sample_argmax(int n_vocab, float* logits) {
    int max_i   = 0;
    float max_p = logits[0];
    for (int i = 1; i < n_vocab; i++) {
        if (logits[i] > max_p) {
            max_i = i;
            max_p = logits[i];
        }
    }
    return max_i;
}

/*
void apply_repetition_penalty(Logits& logits, const Tokens& history, float penalty){
    const std::unordered_set<int> seen(history.begin(), history.end());
    for (int t : seen) {
        if (t < 0 || t >= static_cast<int>(logits.size())) continue;
        float& x = logits[t];
        x = (x > 0.0f) ? x / penalty : x * penalty;
    }
}
void apply_freq_presence_penalty(Logits& logits, const Tokens& history,
                                 float freq_penalty, float presence_penalty){
    std::unordered_map<int, int> count;
    for (int t : history) ++count[t];
    for (const auto& [t, c] : count) {
        if (t < 0 || t >= static_cast<int>(logits.size())) continue;
        logits[t] -= freq_penalty * static_cast<float>(c) + presence_penalty;
    }
}

void apply_no_repeat_ngram(Logits& logits, const Tokens& history, int n)
{
    if (n <= 0) return;
    const std::size_t m = history.size();
    const std::size_t len = static_cast<std::size_t>(n);
    if (m + 1 < len) return;  //

    const std::size_t prefix = len - 1;
    for (std::size_t i = 0; i + len <= m; ++i) {  // 历史中的 n-gram：history[i .. i+n-1]
        bool match = true;
        for (std::size_t k = 0; k < prefix; ++k) {
            if (history[i + k] != history[m - prefix + k]) { match = false; break; }
        }
        if (match) {
            const int banned = history[i + prefix];
            if (banned >= 0 && banned < static_cast<int>(logits.size()))
                logits[banned] = NEG_INF;
        }
    }
}
*/

bool GeneratOnPrompt::RepeatPenalty(hLogitsInfo hLogit, int flag) {
    const int n = static_cast<int>(history_.size());
    if (n < 2)
        return false;
    int max_match = samp_params_.dry.maxDup, allow = samp_params_.dry.leastDup;
    std::unordered_map<int, int> best;  //
    for (int i = 1; i < n; ++i) {       //
        int len = 0;
        while (len < max_match && i - 1 - len >= 0 && history_[i - 1 - len] == history_[n - 1 - len]) {
            ++len;
        }
        if (len > 0) {
            TOKEN_ID token = history_[i];
            best[token]    = std::max(best[token], len);
        }
    }

    for (const auto& [t, len] : best) {
        if (len < allow)
            continue;
        const float penalty = samp_params_.dry.Penalty(len);
        hLogit->logits[t] -= penalty;
    }
    return false;
}

/**
 * logits
        → Penalty on repeat
        → temperature
        → top_k
        → top_p
        → softmax
        → multinomial / flip‑coin sample
 */
void GeneratOnPrompt::SampFromLogits(int step, int flag) {
    auto tokenizer = fish_0->GetTokenizer();
    assert(candLogit.size() > 0);
    arrQu.clear();
    for (auto hLogit : candLogit) {
        hLogit->Clear();
        int n_vocab = fish_1 == nullptr ? wiki0->n_vocab : fish_1->nClass();
        if (samp_params_.temperature_ == 0.0f || samp_params_.top_k == 1) {
            assert(0);
            // return sample_argmax(n_vocab, hLogit->logits);
        }
        hLogit->UpdateLogits(samp_params_, 0x100);
        RepeatPenalty(hLogit);
        hLogit->TopK(nCanTopK_);
        //  It( P/temperature_) is the usual order in Hugging Face Transformers. High T gives more diversity, but also lets in more weak tokens.
        hLogit->UpdateLogits(samp_params_);  //
        float prob_sum = hLogit->TopP(samp_params_.top_p, nCanTopK_);
        hLogit->Qu_RouletteWheel(tokenizer, rand_coin);
        arrQu.push_back(hLogit->qu);
    }
}

void GeneratOnPrompt::AfterSample(int iter, double x, bool isLast, int flag) {
    double tps = (generated_tokens_ > 0 && tSample_ > 0) ? (generated_tokens_ - 1) / tSample_ : 0.0;

    hSAMP samp = curSamps.empty() ? nullptr : curSamps[0];
    // _INFO("\n%s[%.2f tk/s, %d tokens in %.2fs(qkv=%.3fs ffn=%.3fs PreLgits=%.3fs X=%.3fs)]%s\n===================================\n", COLOR_GREEN, tps,
    //       generated_tokens - 1, elapsed_s, SUM::tQKV_forw / 1.0e6, SUM::tFFN / 1.0e6, SUM::tPreLogits / 1.0e6, SUM::tX1 / 1.0e6, COLOR_RESET);
    bool isAppend = iter > 1;
    // cur_answer += "\t\t" + SUM::sQuantInfo;
    string path = fResult + sResult + "_.txt";  // hOPT->GetSomeInfo("gopt_result_file");
    if (!fResult.empty()) {
        string a = "\n[" + std::to_string(iter) + "] ";
        if (samp != nullptr && !samp->sLabel.empty()) {
            if (samp->sLabel == cur_answer) {
                nMatch_++;
            }
            a += _sLOG("\tlable=\"%s\"\ttime=(%.2g,%.3g)\n", samp->sLabel.c_str(), tPrefill_, tSample_);
            // "\tlable=\"" + samp->sLabel + "\"\ttime=(" + std::to_string(tPrefill) + "," + std::to_string(tSample) + ")\n";
        }
        a += cur_answer;
        for (std::size_t pos = 0; (pos = a.find("**", pos)) != std::string::npos;) {  // remove "**"
            a.erase(pos, 2);                                                          // don't advance pos: new chars may form a pair
        }
        STR2FILE(path, a, isAppend ? std::ofstream::app : std::ofstream::out);
    }
    // OnEOS(shared_from_this());
    /*if (next_turn) {
        _INFO("[MEMORY] %s\t%s\n", SUM::GPU_Info(0x0).c_str(), SUM::CPU_Info(0x0).c_str());
        _INFO("\t quant=%s\t DEBUG_switch={generate=%d %d} QKV=%d FFN=%d\n", SUM::sQuantInfo.c_str(), DEBUG.verGenerate, DEBUG.T_cuQK, DEBUG.verInferQKV,
              DEBUG.verInferFFN);
        _INFO("\n");  // next turn
    }*/
    if (isLast) {
        std::filesystem::copy_file(path, "./output/gopt/gopt__.txt", std::filesystem::copy_options::overwrite_existing);  // for test_lite.py
        double accu = nMatch_ * 1.0 / iter;
        string a    = _sLOG("\n Accuracy=%g(%d/%d)", accu, nMatch_, iter);
        _HILIGHT("\n \xF0\x9F\x93\x8A Accuracy=%g(%d/%d) \xF0\x9F\x93\x8A", accu, nMatch_, iter);
        STR2FILE(path, a, std::ofstream::app);
    }
    fflush(stdout);
}

GOPT_Diffusion::GOPT_Diffusion(hDataToken coral, arrHWIKI& wikis_, Fish* hG_, int flag) : GeneratOnPrompt(coral, wikis_, hG_, flag) {
    auto hToken = hG_->GetTokenizer();
    mask_id     = hToken->S._mask;
}

int TOPK_heap::SelectBy(int nPick, SORT_BY sort, int flag) {
    assert(nPick <= dim);
    _picks.clear();
    for (int i = 0; i < dim; ++i) {
        if ((int)heap.size() < nPick) {
            heap.push(i);
        } else if (isLarge(i, heap.top())) {  // v > heap.top().val
            heap.pop();
            heap.push(i);
        }
    }
    int cur, prev = -1;
    // Extract IDs
    while (!heap.empty()) {
        cur     = heap.top();
        float a = ValueAt(cur);
        if (prev != -1) {
            // assert(isLarge(prev, cur));  //no ordering among the k items inside the heap.
        }
        _picks.push_back(IntFloat{cur, a});
        heap.pop();
        prev = cur;
    }
    assert(_picks.size() == nPick);

    maxLogit = -FLT_MAX, lastLogit = FLT_MAX;
    for (auto [i, f] : _picks) {
        // float a   = ValueAt(k);
        maxLogit  = std::max(maxLogit, f);
        lastLogit = std::min(lastLogit, f);
    }

    switch (sort) {
        case SORT_BY::BY_VALUE:
            std::sort(_picks.begin(), _picks.end(), [](const IntFloat& a, const IntFloat& b) {
                return a.second > b.second;  // descending by float
            });
            break;
        case SORT_BY::BY_ID:
            std::sort(_picks.begin(), _picks.end(), [](const IntFloat& a, const IntFloat& b) {
              return a.first < b.first;   // 1,2,3...
          });
            break;
        default:
            break;
    }

    return 0x0;
}

LogitsInfo::LogitsInfo(CSTRING& nam_, CSTRING& sN, int n0, FEAT_TYPE tpF, int flag) : PROBER(nam_, sN, n0, n0 + 1, tpF, flag) {
    /*ver         = 1;  //  0,  1
    T_coin      = T_x_;
    tid         = id;
    posInBatch  = id;
    int n_vocab = hG_->nClass();
    dim         = n_vocab;
    hClsLogits  = hClsLogits_;
    assert(id >= 0 && (id + 1) * dim <= hClsLogits->size());*/

    // src = (floatX*)(hClsLogits->host_data) + id * dim;
    // assert(src != nullptr);
    // logits = new float[n_vocab];
}

LogitsInfo::LogitsInfo(int id, const Fish* hG_, hGTensor hClsLogits_, float T_x_, int flag) {
    ver_ = 1;  //  0,  1
    // T_coin      = T_x_;
    tid         = id;
    posInBatch  = id;
    int n_vocab = hG_->nClass();
    dim         = n_vocab;
    hClsLogits  = hClsLogits_;
    assert(id >= 0 && (id + 1) * dim <= hClsLogits->size());
    // index = new int[n_vocab];
    // for (int i = 0; i < n_vocab; i++) {
    //     index[i] = i;
    // }

    src = (floatX*)(hClsLogits->host_data) + id * dim;
    assert(src != nullptr);
    logits = new float[n_vocab * 2];
    tmpF   = logits + n_vocab;

    return;
}

void LogitsInfo::Clear() {
    TOPK_heap::Clear();
    memset(logits, 0x0, sizeof(float) * dim);
    memset(tmpF, 0x0, sizeof(float) * dim);
}
/*
    keeps the smallest set of highest-probability tokens whose cumulative probability reaches p
    1. common settings are more like k = 20–100, or no top-k at all. Then, top-p does real work.
    2. Untruncated sampling stays inside the top-p set for 100 tokens is 0.95¹⁰⁰ ≈ 0.6%
    3. logits → temperature → top_k (prefix slice) → top_p (cumsum prefix) → renormalize → sample
    4. should after softmax(in SampFromLogits), each logits is actually Probability

*/
float LogitsInfo::TopP(float top_p, int nCanTopK, int flag) {
    assert(top_p > 0.0f);
    if (top_p >= 1.0) {  // no need do top_P
        return 1.0;
    }

    float cumulative_prob = 0.0f;
    int last_idx          = nCanTopK - 1;
    for (int i = 0; i < nCanTopK; i++) {
        if (i > 0) {
            assert(logits[i] <= logits[i - 1]);
        }
        cumulative_prob += float(logits[i]);
        if (cumulative_prob > top_p) {
            last_idx = i;
            break;
        }
    }
    // nPick = last_idx + 1;
    return cumulative_prob;
    // }
}

//  The probability vector must be in the same order as the categories
void LogitsInfo::TopK(int k, int flag) {
    SelectBy(k, SORT_BY::BY_VALUE);
    // SelectBy(k, SORT_BY::BY_ID);
    /*int i = 0;

    for (auto k : _picks) {
        float a = logits[k];  // ValueAt(k);
        tmpF[i] = a;          // index[i] = k;
        if (i > 0) {
            assert(tmpF[i] <= tmpF[i - 1]);
        }
        i++;
    }
    memcpy(logits, tmpF, sizeof(float) * _picks.size());*/
}

//
void LogitsInfo::UpdateLogits(const CHAT_SAMPLER& samp_params, int flag) {
    assert(src != nullptr);
    if (flag == 0x100) {  // only init logits
        assert(_picks.empty());
        for (int p = 0; p < dim; p++) {
            float a   = ValueAt(p);  //  T2Float<bf16>(src + p);
            logits[p] = a;
        }
        return;
    }
    float prob_sum = 0.0f;
    int i          = 0;
    for (auto [p,a] : _picks) {
        // float a       = ValueAt(p);  // T2Float<bf16>(src + p);
        float logit_1 = a - maxLogit;
        // if (false)   // moved to RepeatPenalty
        //     logit_1 -= presence_penalty;
        float prob = expf((logit_1) / samp_params.temperature_);  // Temperature modifies the logits, not the probabilities.
        if (i > 0) {
            // assert(a <= tmpF[i - 1]);
            assert(prob <= logits[i - 1]);
        }
        logits[i] = prob;
        prob_sum += prob;
        i++;
    }
    for (int i = 0; i < _picks.size(); i++) {
        logits[i] /= prob_sum;
    }
}

void LogitsInfo::Dump(int type, int flag) const {
    switch (type) {
        default:
            _INFO("\t(%d,%.6f)\n", qu.token, qu.confi);
            break;
    }
}

//  Inverse transform
int LogitsInfo::Qu_RouletteWheel(hTokenizer tokenizer, GRander& rander, int flag) {
    float prob_sum = 0.0;
    int nPick = _picks.size(), pos = nPick - 1;
    for (int i = 0; i < nPick; i++) {
        assert(isValidF(logits[i]));
        prob_sum += logits[i];
    }
    float T_roll = rander.NextFloat_01();
    float cdf = 0.0f, coin = T_roll * prob_sum;  //  0.00294704828
    assert(coin > 0.0);

    for (int i = 0; i < nPick; i++) {
        cdf += logits[i];
        if (coin < cdf) {
            isHeaviside = cdf > 0.999 && logits[i] > 0.999;
            pos         = i;
            break;
        }
    }
    qu.token       = _picks[pos].first;  // probindex[nPick - 1].index;
    qu.confi       = logits[pos];
    qu.posOfTarget = posOfTarget;
    qu.word        = tokenizer->decode_one(0, qu.token);
    if (qu.word.empty()) {  // special symbols like
    }
    return qu.token;
}

void GeneratOnPrompt::OnAntiPrompt(int flag) {
    /*if (!params.antiprompt.empty())
    {
        const int n_prev = 32;
        const std::string last_output = llama_sampling_prev_str(ctx_sampling, ctx, n_prev);

        is_antiprompt = false;
        // Check if each of the reverse prompts appears at the end of the output.
        // If we're not running interactively, the reverse prompt might be tokenized with some following characters
        // so we'll compensate for that by widening the search window a bit.
        for (std::string &antiprompt : params.antiprompt)
        {
            size_t extra_padding = params.interactive ? 0 : 2;
            size_t search_start_pos = last_output.length() > static_cast<size_t>(antiprompt.length() + extra_padding)
                                          ? last_output.length() - static_cast<size_t>(antiprompt.length() + extra_padding)
                                          : 0;

            if (last_output.find(antiprompt, search_start_pos) != std::string::npos)
            {
                if (params.interactive)
                {
                    is_interacting = true;
                }
                is_antiprompt = true;
                break;
            }
        }

        // check for reverse prompt using special tokens
        TOKEN_ID last_token = llama_sampling_last(ctx_sampling);
        for (std::vector<TOKEN_ID> ids : antiprompt_ids)
        {
            if (ids.size() == 1 && last_token == ids[0])
            {
                if (params.interactive)
                {
                    is_interacting = true;
                }
                is_antiprompt = true;
                break;
            }
        }

        if (is_antiprompt)
        {
            _INFO("found antiprompt: %s\n", last_output.c_str());
        }
    }*/
}

std::string GeneratOnPrompt::T2STR(TOKEN_ID tok, int flag) {
    NLP_AutoRegressive* dolphin = dynamic_cast<NLP_AutoRegressive*>(fish_1);
    std::string token_str;
    if (dolphin != nullptr)
        token_str = dolphin->hDict->T2STR(tok);
    else {
        token_str = wikis[0]->T2STR(tok);
    }
    return token_str;
}

bool GeneratOnPrompt::Inference(hSAMP samp, int& n_past, int flag) {
    int n_eval = (int)tokens.size();
    // _INFO("eval: %s\n", LOG_TOKENS_TOSTR_PRETTY(ctx, tokens).c_str());
    bool bRet = false;
    if (fish_1 != nullptr) {
        fish_1->UpdateNCTX(dialogs->nLeastCTX());
        fish_1->CopyWeight(fish_0);
        // bRet = fish_1->LocalFeeling(dialogs, cpuLogits.logits, 0);
        assert(bRet);
    }
    /*if(flag==0x100)     {   //  debug flag of "only fish"
        // vector<float> preP;
        // float fLos = fish_1->LocalFeeling(&dialogs,preP);
        // bRet = true;
    }else*/
    if (wiki0 != nullptr && wiki0->teach != WIKI::_OFF) {
        bRet = wiki0->Decode(tokens, 0, n_past, false);
        // bDecode = llama_decode(ctx, llama_batch_get_one(&tokens[0], n_eval, n_past, 0)) >= 0;
    }

    if (!bRet) {
        _INFO("%s_%d : failed @%s\n", __func__, samp->len, dialogs->sentence.c_str());
        return 1;
    }
    n_past += n_eval;
    // _INFO("n_past = %d n_remain=%d\n", n_past,n_remain);
    return bRet;
}

/**
 * 道行之而成,物谓之而然
 * 恶乎然？然于然。恶乎不然？不然于不然。
 * 物固有所然，物固有所可。无物不然，无物不可。
 * 故为是举莛与楹，厉与西施，恢诡谲怪，道通为一。其分也，成也；其成也，毁也。凡物无成与毁，复通为一。
 * 唯达者知通为一，为是不用而寓诸庸。庸也者，用也；用也者，通也；通也者，得也；适得而几矣。因是已。
 * 已而不知其然，谓之道。
 */
int GeneratOnPrompt::Generate_v0(int nJob, int flag) {
    assert(0);  // Deprecate, replace by Fish::chat
    GST_TIC(tic);
    hSAMP samp = (dialogs == nullptr || dialogs->empty()) ? nullptr : dialogs->SampAt(0);
    output_tokens.clear();
    delta_max_  = 0;
    delta_a_    = 0;
    string info = "only fish", sTok;
    if (wiki0 != nullptr) {
        info = wiki0->teach == WIKI::_OFF ? "only fish" : "WIKI";
        // ctx_sampling = nullptr;
    }
    _INFO("<--- GeneratOnPrompt %s job=%d logits_all=%d fish=%s teach=%d\n", info.c_str(), nJob, 0, fish_1 == nullptr ? "" : fish_1->Name().c_str(),
          wiki0 == nullptr ? -1 : wiki0->teach);
    // rng_state = config.common.seed;
    // _INFO("%s logits_all=%d\n", __func__, );
    // bool need_to_save_session = !path_session.empty() && n_matching_session_tokens < embd_inp.size();
    int n_past = 0, n_predict = 32, n_remain = n_predict, n_session_consumed = 0, ga_i = 0;
    tokens.clear();  // embd_guidance.clear();
    _INFO("embd_inp.size(): %d \n", (int)embd_inp.size());
    tokens = embd_inp;
    _INFO("%s", config_.prompt.c_str());

    while ((--n_remain >= 0 && !is_antiprompt)) {
        if (tokens.empty())
            break;
        assert((int)tokens.size() <= fish_0->curChatLen());
        // assert(ga_n == 1);
        // assert(ctx_guidance == nullptr);
        if (!Inference(samp, n_past))
            return 1;

        if (!tokens.empty()) {
            session_tokens.insert(session_tokens.end(), tokens.begin(), tokens.end());
            n_session_consumed = session_tokens.size();
        }

        tokens.clear();                  //  kv cache only need one token
        TOKEN_ID tok = Sample(nullptr);  // llama_sampling_sample(ctx_sampling, ctx, ctx_guidance);
        if (tok < 0) {
            _INFO("\t<E>");
            break;
        }
        if (samp != nullptr) {
            dialogs->hCoral->Append(tok);
            samp->len++;
        }
        sTok = T2STR(tok);
        if (samp != nullptr)
            _INFO("[Generate]_%d {%s}%s\n", samp->len, dialogs->sentence.c_str(), sTok.c_str());
        else {
            _INFO("%s", sTok.c_str());
            fflush(stdout);
        }
        tokens.push_back(tok);

        // if not currently processing queued inputs;
        // if ((int)embd_inp.size() <= n_consumed)        {            // check for reverse prompt in the last n_prev tokens
        //     OnAntiPrompt(0x0);
        //     // if(ctx_sampling!=nullptr)   OnInteractive(n_past, n_consumed, n_remain, 0x0);
        // }
        // end of text token
        if (tok == eos /*!tokens.empty() && tokens.back() == eos*/) {
            _INFO(" [end of text]\n");
            break;
        }
    }

    _INFO("\n delta=%.3g(%.3g) T=%gs --------------->\n", delta_max_, delta_a_ / n_predict, GST_TOC(tic));
    return 0x0;
}

int GeneratOnPrompt::Tokenize(int flag) {
    // auto& embd_inp = prompt
    // const int n_ctx = llama_n_ctx(ctx);
    if (!GetRawPrompt().empty()) {
        InitInput();
    } else {
        _INFO("use session tokens\n");
        embd_inp = session_tokens;
    }
    assert(!embd_inp.empty());
    int n_keep = (int)embd_inp.size();
    // _INFO("prompt: \"%s\"\n", log_tostr(GetPrompt()));
    // _INFO("tokens: %s\n", LOG_TOKENS_TOSTR_PRETTY(ctx, embd_inp).c_str());

    // Should not run without any tokens

    // negative prompt
    std::vector<TOKEN_ID> guidance_inp;
    int guidance_offset     = 0;
    int original_prompt_len = 0;

    if ((int)embd_inp.size() > fish_0->curChatLen() - 4) {
        _ERROR("%s: prompt is too long (%d tokens, max %d)\n", __func__, (int)embd_inp.size(), fish_0->curChatLen() - 4);
        return 1;
    }

    // debug message about similarity of saved session, if applicable
    size_t n_matching_session_tokens = 0;

    // LOGLN(
    //         "recalculate the cached logits (check): embd_inp.empty() %s, n_matching_session_tokens %zu, embd_inp.size() %zu, session_tokens.size() %zu,
    //         embd_inp.size() %zu", log_tostr(embd_inp.empty()), n_matching_session_tokens, embd_inp.size(), session_tokens.size(), embd_inp.size());

    // if we will use the cache for the full prompt without reaching the end of the cache, force
    // reevaluation of the last token token to recalculate the cached logits
    if (!embd_inp.empty() && n_matching_session_tokens == embd_inp.size() && session_tokens.size() > embd_inp.size()) {
        // LOGLN("recalculate the cached logits (do): session_tokens.resize( %zu )", embd_inp.size() - 1);

        session_tokens.resize(embd_inp.size() - 1);
    }

    // number of tokens to keep when resetting context
    return 0x0;
}

//  Keeping the prefill process uncompressed is crucial for performance maintenance
int Prefill(hFISH fish, int enable_thinking) { return 0x0; }

TOKEN_ID GeneratOnPrompt::Sample(hBATCH hBatch, bool is_resampling) {
    hTokenizer tokenizer = fish_0->GetTokenizer();
    int curTokPos        = hBatch_->tok_pos;
    for (int stp = 0; stp < samp_params_.most_hua; stp++) {
        SampFromLogits(stp);
    }
    assert(arrQu.size() == 1);
    auto& qu = arrQu[0];
    avgConfi_ += qu.confi;
    if (isCancelHere()) {  // prevention fails and repetition severely wastes resources.
        return tokenizer->S.eos;
    } else {
        generated_tokens_++;
        history_.push_back(qu.token);
    }
    // hBatch->SetToken(qu.posOfTarget, 0, 0, 0, qu.token);

    return qu.token;
}

/*
 */
int Fish::Chat(int iter, int flag) {
    int seq_len = curChatLen(LIMIT), next, token;

    hTokenizer tokenizer = GetTokenizer();
    double start_time = 0, eval = 0;
    hChater gopt       = GetGenerator();
    hBATCH hBatch      = gopt->hBatch_;
    Head4Token* header = GetNeuron<Head4Token>("Head4Token", 0);
    // header->dump_flag  = -1;  // only for debug
    // DEBUG.T_generate_most_layer = 1;
    DEBUG.verGenerate     = DEBUG.cmd_p1;  // use this flag to comparse accu/time of different version
    DEBUG.T_cuQK          = 0;
    DEBUG.T_kvcache_quant = 0;
    // g_dump_level          = -1;
    gopt->cur_answer = "";
    gopt->OnPrompt(iter, nullptr);
    int num_prompt_tokens = gopt->hBatch_->nTokens(BATCH_INPUT::F_PROMPT_LEN);
    for (int i = 0; i < num_prompt_tokens - 1; i++) {  // prefill
        eval = Evaluate({gopt->tsChat_}, DL_BATCH_UPATE::BATCHofEMBED);
        gopt->hBatch_->tok_pos++;
        if (gopt->hBatch_->tok_pos == 1) {  // nRound == 2
            DEBUG_HERE;
            // K_EXIT(KOIFISH_EXIT_DEBUG);
        }
    }
    start_time = GST_ms();
    SUM::tX1 = 0.0, SUM::tQKV_forw = 0.0, SUM::tFFN = 0.0, SUM::tPreLogits = 0.0;
    gopt_->BeforeGenerate();
    while (true) {
        eval = Evaluate({}, DL_BATCH_UPATE::BATCHofEMBED);
        gopt->OnLogits(nullptr, nullptr);
        hBatch->tok_pos++;
        // _INFO(" %d[%d->%d]", pos, token, next), fflush(stdout);
        token = gopt->Sample(hBatch);  // 2753
        // gopt->generated_tokens_++;
        if (token == tokenizer->S.eos || hBatch->tok_pos >= seq_len) {  //  stop generation if get EOS token
            if (hBatch->tok_pos >= seq_len) {
                if (outer_phase == P_TRAIN) {
                    gopt->DisplayAnswer(gopt->cur_answer, 0x0);
                    return 0x0;
                }

                _WARN("%scontext window full!%s\t", COLOR_YELLOW, COLOR_RESET);
            }
            /*double elapsed_s = (double)(GST_ms() - start_time) / 1000.0;
            double tps       = (generated_tokens > 0 && elapsed_s > 0) ? (generated_tokens - 1) / elapsed_s : 0.0;
            _INFO("\n%s[%.2f tk/s, %d tokens in %.2fs(qkv=%.3fs ffn=%.3fs PreLogits=%.3fs X=%.3fs)]%s\n===================================\n", COLOR_GREEN, tps,
                  generated_tokens - 1, elapsed_s, SUM::tQKV_forw / 1.0e6, SUM::tFFN / 1.0e6, SUM::tPreLogits / 1.0e6, SUM::tX1 / 1.0e6, COLOR_RESET);

            cur_answer += "\t\t" + SUM::sQuantInfo;
            STR2FILE("chat.csv", cur_answer, std::ofstream::out);
            OnEOS(shared_from_this());
            */
            break;
        }
        hBatch->SetToken(hBatch->tok_pos, 0, 0, 0, token);
        if (token != tokenizer->S.eos) {
            string a = tokenizer->T2STR(token);
            if (a.empty())
                break;
            gopt->cur_answer += a;
        }
    }
    // G_Rtrim(gopt->cur_answer);
    double tSample = (double)(GST_ms() - start_time) / 1000.0;
    gopt->DisplayAnswer(gopt->cur_answer, 0x0);
    gopt->AfterSample(iter, tSample);

    return 0x0;
}

void GeneratOnPrompt::DisplayAnswer(const std::string& answer, int flag) {
    int in_thinking_section = config_.chat_sampler->enable_thinking;  // reset thinking state
    int in_bold_section = 0, len = answer.size();

    if (in_thinking_section) {
        _INFO(COLOR_YELLOW);
    }
    const char *base = answer.data(), *end = base + std::min<std::size_t>(len, answer.size());
    for (const char* current = base; current < end; /* inside: current += n */) {
        if (std::strncmp(current, "</think>", 2) == 0) {  // strcmp(piece, "</think>") == 0
            in_thinking_section = 0;
            if (!in_bold_section) {
                _INFO(COLOR_RESET);
            }
            current += strlen("</think>");
        } else if (std::strncmp(current, "**", 2) == 0) {
            // print the text before the marker
            // fwrite(current_pos, 1, marker - current_pos, stdout);
            in_bold_section = !in_bold_section;
            if (in_bold_section) {
                _INFO(COLOR_BOLD_RED);
            } else if (in_thinking_section) {
                _INFO(COLOR_YELLOW);
            } else {
                _INFO(COLOR_RESET);
            }
            current += strlen("**");
            ;  // Move past the "**"
        } else {
            _INFO("%c", current[0]);
            current++;
        }
    }
    _INFO("\tconfi=%g", avgConfi_ / generated_tokens_);
    fflush(stdout);
}

// Although each batch has B samples, but preLogits contains only dB samples(enough tokens since T is large)
int GeneratOnPrompt::SampleOnBatch(hBATCH hBatch, float* fLoss, int B, int T, SampNanny* hLoader, int flag) {
    try {
        Fish* dolphin = fish_1;
        assert(dolphin != nullptr);
        int nVocab      = dolphin->nClass();  // fish_1 == nullptr ? wiki0->n_vocab : fish_1->nClass();
        Head4Token* cls = ((Fish*)fish_0)->GetNeuron<Head4Token>("Head4Token", 0);
        assert(cls != nullptr);
        int nSampDB = cls->preLogits->ne[0];
        assert(T == hBatch->hostToken->ne[0] && T == cls->preLogits->ne[1]);
        assert(hBatch->hostToken->type == typNUMBER::I32);
        int* curToken        = (int*)(hBatch->hostToken->data) + (B - nSampDB) * T;
        float* curLoss       = fLoss + (B - nSampDB) * T;
        int generated_tokens = 0, token, target, predict, nMostLine = std::min(T, 32), nMostToken = nSampDB * T, i_sec, j;

        string fpath = "./log/SampleBatch_.csv", line_0, sP, sT;  //
        FILE* fp     = fopen(fpath.c_str(), "wt");
        if (fp == NULL) {
            _INFO("%s: warning: empty or not existing training data file '%s'\n", __func__, fpath.c_str());
            return false;
        }
        //    iiLoss.Add(mean_loss);    iiPPL.Add(ppl);
        fprintf(fp, "iter=generate-predict sample loss=%g ppl=%g\n", hLoader->iiLoss.Last(), hLoader->iiPPL.Last());
        hBITARR _dev = (hBITARR)(cls->preLogits->data), _host = (hBITARR)(cls->preLogits->host_data);
        std::vector<TOKEN_ID> toks_0, toks_1;
        std::vector<int> tic0 = hBatch->arrTic0, tic1 = hBatch->arrTic1;
        if (tic0.empty()) {
            j = nMostLine;
            while (j <= nMostToken) {
                tic1.push_back(j), tic0.push_back(j - nMostLine);
                j += nMostLine;
            }
        }

        for (int i_sec = 0; i_sec < tic1.size(); i_sec++) {
            // for (i = 0; i < nMostToken; i += nMostLine) {  //  preLogits contains only dB samples!!!
            toks_0.clear();
            for (j = tic0[i_sec]; j < tic1[i_sec]; j++) {
                token = curToken[j];
                toks_0.push_back(token);
                // toks_1.push_back(token);
            }
            D2H(_dev + sizeof(floatX) * nVocab * (j - 1), _host, sizeof(floatX) * nVocab);
            target  = j == nMostToken ? -1 : curToken[j];
            predict = Sample(hBatch);  // from cls->preLogits->host_data
            if (target == predict) {
                // assert(curLoss[j - 1] < 0.3);
            }

            line_0 = dolphin->hDict->Decode(toks_0);
            sP     = dolphin->hDict->T2STR(predict, 0x0);
            sT     = j == nMostToken ? "" : dolphin->hDict->T2STR(target, 0x0);
            fprintf(fp, "\n------ %d=\"%s\"(%d)-\"%s\"(%d) loss=%g\n\t\"%s\" => %s", i_sec, sP.c_str(), predict, sT.c_str(), target, curLoss[j - 1],
                    line_0.c_str(), sP.c_str());
            // fprintf(fp, "\n");
            // generated_tokens++;
        }

        fclose(fp);
        _INFO(">>>>>> Save SampleBatch_.csv @\"%s\"\n", fpath.c_str());
        return true;
    } catch (...) {
        return false;
    }

    return 0x0;
}

#ifdef __USE_GGML__
#else
std::vector<hWIKI> WIKI::MakeInstance(const std::string nam_, struct CLI_params& params, int flag) {
    std::vector<hWIKI> wikis;
    if (params.tpWiki != "off") {  // wiki is so heavy(ugly) that only load one instance here!
        for (auto path : params.fn_model_base) {
            assert(0);
            // hWIKI wiki = std::make_shared<LAMA>(params,path);
            // wikis.push_back(wiki);
        }
    }
    return wikis;
}
#endif

void GeneratOnPrompt::BeforeGenerate(int flag) {
    generated_tokens_ = 0;
    avgConfi_         = 0.0;
}

GOPT_strata::GOPT_strata(hDataToken coral, arrHWIKI& wikis_, Fish* hG_, int flag) : GeneratOnPrompt(coral, wikis_, hG_, flag) {
    auto hToken = hG_->GetTokenizer();
}
