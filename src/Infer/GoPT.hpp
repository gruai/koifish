/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  \brief Generate some nonsense on Prompt
 *  \author Yingshi Chen
 */
#pragma once

#include <float.h>
#include <inttypes.h>
#include <stdio.h>

#include <cassert>
#include <memory>
#include <vector>
using namespace std;
#include "../Dynamics/Langevin.hpp"
#include "../Fuzi/WIKI.hpp"
#include "../Shoal/Prober.hpp"
#include "../TokenSet/DataLoader.hpp"
#include "../g_float.hpp"

class Fish;
class FeatPicker;

/**
    非我无所取(qu), 为善无近名, 为恶无近刑, 缘督以为经
 */
class LogitsInfo : PROBER {
   public:
    bool isHeaviside = false;
    int ver_         = 0;
    int posInBatch = 0, posOfTarget = 0;
    bool isCPU = true;
    float repetition_penalty;  // Need fewer loops
    // float presence_penalty = 0.f;  // Need more topic variety.  Qwen recommending =1.5
    float frequency_penalty;  // Need less word reuse

    float *logits = nullptr, *tmpF = nullptr;
    floatX* src                    = nullptr;  //      cls->preLogits->host_data
    shared_ptr<GTensor> hClsLogits = nullptr;
    // float T_coin                   = 0.0f;

    QU qu;

    LogitsInfo(CSTRING& nam_, CSTRING& sN, int n0, FEAT_TYPE tpF, int flag);
    LogitsInfo(int id, const Fish* hG_, hGTensor hClsLogits_, float T_x_, int flag = 0x0);
    void Clear() override;

    // 
    virtual void UpdateLogits(const CHAT_SAMPLER& samp_params, int flag = 0x0);

    bool isLarge(int i, int k, int flag = 0x0) override {
        assert(i >= 0 && i < dim);
        assert(k >= 0 && k < dim);
        // float a = T2Float(src + i);
        // float b = T2Float(src + k);
        // return a > b;
        return logits[i] > logits[k];
    }
    float ValueAt(int k) override {  // BF16->float
        assert(k >= 0 && k < dim);
        float a = T2Float(src + k);
        assert(isValidF(a));
        return a;
    }

    virtual void TopK(int k, int flag = 0x0);
    virtual float TopP(float top_p, int k, int flag = 0x0);
    virtual int Qu_RouletteWheel(hTokenizer tokenizer, GRander& rander, int flag = 0x0);

    void Dump(int type, int flag = 0x0) const override;

    // virtual void SortPair(int nPick, int flag = 0x0) { assert(0); }
    virtual ~LogitsInfo() { FREE_a(logits); }
};
typedef std::shared_ptr<LogitsInfo> hLogitsInfo;

template <typename Typ>
class LogitsInfo_GPU : public LogitsInfo {
   public:
    void* d_temp  = nullptr;
    size_t szTemp = 0;

    virtual bool Init(int n_vocab, hGTensor hClsLogits_, int flag = 0x0) {
        this->isCPU = false;
        assert(0);
        return false;
    }

    // void SortPair(int nPick, int flag = 0x0) override { assert(0); }
};

/*

*/
class GeneratOnPrompt {
    // GeneratOnPrompt(const GeneratOnPrompt&);
    // GeneratOnPrompt& operator=(const GeneratOnPrompt&);

   protected:
    CLI_params config_;
    CHAT_SAMPLER samp_params_;
    hBATCH hBatch_     = nullptr;  // for chat(1 batch with prompt & mask/pad tokens)
    hDataToken tsChat_ = nullptr;

    std::vector<std::string> some_prompts, some_answers;

    hGTensor hClsLogits_ = nullptr;
    hHuaPLAN planner_    = nullptr;  // planner to decide which masked tokens to reveal at each sample step
    // LogitsInfo cpuLogits;
    std::vector<hLogitsInfo> originLogits, maskLogits;
    std::vector<hLogitsInfo> candLogit;  // candidate of SampFromLogits
    // LogitsInfo_GPU<floatLogits> gpuLogits;   // [todo]

    float delta_max_ = 0, delta_a_ = 0, avgConfi_ = 0., tSample_, tPrefill_;

    bool display = true;

    MODEL_ARCH _arch = MODEL_ARCH::_X_;

    int ga_n = -1, ga_w = -1;
    int32_t bos = 1, eos = 2;
    // int n_predict = 32, n_batch = 2048, n_keep;
    bool is_antiprompt = false;

    int generated_tokens_ = 0;  // for diffusion/mtp, generated position is not in sequence
    std::vector<TOKEN_ID> history_;

    int nCanTopK_ = -1, nMatch_ = 0;

    std::vector<hSAMP> curSamps;
    std::string fResult, sResult, cur_answer;  // path of file to save result
    // std::string path_session = params.path_prompt_cache;
    std::vector<TOKEN_ID> session_tokens;
    std::vector<TOKEN_ID> embd_inp;
    std::vector<QU> arrQu;
    std::string GetRawPrompt(int flag = 0x0);
    hSampNanny dialogs;
    std::vector<int> input_tokens, output_tokens;
    std::ostringstream output_ss;
    bool is_interacting = false;
    hWIKI wiki0         = nullptr;
    arrHWIKI wikis;
    Fish* fish_0 = nullptr;
    Fish* fish_1 = nullptr;
    // shared_ptr<Fish> fish_1 = nullptr;        //for generate, only 1 input

    virtual std::string T2STR(TOKEN_ID tok, int flag = 0x0);

    virtual void Clear();
    uint64_t rng_state;
    GRander rand_coin;

    virtual void OnAntiPrompt(int flag);
    virtual bool Inference(hSAMP samp, int& nPast, int flag = 0x0);
    // virtual void TopK(int idx = -1, int flag = 0x0);
    virtual void SampFromLogits(int step, int flag = 0x0);
    virtual bool RepeatPenalty(hLogitsInfo hLogit, int flag = 0x0);
    virtual bool isCancelHere(int flag = 0x0) { return false; }

   public:
    GeneratOnPrompt() {}
    // GeneratOnPrompt(struct gpt_params& par_, int flag);
    GeneratOnPrompt(hDataToken coral, arrHWIKI& wiki_, Fish* hG_, int flag);
    virtual void InitRandomState(int seed = 20251021, int flag = 0x0);

    static shared_ptr<GeneratOnPrompt> MakeInstance(hDataToken coral, arrHWIKI& wiki, Fish*, int flag);

    virtual ~GeneratOnPrompt() { Clear(); }

    virtual bool InitCoral(const std::string& prompt_, Fish* hG_, int flag = 0x0);
    // Deprecated
    virtual bool Init_0(const std::string& prompt_, int flag = 0x0);

    std::vector<TOKEN_ID> guidance_inp;
    std::vector<TOKEN_ID> inp_pfx, inp_sfx, cml_pfx, cml_sfx;
    int guidance_offset     = 0;
    int original_prompt_len = 0;

    virtual void InitInput(int flag = 0x0);
    virtual void OnPrompt(int iter, hBATCH hBatch, int flag = 0x0);  // Prepare for CHAT_N(diffusion model)

    virtual int Tokenize(int flag);

    std::vector<TOKEN_ID> tokens;  //  tokens=hBatch->host_toks[i] (dialect)
    std::vector<std::vector<TOKEN_ID>> antiprompt_ids;

    virtual int Generate_v0(int nJob, int flag = 0x0);
    void BeforeGenerate(int flag = 0x0);
    // virtual TOKEN_ID Sample_cpu(int idx = -1, bool isSorted = false);
    virtual TOKEN_ID Sample(hBATCH hBatch, bool is_resampling = false);
    virtual int SampleOnBatch(hBATCH hBatch, float* hostLoss, int B, int T, SampNanny* hLoader, int flag = 0x0);
    virtual bool OnLogits(hSAMP hSamp, shared_ptr<FeatPicker> logitsPicker, int flag = 0x0);
    virtual void DisplayEmbd(bool input_echo, int n_consumed, int flag = 0x0);
    virtual void DisplayAnswer(const std::string& answer, int flag);

    virtual void AfterSample(int iter, double elapsed_s, bool isLast = true, int flag = 0x0);

    virtual void Dump(int type, int flag = 0x0);
    friend class Fish;
    friend class Maisui;
    friend class QWen38_strata;
};
typedef shared_ptr<GeneratOnPrompt> hGENERATOR;
using hChater = hGENERATOR;

// for mask(denoising) models(diffusion LM, ...)
class GOPT_Diffusion : public GeneratOnPrompt {
   protected:
    int nCurMask = 0, nToMask = 0;
    TOKEN_ID mask_id;
    TOKEN_ID Sample(hBATCH hBatch, bool is_resampling = false) override;

   public:
    GOPT_Diffusion(hDataToken coral, arrHWIKI& wikis_, Fish* hG_, int flag);
    bool OnLogits(hSAMP hSamp, shared_ptr<FeatPicker> logitsPicker, int flag = 0x0) override;
    virtual ~GOPT_Diffusion() {}
};

class GOPT_Metropolis : public GeneratOnPrompt {
   protected:
    TOKEN_ID Sample(hBATCH hBatch, bool is_resampling = false) override;

   public:
    // GOPT_Metropolis(struct gpt_params& par_, int flag) : GeneratOnPrompt(par_, flag) {}
    GOPT_Metropolis(hDataToken coral, arrHWIKI& wikis_, Fish* hG_, int flag) : GeneratOnPrompt(coral, wikis_, hG_, flag) {}

    virtual ~GOPT_Metropolis() { Clear(); }

    // int Generate(int nJob,int flag=0x0) override;
};

class GOPT_strata : public GeneratOnPrompt {
   protected:
    inline static char context_buffer[KOIFISH_CHAT_LIMIT64]{};
    TOKEN_ID Sample(hBATCH hBatch, bool is_resampling = false) override;

   public:
    GOPT_strata(hDataToken coral, arrHWIKI& wikis_, Fish* hG_, int flag);
    virtual ~GOPT_strata() { Clear(); }
};
