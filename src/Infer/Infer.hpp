/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *      user request/quesiont/prompt "hello"
            │  client SDK wraps it
            ▼
            messages json         [{"role":"user","content":"hello"}]     ← API format (OpenAI/Anthropic)
            │  chat template/Jinja ({%- for message in messages %}<|im_start|>{{ message.role }}{{ message.content }}<|im_end|>{% endfor %}{%- if
 add_generation_prompt %}<|im_start|>assistant{% endif %}) ▼ prompt text           <|im_start|>user\nhello<|im_end|>...    ← model format (ChatML, Llama 3, ...)
            │  tokenizer
            ▼
            token ids             [151644, 872, 198, 14990, ...]          ← what the model actually reads
            │  model generates, one id at a time
            ▼
            reply ids → text → wrapped back into the API's json reply

 *  \brief Params & API of infer modular
 *  \author Yingshi Chen
 */

#pragma once

#include <memory>
#include <string>

#include "../Utils/json/json12.hpp"
#include "../g_def_x.hpp"
#include "../g_float.hpp"

class Fish;

namespace jinja {
class Template;
};
class CLI_params;

enum CHAT_MODE {
    YABA,
    CHAT_SMOKE,
    CHATML_ASSIST,
    CHATML_THINK,
};

/**

 */

struct JINJA {
    bool onlyUser                 = true;
    static constexpr int szBuffer = 32768;
    std::string prompt_template_, system_prompt_template_;
    std::string system_guide_;  // A high-priority text to guide system

    // HF puts prompt_template_ in tokenizer_config.json
    std::shared_ptr<jinja::Template> template_ = nullptr;
    std::string source_;
    virtual bool Init(Fish* dolphin, const std::string& str_path, bool isPath = false, int flag = 0x0);
    virtual bool InitPromptTemplate(bool enable_thinking, CLI_params* hConfig, int flag = 0x0);
    //  1) template(+sys) 2)rewrite
    virtual std::string ApplyT(const std::string& prompt_0, int flag = 0x0);
    // virtual std::string GetSysPrompt_(const std::string& prompt_0, const std::string& sys = "", int flag = 0x0);
    // virtual std::string GetUserPrompt_(const std::string& prompt_0, int flag = 0x0);
};

struct DontREPEAT {
    float multiplier = 0.8f;
    float base       = 1.75f;
    int leastDup = 2, maxDup = 50;
    float Penalty(int len) { return multiplier * std::pow(base, static_cast<float>(len - leastDup)); }
};

// one sample(conversation) in ChatML format(support multi_turn)
struct ChatML_samp {
    TOKEN_ID eoc;  // end of conversation
    bool multi_turn = false;
    /** <|im_start|>systemis notstrictly required​ in ChatML / Qwen-style SFT!
     * Most models (Qwen, LLaMA, Mistral) are robust to unseen prefixes if they're short and appear early.The model generalizes:
            “Oh, there's some text before user — treat it as context.”
    */
    bool hasSystemPrompt = true;
    std::string role;
    std::string content;
    TOKENS_SECTION answers;
    size_t start = (size_t)-1, end = (size_t)-1;
    ChatML_samp(size_t _start, bool isMulti, TOKEN_ID _eoc) : start(_start), multi_turn(isMulti), eoc(_eoc) {}
    ChatML_samp(const std::string& r, const std::string& c, int flag = 0x0) : role(r), content(c) {}
};

enum CHAT_LENGTH_TYPE {
    LIMIT,  // max_sequence_length - Max tokens allowed in inference/chat
    RECOMMEND,
    MAX_POSE,  // max_position_embeddings, maybe RoPE positional limit
    ONLY_1,    //
};

//  See HF's "generation_config.json"
class CHAT_SAMPLER {
   public:
    enum METHOD {
        TEMPERATURE,
        // Top_K,
        Top_P,
        Min_P,
        BEAM,
        // for musk-diffusion-model
        MD_SNR,
        MD_PATH_PLAN,
        MD_DILATE,       // https://arxiv.org/pdf/2506.19037v3
        MD_DUEL,         // https://arxiv.org/pdf/2603.01367
        MD_PUMA,         // https://arxiv.org/pdf/2602.10314
        MD_Speculative,  // https://arxiv.org/pdf/2609.04010

        CONFIDENCE,
        InfoGAIN,
    };
    // SAMPLE is 雕琢/琢磨
    METHOD tpZhuomo = METHOD::TEMPERATURE;
    CHAT_MODE mode  = CHAT_MODE::YABA;
    int test_every  = -1;  // called in training process

    DontREPEAT dry;  // Don't Repeat Yourself
    // 0.8–1.2 for open‑ended chat   0.0–0.3 for deterministic tasks(Extraction, classification, routing, SQL, json, code generation)
    //  keeps only the smallest set of tokens whose total probability exceeds p, then renormalizes and samples from that set.
    float temperature_ = 1.0f;
    float top_p        = 0.95f;  // 0.9~0.95
    int top_k          = 200;    // 40,50
    bool ignore_eos    = false;  // ignore EOS token when generating text
    bool isSampleCPU   = true;
    bool isTopPFirst   = false;
    bool isPrefixBlank = false;

    /**1. max_position_embeddings - Hard ceiling on (prompt + generated). But there are extrapolation tricks (NTK scaling, YaRN, PI, etc.).
     * 2. nSeqLimit = max_sequence_length
     * 3. max_new_tokens -  generation limit: number of new tokens to generate, independent of prompt length.
     */
    int nSeqLimit = 1024, max_position_embeddings = -1;
    // For example, “This model supports up to 32k context, but quality is best under 8k.” Many (attention, RoPE geometry, weight distribution ...) would affect
    //
    int nSeqRecommend = -1;

    int repeat_last_n        = 64;
    float repeat_penalty     = 1.00f;
    bool interactive         = false;
    int32_t interactive_port = -1;

    // most hua(transition) used to sampling a result
    int most_hua = 1;

    std::string prompt     = "";
    std::string token_test = "";
    JINJA jinja_;

    bool enable_thinking = false;  //  true

    virtual bool Init(CLI_params* hConfig, const json11::Json& jConfig, int flag = 0x0);

    virtual bool OnArch(MODEL_ARCH arch, int flag = 0x0);

    std::string toChatML(const std::vector<ChatML_samp>& line, int flag = 0x0);

    void Dump(int typ, int flag = 0x0) const;
};
