/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  \brief Chat/Sys - Template
 *  \author Yingshi Chen
 */

#include <iostream>
#include <string>

#include "../CLI_params.hpp"
#include "../Infer/Infer.hpp"
#include "../Shoal/Fish.hpp"
#include "../Utils/GST_log.hpp"
#include "../Utils/GST_obj.hpp"
#include "../Utils/GST_util.hpp"
#ifdef _USE_MINJIA_
#include "./minja/chat-template.hpp"
static std::shared_ptr<minja::chat_template> tmpl_minja;  // hack
#else
#include "../TokenSet/jinja.hpp"
#endif

bool JINJA::Init(Fish* dolphin, const std::string& str_path, bool isPath, int flag) {
    string sRaw = str_path;
    if (isPath) {
        sRaw = FILE2STR(str_path);
        _INFO("[Jinja] Init@%s template=\n", str_path.c_str());
        // std::cout.write(sRaw.data(), static_cast<std::streamsize>(sRaw.size()));  // very long string
    } else {
    }
    source_               = sRaw;
    std::string bos_token = "", eos_token = "";
#ifdef _USE_MINJIA_
    tmpl_minja = std::make_shared<minja::chat_template>(sRaw, bos_token, eos_token);
#else
    // failed to parse Strata-data/packs/iq3_s/tokenizer/chat_template.jinja!
    // template_ = std::make_shared<jinja::Template>(sRaw);
    if (!DEBUG.sPromptGuide.empty())
        system_guide_ = DEBUG.sPromptGuide;
    else {
        switch (dolphin->curTask()) {
            case MODEL_TASK::DECISION_BOOL:
                system_guide_ =
                    "You are a strict yes/no classifier. Answer ONLY with the single word 'true' or 'false'. Do not explain, do not add punctuation, do not "
                    "add any other text.";
                break;
            default:
                system_guide_ =
                    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and "
                    "prioritize correctness, consistency, and clarity in the final answer.";
                break;
        }
    }

#endif
    return true;
}

std::string JINJA::ApplyT(const std::string& prompt_0, int flag) {
    bool add_generation_prompt = true;

    char rendered_prompt[szBuffer] = "\0";
    if (onlyUser) {
        int n = snprintf(rendered_prompt, szBuffer, prompt_template_.c_str(), prompt_0.c_str());
        assert(n>=0 && n<szBuffer);
    } else {
#ifdef _USE_MINJIA_
        json extra_context = json::object(), m;
        json filtered      = json::array();
        m["role"] = "system", m["content"] = prompt_0;
        filtered.push_back(m);
        // filtered = json::parse(R"([
        //     {"role": "system",    "content": "You are helpful."},
        //     {"role": "user",      "content": "Hello!"},
        //     {"role": "assistant", "content": "Hi, how can I help?"},
        //     {"role": "user",      "content": "What is 2+2?"}
        // ])");
        minja::chat_template_inputs inputs;
        inputs.messages              = filtered;
        inputs.tools                 = json();  // null json => no tools
        inputs.add_generation_prompt = add_generation_prompt;
        inputs.extra_context         = extra_context;  // extra template vars, e.g. {"enable_thinking": false}

        minja::chat_template_options opts;
        opts.apply_polyfills = false;  // render the template as written, like transformers
        std::string p0       = tmpl_minja->apply(inputs, opts);
#else
        // if (!sys.empty()) {
        //     system_guide = sys;
        // }
        if (template_ == nullptr) {
        } else {
            JSON jMsgs  = JSON::array{}, msg;
            msg["role"] = "system", msg["content"] = prompt_0;
            jMsgs.push_back(msg);
            // jDump("./log/_koifish_jMsg_.json", jMsgs, 0x0);
            std::string p0 = template_->apply_chat_template(jMsgs);
        }
#endif
        sprintf(rendered_prompt, system_prompt_template_.c_str(), system_guide_.c_str(), prompt_0.c_str());
    }
    std::string p1 = G_rewrite_special_tokens(rendered_prompt);
    return rendered_prompt;
}
