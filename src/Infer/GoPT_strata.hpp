/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  Wrapper of STRATA
 *
 *  \brief NLP_AutoRegressive Model(https://llama.meta.com/)
 *  \author Yingshi Chen
 */

#pragma once

#include "../Shoal/gLLM.hpp"
#include "../Utils/GST_IPC.hpp"
class Strata_PIPE : public Engine_PIPE {
   protected:
    std::vector<int64_t> produced_;
    
   public:
    Strata_PIPE();
    bool Start(std::vector<std::string> args, int flag = 0x0) override;
    virtual std::string generate(const std::vector<int>& prompt, int max_new, TOKENS& answer, int flag=0x0);
};

class QWen38_strata : public QWen {
   protected:
    Strata_PIPE strata_;

    std::filesystem::path dPackFolder, dMTPFolder, dBase;
    std::string tpQuant = "IQ3_S";
    std::vector<std::string> gguf_files;
    bool Build(int flag = 0x0) override;

   public:
    static std::string sBackBone;
    QWen38_strata(const std::string& nam_, struct CLI_params params, MODEL_ROLE role, int flag = 0x0);

    virtual ~QWen38_strata();

    void InitModel(int flag = 0x0) override;
    // call strata_ & decode results to gopt_->cur_answer
    int ForwardOnRLS(int iter, int flag) override;
    // float Evaluate(std::vector<hDataToken>, DL_BATCH_UPATE tpBatch, int flag = 0x0) override;
    int Chat(int iter, int flag) override;
    int ChatOnCoral(hDataToken coral, int flag = 0x0) override;
    friend class GTokenizer_STRATA;
};
