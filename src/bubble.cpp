/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *  Some user cases
 *     bubble ./scripts/qwen3.json
 *
 *  \brief bubble - chat,answer some questions,...
 *  \author Yingshi Chen
 */
#include <filesystem>
#include <iostream>
#include <string>

#include "./Shoal/gLLM.hpp"
#include "./Utils/GST_Application.hpp"
#include "./Utils/GST_log.hpp"
#include "./g_def_x.hpp"
#include "GST_obj.hpp"

// struct ArgsFirst {
//     Args m_args;
//     explicit ArgsFirst(int argc, char* argv[]) : m_args(ParseCmdlineStatic(argc, argv)) {
//         if (!m_args.ok) { cli_parser.help(); std::exit(EXIT_FAILURE); }
//     }
// };
bool CmdLineParser::bubble_configure(bool isParse, int flag) {
    add_positional("config_file", "path of the config file", false);
    add("hf", "path of hugging face model files", "--hf", false);
    add("fish", "path of koifish model files", "--fish", false);
    add("prompts", "A string array contain 1 or some prompts", "--prompts", false);
    add("hf_tokenizer", "directory of tokenizer(in HF format)", "--hf_tokenizer", false);
    add("chat_template", "template of chat", "--chat_template", false);
    add("chat_topk", "keep the K most likely tokens", "--chat_topk", false);
    add("chat_temperature", "T<1(more deterministic, safer, more repetitive); T>1(more random, diverse, riskier)", "--chat_temperature", false);

    add("seq_len", "KV/state capacity (default 4096)", "--seq_len", false);
    add("most sample", "number of most-sample", "--most_sample", false);
    add("max-context", "KV/state capacity (default 4096)", "--max-context", false);
    add("temperature", "A string array contain 1 or some prompts", "--temperature", false);
    add("md_method", "method of mask-diffusion", "--md_method", false);
    add("coral_test", "Answer each prompt in a coral", "--coral", false);
    add("task", "The type of task(decision,rank,solve,chat, ...)", "--task", false);
    if (isParse) {
        bool success = parse();
        return success;
    } else {
        return true;
    }
}

bool CmdLineParser::strata_configure(int flag) {
    add_positional("config_file", "path of the config file", false);
    add("strata", "directory of strata-data ", "--strata", false);
    add("pack_folder", "directory of strata-pack ", "--pack", false);
    add("mtp_folder", "directory of mtp ", "--mtp", false);

    bubble_configure(false, flag);

    bool success = parse();
    return success;
}

class BubbleApp : public GST_MVC_APP {
   protected:
    hFISH fish           = nullptr;
    LIFE_PHASE chatPhase = LIFE_PHASE::P_CHAT_1;
    vector<hWIKI> wikis;  // reserved for hybrid llm training
    bool ParseCmdline(int flag = 0x0) override {
        bool success = cli_parser_.bubble_configure(true);
        if (!success)
            return false;
        return true;
    }

    void OnGenerate(const json11::Json& request, const TokenSink& emit, const std::atomic<bool>& stop) override { ; }
    bool IsLoaded() const override { return true; }
    void OnSetLoaded(bool load) override { ; }

   public:
    BubbleApp(int argc, char* argv[]) : GST_MVC_APP("Bubble", argc, argv) { fish_name_ = "Bubble_"; }
    virtual ~BubbleApp() {}

    bool Initialize() override {
        if (!GST_Application::Initialize())  // would call ParseCmdline
            return false;
        string value = "";
        //  most params should remove to bool CLI_params::OnCmdLine(CmdLineParser* parser, int flag)
        cli_parser_.get<int>("max-context", params_.chat_sampler->nSeqRecommend);
        cli_parser_.get<int>("seq_len", params_.chat_sampler->nSeqRecommend);
        cli_parser_.get<float>("temperature", params_.chat_sampler->temperature_);

        cli_parser_.get<std::string>("coral_test", value);
        // if (!value.empty()) {
        //     params.phase                       = P_EVAL_CHAT;
        //     params.chat_sampler->nSeqRecommend = 1024;
        //     params.jCoral = {{"eval", {{"glob", "/all_datasets/Jev/boolq/data/train*.parquet"}, {"name", "boolq_train"}, {"type", "boolq"}}}};
        // }
        value = "";
        cli_parser_.get<std::string>("md_method", value);
        STR2ENUM("MD_" + value, params_.chat_sampler->tpZhuomo);

        auto arch = params_.ModelArch();
        params_.OnArch();
        if (params_.phase == P_EVAL_CHAT) {
            chatPhase            = P_EVAL_CHAT;
            DEBUG.N_mostEvalSamp = 100;  // params.ARG<int>("most_sample", DEBUG.N_mostEvalSamp);
        } else
            chatPhase = (arch == MD_QWEN || arch == MD_AR_QWEN) ? LIFE_PHASE::P_CHAT_N : LIFE_PHASE::P_CHAT_1;
        params_.OnPhase(chatPhase);
        params_.chat_sampler->mode = params_.chat_sampler->enable_thinking ? CHAT_MODE::CHATML_THINK : CHAT_MODE::CHATML_ASSIST;
        // params.chat_sampler->isSampleCPU = true;
        params_.model.preLogits_dB  = 1;
        params_.model.sparse.method = -1;
        params_.kernels.verHeadLoss = KERNEL_LIB_TYPE::TL_CUDA;
        // params.chat_sampler->seq_len     = 32;
        //
        // params.quant.T_errQ             = 0.3;
        // params.quant.isNormalFloat = true;
        // params.quant.default_bits       = 2;
        params_.dumpSwitch.tensor_load = 0;
        // params.dumpSwitch.nn_structure = 0;
        DEBUG.verCuda = 1, DEBUG.T_cpu = 0, DEBUG.graph_dump = 0, DEBUG.Time_most = 60;
        DEBUG.verInferQKV = 0, DEBUG.verInferFFN = 0;

        // DEBUG.dump_TensorDetail = 1;

        // config.quant.filter_KVcache = {"0.self_attn"};    //   "layers.27.mlp" model.blk.0.attn
        params_.Dump(0x100);
        return true;
    }
    int Swim() override {
        // GST_MVC_APP::Swim();

        fish = Fish::MakeInstance(fish_name_, params_, wikis, MODEL_ROLE::COMMON, 0x110);
        if (fish == nullptr) {
            _ERROR("[APP] %s is nullptr!!!", meta_.name.c_str());
            return KOIFISH_NULL_FISH;
        }

        hDataToken coral = nullptr;
        if (fish->isAtPhase({P_EVAL_CHAT})) {
            assert(!fish->tsEval.empty());
            // assert(some_prompts.empty());
            coral = fish->tsEval[0];
            fish->ChatOnCoral(coral);
        } else
            fish->Chat(0);
        // while (iRunning() > 0) { // no need this loop
        //     usleep(100000);
        // }
        return KOIFISH_OK;
    }
};

class SwardFish : public BubbleApp {
   public:
    SwardFish(int argc, char* argv[]) : BubbleApp(argc, argv) {
        meta_.name = "SwardFish";
        fish_name_ = "Sward_";
    }
    virtual ~SwardFish() {}

    bool ParseCmdline(int flag = 0x0) override {
        bool success = cli_parser_.strata_configure();
        if (!success)
            return false;
        return true;
    }

    int Swim() override { return BubbleApp::Swim(); }
};

int main(int argc, char* argv[]) {
    std::shared_ptr<BubbleApp> hApp = nullptr;

    if (strcmp(argv[1], "--strata") == 0)
        hApp = std::make_shared<SwardFish>(argc, argv);
    else
        hApp = std::make_shared<BubbleApp>(argc, argv);
    int iRet = hApp->Run();
    return iRet;
}
