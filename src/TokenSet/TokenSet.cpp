/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  \brief
 *  \author Yingshi Chen
 */

#include "TokenSet.hpp"

#include "../Shoal/Fish.hpp"
#include "../Tensor/Safetensors.hpp"
#include "../Utils/GST_Serialize.hpp"
#include "../Utils/GST_obj.hpp"
#include "DataLoader.hpp"
#include "Dictionary.hpp"

// #define _USE_ARROW_
#ifdef _USE_ARROW_
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <parquet/arrow/reader.h>
#endif

SyntheticCoral::SyntheticCoral(const JSON& jit, hTokenizer hDict, int flag) : TokenCoral(hDict) {
    hPickRander = std::make_shared<GRanderTorch>(20261027);  //  20260907 - 独与天地往来 而不敖倪于万物

    eval_every    = jKV(jit, {"eval-every"}, eval_every);
    rSplitOfTrain = jKV(jit, {"split"}, rSplitOfTrain);
    N_mostSamp    = jKV(jit, {"most_samp"}, N_mostSamp);  // sPrompt = jit["prompt"];
    tpProblem     = jKV(jit, {"problem"}, tpProblem);     // sPrompt = jit["prompt"];
    name          = jKV(jit, {"name"}, name);
    // hDict->eos = 0;
    if (tpProblem != 1) {
        hDict->S.equal_token = nBASE + 1;
        hDict->S.op_token    = nBASE;
        result_marker        = hDict->S.equal_token;
    }
}

bool TokenCoral::Init(Fish* hFish_, int flag) {
    hFish = hFish_;
    if (!hFish->config.model.sResultMarker.empty()) {
        TOKENS tokens = hDict->Encode(hFish->config.model.sResultMarker);
        assert(tokens.size() == 1);
        result_marker = tokens[tokens.size() - 1];  //  28("=")
    }
    return true;
}
/**
 * "samp_1": {
    "state":"you are a calculator"
            "type": "score",
            "instructions": "3+2=5",
            "label": "5",
            "src": "sync",
        }
 */
hSAMP SyntheticCoral::S_math(int i, int j, MAP_S2S& q_kv, int flag) {
    sOperation   = "(i * j) % nBASE";
    string state = "", qid = "samp_" + std::to_string(shard_samps.size());
    float a              = (i * j) % nBASE;  // i + j
    q_kv["instructions"] = _sLOG("%d#%d=%g", i, j, a);
    string sLabel        = _sLOG("%g", a);
    q_kv["label"]        = sLabel;

    std::shared_ptr<SAMP_JEV> hSamp = std::make_shared<SAMP_JEV>(state, qid, q_kv);
    std::vector<TOKEN_ID> tokens;
    hSamp->ToTokens(shared_from_this(), SAMP::RAW, tokens, -1);
    return hSamp;
}
hSAMP SyntheticCoral::S_permutegroup(int i, int j, MAP_S2S& q_kv, int flag) {
    sOperation   = "([i],[j])->[k]";
    string state = "", qid = "samp_" + std::to_string(shard_samps.size());
    int k = (i * j) % nBASE, offset = 15;  // i + j
    q_kv["instructions"] = _sLOG("([%d],[%d])->[%d]", i, j, k);
    TOKEN_ID ti = i + offset, tj = j + offset, tk = k + offset;
    TOKEN_ID tOP = hDict->S.op_token + offset, tEqual = hDict->S.equal_token + offset;
    result_marker = tEqual;
    string sLabel = _sLOG("%d", tk);
    q_kv["label"] = sLabel;

    std::shared_ptr<SAMP_JEV> hSamp = std::make_shared<SAMP_JEV>(state, qid, q_kv);
    hSamp->ttoks                    = {ti, tOP, tj, tEqual, tk};  // ti#tj=tk
    hSamp->MergeToCoral(shared_from_this());
    assert(hSamp->nzROI(0) == 1);
    return hSamp;
}

bool SyntheticCoral::Init(Fish* hFish_, int flag) {
    if (!TokenCoral::Init(hFish_, flag))
        return false;

    MAP_S2S q_kv;
    q_kv["src"]  = "sync";
    q_kv["type"] = "score";

    float a;
    hSAMP hSamp = nullptr;
    for (int i = nBASE - 1; i >= 0; i--) {
        for (int j = nBASE - 1; j >= 0; j--) {
            // if (hPickRander->NextCoin(0.5))
            //     continue;
            hSamp = tpProblem == 1 ? S_math(i, j, q_kv) : S_permutegroup(i, j, q_kv);
            // std::shared_ptr<SAMP_JEV> hSamp = std::make_shared<SAMP_JEV>(state, qid, q_kv);
            // hSamp->ToTokens(shared_from_this(), SAMP::RAW);
            shard_samps.push_back(hSamp);

            if (result_marker > 0) {
                assert(!hSamp->arrROI.empty());
            }
        }
    }
    int n_ctx   = hFish->config.n_ctx(), len;
    size_t step = 1, nSamp = shard_samps.size();
    float rSample = hFish->config.common.rSubSample;
    if (rSample > 0 && rSample < 1)
        step /= rSample;
    for (size_t i = 0; i < nSamp; i += step) {
        int sample_begin;
        // shard_samps.push_back(new SAMP(sample_begin, len));
    }
    size_t n0 = shard_samps.size();
    if (n0 == 0) {
        assert(0);
    } else {
        nMostShard = 1;
        N_mostSamp = n0;
        nMostTok   = N_mostSamp * n_ctx;
        if (DEBUG.dump_ShardInfo > 0)
            _INFO("\n[shard \"%s\"]: %ld(samps) nBach=%d\n", name.c_str(), shard_samps.size(), nBatch());
    }
    _INFO("\n[Tokenset]_%s Synthetic=\"%s\" %ld(samps) nToken=%ld [base]=%d\n", name.c_str(), sOperation.c_str(), N_mostSamp, tokens.size(), nBASE);
    return true;
};

TokenCoral::TokenCoral(CSTRING& name_, hDataToken hBase, int flag) : hDict(hBase->hDict), name(hBase->name) {
    if (!name_.empty())
        name = name_;
    assert(hDict->isValid(true));
    nVocab = hDict->nVocab(-1);
    assert(nVocab > 0);
    nMostShard = hBase->nMostShard;
    N_mostSamp = hBase->N_mostSamp;
    tokens     = hBase->tokens;
}

void TokenCoral::SetMostSamp(int nMost, int flag) {
    N_mostSamp = nMost;
    _WARN("[Tokenset]_\"\"%s N_mostSamp=%d", name.c_str(), N_mostSamp);
}

std::tuple<hDataToken, hDataToken> TokenCoral::Split(int type, int flag) {
    size_t nTrain = shard_samps.size() * rSplitOfTrain, nEval = shard_samps.size() - nTrain;
    assert(nMostShard == 1 && nTrain > 1 && nEval > 1);
    hDataToken tsTrain = nullptr, tsEval = nullptr;
    tsTrain       = std::make_shared<TokenCoral>(name + "_train", shared_from_this(), flag);
    tsEval        = std::make_shared<TokenCoral>(name + "_eval", shared_from_this(), flag);
    tsTrain->tpDT = DT_TRAIN, tsEval->tpDT = DT_EVAL;
    tsTrain->result_marker = tsEval->result_marker = result_marker;
    std::mt19937 g(20261028);
    std::shuffle(shard_samps.begin(), shard_samps.end(), g);  // shuffle sample

    tsTrain->SetSamps(std::vector<hSAMP>(shard_samps.begin(), shard_samps.begin() + nTrain));
    tsEval->SetSamps(std::vector<hSAMP>(shard_samps.begin() + nTrain, shard_samps.end()));
    tsEval->eval_every = eval_every;
    tsTrain->nMostTok = nMostTok * rSplitOfTrain, tsEval->nMostTok = nMostTok - tsTrain->nMostTok;
    return {tsTrain, tsEval};
}
bool TokenCoral::SetSamps(const std::vector<hSAMP>& samps, int flag) {
    shard_samps = samps;
    for (auto samp : shard_samps) {
    }
    N_mostSamp = samps.size();
    return true;
}

PromptTokenset::PromptTokenset(const JSON& jit, hTokenizer hDict, int flag) : TokenCoral(hDict) {
    // auto k  = jit.key();
    // auto v  = jit.value();
    jKV(jit, {"prompt"}, sPrompt);  // sPrompt = jit["prompt"];
    name = sPrompt;
    // hDict->eos = 0;
}

PromptTokenset::PromptTokenset(const string& prompt, hTokenizer hDict, int flag) : TokenCoral(hDict) {
    sPrompt = prompt;
    name    = sPrompt;
}

Tokenset_HellaSwag::Tokenset_HellaSwag(const JSON& jit, hTokenizer hDict, int flag) : GlobTokenset(jit, hDict, flag) {
    name = "HellaSwag";
    // rStepOfEval = 0.0;  //  no sample on evaluate
    // auto k    = jit.key();
    // auto v    = jit.value();
    rSampling = 0;
    rSampling = jKV(jit, {"samp"}, rSampling);
    assert(rSampling > 0.0);
    int nFile = shard_paths.size();
    assert(nFile == 1);
}

std::string TokenCoral::Dump(int type, int flag) { return name; }

/**
 * AR LMs succeed with chaotic, mixed, random‑crop samples because:
        the objective is local
        the prefix always defines a valid context
        the loss decomposes into independent predictions
        global coherence is not required

    Mask‑diffusion LMs fail under the same conditions because:
        the objective is global
        denoising requires coherent sequences
        corruption must be stationary
        multimodal sequences break the score function
 */

Tokenset_KST::Tokenset_KST(const JSON& jit, hTokenizer hDict, int flag) : GlobTokenset(jit, hDict, flag) {}

bool Tokenset_KST::Shard2Sample(int id, int flag) {
    try {
        return true;
    } catch (...) {
        return false;
    }
}

Tokenset_PARQUET::Tokenset_PARQUET(const JSON& jit, hTokenizer hDict, int flag) : GlobTokenset(jit, hDict, flag) {
    // rm ./Datasets/fine_code/data/*.tokens
    isCache = true;  // parquet is too large to load at every training  ll ./Datasets/fine_code/data/*.tokens
}
Tokenset_KCODER::Tokenset_KCODER(const JSON& jit, hTokenizer hDict, int flag) : Tokenset_PARQUET(jit, hDict, flag) {
    // rm ./Datasets/fine_code/data/*.tokens
    isCache = true;  // parquet is too large to load at every training  ll ./Datasets/fine_code/data/*.tokens
}
Tokenset_BoolQ::Tokenset_BoolQ(const JSON& jit, hTokenizer hDict, int flag) : Tokenset_PARQUET(jit, hDict, flag) { isCache = false; }

#ifdef _USE_ARROW_
#include <arrow/compute/api.h>

std::shared_ptr<arrow::StringArray> COLUMN2STR(const std::shared_ptr<arrow::Table>& table, int index, int flag = 0x0) {
    auto column                              = table->column(index)->chunk(0);
    auto schema                              = table->schema();
    auto type_id                             = schema->field(index)->type()->id();
    std::shared_ptr<arrow::StringArray> arrA = nullptr;
    if (type_id == arrow::Type::STRING)
        arrA = std::static_pointer_cast<arrow::StringArray>(column);
    else if (type_id == arrow::Type::BOOL) {
        auto converted = arrow::compute::Cast(column, arrow::utf8());
        assert(converted.ok());
        auto arr = converted.ValueOrDie().make_array();
        arrA     = std::static_pointer_cast<arrow::StringArray>(arr);
    } else {
        assert(0);
    }
    return arrA;
}
#endif

bool Tokenset_BoolQ::LoadArrow(const std::filesystem::path& path, int flag) {
    try {
#ifdef _USE_ARROW_
        std::shared_ptr<arrow::io::ReadableFile> infile;
        PARQUET_ASSIGN_OR_THROW(infile, arrow::io::ReadableFile::Open(path.c_str()));
        auto reader_result = parquet::arrow::OpenFile(infile, arrow::default_memory_pool());
        PARQUET_THROW_NOT_OK(reader_result.status());
        std::unique_ptr<parquet::arrow::FileReader> reader = std::move(reader_result).ValueOrDie();

        std::shared_ptr<arrow::Table> table;
        PARQUET_THROW_NOT_OK(reader->ReadTable(&table));
        auto schema   = table->schema();
        nShardSamples = table->num_rows();
        nCol          = table->num_columns();
        assert(nCol == 3);
        string header = "", qid = "question_", sY;
        for (int i = 0; i < nCol; i++) {
            arrHeader.push_back(schema->field(i)->name());
            header += " " + arrHeader[arrHeader.size() - 1];
        }
        _INFO("[Dataset] %d samps, %d header=[%s], @\"%s\"\n", nShardSamples, nCol, header.c_str(), path.c_str());
        int col_index = schema->GetFieldIndex("question");
        if (col_index != 0) {
            _ERROR("Column %s not found @\"%s\"\n", "question", path.c_str());
            return false;
        }
        nShardToks = 0;
        if (BIT_TEST(flag, ONLY_COUNT_TOKENS)) {
            return nShardSamples;
        }
        auto arrQ = COLUMN2STR(table, 0), arrA = COLUMN2STR(table, 1), arrS = COLUMN2STR(table, 2);
        double t0 = GST_ms();
        for (int64_t i = 0; i < arrQ->length(); i++) {
            MAP_S2S q_kv;
            q_kv["src"]          = "boolq";
            q_kv["type"]         = "noul";
            q_kv["instructions"] = arrQ->GetString(i);
            q_kv["label"] = sY = arrA->GetString(i);
            if (q_kv["label"] == "true")
                nPosi++;
            else {
                assert(q_kv["label"] == "false");
                nNega++;
            }
            std::shared_ptr<SAMP_JEV> hSamp = std::make_shared<SAMP_JEV>(arrS->GetString(i), std::to_string(i), q_kv);
            shard_samps.push_back(hSamp);
            if (N_mostSamp > 0 && shard_samps.size() >= N_mostSamp)
                break;
            // nShardToks += cur.size();  // most token
            // tokens.insert(tokens.end(), cur.begin(), cur.end());

            if ((i + 1) % 10000 == 0) {
                double t = (GST_ms() - t0) / 1000.0, tps = nShardToks / t / 1000.0f;
                double eta = t * nShardSamples / (i + 1) - t;
                _INFO("\r[Tokenset_BoolQ] %-8dnPosi/Nega=%d(%d) eta=%8.3g(s) | %.3gK token/s ...", i, nPosi, nNega, eta, tps);
                // break;
            }
        }
        _INFO("\r[Tokenset_BoolQ] nSamp=%ld nPosi=%d Nega=%d T=%.3gs ... OK\n", shard_samps.size(), nPosi, nNega, (GST_ms() - t0) / 1000.0);
        nShardSamples = shard_samps.size();
#endif
    } catch (...) {
        _WARN("\r[Tokenset_arrow] failed @\"%s\"!", path.c_str());
        K_EXIT_NOW(KOIFISH_LOAD_ARROW_ERROR);
        return false;
    }
    return true;
}

bool Tokenset_KCODER::LoadArrow(const std::filesystem::path& path, int flag) {
    try {
#ifdef _USE_ARROW_
        std::shared_ptr<arrow::io::ReadableFile> infile;
        PARQUET_ASSIGN_OR_THROW(infile, arrow::io::ReadableFile::Open(path.c_str()));
        auto reader_result = parquet::arrow::OpenFile(infile, arrow::default_memory_pool());
        PARQUET_THROW_NOT_OK(reader_result.status());
        std::unique_ptr<parquet::arrow::FileReader> reader = std::move(reader_result).ValueOrDie();

        std::shared_ptr<arrow::Table> table;
        PARQUET_THROW_NOT_OK(reader->ReadTable(&table));
        auto schema   = table->schema();
        nShardSamples = table->num_rows();
        nCol          = table->num_columns();
        string header = "";
        for (int i = 0; i < nCol; i++) {
            header += " " + schema->field(i)->name();
        }
        _INFO("[Dataset] %d samps, %d header=[%s], @\"%s\"\n", nShardSamples, nCol, header.c_str(), path.c_str());

        int col_index = schema->GetFieldIndex("text");
        if (col_index == -1) {
            std::cerr << "Column A not found\n";
            return false;
        }
        auto chunk   = table->column(col_index)->chunk(0);
        auto type_id = schema->field(col_index)->type()->id();
        assert(type_id == arrow::Type::STRING);

        nShardToks = 0;
        auto arr   = std::static_pointer_cast<arrow::StringArray>(chunk);
        arrText.clear();
        double t0 = GST_ms();
        for (int64_t i = 0; i < arr->length(); i++) {
            std::string s = arr->GetString(i);
            TOKENS cur;
            try {
                cur = hDict->Encode(s);
            } catch (...) {
                continue;
            }
            if (cur.size() <= 0 || cur.size() > 100000)
                continue;
            shard_samps.push_back(std::make_shared<SAMP>(nShardToks, cur.size()));
            nShardToks += cur.size();  // most token
            tokens.insert(tokens.end(), cur.begin(), cur.end());

            if ((i + 1) % 10000 == 0) {
                double t = (GST_ms() - t0) / 1000.0, tps = nShardToks / t / 1000.0f;
                double eta = t * nShardSamples / (i + 1) - t;
                _INFO("\r[Tokenset] %-8dnToken=%-d eta=%8.3g(s) | %.3gK token/s ...", i, nShardToks, eta, tps);
                // break;
            }
        }
#endif
    } catch (...) {
        _WARN("\r[Tokenset_arrow] failed @\"%s\"!", path.c_str());
        K_EXIT_NOW(KOIFISH_LOAD_ARROW_ERROR);
        return false;
    }
    return true;
}
bool Tokenset_PARQUET::GetShardInfo(int id, int flag) {
    std::filesystem::path path = shard_paths[id];
    if (!std::filesystem::exists(path)) {
        K_EXIT(KOIFISH_LOAD_SHARD_NULL);
    }
    try {
        assert(hDict != nullptr);
        pathToken = path.replace_extension(".tokens");
        path      = shard_paths[id];
        if (isCache && std::filesystem::exists(pathToken)) {
            FSerial S(pathToken.c_str(), false, 0x0);
            CHECK_(S.Serial(tokens, false, flag));
            nShardToks = tokens.size();
            auto bRet  = S.Serial_hVector<SAMP, SAMP>(shard_samps, false, flag);
            CHECK_(bRet);
            nShardSamples = shard_samps.size();
            // assert(shard_samps.size() == nShardSamples);
            _INFO("[Dataset] %d samps, tokens=%d @\"%s\"\n", nShardSamples, nShardToks, pathToken.c_str());
        } else {
            LoadArrow(path, flag);
            if (isCache) {
                FSerial S(pathToken.c_str(), true, 0x0);
                CHECK_(S.Serial(tokens, true, flag));
                auto bRet = S.Serial_hVector<SAMP, SAMP>(shard_samps, true, flag);
                CHECK_(bRet);
            }
        }

        assert(nShardSamples > 0);
        return nShardSamples > 0;
    } catch (...) {
        _WARN("\r[Tokenset_PARQUET] failed @\"%s\"!", shard_paths[id].c_str());
        return false;
    }
}

bool Tokenset_PARQUET::Shard2Sample(int id, int flag) {
    try {
        int n_ctx   = hDict->config.n_ctx(), len;
        size_t step = 1, nSamp = shard_samps.size();
        float rSample = hDict->config.common.rSubSample;
        if (rSample > 0 && rSample < 1)
            step /= rSample;
        for (size_t i = 0; i < nSamp; i += step) {
            int sample_begin;
            // shard_samps.push_back(new SAMP(sample_begin, len));
        }
        size_t n0 = shard_samps.size();
        if (n0 == 0) {
            assert(0);
        } else {
            if (DEBUG.dump_ShardInfo > 0)
                _INFO("\n[shard \"%s\"]: %ld(samps) nBach=%d\n", name.c_str(), shard_samps.size(), nBatch());
        }
        return true;
    } catch (...) {
        return false;
    }
}

Tokenset_TEXT::Tokenset_TEXT(const JSON& jit, hTokenizer hDict, int flag) : GlobTokenset(jit, hDict, flag) {
    fType_      = CORAL_TEXT;
    hPickRander = std::make_shared<GRanderTorch>(20260907);  //  20260907 - 独与天地往来 而不敖倪于万物
}

std::string Tokenset_TEXT::Dump(int typ, int flag) {
    char info[KOIFISH_MOST_LOG];
    auto sType = std::string(magic_enum::enum_name(fType_));
    sprintf(info, "%s %s nV=%d", name.c_str(), sType.c_str(), hDict->nVocab());
    return info;
}

size_t Tokenset_TEXT::nMostToken(int flag) {
    int seq_len = hFish->config.n_ctx();
    size_t n    = shard_samps.size() * seq_len;
    return n;
}
bool Tokenset_TEXT::GetShardInfo(int id, int flag) {
    std::filesystem::path path = shard_paths[id];
    if (!std::filesystem::exists(path)) {
        K_EXIT(KOIFISH_LOAD_SHARD_NULL);
    }
    assert(hDict != nullptr);
    int seq_len = hFish->config.n_ctx();
    pathToken   = path;
    pathToken.replace_extension(".tokens");
    if (isCache && std::filesystem::exists(pathToken)) {
        FSerial S(pathToken.c_str(), false, 0x0);
        CHECK_(S.Serial(tokens, false, flag));
        nShardToks = tokens.size();
    } else {
        nShardToks        = 0;
        std::string sText = FILE2STR(path.c_str(), 10000000);
        TOKENS cur;
        try {
            cur = hDict->Encode(sText);
        } catch (...) {
            _ERROR("");
            return false;
        }
        if (cur.size() <= 0)
            return false;
        nShardToks += cur.size();  // most token
        tokens.insert(tokens.end(), cur.begin(), cur.end());
        if (isCache) {
            FSerial S(pathToken.c_str(), true, 0x0);
            CHECK_(S.Serial(tokens, true, flag));
        }
    }
    assert(nShardToks >= seq_len * 2);
    if (hDict->isDialect) {
        hDict->UpdateUniqueTokens(tokens);
    }

    shard_samps.clear();
    if (0) {
        int nPick  = (nShardToks - seq_len) / seq_len;
        auto picks = hPickRander->kSampleInN(nPick, nShardToks - seq_len, true);
        for (auto pos : picks) shard_samps.push_back(std::make_shared<SAMP>(pos, seq_len));
    } else {
        for (int i = 0; i <= nShardToks - seq_len; i++) {
            shard_samps.push_back(std::make_shared<SAMP>(i, seq_len));
        }
    }

    nShardSamples = shard_samps.size();
    return nShardSamples > 0;
}

bool Tokenset_TEXT::Shard2Sample(int id, int flag) {
    try {
        int n_ctx   = hDict->config.n_ctx(), len;
        size_t step = 1, nSamp = shard_samps.size();
        float rSample = hDict->config.common.rSubSample;
        if (rSample > 0 && rSample < 1)
            step /= rSample;
        for (size_t i = 0; i < nSamp; i += step) {
            int sample_begin;
            // shard_samps.push_back(new SAMP(sample_begin, len));
        }
        size_t n0 = shard_samps.size();
        if (n0 == 0) {
            assert(0);
        } else {
            if (DEBUG.dump_ShardInfo > 0)
                _INFO("\n[shard \"%s\"]: %ld(samps) nBach=%d\n", name.c_str(), shard_samps.size(), nBatch());
        }
        return true;
    } catch (...) {
        return false;
    }
}

GlobTokenset::GlobTokenset(const JSON& jit, hTokenizer hDict, int flag) : TokenCoral(hDict) {
    header_bytes = K_SHARD_HEADER_SIZE * sizeof(int);

    // auto k       = jit.key();
    // auto v       = jit.value();
    auto v       = jit;
    glob_pattern = jKV(v, {"glob"}, glob_pattern);  // v["glob"];
    name         = jKV(v, {"name"}, name);
    eval_every   = jKV(v, {"eval-every"}, eval_every);
    // rSampling    = 0.01;
    rSampling = jKV(v, {"samp"}, rSampling);
    if (v.find("most") == v.end())
        nMostShard = 100000;
    else
        nMostShard = jKV(v, {"most"}, nMostShard);
    if (nMostShard == 0)  // in some case, create a blank dataset
        return;
}

bool GlobTokenset::Init(Fish* fish_, int flag) {
    hFish = fish_;

    glob_t glob_result;
    int glob_status = glob(glob_pattern.c_str(), 0, NULL, &glob_result);
    if (glob_status != 0) {
        _ERROR("%s Error: glob failed to find \"%s\"\n", __func__, glob_pattern.c_str());
        K_EXIT(KOIFISH_LOAD_TOKENSET_GLOB);
    }
    if (glob_result.gl_pathc == 0) {
        _ERROR("%s No files found matching the pattern: %s\n", __func__, glob_pattern.c_str());
        K_EXIT(KOIFISH_LOAD_TOKENSET_GLOB);
    }
    int nFile = 0;
    nMostTok  = 0;
    for (int id = 0; id < glob_result.gl_pathc; id++) {
        string sPath = glob_result.gl_pathv[id];
        shard_paths.push_back(sPath);
        int64_t shard_ntok = OnShardFile(id, false, ONLY_COUNT_TOKENS);
        nFile++;
        // assert(shard_ntok >= (int64_t) (num_processes * B * T + 1));
        nMostTok += nMostToken();  //  shard_ntok;
        if (nMostShard > 0 && shard_paths.size() == nMostShard)
            break;
    }

    double nG = nMostTok / 1.0e9;
    if (nMostTok == 0) {
        if (nShardSamples == 0)
            assert(0 && "GlobTokenset::Failed to load tokens");
        else {
            _INFO("[Dataset] %s find %ldsamps @\"%s\"(%d files)\n", name.c_str(), nShardSamples, glob_pattern.c_str(), nFile);
        }
    } else
        _INFO("[Dataset] %s find %.8gG tokens @\"%s\"(%d files)\n", name.c_str(), nG, glob_pattern.c_str(), nFile);
    return true;
}

size_t TokenCoral::nBatch(int flag) {
    size_t nSample  = shard_samps.size();  //  shard_samps init @Shard2Sample
    size_t nBatches = nSample / hDict->config.n_batch();
    nBatches        = nSample == 0 ? 0 : max(nBatches, (size_t)1);
    return nBatches;
}

bool GlobTokenset::LoadNextShard(SampNanny* hLoader, int flag) {
    if (shard_index > 0)
        _INFO("-------- End of shard_%d@\"%s\"-------- \n", shard_index, shard_paths[shard_index - 1].c_str());
    if (shard_index == shard_paths.size()) {
        hLoader->NextEpoch();
        shard_index = 0;
        // shard_samps.clear();        nShardSamples = 0;
    }

    if (!hLoader->isLastShard) {
        size_t iRet = OnShardFile(shard_index++, true, PREPARE4COLLATE);
        if (iRet == size_t(-1))
            return false;
    }

    return true;
}

bool GlobTokenset::fp2Tokens(int flag) {
    try {
        int nT = (szFile - header_bytes) / bpToken;
        assert(nT == nShardToks);
        assert(fpShard != nullptr);
        // tokens.resize(nT);
        fseekCheck(fpShard, (long)header_bytes, SEEK_SET);
        hBITARR tmp = new BIT_8[nT * bpToken];  // TOKEN may 8/16/32 bit
        if (fread(tmp, bpToken, nT, fpShard) != nT) {
            _ERROR("file size is not as expected\n");
            return 0x0;
        }
        switch (bpToken) {
            case 2: {
                uint16_t* tmp16 = (uint16_t*)tmp;
                tokens.assign(tmp16, tmp16 + nT);
            } break;
            case 4: {
                int32_t* tmp32 = (int32_t*)tmp;
                tokens.assign(tmp32, tmp32 + nT);
            } break;
            default:
                assert(0);
                break;
        }
        delete[] tmp;
        return true;
    } catch (...) {
        return false;
    }
}
// shard type != token type
bool GlobTokenset::Shard2Sample(int id, int flag) {
    try {
        fp2Tokens(flag);

        // InitSamps
        shard_samps.clear();
        int n_ctx     = hDict->config.n_ctx(), len;
        size_t nToken = tokens.size(), nFirst = std::min((size_t)n_ctx, nToken), step = 1, n0 = shard_samps.size();
        // samples_size.push_back(nFirst);
        size_t end = (nToken >= n_ctx) ? (nToken - n_ctx) : 0;
        // if (end > 10 * 1024 * 1024) {
        step = n_ctx;
        // }
        float rSample = hDict->config.common.rSubSample;
        if (rSample > 0 && rSample < 1)
            step /= rSample;
        for (size_t sample_begin = 0; sample_begin < end; sample_begin += step) {
            len = std::min(n_ctx, (int)(end - sample_begin));
            if (len != n_ctx)  // to simplifi collate function
                continue;
            shard_samps.push_back(std::make_shared<SAMP>(sample_begin, len));
        }
        n0 = shard_samps.size();
        if (n0 == 0) {
            assert(0);
        } else {
            // _INFO("\n[shard \"%s\"]: %ld(tokens)=>%ld(samps) nBach=%d step=[%ld:%ld:%ld]\n", name.c_str(), nToken, shard_samps.size(), nBatch(), 0, end,
            // step);
        }
        return true;
    } catch (...) {
        return false;
    }
}

size_t GlobTokenset::OnShardFile(int id0, bool load, int flag) {
    int id = id0, num_processes = 1, process_rank = 0;
    int B = hDict->config.n_batch(), T = hDict->config.n_ctx();
    // local_batch_offset = process_rank * B * T;
    total_batch_size = num_processes * (B * T);

    id = id0 % shard_paths.size();
    if (isShuffle) {
    }
    if (id >= shard_paths.size()) {
        return -1;
    }
    size_t expected_file_size = 0x0;
    if (!VERIFY_DIR_EXIST(shard_paths[id])) {
        K_EXIT(KOIFISH_LOAD_SHARD_NULL);
    }
    const char* filename = shard_paths[id].c_str();
    if (GetShardInfo(id, flag)) {
    } else {  //  get meta(nShardToks) from head
        assert(fpShard == NULL);
        fpShard = fopen(filename, "rb");
        if (fpShard == NULL) {
            K_EXIT(KOIFISH_LOAD_SHARD_NULL);
        }
        // validate the header
        uint32_t header[K_SHARD_HEADER_SIZE];
        freadCheck(header, sizeof(int), K_SHARD_HEADER_SIZE, fpShard);
        if (header[1] != 1) {
            _ERROR("Bad version<%d> of data file@\"%s\"\n", header[1], filename);
            K_EXIT(KOIFISH_LOAD_TOKENFILE_HEADER);
        }
        fType_ = CORAL_BIN;
        fseekCheck(fpShard, 0, SEEK_END);  // seek to end of file
        szFile     = ftell(fpShard);       // read the offset, i.e. file size
        nShardToks = 0;
        bpToken    = -1;
        switch (header[0]) {  //
            case 20240522:    //  hellaswag dataset
                tpSample_ = HellaSwag;
                bpToken   = 2;
                // int nMostCompletion =4,can_fit_examples = (int) (B / nMostCompletion);
                longest_example_bytes = header[3];
                nShardSamples         = header[2];
                nShardToks            = B * T;
                // label = (int*)mallocCheck(can_fit_examples * sizeof(int));
                break;
            case 20240520:  //
            case 20250520:  // qwen2.5:
                nShardToks = header[2];
                assert(nShardToks > 0);
                bpToken            = header[0] == 20240520 ? 2 : header[3];
                expected_file_size = K_SHARD_HEADER_SIZE * sizeof(int) + nShardToks * bpToken;
                if (szFile != expected_file_size) {
                    _ERROR("file size(%ld) is not as expected(%ld) @%s\n", expected_file_size, szFile, filename);
                    K_EXIT(EXIT_FAILURE);
                }
                // -1  due to us taking B*T+1 tokens but moving by B*T tokens
                nShardSamples = (nShardToks - 1) / total_batch_size;
                break;
            case 20251218:  // qwen3:
                nShardToks = header[2];
                assert(nShardToks > 0);
                bpToken            = /*header[0] == 20251218 ? 2 :*/ header[3];
                expected_file_size = K_SHARD_HEADER_SIZE * sizeof(int) + nShardToks * bpToken;
                if (szFile != expected_file_size) {
                    _ERROR("file size(%ld) is not as expected(%ld) @%s\n", expected_file_size, szFile, filename);
                    K_EXIT(EXIT_FAILURE);
                }
                // -1  due to us taking B*T+1 tokens but moving by B*T tokens
                nShardSamples = (nShardToks - 1) / total_batch_size;
                break;
            default:
                _ERROR("Bad magic<%d> in the data file @\"%s\"\n", header[0], filename);
                K_EXIT(KOIFISH_LOAD_TOKENFILE_HEADER);
                break;
        }
    }
    if (load) {
        if (Shard2Sample(0x0)) {
            if (DEBUG.dump_ShardInfo > 0)
                _INFO("[shard \"%s\"_%d]@\"%s\": tokens=%.3g(M) nShardSamples=%ld(%ld) \n", name.c_str(), id + 1, filename, nShardToks / 1.0e6, nShardSamples,
                      shard_samps.size());
        } else {
            _WARN("[shard \"%s\"_%d]@\"%s\": tokens=%.3g(M) nShardSamples=%ld(%ld) \n", name.c_str(), id + 1, filename, nShardToks / 1.0e6, nShardSamples,
                  shard_samps.size());
        }
    }
    if (tpSample_ == RANDOM_GENERATE) {
    }

    if (load) {
    }
    if (fpShard != NULL) {
        fcloseCheck(fpShard);
        fpShard = NULL;
    }
    return nShardToks;
}

TokenCoral::TokenCoral(hTokenizer hD) : hDict(hD) {
    assert(hDict->isValid(true));
    nVocab = hDict->nVocab(-1);
    assert(nVocab > 0);
}
TokenCoral::~TokenCoral() {
    // for (auto hSamp : shard_samps) delete hSamp;
    shard_samps.clear();
}

TOKEN_ID TokenCoral::At(size_t pos) {
    assert(pos < tokens.size());
    int32_t token = CLAMP(tokens[pos], 0, (nVocab - 1));
    return token;
}

bool TokenCoral::getTokens(size_t start, size_t len, std::vector<TOKEN_ID>& tokens, SAMP::S2TOKEN s2token, int flag)   const   {
    NOT_IMPLEMENTED;
    return false;
}

bool TokenCoral::Serialize(const fPath& path, bool isSave, int flag) {
    try {
        FSerial S(path, isSave, flag);
        if (!S.isValid())
            return false;

        _INFO("%s %s@%s...", __func__, isSave ? "save@" : "load@", path.c_str());
        CHECK_(S.Serial(nVocab, isSave, flag));
        CHECK_(S.Serial(nUnique, isSave, flag));
        CHECK_(S.Serial(fsize, isSave, flag));
        CHECK_(S.Serial(nDialect, isSave, flag));
        CHECK_(S.Serial(tokens, isSave, flag));
        if (nDialect > 0) {
            // CHECK_(S.Serial(dialect, isSave, flag));
            // CHECK_(S.Serial(mapT2T, isSave, flag));
        }
        if (isSave) {
        } else {
            if (tokens.size() == 0)
                return false;
            for (auto token : tokens) {
                if (token < 0 || token >= nVocab) {
                    return false;
                }
            }
        }

        return true;
    } catch (...) {
        return false;
    }
}

bool Tokenset_Minimind::Serialize(const fPath& path, bool isSave, int flag) {
    try {
        FSerial S(path, isSave, flag);
        if (!S.isValid())
            return false;

        _INFO("%s %s@%s...", __func__, isSave ? "save@" : "load@", path.c_str());
        CHECK_(S.Serial(nVocab, isSave, flag));
        CHECK_(S.Serial(nUnique, isSave, flag));
        CHECK_(S.Serial(fsize, isSave, flag));
        CHECK_(S.Serial(nDialect, isSave, flag));
        CHECK_(S.Serial(item_offsets_, isSave, flag));
        // CHECK_(S.Serial(tokens, isSave, flag));
        if (nDialect > 0) {
            // CHECK_(S.Serial(dialect, isSave, flag));
            // CHECK_(S.Serial(mapT2T, isSave, flag));
        }
        if (isSave) {
        } else {
            if (item_offsets_.size() == 0)
                return false;
            for (auto offset : item_offsets_) {
                if (offset < 0) {
                    return false;
                }
            }
        }

        return true;
    } catch (...) {
        return false;
    }
}
/*
double Tokenset_HellaSwag::LossOnResult(hSampNanny hLoader, Head4Token* cls, int flag) {
    assert(cls != nullptr);
    double mean_loss = 0, a = 0, a_0 = DBL_MAX;
    // auto sp = hLoader->hostBatch->shape;
    // auto config = hFish->config;
    int nB = hLoader->B, nT = hLoader->T;  //,nB=sp[1],nT=sp[0]

    int *mask = nullptr, n = 0, nzLoss = cls->nzLoss, i = 0, t, b = 0, q, no = -1, nOK = 0, nQ = 0, s = 0;
    assert(nB % nMostCompletion == 0);

    float* loss = cls->hostLoss;
    TOKEN_ID token;
    quesInBatch.clear();
    while (s < hLoader->cur_samps.size()) {
        auto samp          = hLoader->cur_samps[s];
        hQuestion question = (hQuestion)(samp->target);
        quesInBatch.push_back(question);
        for (b = question->b0; b < question->b1; b++, s++) {
            samp = hLoader->cur_samps[s];
            assert(samp->target == question);
        }

        for (a_0 = DBL_MAX, no = -1, b = question->b0; b < question->b1; b++) {
            for (a = 0, n = 0, t = 0; t < nT; t++, i++) {
                if (!hLoader->isHostMask(i)) {
                    continue;
                }
                a += loss[i];
                n++;
            }
            assert(n > 0);
            a /= n;
            if (a < a_0) {
                a_0 = a;
                no  = b - question->b0;
            }
        }
        if (no == question->label) {
            nOK++;
        }
        nQ++;
    }
    assert(s == hLoader->cur_samps.size());
    assert(nQ == nB / nMostCompletion);
    mean_loss = nOK * 1.0 / nQ;
    return mean_loss;
}*/

bool Tokenset_HellaSwag::Shard2Sample(int id, int flag) {
    try {
        size_t B = hDict->config.n_batch(), T = hDict->config.n_ctx();
        int batch_dim_offset, nComplete       = 0;
        int can_fit_examples = (int)(B / nMostCompletion), examples_per_process = nShardSamples, end_example_index = examples_per_process,
            start_example_index = 0;
        uint16_t* buffer16      = new uint16_t[longest_example_bytes];
        assert(can_fit_examples > 0);
        tokens.resize(nShardSamples * nMostCompletion * T);
        tokens_mask.resize(tokens.size());
        int num_batches = CEIL_DIV(examples_per_process, can_fit_examples), id;
        // now seek through the file to the start of that example
        // utilize <EXAMPLE_BYTES> for efficiency
        size_t header_bytes = K_SHARD_HEADER_SIZE * sizeof(int), sz = header_bytes;
        uint16_t example_header[3];  //<START_EXAMPLE>, <EXAMPLE_BYTES>, <EXAMPLE_INDEX>
        fseekCheck(fpShard, (int)header_bytes, SEEK_SET);
        for (id = start_example_index; id < end_example_index; id++) {
            batch_dim_offset = id * nMostCompletion;
            freadCheck(&example_header[0], sizeof(uint16_t), 3, fpShard);
            assert(example_header[0] == 65535);
            assert(example_header[2] == id);
            sz += example_header[1];
            // skip to the next example, keeping in mind that we already read the header
            size_t remaining_bytes = example_header[1] - sizeof(uint16_t) * 3;
            assert(remaining_bytes > 0);
            // fseekCheck(fpShard, (int) remaining_bytes, SEEK_CUR);
            freadCheck(buffer16, sizeof(char), remaining_bytes, fpShard);

            int l = (int)buffer16[0], nComplete = (int)buffer16[1], context_length = (int)buffer16[2];
            assert(l >= 0 && l < nMostCompletion);  // we expect the label to be in [0, 4) for right now
            // samp->label = l;
            hQuestion question = new QUESTION(l, batch_dim_offset, batch_dim_offset + nComplete);
            assert(nComplete == nMostCompletion);  // we expect 4 completions for now
            // assert(batch_dim_offset + c <= B); // we expect to fit in the batch
            assert(context_length > 0 && context_length < T);            // context is non-empty and up to T
            uint16_t* context_tokens_start = (uint16_t*)(buffer16 + 3);  // where the tokens start
            for (int b = 0; b < nComplete; b++) {
                for (int i = 0; i < context_length; i++) {
                    int boff             = batch_dim_offset + b;
                    int tok_cur          = (int)context_tokens_start[i];
                    tokens[boff * T + i] = tok_cur;
                }
            }
            // process the completions, insert them in their row, right after the (shared) context
            uint16_t* completions_iter = buffer16 + 3 + context_length;
            for (int c = 0; c < nComplete; c++) {
                int coff                          = batch_dim_offset + c;
                int completion_length             = (int)completions_iter[0];
                uint16_t* completion_tokens_start = completions_iter + 1;
                assert(completion_length > 0 && context_length + completion_length < T);  // things fit?
                for (int i = 0; i < completion_length; i++) {
                    int tok_cur                           = (int)completion_tokens_start[i];
                    tokens[coff * T + context_length + i] = tok_cur;  // at inputs, the completions simply follow the context
                    // at targets things start to get tricky
                    // we expect the last context token to predict the first completion token
                    // and then onwards from there.
                    // targets[coff * T + context_length + i - 1] = tok_cur;
                    // and at these positions, we want to set mask=1, because these are the
                    // positions where we want to average the loss, in each row, to determine
                    // its overall probability of following the context.
                    tokens_mask[coff * T + context_length + i - 1] = 1;
                }
                completions_iter += 1 + completion_length;  // move to the next completion
                hSAMP samp   = std::make_shared<SAMP>(coff * T, T);
                samp->target = (void*)question;
                shard_samps.push_back(samp);
            }
            questions.push_back(question);
        }
        assert(sz == szFile);
        delete[] buffer16;
        return true;
    } catch (...) {
        return false;
    }
}

double SampNanny::LossOnResult(Fish* hFish, int flag) {
    Head4Token* cls = hFish->GetNeuron<Head4Token>("Head4Token", 0);
    assert(cls != nullptr);
    double mean_loss = 0, sum = 0, ss = 0, ppl = 0, sigma = 0, logprob = 0;
    int *mask = hBatch->mask32, n = 0, nMostLoss = cls->nzLoss;
    int nVocab = cls->nCls, ldP = cls->padded_nCls;
    float* loss      = cls->hostLoss;
    TOKEN_ID* labels = TO<TOKEN_ID>(hBatch->hostLabel);  // hBatch->hostToken
    float* logits    = nullptr;

    // cur_samps[0]->Dump(hBatch->hFish, hDict, GetTokens(), 0x0, "Detail check");

    for (int i = 0; i < nMostLoss; i++) {
        if (BIT_TEST(mask[i], MASK_FLAG::F_IGNORE_LOSS)) {
            if (loss[i] != 0.0) {
                _ERROR("SampNanny::LossOnResult loss[i]=%g", loss[i]);
                if (!hFish->config.ckp_out.empty())  // ckp_err
                    hFish->SaveTrain(hFish->config.ckp_out[0], false);
                assert(0);
            }
            continue;
        }
        if (!isValidF(loss[i])) {
            if (DEBUG.dump_LossDetail)
                hBatch->DumpX(labels, cls->hostLoss);
            // TOKENS tokens(hBatch->host_toks, hBatch->host_toks + nzLoss);
            // DumpTokens(hDict, tokens, -1);
            hSAMP samp = hBatch->curSamps[i / ldP];
            samp->Dump(hCoral, GetTokens(), 0x0, "Invalid LossOnResult");
            TOKEN_ID spot = hBatch->host_toks[i];
            _ERROR("spot=%s(%d) loss=%g(%d)", hDict->Decode({spot}).c_str(), spot, loss[i], i);
            K_EXIT_NOW(KOIFISH_INVALID_LOSS);
        }

        mean_loss += loss[i];
        n++;

        /*if (0) {  //  Debug_PPL   t=921 -10.825027195036846   [1.30967237e-09,...,2.09547579e-09]
            if (logits == nullptr)
                logits = cls->fLogits();
            logprob = log(P_softmax(tokens[i], logits + ldP * i, nVocab));
            assert(fabs(logprob + loss[i]) < 1.0e-5 * fabs(logprob));
        } else*/
        {
            logprob = -loss[i];
        }
        sum += logprob;
        ss += logprob * logprob;
        ppl   = exp(-sum / n);
        sigma = ppl * sqrt((ss - sum * sum / n) / n / n);
    }
    assert(n > 0);
    mean_loss /= n;
    // UpdateII(mean_loss, 0x0);
    ppl = exp(mean_loss);
    iiLoss.Add(mean_loss);
    iiPPL.Add(ppl);

    iiLoss.Stat();
    iiPPL.Stat();

    return mean_loss;
}

Tokenset_JSONL::Tokenset_JSONL(const JSON& jit, hTokenizer hDict, const string& format_, int flag) : GlobTokenset(jit, hDict, flag) {
    name   = "Chat_JSONL";
    format = format_;
    // rStepOfEval = 0.0;  //  no sample on evaluate
    // auto k          = jit.key();
    // auto v          = jit.value();
    auto v          = jit;
    enable_thinking = hDict->config.chat_sampler->enable_thinking;
    assert(!enable_thinking && "Koifish don't support enable_thinking mode now!");
    // rSampling = jKV(v, {"samp"}, rSampling);
    std::vector<string> features;
    features = jKV_arr(v, {"x"}, features);
    if (G_Has_("multi_turn", features, false)) {
        multi_turn = true;
    }
    assert(rSampling == 1);
    assert(!glob_pattern.empty());
}

/**
 * Hack - Reuse rarely-used Qwen special tokens - (state, q, opt, /opt, decide)
 *  "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>"    These tokens are used for code completion in Qwen2.5-Coder models. The model is trained to predict
 * missing code between a prefix and suffix.
 * "<|box_start|>", "<|box_end|>", These tokens are part of Qwen's vision-language architecture for object detection and spatial reasoning. They mark the
 * boundaries of a "bounding box" around objects in an image
 */
TOKENS Tokenset_JEV::specials;
int InitSpecialTokensOfDecision(hTokenizer hDict, int flag) {
    if (Tokenset_JEV::specials.empty()) {
        std::vector<string> _JEV_SPECIAL = {"<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"};
        for (auto s : _JEV_SPECIAL) {
            TOKENS ids = hDict->Encode(s);
            assert(ids.size() == 1);
            Tokenset_JEV::specials.push_back(ids[0]);
        }
        assert(Tokenset_JEV::specials.size() == 5);
    }
    return Tokenset_JEV::specials.size();
}

Tokenset_JEV::Tokenset_JEV(const JSON& jit, hTokenizer hDict, const string& format_, int flag) : Tokenset_JSONL(jit, hDict, format_, flag) {
    name = "Decision_JEV";
    InitSpecialTokensOfDecision(hDict);
}

std::string Tokenset_JEV::Dump(int typ, int flag) {
    char info[KOIFISH_MOST_LOG];
    auto sType = std::string(magic_enum::enum_name(fType_));
    sprintf(info, "%s %s nV=%d", name.c_str(), sType.c_str(), hDict->nVocab());
    return info;
}

//  ChatML​ is a tokenization-friendly text formatthat encodes chat messages into a single string
std::string Tokenset_JSONL::toChatML(const JSON& jMsg, int flag) {
    assert(jMsg.find("messages") != jMsg.end());
    /*{"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"},
    {"role": "assistant", "content": "The capital of France is Paris."}*/
    //' <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of
    // France?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe capital of France is Paris.<|im_end|>\n'
    //    <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of
    //    France?<|im_end|>\n<|im_start|>assistant\n\n\nThe capital of France is Paris.<|im_end|>\n"
    std::vector<ChatML_samp> lines;
    for (auto& msg : jChilds(jMsg, {"messages"})) {  // jMsg["messages"]
        std::string role, content;                   // role    = msg["role"],content = msg["content"];
        role    = jKV(msg, {"role"}, role);
        content = jKV(msg, {"content"}, content);
        lines.push_back(ChatML_samp(role, content));
    }
    assert(hDict != nullptr);

    std::string result = hDict->config.chat_sampler->toChatML(lines);

    return result;
}

void HST2JSON(const std::string& path, K_SafeTensors* hKST, int flag = 0x0);

/*
    GetShardInfo_ would be called many times, for jsonl, only load json & get meta-info(then to sample) once
    too slow!
 */
bool Tokenset_JSONL::GetShardInfo_txt(int id, int flag) {
    std::string sPath;
    if (!messages.empty())
        return true;

    try {
        sPath = shard_paths[id];
        if (!VERIFY_DIR_EXIST(sPath)) {
            K_EXIT(KOIFISH_LOAD_SHARD_NULL);
        }
        int max_length = hDict->config.n_ctx(), nPad = 0, nDrop = 0;
        double tX, tSum, t0                                     = GST_us();
        JSON jData;
        std::ifstream file(sPath);
        file >> jData;
        size_t nMsg = jData.size();

        for (auto& item : jChilds(jData)) {  // jData
            // _INFO("%s", item.dump().c_str());
            string msg;
            if (G_Aa(format, "OAI_message")) {
                assert(item.find("messages") != item.end());
                msg = toChatML(item);
            } else {
                // _INFO("%s\n", item.dump().c_str());
                assert(item.find("text") != item.end());
                msg = jKV(item, {"text"}, msg, false);  // item["text"];
            }
            double t1   = GST_us();
            TOKENS curT = hDict->Encode(msg);
            tX += GST_us() - t1;
            if (curT.size() >= max_length) {  //  high-quality, clean data is far more valuable than noisy, truncated data.)
                nDrop++;
                continue;
            }
            nPad = max_length - curT.size();
            for (int i = curT.size(); i < max_length; i++) {
                curT.push_back(hDict->S._pad);
            }
            messages.push_back(msg);
            size_t begin = tokens.size();
            tokens.insert(tokens.end(), curT.begin(), curT.end());
            shard_samps.push_back(std::make_shared<SAMP>(begin, curT.size(), nPad));
            if (messages.size() <= 2) {
                string msg_1 = hDict->Decode(curT);
                assert(msg_1.find(msg) == 0);
                DumpTokens(hDict, curT, -1);
            }
            if (messages.size() % 20 == 0) {
                tSum = (GST_us() - t0) / 1.0e6;
                _INFO("\r%ld(%ld)\tavg=%.5gs\tT=%.5g(%.5g) ...", messages.size(), tokens.size(), tSum / tokens.size(), tSum, tX / 1.0e6);
            }
        }
        if (nPad == 0 && tokens.size() >= max_length) {  // last-sample: training need extra 1 token as target
            shard_samps.pop_back();
            tokens.resize(tokens.size() - max_length);
        } else {
        }
        nShardSamples = shard_samps.size();
        nShardToks    = tokens.size();
        assert(nShardToks > 0);
        // messages=>tokens

    } /*catch (JSON::parse_error& e) {
        _ERROR("\r\n>>>>>> Tokenset_JSONL::OnShardFile @ %s!!! ERR=%s", sPath.c_str(), e.what());
        return false;
    }*/
    catch (...) {
        return false;
    }
    return nShardSamples > 0;
}

bool Tokenset_JSONL::GetShardInfo(int id, int flag) {
    std::filesystem::path path = shard_paths[id];
    if (!std::filesystem::exists(path)) {
        K_EXIT(KOIFISH_LOAD_SHARD_NULL);
    }
    isJsonTxt = !G_Aa(path.extension(), ".bin");
    if (isJsonTxt)
        return GetShardInfo_txt(id, flag);

    return isJsonTxt && nShardSamples > 0;
}

/**
 * '<|im_start|>system\nYou are a dog.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nFine<|im_end|>\n'
 *      1.  <|im_start|>systemis notstrictly required​ in ChatML / Qwen-style SFT!
 *
 *
 * */
bool Tokens2Samp_Chatml(hTokenizer hDict, const TOKENS& tokens, size_t& pos, ChatML_samp& meta, bool multi_turn, int flag) {
    bool think_closed = false;
    size_t answer_0 = 0, answer_1 = 0, nToken = tokens.size(), end;
    TOKEN_ID current = -1;
    do {
        while (++pos < nToken && tokens[pos] != hDict->S.assist);
        assert(tokens[pos] == hDict->S.assist);  //  Detect start of assistant turn: <|im_start|> followed by "assistant"
        while (++pos < nToken) {
            current = tokens[pos];
            if (current == hDict->S.think_close) {
                think_closed = true;
                TOKEN_ID a1 = tokens[pos + 1], a2 = tokens[pos + 2];  // tokenizer.decode(seq[pos+1]),tokenizer.decode(seq[pos+2])
                if (a1 == hDict->S.newline2)                          //"\n\n":    pos = pos+1
                    pos = pos + 1;
                if (a1 == hDict->S.newline && a2 == hDict->S.newline)
                    pos = pos + 2;
                answer_0 = pos + 1;
            } else if (current == hDict->S.im_end) {  // hDict->S.im_end
                answer_1     = pos;
                think_closed = false;
                end          = pos + 1;
                // TOKENS curT(tokens.begin() + answer_0, tokens.begin() + answer_1);
                // string ans = hDict->Decode(curT);
                meta.answers.push_back(std::make_tuple(answer_0 - meta.start, answer_1 - meta.start));
                break;
            } else {                 // Only enable loss for tokens after  inside assistant block
                if (think_closed) {  // Skip padding tokens
                    // a = tokenizer.decode(current)
                    if (current != hDict->S._pad) {
                        // labels[batch_idx, pos] = current
                        // true_answer += a
                    }
                }
            }
        }
        if (multi_turn && tokens[pos + 1] == meta.eoc) {
            pos++;
            break;
        }
    } while (current != meta.eoc && pos + 1 < nToken);

    if (!multi_turn)
        assert(meta.answers.size() <= 1);
    meta.end = pos + 1;
    assert(tokens[meta.end - 1] == meta.eoc);
    return true;
}

bool Tokenset_JEV::Shard2Sample(int id, int flag) { return shard_samps.size() > 0; }

bool Tokenset_JSONL::Shard2Sample(int id, int flag) {
    // assert(hDict->isValid());
    int n_ctx = hDict->config.n_ctx(), len, pad_id = hDict->S._pad, nDrop = 0;
    int max_length = hDict->config.n_ctx();
    float rSample  = hDict->config.common.rSubSample;
    assert(!enable_thinking);
    if (isJsonTxt) {
        assert(shard_samps.size() > 0);  // in this trival case, all samps generated in GetShardInfo_txt
        _INFO("\n[shard \"%s\"]: %ld(tokens)=>%ld(samps) nBach=%d\n", name.c_str(), tokens.size(), shard_samps.size(), nBatch());
        return true;
    }
    try {
        fp2Tokens(flag);
        size_t nToken = tokens.size(), pos = -1;
        while (++pos < nToken) {
            assert(tokens[pos] == hDict->S.im_start);
            if (pos == 3376)
                DEBUG_HERE;
            ChatML_samp chatml(pos, multi_turn, multi_turn ? hDict->S._pad : hDict->S.im_end);
            if (!Tokens2Samp_Chatml(hDict, tokens, pos, chatml, multi_turn, flag)) {
                assert(0);
            }
            if (chatml.answers.size() == 0) {
                assert(0);  // so strange!
                continue;
            }
            TOKENS curT(tokens.begin() + chatml.start, tokens.begin() + chatml.end);
            // if (shard_samps.size() <= 8 && !chatml.answers.empty()) {
            //     DumpTokens(hDict, curT, -1);
            //     if (multi_turn) {
            //         for (auto [a, b] : chatml.answers) {
            //             string msg = hDict->Decode(TOKENS(curT.begin() + a, curT.begin() + b));
            //             _INFO("\"%s\"\t", msg.c_str());
            //         }
            //         _INFO("\n");
            //     }
            // }

            if (curT.size() > max_length) {
                nDrop++;
                continue;
            }
            int nPad = max_length - curT.size();
            for (int i = curT.size(); i < max_length; i++) {
                curT.push_back(hDict->S._pad);
            }
            hSAMP hSamp   = std::make_shared<SAMP>(chatml.start, curT.size(), nPad);
            hSamp->arrROI = chatml.answers;
            if (shard_samps.size() <= 8 /*|| hSamp->pos == 3376*/)
                hSamp->Dump(shared_from_this(), tokens, 0x0);
            shard_samps.push_back(hSamp);

            // if (messages.size() % 20 == 0) {
            //     tSum = (GST_us() - t0) / 1.0e6;
            //     _INFO("\r%ld(%ld)\tavg=%.5gs\tT=%.5g(%.5g) ...", messages.size(), tokens.size(), tSum / tokens.size(), tSum, tX / 1.0e6);
            // }
        }

        /*
        if (rSample > 0 && rSample < 1)
            step /= rSample;
        for (size_t sample_begin = 0; sample_begin < end; sample_begin += step) {
            len = std::min(n_ctx, (int)(end - sample_begin));
            if (len != n_ctx)  // to simplifi collate function
                continue;
            shard_samps.push_back(new SAMP(sample_begin, len));
        }*/
        if (DEBUG.dump_ShardInfo > 0)
            _INFO("\n[shard \"%s\"]: %ld(tokens)=>%ld(samps) nDrop=%d nBach=%d\n", name.c_str(), tokens.size(), shard_samps.size(), nDrop, nBatch());
        return true;
    } catch (...) {
        return false;
    }
}

void DumpTokens(hTokenizer hDict, const TOKENS& tokens, int nX, int flag) {
    std::string msg;
    int nPad = 0, PAD_ID = -1, eachInLine = 16;
    if (hDict != nullptr) {
        msg    = hDict->Decode(tokens);
        PAD_ID = hDict->S._pad;
    }

    size_t pos = 0;
    while ((pos = msg.find('\n', pos)) != std::string::npos) {  //  escape_newlines
        msg.replace(pos, 1, "\\n");
        pos += 2;  // skip the inserted "\n"
    }
    _INFO("[%s]\n{'input_ids': tensor([[", msg.c_str());
    if (nX >= 0) {
        int i = 0;
        for (auto id : tokens) {
            _INFO("%7d,", id);
            if (++i % eachInLine == 0)
                _INFO("\n");
            if (id == PAD_ID) {
                _INFO("%7d <pad>...", id);
                break;
            }
        }
    }
    _INFO("]]),\n");
    return;
}
