/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  \brief
 *  \author Yingshi Chen
 */

#include <filesystem>

#include "../Shoal/Fish.hpp"
#include "../Utils/GST_obj.hpp"
#include "../Utils/GST_util.hpp"
#include "../Utils/json/simdjson.h"
#include "Sample.hpp"
#include "TokenSet.hpp"
using namespace simdjson;
#include "Dictionary.hpp"

// #define _USE_ARROW_
#ifdef _USE_ARROW_
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <parquet/arrow/reader.h>
#endif

/**
 * 1) If val is obect(not string), just return val.raw_json()! So some
 * "state": {
        "ticket": {
            "channel": "email",
            "body": "..."
        }
    }
        would contain some trash, which would lower down the accuracy
 *  */
static std::string value_to_raw_or_string(ondemand::value val, bool& was_object) {
    was_object            = false;
    ondemand::json_type t = val.type();
    if (t == ondemand::json_type::string) {
        std::string_view sv = val.get_string();
        return std::string(sv);
    }
    if (t == ondemand::json_type::object)
        was_object = true;
    // raw_json() returns the exact source bytes for this value — works for object/array/number/bool alike, no extra parsing cost
    std::string_view raw = val.raw_json();
    return std::string(raw);
}

/*double t1   = GST_us();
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
            }*/
bool Tokenset_JSONL::Msg2Tokens(CSTRING& msg, double t0, int flag) {
    int max_length = hDict->config.n_ctx(), nPad = 0;
    double t1   = GST_us();
    TOKENS curT = hDict->Encode(msg);
    tEncode_ += GST_us() - t1;
    if (curT.size() >= max_length) {  //  high-quality, clean data is far more valuable than noisy, truncated data.)
        nDrop_++;
        return true;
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
    if (messages.size() % 200 == 0) {
        tSum_ = (GST_us() - t0) / 1.0e6;
        _INFO("\r%ld(%ld)\tavg=%.5gs\tT=%.5g(%.5g) ...", messages.size(), tokens.size(), tSum_ / tokens.size(), tSum_, tEncode_ / 1.0e6);
    }
    return true;
}

Tokenset_Minimind::Tokenset_Minimind(const JSON& jit, hTokenizer hDict, const string& format_, int flag) : Tokenset_JSONL(jit, hDict, format_, flag) {
    name      = "Decision_JEV";
    tpSample_ = SAMPLES_123;
}
Tokenset_Minimind::~Tokenset_Minimind() {
    if (hFileMap_ != nullptr) {
        padded_memory_map* mapped = (padded_memory_map*)hFileMap_;
        delete mapped;
    }
}
std::string Tokenset_Minimind::Dump(int typ, int flag) {
    char info[KOIFISH_MOST_LOG];
    auto sType = std::string(magic_enum::enum_name(fType_));
    sprintf(info, "%s %s nV=%d", name.c_str(), sType.c_str(), hDict->nVocab());
    return info;
}

bool Tokenset_Minimind::Shard2Sample(int id, int flag) { return shard_samps.size() > 0; }

/*
    GetShardInfo_ would be called many times, for jsonl, only load json & get meta-info(then to sample) once
    too slow!
 */
bool Tokenset_Minimind::GetShardInfo(int id, int flag) {
    std::string sPath = shard_paths[id];
    if (!messages.empty())
        return true;
    if (!VERIFY_DIR_EXIST(sPath)) {
        K_EXIT(KOIFISH_LOAD_SHARD_NULL);
    }
    fIndex_ = sPath + ".index";
    item_offsets_.clear();
    padded_memory_map* hMapped = new padded_memory_map(sPath.c_str());
    hFileMap_                  = hMapped;
    if (fs::exists(fIndex_)) {
        if (Serialize(fIndex_, false)) {
            _INFO("[Tokenset] load minimid %ld items, index@%s\n", item_offsets_.size() - 1, fIndex_.c_str());
        }
    }
    if (item_offsets_.empty()) {
        double t0   = GST_ms();
        int nErrDoc = 0, nMost = -1000;
        constexpr size_t batch_size = 16 * 1024 * 1024;  //

        padded_string_view view = hMapped->view();
        ondemand::parser scanner;
        ondemand::document_stream stream;
        if (scanner.iterate_many(view, batch_size).get(stream))
            return false;

        try {
            for (auto it = stream.begin(); it != stream.end(); ++it) {
                auto doc = *it;
                if (doc.error()) {
                    nErrDoc++;
                    continue;
                }
                item_offsets_.push_back(it.current_index());  // byte offset of this object
                if (item_offsets_.size() >= nMost)
                    break;
            }
            if (nMost < 0 && stream.truncated_bytes() != 0)
                return false;                        // incomplete data
            item_offsets_.push_back(view.length());  // sentinel: end of last object
        } catch (const simdjson_error& e) {
            std::cerr << "JSON error at object " << item_offsets_.size() << ": " << e.what() << "\n";
            return false;
        } catch (const std::exception& e) {  // e.g. std::bad_alloc
            std::cerr << "indexing failed: " << e.what() << "\n";
            return false;
        }

        _INFO("[Tokenset] minimid index=%ld Init=%.3gs save@%s\n", item_offsets_.size() - 1, (GST_ms() - t0) / 1000.0, fIndex_.c_str());
        Serialize(fIndex_, true);
    }
    size_t nSamp = item_offsets_.size() - 1;
    shard_samps.resize(nSamp);
    std::shared_ptr<SAMP_CHATML> cur;
    for (size_t i = 0; i < nSamp; i++) {
        cur            = std::make_shared<SAMP_CHATML>();
        cur->pos       = item_offsets_[i];
        cur->len       = item_offsets_[i + 1] - item_offsets_[i];
        shard_samps[i] = cur;
    }

    nShardSamples = shard_samps.size();
    nShardToks    = item_offsets_[nShardSamples];  // just upper bound!
    // assert(nShardToks > 0);
    return nShardSamples > 0;
}

bool Tokenset_Minimind::getTokens(size_t start, size_t len, std::vector<TOKEN_ID>& tokens, SAMP::S2TOKEN s2token, int flag) const {
    if (start >= nMost_ || start + len >= nMost_)
        return false;
    assert(tpSample_ == SAMPLES_123);
    assert(hFileMap_ != nullptr);
    padded_memory_map* mapped  = (padded_memory_map*)hFileMap_;
    padded_string_view view    = mapped->view();
    padded_string_view curView = padded_string_view(view.data() + start, len, view.capacity() - start);

    ondemand::parser parser;  // reuse for all lookups
    ondemand::document doc;
    if (parser.iterate(curView).get(doc))
        return false;
    ondemand::value state_val = doc["text"];
    bool is_obj               = false;
    std::string prompt        = value_to_raw_or_string(state_val, is_obj);
    //  tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
    prompt                    = "<|im_start|>" + prompt + "<|im_end|>";
    tokens.clear();
    bool isDaoyin = true;  //  daoyin, yaoyin
    switch (s2token) {
        default:
            tokens = hDict->Encode(prompt);
            break;
    }
    int nMost = hFish->curContextLen();
    // if (tokens.size() > nMost) {
    //     _INFO("[minimind] %ld tokens=\"%s\"\n", tokens.size(), prompt.c_str());
    // }
    return true;
}

bool Tokenset_JEV::GetShardInfo(int id, int flag) {
    shard_samps.clear();
    std::filesystem::path path = shard_paths[id];
    if (!std::filesystem::exists(path)) {
        K_EXIT(KOIFISH_LOAD_SHARD_NULL);
    }
    _INFO(">>>>>> SIMDJSON_mmap shard@ %s \"%s\" %s f=%d......\n", COLOR_ORANGE, path.c_str(), COLOR_RESET, flag);
    double start = GST_ms();
    // std::vector<Record> records;
    int nErrDoc = 0;
    padded_memory_map mapped(path.c_str());
    ondemand::parser parser;
    constexpr size_t batch_size = 1024 * 1024;  // 1 MB batches
    ondemand::document_stream stream;
    auto error = parser.iterate_many(mapped.view(), batch_size).get(stream);
    //  parser.iterate(mapped.view().substr(offset))
    if (error) {
        return false;
    }
    for (auto doc : stream) {
        try {
            if (doc.error()) {
                nErrDoc++;
                continue;  // Skip malformed document
            }
            string state_raw, qid, value;
            MAP_S2S q_kv;
            bool is_obj               = false;
            ondemand::value state_val = doc["state"];
            state_raw                 = value_to_raw_or_string(state_val, is_obj);
            if (is_obj) {
                _WARN("\nstate=%s", state_raw.c_str());
            }
            // ---- "questions" : object with dynamic keys ----
            ondemand::object questions_obj = doc["questions"];
            for (auto field : questions_obj) {
                std::string_view key      = field.unescaped_key();
                qid                       = std::string(key);
                ondemand::object question = field.value();
                for (auto kv : question) {
                    std::string_view key = kv.unescaped_key();
                    value                = value_to_raw_or_string(kv.value(), is_obj);
                    q_kv.emplace(std::string(key), value);
                }
                //  each question gen One sample

                std::shared_ptr<SAMP_JEV> rec = std::make_shared<SAMP_JEV>(state_raw, qid, q_kv);
                if (rec->tpDecisoin != SAMP_JEV::NOUL)
                    continue;
                shard_samps.push_back(rec);  // one rec may generate multiple samps
                // assert(!is_obj);
            }

            /*// ---- "_meta" : fairly fixed schema ----
                ondemand::object meta = doc["_meta"].get_object();
                for (auto field : meta) {
                    std::string_view key = field.unescaped_key();
                    if (key == "row") {
                        rec->meta_row = field.value().get_int64();
                    } else if (key == "source") {
                        rec->meta_source = std::string(field.value().get_string().value());
                    } else if (key == "id") {
                        rec->meta_id = std::string(field.value().get_string().value());
                    } else if (key == "split") {
                        // may be null in some rows
                        auto v = field.value();
                        if (v.is_null()) {
                            rec->meta_split.clear();
                        } else {
                            rec->meta_split = std::string(v.get_string().value());
                        }
                    }
                    // ignore other meta fields (text_sha256, row_sha256, repo, revision, ...)
                }
            */

        } catch (const simdjson::simdjson_error& e) {
            _ERROR("simdjson error @%s\n", e.what());
            nErrDoc++;
            continue;  // skip this document, keep going
        } catch (const std::exception& e) {
            _ERROR("simdjson error @%s\n", e.what());
            nErrDoc++;
            continue;
        }
    }
    double tJson  = (GST_ms() - start) / 1000.0;
    nShardSamples = shard_samps.size();
    _INFO("\n>>>>>> SIMDJSON_mmap shard@ %s \"%s\" %s OK! nSamp=%d(tps=%.3gK) tJson=%.3g\n", COLOR_ORANGE, path.c_str(), COLOR_RESET, nShardSamples,
          nShardSamples / tJson / 1000.0, tJson);
    return nShardSamples > 0;
}
