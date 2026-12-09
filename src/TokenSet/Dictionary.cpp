/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  \brief
 *  \author Yingshi Chen
 */
#include <stdlib.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#ifdef _USE_UNICODE_
#include <unicode/uchar.h>
#endif
#include <memory>

#include "../Infer/Infer.hpp"
#include "../Shoal/gLLM.hpp"
#include "Dictionary.hpp"

namespace fs = std::filesystem;

#ifdef _USE_SENTENCEPIECE_
#include <sentencepiece_processor.h>
{
    sentencepiece::SentencePieceProcessor processor;
    const auto status = processor.Load(sTokenJsonPath);
    if (!status.ok()) {
        std::cerr << status.ToString() << std::endl;
        // error
    }
}
#endif

/**
 * - single sequence: `[CLS] X [SEP]`
   - pair of sequences: `[CLS] A [SEP] B [SEP]`
 */

std::string wstring_to_utf8(const std::wstring& wstr) {
    std::wstring_convert<std::codecvt_utf8<wchar_t>, wchar_t> converter;
    return converter.to_bytes(wstr);
}

std::wstring utf8_to_wstring(const std::string& str) {
    std::wstring_convert<std::codecvt_utf8<wchar_t>, wchar_t> converter;
    return converter.from_bytes(str);
}

#ifdef _USE_UNICODE_
bool isPunctuation(UChar32 charCode) {
    auto tp                = u_charType(charCode);
    UCharCategory category = static_cast<UCharCategory>(tp);

    switch (category) {
        case U_DASH_PUNCTUATION:
        case U_START_PUNCTUATION:
        case U_END_PUNCTUATION:
        case U_CONNECTOR_PUNCTUATION:
        case U_OTHER_PUNCTUATION:
        case U_INITIAL_PUNCTUATION:
        case U_FINAL_PUNCTUATION:
            return true;
        default:
            return false;
    } /**/
}

bool _is_punctuation(UChar32 c) {
    if ((c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126)) {
        return true;
    }
    if (isPunctuation(c)) {
        return true;
    }
    return false;
}

bool _is_chinese_char(UChar32 c) {
    // This defines a "Chinese character" as anything in the CJK Unicode block:
    // https://en.wikipedia.org/wiki/CJK_Unified_Ideographs_(Unicode_block)
    //
    // Note that the CJK Unicode block is NOT all Japanese and Korean characters,
    // despite its name. The modern Korean Hangul alphabet is a different block,
    // as is Japanese Hiragana and Katakana. Those alphabets are used to write
    // space-separated words, so they are not treated specially and handled
    // like all of the other languages.

    if ((c >= 0x4E00 && c <= 0x9FFF) ||    // CJK Unified Ideographs
        (c >= 0x3400 && c <= 0x4DBF) ||    // CJK Unified Ideographs Extension A
        (c >= 0x20000 && c <= 0x2A6DF) ||  // CJK Unified Ideographs Extension B
        (c >= 0x2A700 && c <= 0x2B73F) ||  // CJK Unified Ideographs Extension C
        (c >= 0x2B740 && c <= 0x2B81F) ||  // CJK Unified Ideographs Extension D
        (c >= 0x2B820 && c <= 0x2CEAF) ||  // CJK Unified Ideographs Extension E
        (c >= 0xF900 && c <= 0xFAFF) ||    // CJK Compatibility Ideographs
        (c >= 0x2F800 && c <= 0x2FA1F)) {  // CJK Compatibility Ideographs Supplement
        return true;
    }
    return false;
}

wstring pad_chinese_chars(const wstring& text) {
    vector<wchar_t> vec_padded_chars;
    for (auto& c : text) {
        if (_is_chinese_char(static_cast<UChar32>(c))) {
            vec_padded_chars.push_back(L' ');  // wide-character representation of space
            vec_padded_chars.push_back(c);
            vec_padded_chars.push_back(L' ');
        } else {
            vec_padded_chars.push_back(c);
        }
    }
    return wstring(vec_padded_chars.begin(), vec_padded_chars.end());
}

vector<wstring> run_split_on_punctuation(const wstring& text, bool split_specials, const vector<wstring>& special_tokens) {
    if (!split_specials && find(special_tokens.begin(), special_tokens.end(), text) != special_tokens.end()) {
        // we do not want to split special tokens and we found the text in the vector of special tokens
        return vector<wstring>{text};
    }
    size_t i            = 0;
    bool start_new_word = true;
    vector<vector<wchar_t>> output;

    while (i < text.length()) {
        wchar_t c = text[i];
        if (_is_punctuation(static_cast<UChar32>(c))) {
            vector<wchar_t> s;
            s.push_back(c);
            output.push_back(s);
            start_new_word = true;
        } else {
            if (start_new_word) {
                vector<wchar_t> empty_str;
                output.push_back(empty_str);
            }
            start_new_word = false;
            output.back().push_back(c);
        }
        i++;
    }

    vector<wstring> out_str;
    for (size_t i = 0; i < output.size(); i++) {
        wstring s(output[i].begin(), output[i].end());
        out_str.push_back(s);
    }
    return out_str;
}
#else
vector<wstring> run_split_on_punctuation(const wstring& text, bool split_specials, const vector<wstring>& special_tokens) {
    vector<wstring> output;
    return output;
}
wstring pad_chinese_chars(const wstring& text) { return L""; }
#endif

bool TOKEN_Special::Has(const int tok, int flag) const {
    if (tok == _pad)
        return true;
    if (tok == sep)
        return true;
    if (tok == cls)
        return true;
    if (tok == _mask)
        return true;
    if (tok == _noise)
        return true;
    if (tok == bos)
        return true;
    if (tok == eos)
        return true;
    if (tok == eot)
        return true;
    return false;
}

bool GTokenizer::isSpecialTok(const int tok, int flag) const { return S.Has(tok, flag); }

TOKENS GTokenizer::Translate(const TOKENS& input, int flag) const {
    TOKENS out;
    for (auto id0 : input) {
        assert(invT2T.contains(id0));
        auto id1 = invT2T.at(id0);
        out.push_back(id1);
    }
    return out;
}

std::string GTokenizer::Decode(const TOKENS& ids, bool skip_pad, bool skip_special_tokens) const {
    string line;
    int nV = nVocab(), i = 0;
    for (auto id : ids) {
        assert(id < nV);
        if (skip_pad && id == S._pad)
            continue;
        if (skip_special_tokens && isSpecialTok(id))
            continue;

        string tok = decode_one(0, id);
        line += tok;
        i++;
    }
    return line;
}

bool GTokenizer::DoSomeTest(int flag) {
    if (!GTokenizer::isValid())
        return false;
    string sA     = "What is the capital of Shanghai?";
    sA            = "天命玄鸟,降而生生. 玄鸟是什么鸟?尚书·商书·胤征";
    TOKENS tokens = Encode(sA);
    string sD     = Decode(tokens);
    // assert(sA == sD);

    return true;
}

bool TOKEN_Special::isValid(int flag) const {
    /*if (eot_id < 0) {
                _WARN("[DICT] \"%s\" invalid eot_id=%d!\n", name.c_str(), eot_id);
                return false;
            }
            if (id_im_start < 0) {
                _WARN("[DICT] \"%s\" invalid id_im_start=%d!\n", name.c_str(), id_im_start);
                return false;
            }
            if (id_im_end < 0) {
                _WARN("[DICT] \"%s\" invalid id_im_end=%d!\n", name.c_str(), id_im_end);
                return false;
            }
            if (id_think_open < 0) {
                _WARN("[DICT] \"%s\" invalid id_think_open=%d!\n", name.c_str(), id_think_open);
                return false;
            }
            if (id_think_close < 0) {
                _WARN("[DICT] \"%s\" invalid id_think_close=%d!\n", name.c_str(), id_think_close);
                return false;
            }
            if (S._pad < 0) {  //
                _WARN("[DICT] \"%s\" invalid S._pad=%d!\n", name.c_str(), S._pad);
                return false;
            }
            // if (mask_id < 0) {  //
            //     _WARN("[DICT] \"%s\" invalid mask_id=%d!\n", name.c_str(), mask_id);
            //     return false;
            // }
            if (S.eos < 0) {  //
                _WARN("[DICT] \"%s\" invalid S.eos=%d!\n", name.c_str(), S.eos);
                return false;
            }
            if (assist_id < 0) {
                _WARN("[DICT] \"%s\" invalid assist_id=%d!\n", name.c_str(), assist_id);
                return false;
            }*/
    return true;
}

bool GTokenizer::isValid(bool allowEmpty, int flag) const {
    if (empty()) {
        _WARN("[DICT] Invalid \"%s\" with null vocab!", name.c_str());
        return allowEmpty;
    }
    std::string sFirst = Decode({0}, false);  // T2STR(TOKEN_ID(0));
    if (sFirst.empty()) {                     // sometimes, hDict->vocab.resize(151936) only has an empty vocab table
        _WARN("[DICT] \"%s\" is an empty vocab table(len=%d)!", name.c_str(), nVocab());
        if (!allowEmpty)
            return false;
    }

    if (sFirst.empty()) {
    } else if (!S.isValid()) {
        return false;
    }
    return true;
}
TOKENS GTokenizer::Encode(const std::wstring& wtext, bool encode_bos, bool encode_eos) {
    using convert_type = std::codecvt_utf8<wchar_t>;
    std::wstring_convert<convert_type, wchar_t> converter;
    // use converter (.to_bytes: wstr->str, .from_bytes: str->wstr)
    std::string text = converter.to_bytes(wtext);
    // string text(wtext.begin(),wtext.end());
    return Encode(text, encode_bos);
}
/*
int GTokenizer_Heap::sLookup(const char* str, int flag) {
    // efficiently find the perfect match for str in vocab, return its index or -1 if not found
    int vocab_size         = nVocab();
    struct TokenIndex tok  = {str, -1};  // acts as the key to search for
    struct TokenIndex* res = (struct TokenIndex*)bsearch(&tok, sorted_vocab, vocab_size, sizeof(struct TokenIndex), compare_tokens);
    return res != NULL ? res->id : -1;
}
int GTokenizer_Heap::Lookup(const std::string& word, int flag) { return sLookup(word.c_str(), flag); }

int GTokenizer_Heap::merge_tokens_tryadd(struct Merge* heap, int n_heap, int lpos, int lid, int rpos, int rid) {
    assert(0);
    char str_buffer[MAX_TOKEN_LENGTH * 2 + 1];
    strcpy(str_buffer, vocab[lid].c_str());
    strcat(str_buffer, vocab[rid].c_str());
    int id = sLookup(str_buffer);
    if (id != -1) {
        float s            = scores == nullptr ? 0 : scores[id];
        struct Merge merge = {lpos, lid, rpos, rid, id, s};
        heap_insert(heap, n_heap++, merge);
    }
    return n_heap;
}

int GTokenizer_Heap::merge_tokens(std::vector<TOKEN_ID>& tokens, int flag) {
    // create heap for all token merge pairs
    size_t n_tokens = tokens.size(), nV = nVocab();
    struct Merge* heap = new Merge[2 * n_tokens];  // malloc(2 * n_tokens * sizeof(struct Merge));
    int n_heap         = 0;

    // insert all initial pairs
    for (int i = 0; i < n_tokens - 1; i++) {
        assert(tokens[i] < nV);
        n_heap = merge_tokens_tryadd(heap, n_heap, i, tokens[i], i + 1, tokens[i + 1]);
    }

    // merge all pairs
    while (n_heap > 0) {
        struct Merge merge = heap[0];
        heap_poptop(heap, n_heap--);

        if (tokens[merge.lpos] != merge.lid || tokens[merge.rpos] != merge.rid) {
            continue;  // this pair was already merged, skip it
        }

        // merge
        tokens[merge.lpos] = merge.resid;
        tokens[merge.rpos] = TOKEN_MAX;

        // we might have new pairs to merge
        for (int i = merge.lpos - 1; i >= 0; i--) {
            if (tokens[i] != TOKEN_MAX) {
                n_heap = merge_tokens_tryadd(heap, n_heap, i, tokens[i], merge.lpos, merge.resid);
                break;
            }
        }

        for (int i = merge.rpos + 1; i < n_tokens; i++) {
            if (tokens[i] != TOKEN_MAX) {
                n_heap = merge_tokens_tryadd(heap, n_heap, merge.lpos, merge.resid, i, tokens[i]);
                break;
            }
        }
    }

    free(heap);

    // compact tokens
    int nm_tokens = 0;
    for (int i = 0; i < n_tokens; i++) {
        if (tokens[i] != TOKEN_MAX) {
            assert(tokens[i] < nV);
            tokens[nm_tokens++] = tokens[i];
        }
    }
    tokens.resize(nm_tokens);

    return nm_tokens;
}
GTokenizer_Heap::GTokenizer_Heap(Fish* dolphin, int flag) {
    config = dolphin->config;
    // assert(!dolphin->config.model.isLoadCard());
}

bool GTokenizer_Heap::Prepare(int flag) {
    int vocab_size = config.model.pad_vocab_size;
    assert(vocab_size < TOKEN_MAX);

    sorted_vocab = new TokenIndex[vocab_size];
    for (int i = 0; i < vocab_size; ++i) {
        // vocab[i]            = tokens + off;
        sorted_vocab[i].str = vocab[i].c_str();
        sorted_vocab[i].id  = i;
    }

    qsort(sorted_vocab, vocab_size, sizeof(struct TokenIndex), compare_tokens);

    byte_fallback = sLookup("<0x00>");

    if (byte_fallback >= 0) {
        for (int i = 0; i < 256; i++) {
            byte_pieces[i][0] = (char)i;
            byte_pieces[i][1] = '\0';
        }
    }
    jVocab.clear();
    S._pad = sLookup("<|endoftext|>");  //  151643
    _INFO("\n[Tokenizer_HEAP] Init from \"%s\", n_vocab=%d S._pad=%d\n", config.model.sTokenJsonPath.c_str(), vocab_size, S._pad);

    return true;
}

*/

TOKENS GTokenizer::Encode(const std::string& text, bool encode_bos, bool encode_eos) { assert(0 && "Encode is not Implemented ..."); }

GTokenizer::GTokenizer(Fish* dolphin, int flag) {
    config    = dolphin->config;
    isDialect = config.dict.tpDialect == DIALECT_TYPE::DIALECT_on;

    if (dolphin->config.model.isLoadCard()) {
        bool bRet = this->InitFromFiles(dolphin, flag);
    }
    int nCurrentVocab = this->nVocab();
    if (nCurrentVocab != dolphin->config.model.pad_vocab_size) {
        _WARN("GTokenizer nVocab mismatch! \"vocab_size\"(in config.json)=%d.", dolphin->config.model.pad_vocab_size);
    }
}

std::string TOKEN_Special::Dump(int type, int flag) const {
    char buf[KOIFISH_MOST_LOG];
    switch (type) {
        default:
            sprintf(buf, "bos=%d,eos=%d,sep=%d,pad=%d,cls=%d,mask=%d,noise=%d", bos, eos, sep, _pad, cls, _mask, _noise);
    }
    return buf;
}

std::string GTokenizer::Dump(int type, int flag) const {
    char buf[KOIFISH_MOST_LOG];
    size_t nSpecial = 0;  // special_tokens.size()
    switch (type) {
        default:
            sprintf(buf, "[DICT_\"%s\"] nVocab=%ld(nAdd=%d dialect=%ld) %s special=%ld\n", name.c_str(), vocab.size(), nAddedToken, mapT2T.size(),
                    S.Dump(0x0).c_str(), nSpecial);
    }
    return buf;
}

GTokenizer_GPT2::GTokenizer_GPT2(Fish* dolphin, int flag) {
    config = dolphin->config;
    assert(!dolphin->config.model.isLoadCard());
    // some init value to pass check in isValid
    S.im_start = 3, S.im_end = 4;
    S.think_open = 5, S.think_close = 6;  //"<think>")"</think>"
    S.eot     = 7;                        //  End of Tool / End of Text block
    S.unk     = 8;                        //<unk>
    S.newline = 9, S.newline2 = 10;
    S._pad   = 11;
    S.assist = 12;
}

// todo - call gpt2 tokenizer in next version
std::string GTokenizer_GPT2::T2STR(TOKEN_ID tok, int flag) const { return std::to_string((int)(tok) % 10); }

bool GTokenizer::CheckSpecialTokens(bool isAllowNone, int flag) {
    whitespace_token = (TOKEN_ID)STR2T(" ");
    if (whitespace_token == TOKEN_NAN) {
        whitespace_token = 220;  // In Qwen3’s tokenizer.json, there is no vocab entry whose string is a literal ASCII space " ". It's Ġ (U+0120, Latin Capital
                                 // Letter G with Dot Above)
    }

    if (S.im_start < 0) {
        S.im_start = STR2T("<|im_start|>");
    }
    if (S.im_end < 0) {
        S.im_end = STR2T("<|im_end|>");
    }
    if (S.think_open < 0) {
        S.think_open = 151667;  // STR2T("<think>");
    }
    if (S.think_close < 0) {
        S.think_close = 151668;  // STR2T("</think>");
    }
    //  In Qwen (and many GPT-family models), <pad>and <eot>(end-of-text) are mapped to the same token — <|endoftext|>!!! because during pretraining there
    //  is no separate "padding" concept in the LM objective.
    if (S._pad < 0) {  //
        S._pad = STR2T("<|endoftext|>");
    }
    if (S.eos < 0) {  //
        S.eos = STR2T("<|endoftext|>");
    }
    if (S.assist < 0) {  //    <|im_start|>assistant
        S.assist = STR2T("assistant");
    }
    if (S._mask < 0) {  //
        S._mask = STR2T("<M>");
    }
    if (S._noise < 0) {  //
        S._noise = STR2T("<noise>");
    }

    S.newline = STR2T("\n");  // 198
    if (S.newline < 0)        //  hack
        S.newline = 198;
    S.newline2 = STR2T("\n\n");  // 271
    if (S.newline2 < 0)          //  hack
        S.newline2 = 271;
    if (S.eot < 0) {  //  <|end|>is NOT a special token in Qwen / Qwen2 / Qwen3.
        S.eot = S.eos;
    }
    if (isDialect) {
        for (auto* tok : S.AllTokens(flag)) {
            if (*tok < 0)
                continue;
            *tok = mapT2T.size();  // in many case, need S.mask, S.noise
            // if (mapT2T.find(*tok) != mapT2T.end()) {  //  S.eot = S.eos
            //     continue;
            // }
            mapT2T[*tok] = mapT2T.size();
        }
    }

    return true;
}
/*
    Qwen uses a Byte Pair Encoding (BPE)​ tokenizer trained from scratch, and it has a unique characteristic:
    1. Qwen uses <|endoftext|>as both EOS and padding token, and it doesn't have a separate BOS token​ in the traditional sense.
        Any token can be the first token !
        More flexible for continuation tasks
        Matches real-world usage where text can start mid-document
        Eliminates special handling for sequence starts
    2.    "additional_special_tokens": [
                "<|im_start|>",
                "<|im_end|>",
                "<|object_ref_start|>",
                "<|object_ref_end|>",
                "<|box_start|>",
                "<|box_end|>",
                "<|quad_start|>",
                "<|quad_end|>",
                "<|vision_start|>",
                "<|vision_end|>",
                "<|vision_pad|>",
                "<|image_pad|>",
                "<|video_pad|>"
            ],
    3. "added_tokens_decoder":  @tokenizer_config.json
*/
GTokenizer_QWEN3::GTokenizer_QWEN3(Fish* dolphin, int flag) : HF_Tokenizer(dolphin, flag) {
    name = "TOKENIZER_QWEN3";

    /*if (nVocab() == 0) {  // vocab.clear();
        isVirtual = true;
        ReserveVocab(151936);  // LoadBin(dolphin, flag);
        assert(nVocab() == 151936);
        _WARN("[QWEN3] virtual tokenizer resize to %lld(an empty vocab table).\n", nVocab());
    } else {
    }*/
}

bool GTokenizer_QWEN3::InitFromFiles(Fish* dolphin, int flag) {
    if (!HF_Tokenizer::InitFromFiles(dolphin, flag)) {  //
        isVirtual = true;
        ReserveVocab(151936);  // LoadBin(dolphin, flag);
        assert(nVocab() == 151936);
        _WARN("[QWEN3] virtual tokenizer resize to %lld(an empty vocab table).\n", nVocab());
    }
    return true;
};

bool GTokenizer::ReserveVocab(int nReserve, int flag) {
    assert(nReserve > 0);
    vocab.reserve(nReserve);
    for (int i = 0; i < nReserve; ++i) {
        vocab[std::to_string(i)] = i;
    }
    _WARN("[Tokenizer] reserve to %d(an empty vocab table).\n", nReserve);
    return true;
}

bool GTokenizer::InitFromFiles(Fish* dolphin, int flag) { return true; }
/*
void load_single_template(char *buffer, size_t buffer_size, const string &dir_path, const char *filename) {
    string full_path = dir_path + filename;
    // construct_path(full_path, sizeof(full_path), dir_path, filename);

    memset(buffer, 0, buffer_size);
    FILE *file = fopen(full_path.c_str(), "rb");
    if (!file) {
        fprintf(stderr, "Error: Couldn't load template file %s\n", full_path.c_str());
        exit(EXIT_FAILURE);
    }
    // Read up to buffer_size - 1 to ensure null termination
    fread(buffer, 1, buffer_size - 1, file);
    fclose(file);
}*/

std::string LoadBytesFromFile(const std::string& path) {
    std::ifstream fs(path, std::ios::in | std::ios::binary);
    if (fs.fail()) {
        std::cerr << "Cannot open " << path << std::endl;
        exit(1);
    }
    std::string data;
    fs.seekg(0, std::ios::end);
    size_t size = static_cast<size_t>(fs.tellg());
    fs.seekg(0, std::ios::beg);
    data.resize(size);
    fs.read(data.data(), size);
    return data;
}

int GTokenizer::Lookup(const std::string& word, int flag) {
    // for (int i = 0; i < vocab.size(); i++)
    //     if (vocab[i] == word)
    //         return i;
    // return -1;
    return vocab[word];
}

//      void Encode(char *text, int *tokens, int *n_tokens,int flag);
TOKENS GTokenizer_QWEN3::Encode(const std::string& sText, bool encode_bos, bool encode_eos) { return HF_Tokenizer::Encode(sText, encode_bos, encode_eos); }

int GTokenizer::nVocab(int flag) const {
    // assert(vocab.size() >= 0);
    if (flag < 0)
        return vocab.size();

    if (!isDialect) {
        return (int)(vocab.size());
    } else {
        assert(!mapT2T.empty());
        return (int)(mapT2T.size());
    }
}

int GTokenizer::UpdateUniqueTokens(const TOKENS& tokens, int flag) {
    assert(isDialect);
    int nMost = vocab.size();
    // mapT2T.clear();
    // dialect.resize(nMost, 0);

    for (auto tok : tokens) {
        assert(tok >= 0 && tok < nMost);
        if (mapT2T.find(tok) != mapT2T.end()) {
            continue;
        }
        mapT2T[tok] = mapT2T.size();
        // ++dialect[id];
    }
    int nUnique = mapT2T.size();

    invT2T.clear();
    for (const auto& [x, y] : mapT2T) {
        invT2T[y] = x;
    }
    return nUnique;
}

bool GTokenizer::isInRange(const int* inp, size_t nz, int flag) {
    int t0 = min(0, S.bos), t1 = nVocab();  // some token maybe -1 in some case
    for (size_t i = 0; i < nz; i++, inp++) {
        if (*inp == S.bos)
            continue;
        if (*inp < 0 || *inp > t1)
            return false;
    }
    return true;
}

std::string GTokenizer::decode_one(int prev_token, int token) const {
    const std::string& piece = T2STR(token);  // vocab[token];
    // if following BOS token, sentencepiece decoder strips any leading whitespace
    if (prev_token == S.bos && piece[0] == ' ') {
        return piece.substr(1);
    }
    // return byte piece for byte fallback tokens (<0x00>, <0x01>, ..., <0xFF>)
    if (byte_fallback_start >= 0 && token >= byte_fallback_start && (token - byte_fallback_start) < 256) {
        return byte_pieces[token - byte_fallback_start];
    }
    return piece;
}

static const char* LLM_KV_GENERAL_NAME         = "general.name";
static const char* LLM_KV_GENERAL_ARCHITECTURE = "general.architecture";
static const char* LLM_KV_GENERAL_FILE_TYPE    = "general.file_type";
static const char* LLM_KV_VOCAB_SIZE           = "%s.vocab_size";
static const char* LLM_KV_CONTEXT_LENGTH       = "%s.context_length";
static const char* LLM_KV_EMBEDDING_LENGTH     = "%s.embedding_length";

static const char* LLM_KV_BLOCK_COUNT                 = "%s.block_count";
static const char* LLM_KV_FEED_FORWARD_LENGTH         = "%s.feed_forward_length";
static const char* LLM_KV_ATTENTION_HEAD_COUNT        = "%s.attention.head_count";
static const char* LLM_KV_ATTENTION_LAYERNORM_RMS_EPS = "%s.attention.layer_norm_rms_epsilon";
static const char* LLM_KV_ROPE_DIMENSION_COUNT        = "%s.rope.dimension_count";
static const char* LLM_KV_ROPE_FREQ_BASE              = "%s.rope.freq_base";  // TODO load in llama.cpp
static const char* LLM_KV_ROPE_SCALE_LINEAR           = "%s.rope.scale_linear";
static const char* LLM_KV_ATTENTION_HEAD_COUNT_KV     = "%s.attention.head_count_kv";

static const char* LLM_KV_TOKENIZER_MODEL      = "tokenizer.ggml.model";
static const char* LLM_KV_TOKENIZER_LIST       = "tokenizer.ggml.tokens";
static const char* LLM_KV_TOKENIZER_TOKEN_TYPE = "tokenizer.ggml.token_type";
static const char* LLM_KV_TOKENIZER_SCORES     = "tokenizer.ggml.scores";
static const char* LLM_KV_TOKENIZER_MERGES     = "tokenizer.ggml.merges";
static const char* LLM_KV_TOKENIZER_BOS_ID     = "tokenizer.ggml.bos_token_id";
static const char* LLM_KV_TOKENIZER_EOS_ID     = "tokenizer.ggml.eos_token_id";
static const char* LLM_KV_TOKENIZER_UNK_ID     = "tokenizer.ggml.unknown_token_id";
static const char* LLM_KV_TOKENIZER_SEP_ID     = "tokenizer.ggml.seperator_token_id";
static const char* LLM_KV_TOKENIZER_PAD_ID     = "tokenizer.ggml.padding_token_id";

// { LLM_KV_DICT_VAE_LAYERS,               "dict.vae.layers"       },
// { LLM_KV_DICT_LATENT_DIM,                  "%s.dict_latent_dim"},
static const char* LLM_KV_DICT_VAE_LAYERS = "dict.vae.layers";
static const char* LLM_KV_DICT_LATENT_DIM = "%s.dict_latent_dim";

static const char* arch_str = "gruai";  // llm_arch_from_string
static char keybuf[512];
const char* kv(const char* key) {
    snprintf(keybuf, 512, key, arch_str);
    return keybuf;
};

#ifdef __USE_DICTVAE__
string DictVAE::__repr__(string& suffix, string& prefix, int flag) {
    char buf[5012]     = "\0";
    const char* _ops[] = {
        "ONLY_LOAD",
        "RND_GRAD",
        "LOAD_GRAD,",
        "LOAD_GRAD_norm",
    };
    const char* tab = prefix.c_str();
    sprintf(buf + strlen(buf), "\n%s[%s]:resi=%d tpNorm=%d opOut=\"%s\" nLevel=%d\n", prefix.c_str(), "DictVAE", (int)(reserve_x), tpNorm, _ops[opOut], nLevel);

    _T_repr_(tok_embeddings, tab, buf);
    _T_repr_(_norm.w, tab, buf);
    _T_repr_(_norm.b, tab, buf);
    _T_repr_(_output.w, tab, buf);
    _T_repr_(_output.b, tab, buf);
    _T_repr_(out_u, tab, buf);
    _T_repr_(out_d, tab, buf);
    _T_repr_(out_v, tab, buf);
    if (nLevel > 0) {
        // sprintf(buf+strlen(buf),"%s\tdims=",tab);

        string s = "\n", p = prefix + "\t";
        auto vae = MAEC[0];
        sprintf(buf + strlen(buf), "%s  [%s] x %ld\tdims=", tab, vae->name.c_str(), MAEC.size());
        for (auto dim : dims) {
            sprintf(buf + strlen(buf), "%d ", dim);
        }
        sprintf(buf + strlen(buf), "%s", vae->__repr__(s, p, 0x0).c_str());
    }
    // sprintf(buf+strlen(buf),"\n");

    sprintf(buf + strlen(buf), "%s", suffix.c_str());
    if (flag > 0)
        _INFO("%s", buf);
    return buf;
}

DictVAE::DictVAE(Fish* dolphin, int flag) : VariationaAE(), dolphin(dolphin) {
    assert(dolphin->isValid());
    config = dolphin->config;
    // isDialect = config.dict_dialect == "on";
    isSVD = config.dict.logits == "svd";
    if (dolphin->wikis.size() > 0)
        wiki_tutor = dolphin->wikis[0];
    // assert(wiki_tutor!=nullptr);

    _norm.Init(dolphin);
    _output.Init(dolphin);
    reserve_x  = true;
    isMirror   = false;
    lama_embed = config.nEmbed();

    latent_dim = config.nEmbed();
    if (dolphin->config.nabla > 3)
        assert(0);
    if (!dolphin->config.dict.vae_dims.empty()) {
        // if(dolphin->config.nabla==3){
        dims = {(int)config.nEmbed(), 256};
        // dims = {config.nEmbed(), 1024, 256};
        // dims = {config.nEmbed(),1024,256,64};       //little difference with {config.nEmbed(),1024,256,128}
        nLevel     = dims.size() - 1;
        latent_dim = dims[nLevel];
        _INFO("%s symmetric=%d resi=%d tpNorm=%d opOut=%d nLevel=%d dims= ", __func__, (int)(isMirror), (int)(reserve_x), tpNorm, opOut, nLevel);
    } else { /**/
        if (dolphin->config.wiki_actor != "copy") {
            if (DEBUG.dict_latent_dim > 0)
                latent_dim = DEBUG.dict_latent_dim;
        }
        _INFO("%s latent_dim=%d Dialect=%s", __func__, latent_dim, "OFF");  // isDialect?"ON":"OFF"
    }
    if (dolphin->config.wiki_actor != "copy") {
        // dolphin->config.nEmbed() = latent_dim;   //Reset n_embd just like nLayerX
        // dolphin->config.SetHead(latent_dim);   // ???????
    }
    for (auto dim : dims) {
        _INFO("%d ", dim);
    }
    _INFO("\n");
}

void DictVAE::InitVAE(int flag) {
    if (nLevel == 0) {
    } else if (nLevel >= 1) {
        isLoadTokenEmbed = true;
        InitMAEC(dolphin->GetGGCTX(), dims);
        // hVarCoder hCoder = std::make_shared<VarCoder>(dolphin->GetGGCTX(), config.nEmbed(), latent_dim);
        // MAEC.push_back(hCoder);
        // encoder = TENSO(dolphin->GetGGCTX(), typNUMBER::F32, config.nEmbed(), latent_dim);
        // decoder = TENSO(dolphin->GetGGCTX(), typNUMBER::F32, latent_dim, config.nEmbed());
    }
}

void DictVAE::CreateEmbeddings(int flag) {
    assert(dolphin != nullptr);
    int n_embd = latent_dim, n_out = hDict->nVocab();
    // auto lama = dolphin->GetRawModel( );
    auto ctx = dolphin->GetGGCTX();
    if (nLevel == 0) {
    } else {
        const int last_dim = dims[dims.size() - 1];
        if (isLoadTokenEmbed) {
            const int n1 = isMirror ? n_embd : last_dim;
            if (opOut == RND_GRAD) {
                _norm.w   = GT(this, typNUMBER::F32, {n1});
                _output.w = GT(this, typNUMBER::F32, {n1, n_out});
            } else if (opOut == LOAD_GRAD_norm) {
                _output.w = GT(this, typNUMBER::F32, {n1, n_out});
            }
            return;
        }
    }
    int group      = config.Get({"model_v0", "target_group"}, 1);
    tok_embeddings = GT(this, typNUMBER::F32, {n_embd, n_out});
    _norm.w        = GT(this, typNUMBER::F32, {n_embd});
    if (!isSVD) {
        if (false) {  // TO_DO maybe useful
            _output.w = tok_embeddings;
        } else {
            if (group == 1)
                _output.w = GT(this, typNUMBER::F32, {n_embd, n_out});
            else {
                assert(n_embd % group == 0);
                _output.w = GT(this, typNUMBER::F32, {n_embd / group, n_out});
            }
        }

    } else {
        out_u = GT(this, typNUMBER::F32, {lo_rank, n_embd});
        out_v = GT(this, typNUMBER::F32, {lo_rank, n_out});
        out_d = GT(this, typNUMBER::F32, {lo_rank, lo_rank});
    }
}

hGTensor DictVAE::Embed2Output(void* ctx, hGTensor t33, int flag) {
    hGTensor tOutput = nullptr;
#ifdef _TENSOR_G_
#else
    int group  = config.Get({"model_v0", "target_group"}, 1);
    int n_embd = latent_dim, n_out = n_vocab, n_tokens = t33->ne[1], g_embd = n_embd / group;
    size_t nb0 = t33->nb[0], offset = 0;
    assert(nb0 == 4);
    assert(n_embd % group == 0);
    if (_output.w != nullptr) {  // 1024 32000
        if (group > 1) {
            if (false) {  // expert version
                for (int i = 0; i < group; i++) {
                    hGTensor embd   = ggml_view_2d(ctx, t33, g_embd, n_tokens, t33->nb[1], nb0 * i * g_embd);             // ne0,ne1,nb1,offset
                    hGTensor w      = ggml_view_2d(ctx, _output.w, g_embd, n_vocab, _output.w->nb[1], nb0 * i * g_embd);  // ne0,ne1,nb1,offset
                    hGTensor expert = ggml_mul_mat(ctx, w, embd);
                    // wB = _repeat(ctx,wB,expert);
                    tOutput = i == 0 ? expert : ggml_add(ctx, tOutput, expert);
                }
            } /*else{
                 assert(n_vocab%group==0);
                 int ne1 = n_vocab/group;
                 for(int i=0;i<group;i++){
                     hGTensor embd = ggml_view_2d(ctx, t33, g_embd, n_tokens, t33->nb[1], nb0*i*g_embd);  //ne0,ne1,nb1,offset
                     hGTensor w = ggml_view_2d(ctx, _output.w, g_embd, ne1,_output.w->nb[1], offset);  //ne0,ne1,nb1,offset
                     offset += tELEM(w)*nb0;
                     hGTensor expert = ggml_mul_mat(ctx, w, embd);
                     // wB = _repeat(ctx,wB,expert);
                     tOutput = i==0 ? expert : ggml_concat(ctx,tOutput,expert,0);
                 }
             }*/
            hGTensor embd = ggml_reshape_3d(ctx, t33, n_embd / group, group, n_tokens);
            strcpy(embd->name, "");
            ;
            gTN(embd, "%s_group%d", t33->name, group);
            embd = ggml_permute(ctx, embd, 0, 2, 1, 3);
            assert(_output.w->ne[0] == n_embd / group);
            hGTensor w = ggml_reshape_3d(ctx, _output.w, _output.w->ne[0], n_vocab / group, group);
            tOutput    = ggml_mul_mat(ctx, w, embd);
            tOutput    = ggml_cont(ctx, ggml_permute(ctx, tOutput, 0, 2, 1, 3));
            tOutput    = ggml_reshape_2d(ctx, tOutput, n_vocab, n_tokens);  // n_vocab, n_tokens
        } else
            tOutput = ggml_mul_mat(ctx, _output.w, t33);
    } else {
        hGTensor dv  = ggml_mul_mat(ctx, out_d, out_v);
        hGTensor svd = ggml_mul_mat(ctx, out_u, dv);
        tOutput      = ggml_mul_mat(ctx, svd, t33);
    }

    gTN(tOutput, "_output.w");
    // assert_shape_2d(t34, n_vocab, N*n_batch);
#endif
    return tOutput;
}

void DictVAE::Update_0(struct random_normal_distribution* rnd, int flag) {
#ifdef _TENSOR_G_
#else
    const uint32_t n_embd = config.nEmbed();
    auto lama             = dolphin->GetRawModel();
    if (isLoadTokenEmbed) {
        bool isParam = false;
        // get tensors from llama_model (possibly mmapped)
        tok_embeddings = llama_get_model_tensor(lama, TN(LLM_TENSOR_TOKEN_EMBD));
        if (isParam)
            nParams += tELEM(tok_embeddings);
        _norm.w = llama_get_model_tensor(lama, TN(LLM_TENSOR_OUTPUT_NORM));
        if (isParam)
            nParams += tELEM(_norm.w);
        _output.w = llama_get_model_tensor(lama, TN(LLM_TENSOR_OUTPUT));
        if (isParam)
            nParams += tELEM(_output.w);
    } else {
        auto ctx = dolphin->GetGGCTX();

        dolphin->InitGensor(ctx, tok_embeddings, TN(LLM_TENSOR_TOKEN_EMBD), rnd);
        dolphin->InitGensor(ctx, _norm.w, TN(LLM_TENSOR_OUTPUT_NORM), rnd);
        if (_output.w != nullptr) {
            if (_output.w != tok_embeddings)
                dolphin->InitGensor(ctx, _output.w, TN(LLM_TENSOR_OUTPUT), rnd);
        } else {
            dolphin->InitGensor(ctx, out_u, "out_u", rnd);
            dolphin->InitGensor(ctx, out_v, "out_v", rnd);
            dolphin->InitGensor(ctx, out_d, "out_d", rnd);
        }
    }
    // ggml_tensor_dequant(ctx_build,gensor,typNUMBER::F32);
    if (0) {
        assert_shape_2d(tok_embeddings, config.nEmbed(), n_vocab);
        assert_shape_1d(_norm.w, config.nEmbed());
        assert_shape_2d(_output.w, config.nEmbed(), n_vocab);
    } else {
    }
#endif
}

void DictVAE::Update_1(struct random_normal_distribution* rnd, int flag) {
    const uint32_t n_embd = config.nEmbed();
#ifdef __USE_GGML__
    bool isParam = false;
    // get tensors from llama_model (possibly mmapped)
    auto lmodel    = dolphin->GetRawModel();
    tok_embeddings = llama_get_model_tensor(lmodel, TN(LLM_TENSOR_TOKEN_EMBD));  // TN(LLM_TENSOR_TOKEN_EMBD)
    if (isParam)
        dolphin->nParams += tELEM(tok_embeddings);
    switch (opOut) {
        case ONLY_LOAD:
            _norm.w   = llama_get_model_tensor(lmodel, TN(LLM_TENSOR_OUTPUT_NORM));
            _output.w = llama_get_model_tensor(lmodel, TN(LLM_TENSOR_OUTPUT));
            break;
        case LOAD_GRAD_norm:  // bug@Optimizer::ggml_train
            _norm.w = llama_get_model_tensor(lmodel, TN(LLM_TENSOR_OUTPUT_NORM));
            assert(_norm.w->type == typNUMBER::F32);
            ggml_set_param(dolphin->GetGGCTX(), _norm.w);
            dolphin->nParams += tELEM(_norm.w);

            dolphin->InitGensor(dolphin->GetGGCTX(), _output.w, TN(LLM_TENSOR_OUTPUT), rnd);
            break;
        case LOAD_GRAD:  // bug!!!
            _norm.w = llama_get_model_tensor(lmodel, TN(LLM_TENSOR_OUTPUT_NORM));
            if (_norm.w->type != typNUMBER::F32)
                Gensor2float(dolphin->GetGGCTX(), _norm.w);
            ggml_set_param(dolphin->GetGGCTX(), _norm.w);
            dolphin->nParams += tELEM(_norm.w);
            _output.w = llama_get_model_tensor(lmodel, TN(LLM_TENSOR_OUTPUT));
            if (_output.w->type != typNUMBER::F32) {
                _output.w->data = Gensor2float(dolphin->GetGGCTX(), _output.w);
                _output.w->type = typNUMBER::F32;
            }
            ggml_set_param(dolphin->GetGGCTX(), _output.w);
            dolphin->nParams += tELEM(_output.w);
            break;
        case RND_GRAD:
            dolphin->InitGensor(dolphin->GetGGCTX(), _norm.w, TN(LLM_TENSOR_OUTPUT_NORM), rnd);
            dolphin->InitGensor(dolphin->GetGGCTX(), _output.w, TN(LLM_TENSOR_OUTPUT), rnd);
            break;

        default:
            assert(0);
    }
    assert(tok_embeddings != nullptr && _norm.w != nullptr && _output.w != nullptr);
    // ggml_tensor_dequant(ctx_build,gensor,typNUMBER::F32);
    if (0) {
        assert_shape_2d(tok_embeddings, config.nEmbed(), n_vocab);
        assert_shape_1d(_norm.w, config.nEmbed());
        assert_shape_2d(_output.w, config.nEmbed(), n_vocab);
    }
    int i = 0;
    for (auto map : MAEC) {
        std::string name = TN(LLM_DICT_DOWN, i);  //"dict.0.down.weight"
        dolphin->InitGensor(dolphin->GetGGCTX(), map->encode, TN(LLM_DICT_DOWN, i), rnd);
        if (map->decode != nullptr)
            dolphin->InitGensor(dolphin->GetGGCTX(), map->decode, TN(LLM_DICT_UP, i), rnd);
        i++;
    }

    assert(gensors.size() == 0);
#endif
}

void CDict_CHAR::LoadVocab(const char* model_path, int flag) {
    assert(strlen(model_path) == 0 || std::filesystem::exists(model_path));
    string word;
}

void VariationaAE::save_gguf(struct gguf_context* fctx, int flag) {
#ifdef _TENSOR_G_
#else
    if (MAEC.size() == 0)
        return;
    int nLay = MAEC.size() + 1;
    assert(nLay >= 2);
    gguf_set_arr_data(fctx, kv(LLM_KV_DICT_VAE_LAYERS), GGUF_TYPE_INT32, dims.data(), nLay);
    for (auto coder : MAEC) {
        gguf_add_tensor(fctx, coder->encode);
        if (coder->decode != nullptr)
            gguf_add_tensor(fctx, coder->decode);
    }
#endif
}

//  llama.cpp/examples/tokenize/tokenize.cpp
CDict_LLAMA::CDict_LLAMA(Fish* nlp_, int flag) : DictVAE(nlp_, flag) {}
#endif

// to test tokenizer
int Fish_token(CLI_params& config) {
    config.wiki_actor     = "copy";
    config.common.n_batch = 1;
    arrHWIKI wikis        = WIKI::MakeInstance("wikis", config, 0x0);

    hFISH fish = Fish::MakeInstance("Token_", config, wikis, MODEL_ROLE::COMMON, 0x110);

    hTokenizer hTok = std::make_shared<GTokenizer>(fish.get());  //
    // GTokenizer_WordPiece has some bug, need more time!
    // hTokenizer hTok = std::make_shared<GTokenizer_WordPiece>(fish.get());    //  [11233,1237,0,278,9100,3254]
    /*
        {12518,262,7523,318,1016,866,11}    llama.cpp
        {12514,1168,5793,2087,270,5143,2900}    GPT2
        {11228,35,1236,35,2760,2654,35,278,35,9095,35,3252}    Mistral-v0.2
    */
    std::string prompt = "when the smoke is going down";  //
    // prompt = "你相信这样的传说吗？";
    // prompt = "觉非所明，因明立所；所既妄立，生汝妄能";
    TOKENS ids                 = hTok->Encode(prompt);
    std::string decoded_prompt = hTok->Decode(ids);
    assert(prompt == decoded_prompt);

    if (0) {
        std::locale::global(std::locale());
        std::wifstream file("./tests/tokens_1.txt");
        file.imbue(std::locale(""));
        if (!file) {
            std::cerr << "Error: Unable to open input file." << std::endl;
            return 1;
        }

        // Read the entire file content into a single wide string
        std::wstringstream buffer;
        buffer << file.rdbuf();
        std::wstring input_text = buffer.str();
        std::wcout << input_text << std::endl;

        // Tokenize the input text
        auto r = hTok->Encode(input_text);
        std::wcout << "===== START=====" << std::endl;
        for (auto& x : r) {
            std::wcout << x << std::endl;
        }
        std::wcout << "===== END ======" << std::endl;
    }
    return 666;
}

GTokenizer_CHARset::GTokenizer_CHARset(Fish* nlp_, const std::vector<char>& charset_, int flag) : GTokenizer(nlp_, flag), charset(charset_) {
    if (charset.empty()) {
        charset = std::vector<char>({'_', '\n', ' ', '!', '$', '&', '\'', ',', '-', '.', '3', ':', ';', '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H',
                                     'I', 'J',  'K', 'L', 'M', 'N', 'O',  'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c', 'd',
                                     'e', 'f',  'g', 'h', 'i', 'j', 'k',  'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z'});  // hack
    }
    assert(charset.size() > 0);
    assert(vocab.empty());
    int vocab_size = charset.size(), i = 0;
    for (auto c : charset) {
        string word{c};
        vocab[word] = (int)vocab.size();
        mapC2T[c]   = i++;
        // vocab.push_back(word);
    }
    S._mask  = 0;
    S._noise = 0;
    // scores = (float*)malloc(vocab_size * sizeof(float));
}

std::string GTokenizer_CHARset::Decode(const TOKENS& tokens, bool skip_pad, bool skip_special_tokens) const {
    string info = "";
    for (auto tok : tokens) {
        if (tok == S._mask)
            continue;
        char a = charset[tok];
        info += a;
    }
    return info;
}

std::vector<TOKEN_ID> GTokenizer_CHARset::Encode(const std::string& text, bool encode_bos, bool encode_eos) {
    std::vector<TOKEN_ID> tokens;
    tokens.resize(text.size());
    STR2T(text.c_str(), text.size(), tokens);
    return tokens;
}

int GTokenizer_CHARset::STR2T(const char* txt, int txt_len, std::vector<TOKEN_ID>& btch, int flag) {
    int n_tokens = 0, nMost = btch.size();
    assert(txt_len <= nMost);
    char* a = (char*)(txt);
    for (int i = 0; i < txt_len; i++, a++) {
        TOKEN_ID t = mapC2T[*a];
        assert(t >= 0 && t < vocab.size());
        btch[i] = t;
        n_tokens++;
    }
    return n_tokens;
}
std::string GTokenizer_CHARset::T2STR(TOKEN_ID tok, int flag) const {
    assert(tok >= 0 && tok < 256);
    string a = string(1, (char)tok);
    return a;
};

inline JSON _make_msg_(const std::string& role, const std::string& content) { return JSON::object{{"role", role}, {"content", content}}; }

/* should replace with jinja.GetSysPrompt */
std::string CHAT_SAMPLER::toChatML(const std::vector<ChatML_samp>& lines, int flag) {
    std::string result;
    for (const auto& line : lines) {
        // jinja_.GetSysPrompt(const std::string &prompt_0);

        result += "<|im_start|>" + line.role + "\n";
        if (line.role == "assistant") {
            if (enable_thinking) {
                result += "\n\n";
            } else {
                result += "<think>\n\n</think>\n\n";
            }
        }
        result += line.content + "<|im_end|>\n";
    }
    return result;
}

static string SYSTEM_GUIDE_bool =
    ("You will be given a passage from Wikipedia and a yes/no question about it. "
     "Decide whether the correct answer to the question is yes or no, based on the passage. "
     "Reply 'true' if the answer is yes and 'false' if the answer is no. "
     "Reply with that single word only.\n\n"
     "Guidelines:\n"
     "- Use the passage as the main evidence. Use general knowledge only to interpret it.\n"
     "- If the passage describes the opposite of what the question asks, or says it is not the case, the answer is false.\n"
     "- Pay attention to negations, exceptions, and qualifiers such as \"only\", \"never\", \"at least\".");

/**
The exact behavior can vary based on model version, configuration, and prompt design
1. enable_thinking
    If ask "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n": The model generates a response starting with <think>(internal thinking) because that's how
it was trained for reasoning tasks If ask "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n": The model sees that the "thinking"
part (<think>followed by \n\n</think>\n\n) is already provided​ in the prompt The model interprets this as: the assistant has already done its thinking, and
now it's at the point of producing the final answer Since the thinking is complete (marked by </think>), the model just continues with the actual response.

2. For raw prompt(like "hello") alone without <|im_start|> / <|im_end|> / `` template markers
Qwen3’s tokenizer + generation pipeline doesn’t detect a valid chat turn boundary
The model falls into:auto-completing random internal reasoning tokens spitting out garbled thought fragments, repeated words, nonsense rambling
it’s trying to "continue raw text" instead of "respond to user chat"
 */
bool JINJA::InitPromptTemplate(bool enable_thinking, CLI_params* hConfig, int flag) {
    string sTemplate;
    hConfig->ARG<std::string>("chat_template", sTemplate);
    if (!sTemplate.empty()) {
        prompt_template_        = sTemplate;
        system_prompt_template_ = sTemplate;
        return true;
    }
    // enable_thinking = hConfig->model.enable_thinking;
    system_prompt_template_ = "<|im_start|>system\n%s<|im_end|>\n";  // %s=>system guide
    if (enable_thinking) {                                           // load the "thinking" versions of the templates
        prompt_template_ = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n";
        system_prompt_template_ += prompt_template_;
        // system_prompt_template = "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n";
    } else {  // load the standard versions of the templates
        prompt_template_ = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        // string sX =
        //     "You are a strict yes/no classifier. Answer ONLY with the single word 'yes' or 'no'. Do not explain, do not add punctuation, do not add any other "
        //     "text.";
        system_prompt_template_ += prompt_template_;
        // system_prompt_template = "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    }
    string user_info;
    auto jGen = hConfig->jConfig["generate"];
    if (jGen.find("template") != jGen.end()) {
        user_info               = jKV(jGen, {"template"}, user_info);
        prompt_template_        = user_info;
        system_prompt_template_ = user_info;
    }

    return true;
}
/**
 * Context:
Persian (Farsi) is one of the Western Iranian languages... [your passage here] ...

Question: Do Iran and Afghanistan speak the same language?
Answer strictly with 'yes' or 'no':<|im_end|>

Yes, adding that "Context:" label and structuring the question will very likely improve accuracy—but the reason is not that Qwen3 has a special hard-coded
preference for the literal word "Context." The benefit comes from clearer instruction following and reduced ambiguity, not from a magic keyword.
 */

bool CHAT_SAMPLER::Init(CLI_params* hConfig, const JSON& jConfig, int flag) {
    // dry.leastDup = dry.maxDup;   //only for debug
    if (jConfig.find("generate") == jConfig.end())
        return false;

    auto jGen = jConfig["generate"];
    if (jGen.find("max_seq_len") != jGen.end())
        nSeqLimit = jKV(jConfig, {"generate", "max_seq_len"}, nSeqLimit);  // "gpt", "max_seq_len"
    else {
        nSeqLimit = hConfig->n_ctx();
    }
    if (jGen.find("max_seq_len") != jGen.end())
        nSeqRecommend = jKV(jConfig, {"generate", "seq_len"}, nSeqRecommend);
    else {
        nSeqRecommend = hConfig->n_ctx();
    }
    test_every = jKV(jConfig, {"generate", "eval-every"}, test_every);  //"train", "gpt-every"
    int n      = -1;
    hConfig->ARG("chat_topk", n);
    if (n > 0) {
        top_k = n;
    } else
        top_k = jKV(jConfig, {"generate", "top_k"}, top_k);
    float a = -1.0;
    hConfig->ARG("chat_temperature", a);
    if (a > 0) {
        temperature_ = a;
    } else
        temperature_ = jKV(jConfig, {"generate", "temperature"}, temperature_);
    prompt               = jKV(jConfig, {"generate", "prompt"}, prompt);
    most_hua             = jKV(jConfig, {"generate", "most-hua"}, most_hua);
    jinja_.system_guide_ = jKV(jConfig, {"generate", "system_guide"}, jinja_.system_guide_);
    isPrefixBlank        = jKV(jConfig, {"generate", "isPrefixBlank"}, isPrefixBlank);
    string key           = "";
    key                  = "MD_" + jKV(jConfig, {"generate", "method"}, key);
    STR2ENUM(key, tpZhuomo);

    if (nSeqLimit <= 0)
        nSeqLimit = KOIFISH_LITE_CHAT_LIMIT;

    
    return true;
}

bool CHAT_SAMPLER::OnArch(MODEL_ARCH arch, int flag) {
    switch (arch) {
        case MD_QWEN:
        case MD_AR_QWEN:
            mode = enable_thinking ? CHAT_MODE::CHATML_THINK : CHAT_MODE::CHATML_ASSIST;
            //  Diffusion LMs do bidirectional iterative denoising, not left‑to‑right autoregressive decoding, do not require AR-style chat templates.
            jinja_.prompt_template_        = "%s";
            jinja_.system_prompt_template_ = "%s";

            if (nSeqRecommend <= 0) {  // should be {"generate","seq_len"}
                nSeqLimit     = 256;
                nSeqRecommend = 256;
            } else {
                nSeqLimit = nSeqRecommend;
            }
            assert(nSeqRecommend > 0);
            top_p = 1.0;
            break;
        case NTP_QWEN38_STRATA:
            jinja_.onlyUser = false;
            nSeqLimit       = 65536;
            if (test_every > 0)
                mode = enable_thinking ? CHAT_MODE::CHATML_THINK : CHAT_MODE::CHATML_ASSIST;
            break;
        default:
            if (test_every > 0)
                mode = enable_thinking ? CHAT_MODE::CHATML_THINK : CHAT_MODE::CHATML_ASSIST;
            break;
    }
    return true;
}

void CHAT_SAMPLER::Dump(int typ, int flag) const {
    _INFO("[Chat] topK=%d topP=%g T=%g\n", top_k, top_p, temperature_);
    
    _INFO("[Dup] len=[%d-%d] penalty=%g*%g^\n", dry.leastDup, dry.maxDup, dry.multiplier, dry.base);
}

GTokenizer_STRATA::GTokenizer_STRATA(Fish* dolphin, int flag) : HF_Tokenizer(dolphin, flag) {
    name = "TOKENIZER_STRATA";
    // config    = dolphin->config;
    // isDialect = config.dict.tpDialect == DIALECT_TYPE::DIALECT_on;

    // if (dolphin->config.model.isLoadCard()) {
    //     bool bRet = this->InitFromFiles(dolphin, flag);
    // }
    int nCurrentVocab = this->nVocab();
    if (nCurrentVocab != dolphin->config.model.pad_vocab_size) {
        _WARN("GTokenizer nVocab mismatch! \"vocab_size\"(in config.json)=%d.", dolphin->config.model.pad_vocab_size);
    }
}

TOKENS GTokenizer_STRATA::Encode(const std::string& sText, bool encode_bos, bool encode_eos) {
    TOKENS tokens = HF_Tokenizer::Encode(sText, encode_bos, encode_eos);
    return tokens;
}

int HF_Tokenizer::SomeTests(int type, int flag) {
    string prompt = "<|im_end|>";  //"1+1=2?"
    char buf[KOIFISH_CHAT_LIMIT64];
    //  \n<|im_start|>assistant\n<think>\n\n</think>\n\n
    sprintf(buf, "<|im_start|>user\n%s<|im_end|>",
            "Persian (/ˈpɜːrʒən, -ʃən/), also known by its endonym Farsi (فارسی fārsi (fɒːɾˈsiː) ( listen)), is one of the Western Iranian languages within "
            "the Indo-Iranian branch of the Indo-European language family. It is primarily spoken in Iran, Afghanistan (officially known as Dari since 1958), "
            "and Tajikistan (officially known as Tajiki since the Soviet era), and some other regions which historically were Persianate societies and "
            "considered part of Greater Iran. It is written in the Persian alphabet, a modified variant of the Arabic script, which itself evolved from the "
            "Aramaic alphabet.do iran and afghanistan speak the same language?");
    prompt                   = buf;
    bool skip_special_tokens = true;
    TOKENS cur               = Encode(prompt);
    string sBack             = Decode(cur, skip_special_tokens);
    if (prompt != sBack) {
        _ERROR("[INPUT] failed to encode prompt=\n\"%s\" sBack=\n\"%s\"", prompt.c_str(), sBack.c_str());
    }
    _INFO("\n[PROMPT] %ld tokens \"%s\"", cur.size(), prompt.c_str());

    return 0x0;
}

/**
 * 1. "vocab" & "added_tokens"
 *  vocab Produced by the tokenizer algorithm during pretraining (BPE, SentencePiece, WordPiece, etc.).
 *  "added_tokens" is extra tokens for the training(for example: Chat tokens: <|im_start|>, <|im_end|>...),
 *      "added_tokens" has richer info than vocab(simple map str to id)
 * But in Rust/C++ tokenizer backend, Both sources are merged into a single trie or hashmap! Encoding and decoding don’t care where a token came from
 * 2. In qwen2/3
 *  The fist of "vocab" is "!", last="â½Ĺ": 151642
 *  Pad the vocab size to 151,936! 151936=187×128, the rest of the vocab is just empty rows in the embedding matrix, not missing tokens.
 * 3. "merges" is the “assembly instructions” for the BPE vocabulary.
 */
bool HF_Tokenizer::InitFromFiles(Fish* dolphin, int flag) {
    assert(dolphin != nullptr);
    fPath fRoot = dolphin->config.model.dirTokenizer, pathTokenJson = fRoot / "tokenizer.json";
    // assert(filesystem::exists(fRoot));
    assert(empty());
    if (!fs::exists(pathTokenJson)) {
        _WARN("[Token] InitFrom Invalid Files=\"%s\"!", pathTokenJson.c_str());
        return false;
    }
    try {
        JSON j = JSON::load(pathTokenJson);  //  /home/cys/rnd/lic/Models/Qwen3-0.6B/tokenizer.json
        if (j.empty()) {
            _WARN("[Tokenset] HF_Init - failed to open tokenizer.json@\"%s\"\n", pathTokenJson.c_str());
            return false;
        }

        JSON jVocab, jAddedTokens;
        int nV0 = 0;
        if (j.contains("model") && j["model"].contains("vocab")) {
            jVocab = j["model"]["vocab"];
            nV0    = jVocab.size();
        }

        if (dolphin->isModel({MD_QWEN, MD_AR_QWEN})) {
            JSON jNoise = JSON::parse(
                R"({
                "id": 151666,
                "content": "<noise>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
                })");
            bool isNeedNoise = true;
            if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
                for (const auto& item : j["added_tokens"]) {
                    std::string c    = item.value("content", "");
                    int id           = item.value("id", -1);
                    bool single_word = item.value(
                        "single_word", false);  //  false​ — It does not require word boundaries. Would match even if it sits adjacent to other  characters
                    bool special = item.value("special", false);  //  true​ — Treated as an indivisible control token:
                    bool lstrip  = item.value("lstrip", false);
                    bool rstrip  = item.value("rstrip", false);
                    bool normalized =
                        item.value("normalized", false);  // false​ — Match against the raw​ input, not the normalized version. So if the tokenizer has a
                                                          // Normalizer (lowercasing, unicode NFC, etc.), that step is bypassed for this token.
                    if (c.empty() || id == -1)
                        continue;
                    if (c == "<noise>") {
                        isNeedNoise = false;
                    }
                }
                if (isNeedNoise) {
                    j["added_tokens"].push_back(jNoise);
                }
            }
        }
        if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
            jAddedTokens = j["added_tokens"];
            nAddedToken  = jAddedTokens.size();
            // assert(nAdded==28);
        }
        std::ifstream fc(fRoot / "tokenizer_config.json");  // dolphin->config.model.sTokenConfigPath
        bool clean_up_spaces = false;
        if (fc.is_open()) {
            std::stringstream ss_jc;
            ss_jc << fc.rdbuf();
            JSON jc = JSON::parse(ss_jc.str());
            if (jc.contains("chat_template")) {
                dolphin->config.chat_sampler->jinja_.Init(dolphin, jc["chat_template"].get<std::string>());
            } else {
                dolphin->config.chat_sampler->jinja_.Init(dolphin, fRoot / "chat_template.jinja", true);
            }

            clean_up_spaces       = jc.value("clean_up_tokenization_spaces", false);
            j["config_overrides"] = jc;
        } else {
            _WARN("[Tokenset] HF_Init - failed to open tokenizer_config.json@%s\n", fRoot.c_str());
        }
        if (!load_from_json_str(j.dump()))
            return false;

        set_clean_up_tokenization_spaces(clean_up_spaces);
        InitVocab(pathTokenJson);
#ifndef NDEBUG
        // SomeTests(0x0);
#endif
        return true;
    } /*catch (JSON::parse_error& ex) {
        _INFO("[Tokenizer] Failed @%s! ERR=%s \n", pathTokenJson.c_str(), ex.what());
        return false;
        // std::cerr << "parse error at byte " << ex.byte << std::endl;
    }*/
    catch (...) {
        _ERROR("[Tokenizer] Failed @%s!\n", pathTokenJson.c_str());
        assert(0);
        return false;
    }
};

bool GTokenizer_STRATA::InitFromFiles(Fish* dolphin, int flag) {
    NEED_SOME_REFACTOR;
    // QWen38_strata* strata = dynamic_cast<QWen38_strata*>(dolphin);
    // assert(strata != nullptr);
    // std::filesystem::path dTokenFolder = strata->dPackFolder / "tokenizer";
    std::filesystem::path dTokenFolder;
    string sNull = "", info;

    int nV0 = 0, nMerge0 = 0;
    std::map<std::string, int> special_ids;
    assert(empty());
    try {
        JSON jTmp = JSON::load(dTokenFolder / "tokenizer.json");
        info      = jKV(jTmp, {"model"}, info);  //  a byte-level BPE in the GPT-2 style
        assert(info == "gpt2" && jTmp["pre"] == "qwen35");
        nV0     = jKV(jTmp, {"vocab_size"}, nV0);                             // 248320,
        nMerge0 = jKV(jTmp, {"n_merges"}, nMerge0);                           // 247587,
        for (const auto [txt, jItem] : jTmp["special_ids"].object_items()) {  //  "tokenizer.ggml.eos_token_id": 248046,
            int id = jItem.get<int>();
            assert(id > 0 && id < nV0);
            S.mapS2T[txt] = (TOKEN_ID)id;
        }
        assert(!jTmp.contains("added_tokens"));

        JSON jVocab = JSON::load(dTokenFolder / "vocab.json");  //  "!": 0, "\"": 1, "#": 2,
        if (nV0 != jVocab.size()) {
            _WARN("tokenizer.json says vocab_size=%d, but vocab.json has %ld", nV0, jVocab.size());
        }
        Json jHF = {
            {{"version", "1.0"},
             {"model",
              {
                  {"type", "BPE"},
                  {"vocab", jVocab},
              }}},
        };
        // jHF["added_tokens"] = jAddedTokens;
        // jHF["config_overrides"] = jc;

        /**
         * "merges.txt" Only for BPE-based models, but it is increasingly being replaced by the tokenizer.json format! This is a more comprehensive, single-file
         solution that bundles everything needed to run a tokenizer: the algorithm, the vocabulary, the merge rules, and the full pipeline configuration.
         * std::vector<std::string> merges;
         */

        bool clean_up_spaces = false;
        if (!load_from_json_str(jHF.dump()))
            return false;

        set_clean_up_tokenization_spaces(clean_up_spaces);
        InitVocab(dTokenFolder);
        if (!S.Init(dTokenFolder / "token_type.json", vocab))
            return false;

        dolphin->config.chat_sampler->jinja_.Init(dolphin, dTokenFolder / "chat_template.jinja", true);

        return true;
    } catch (...) {
        _ERROR("[GTokenizer_STRATA] Failed @%s!\n", dTokenFolder.c_str());
        assert(0);
        return false;
    }
};

//  SpecialTokens are metadata that defines the enc/dec rules
bool TOKEN_Special::Init(CSTRING& jTypeFile, const MAP_VOCAB& vocab, int flag) {
    /**
         *  0: LLAMA_TOKEN_TYPE_UNDEFINED (Undefined)
            1: LLAMA_TOKEN_TYPE_NORMAL (A regular subword token)
            2: LLAMA_TOKEN_TYPE_UNKNOWN (The token used for unknown words)
            3: LLAMA_TOKEN_TYPE_CONTROL (A special control token, like <|im_start|> or <|eot_id|>)
            4: LLAMA_TOKEN_TYPE_USER_DEFINED (A token added by the user)
            5: LLAMA_TOKEN_TYPE_UNUSED (An unused token slot)
            6: LLAMA_TOKEN_TYPE_BYTE (A token representing a raw byte)*/
    std::vector<int> types;
    JSON jType = JSON::load(jTypeFile);
    types      = J_getArray<int>(jType);

    std::vector<std::pair<std::string, TOKEN_ID>> all_lits, always_lits;
    if (!types.empty()) {
        for (auto [txt, id] : vocab) {
            int ty = types[id];
            if (ty == 3 || ty == 4) {
                mapS2T[txt] = id;
                all_lits.push_back({txt, id});
                if (ty == 4)  // LLAMA_TOKEN_TYPE_USER_DEFINED
                    always_lits.push_back({txt, id});
                else  //  LLAMA_TOKEN_TYPE_CONTROL
                    control_tokens_.push_back(txt);
                max_special_len_ = std::max(max_special_len_, txt.size());
            }
        }
    }
    always_.Build(std::move(always_lits));
    special_.Build(std::move(all_lits));
    return true;
}

void LiteralSet::Build(std::vector<std::pair<std::string, TOKEN_ID>> lits) {
    // Longest literal first, or `<|im_end|>` could match a shorter prefix of itself.
    std::stable_sort(lits.begin(), lits.end(), [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    for (auto& v : by_first) v.clear();
    empty = true;
    for (auto& [s, id] : lits) {
        if (s.empty())
            continue;
        by_first[(uint8_t)s[0]].push_back({s, id});
        empty = false;
    }
}

bool LiteralSet::Find(std::string_view text, size_t from, size_t& start, size_t& len, TOKEN_ID& id) const {
    for (size_t p = from; p < text.size(); ++p) {
        for (const Lit& l : by_first[(uint8_t)text[p]]) {
            if (text.size() - p >= l.s.size() && std::memcmp(text.data() + p, l.s.data(), l.s.size()) == 0) {
                start = p;
                len   = l.s.size();
                id    = l.id;
                return true;
            }
        }
    }
    return false;
}