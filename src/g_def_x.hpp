/**
 *  SPDX-FileCopyrightText: 2018-2026 Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  \brief globl macro & error code
 *  \author Yingshi Chen
 */

#pragma once

//  PyTorch's ignore_index - "skip loss for this position"
#define KOIFISH_TOKEN_IGNORE_INDEX = -100

// Some constants
#define KOIFISH_MOST_LOG 5120
#define KOIFISH_MOST_NAME 512
#define KOIFISH_MAX_PROBE_LEN 5120
#define KOIFISH_MOST_PROBE_TI 32
#define KOIFISH_LITE_CHAT_LIMIT 1024
#define KOIFISH_CHAT_LIMIT64 65536

#define KOIFISH_OK 0x0
//  ERR code of exit
#define KOIFISH_INTERNAL_EXCEPTION -10
#define KOIFISH_INTERNAL_ERR -11
#define KOIFISH_INVALID_ARGS -20
#define KOIFISH_INVALID_ARGS_MODEL -21
#define KOIFISH_EMPTY_JSON_CONFIG -22
#define KOIFISH_INVALID_JSON_CONFIG -23

#define KOIFISH_OUTOF_GPUMEMORY -100
#define KOIFISH_OUTOF_CPUMEMORY -101
#define KOIFISH_MISS_MEMBLOCK -110

#define KOIFISH_ZERO_PARAMETERS -200
#define KOIFISH_NULL_FISH -210

#define KOIFISH_LOAD_TOKENIZER -300
#define KOIFISH_LOAD_PRETOKENFILE -301
#define KOIFISH_LOAD_TOKENFILE_HEADER -302
#define KOIFISH_LOAD_TOKENSET_GLOB -310
#define KOIFISH_LOAD_SHARD_NULL -320
#define KOIFISH_LOAD_ARROW_ERROR -330

#define KOIFISH_SAFETENSOR_ERROR -400
#define KOIFISH_SAFETENSOR_SAVE -401
#define KOIFISH_SAFETENSOR_LOAD -402
#define KOIFISH_SAFETENSOR_SERIAL -403

#define KOIFISH_TILL_ERROR -500
#define KOIFISH_TILL_FUNCTION -510

#define KOIFISH_INVALID_GSET -600
#define KOIFISH_INVALID_NAG -601
#define KOIFISH_INVALID_D2E -700

#define KOIFISH_QUANT_ERR -701

#define KOIFISH_CUDA_CHECK -800

#define KOIFISH_UNSUPPORTED_DATATYPE -1000
#define KOIFISH_GRAD_EXPLODE -1100

#define KOIFISH_DATASET_EMPTY -1300
#define KOIFISH_DATALOADER_EMPTY -1310

#define KOIFISH_COLLATE_ERROR -1400
#define KOIFISH_COLLATE_1SAMP -1401

#define KOIFISH_PROBER_ERROR -1500
#define KOIFISH_PROBER_INJECT -1501

#define KOIFISH_BLAS_UNALIGN -2000
#define KOIFISH_BLAS_ERROR -2001
#define KOIFISH_RMS_PARAMS -2100

#define KOIFISH_TENSOR_PARTIAL -3000

#define KOIFISH_OPT_ERROR -5000
#define KOIFISH_ADAMW_MV -5100
#define KOIFISH_ADAMW_D2E_ARRNORM -5110
#define KOIFISH_INVALID_LOSS -5200

#define KOIFISH_CHAT_ERROR -6000
#define KOIFISH_INVALID_PROMPT -6100

#define KOIFISH_DECISION_ERROR -7000
#define KOIFISH_FEATURE_NULL -7100
#define KOIFISH_HIDDEN_NULL -7110

#define KOIFISH_EXIT_DEBUG -10000
#define KOIFISH_EXIT_SYNC_DEVICE -10100
#define KOIFISH_EXIT_SYNC_STREAM -10101
#define KOIFISH_EXIT_OUT_CLS -10200
#define KOIFISH_EXIT_PRINT -10300

// 其名为鲲
#define KOIFISH_CKP_DEFAULT_NAME "fish.kun"
// Some macro
#define CEIL_DIV(M, N) (((M) + (N) - 1) / (N))

#define BIT_SET(val, flag) ((val) |= (flag))
#define BIT_RESET(val, flag) ((val) &= (~(flag)))
#define BIT_TEST(val, flag) (((val) & (flag)) == (flag))
#define BIT_IS(val, flag) (((val) & (flag)) != 0)

#define BYTE_bit(byt, k) (((byt) >> (7 - (k))) & 0x1)

#define BIT_STREAM_SET(char_arr, n) ((char_arr)[(n) / 8] |= (1 << (7 - ((n) % 8))))
#define BIT_STREAM_CLEAR(char_arr, n) ((char_arr)[(n) / 8] &= ~(1 << (7 - ((n) % 8))))
#define BIT_STREAM_GET(char_arr, n) (((char_arr)[(n) / 8] >> (7 - ((n) % 8))) & 1)

#define MEM_CLEAR(mem, size) memset((mem), (0x0), (size))

#define UNUSED(x) (void)(x)

#define CHILD_0909_WIKIS
#define CHILD_1218_GRAD  //

#define CHILD_1012_CACHE true

// #define THREAD_TILE_M 16U
// #define THREAD_TILE_N 16U
#define THREAD_TILE_M 8U
#define THREAD_TILE_N 8U
// #define THREAD_TILE_M 4U
// #define THREAD_TILE_N 4U

#define NOT_IMPLEMENTED throw std::logic_error(std::string("Not implemented in ") + __func__ + " at " __FILE__ ":" + std::to_string(__LINE__))

#define NEED_SOME_REFACTOR throw std::logic_error(std::string("Need some refactor ") + __func__ + " at " __FILE__ ":" + std::to_string(__LINE__))

#ifndef NDEBUG
#define nout printf
#define INSPECT_THIS INSPECT inspect(this);

#define DEBUG_HERE                      \
    do {                                \
        volatile int __debug_break = 0; \
        (void)__debug_break;            \
    } while (0);
#define DEBUG_MARKER(msg)                           \
    do {                                            \
        std::cout << "DEBUG: " << msg << std::endl; \
    } while (0);
#else  // Eliminated in release builds
#define nout(...)
#define INSPECT_THIS

#define DEBUG_HERE ((void)0);
#define DEBUG_MARKER(msg) ((void)0);
#endif

enum MODEL_ARCH {
    _X_,
    //  next-token prediction(autoregressive transformer with causal attention)
    NLP_GPT2,
    NLP_GPT2_char,
    NLP_LLAMA,
    NLP_BITNET,
    NLP_MISTRAL,
    NLP_MAMBA,

    NTP_QWEN2,
    NTP_QWEN3,
    NTP_QWEN38_STRATA,
    NTP_DEEPSEEK,

    NTP_GUPPY,  // Need redesign after 20260715

    NLP_MOE,  //???

    // Decision Model
    DECISION_MAISUI,

    // Time Series
    TIME_MAKOU,

    // MASK Diffusion language model
    MD_QWEN,  // MASK Diffusion model(QWEN structure with bidirectional attention)
    MD_AR_QWEN,
    // NLP_SCORE_char,

    IMAGE_SCORE_,

    VIDEO_SCORE,

    SAM_
};