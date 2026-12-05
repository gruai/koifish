/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  Quantizer is much more subtle & complex than most people think. It refects the essence of our world, just like quantum mechanics
 *
 *  \brief Some quant kernels
 *  \author Yingshi Chen
 */

#include <math_constants.h>

#include <cmath>

#include "../../../Manifold/Optimizer.hpp"
#include "../../../Shoal/Fish.hpp"
#include "../../../Tensor/GTensor.hpp"
#include "../../../Tensor/GeQuant.hpp"
#include "../../../Utils/GST_MemBuffer.hpp"
#include "../PackedQ.hpp"
#include "../cuda_common.h"
#include "../g_float.hpp"
#include "operator.cuh"
#include "utils.cuh"

//  One thread per Group(defined in TASKA_quant)
template <typename KernelType, typename Typ, typename... Args>
void T1pG(KernelType kernel, const TASKA_quant<Typ>& taska, Args&&... args) {
    assert(taska.isValid());
    kernel<<<taska.grid3, taska.block3, taska.smem, taska.stream>>>(taska, std::forward<Args>(args)...);
}

/*
 weight is the dequant value
    $W^q = \text{clamp}\left( \left\lfloor \frac{W}{s} \right\rceil + z, \, q_{\min}, \, q_{\max} \right)$ and $z = \left\lfloor -\frac{W_{\min}}{s}
 \right\rceil$


*/
template <class Typ>
__global__ void CU_GamaBack_1(const TASKA_quant<Typ> tasq, const Typ* inp, const Typ* deltaIn, const Typ* weight, Typ* gW, int nSample, int flag) {
    int tid = threadIdx.x, idG = blockIdx.x * blockDim.x + tid;  // M = tasq.nG, N = tasq.lG;
    if (idG >= tasq.nG)
        return;  // guard
    // inp[3072]    deltaIn[1024]
    size_t offset = idG * tasq.lG;
    int nRow = offset / tasq.nIn, nCol = offset % tasq.nIn;
    float sumX = 0.0, sumWX = 0.0, step = tasq.step[idG];
    for (int i = 0; i < nSample; i++) {
        const Typ* x0     = inp + nCol + i * tasq.nIn;
        const Typ* delta0 = deltaIn + nRow + i * tasq.nOut;
        const Typ* w0     = weight + offset;
        for (int k = 0; k < tasq.lG; k++, x0++, w0++) {
            sumX += CU_T2Float(delta0) * CU_T2Float(x0);
            sumWX += CU_T2Float(delta0) * CU_T2Float(w0) * CU_T2Float(x0);
        }
    }
    gW[idG]           = -sumX * step / nSample;  //  gradinet of zero
    gW[idG + tasq.nG] = sumWX / step / nSample;  //  gradinet of scale
}
/*
    weight is the quant value
    qid = std::round((a + zero) / step )    $W^q = \text{clamp}\left( \left\lfloor \frac{W + z}{s} \right\rceil , \, q_{\min}, \, q_{\max} \right)$ where
   $z=-W_{min}$
*/
template <class Typ>
__global__ void CU_GamaBack_2(const TASKA_quant<Typ> tasq, const Typ* inp, const Typ* deltaIn, const Typ* weight, Typ* gW, int nSample, int flag) {
    int tid = threadIdx.x, idG = blockIdx.x * blockDim.x + tid;  // M = tasq.nG, N = tasq.lG;
    if (idG >= tasq.nG)
        return;  // guard
    // inp[3072]    deltaIn[1024]
    size_t offset = idG * tasq.lG;
    int nRow = offset / tasq.nIn, nCol = offset % tasq.nIn;
    float sumX = 0.0, sumWX = 0.0, step = tasq.step[idG], zero = tasq.zero[idG];
    for (int i = 0; i < nSample; i++) {
        const Typ* x0     = inp + nCol + i * tasq.nIn;
        const Typ* delta0 = deltaIn + nRow + i * tasq.nOut;
        const Typ* w0     = weight + offset;
        for (int k = 0; k < tasq.lG; k++, x0++, w0++) {
            sumX += CU_T2Float(delta0) * CU_T2Float(x0);
            sumWX += CU_T2Float(delta0) * (CU_T2Float(w0) + zero) / step * CU_T2Float(x0);
        }
    }
    gW[idG]           = -sumX / nSample;  //  gradinet of zero
    gW[idG + tasq.nG] = sumWX / nSample;  //  gradinet of scale
}

void GamaBack_v0(const TASKA_quant<floatX>& tasq, hGTensor inp, hGTensor deltaIn, floatX* wX, floatX* gW, size_t nToken, int flag) {
    /*T1pG*/
    if (flag == 1)
        CU_GamaBack_1<floatX><<<tasq.grid3, tasq.block3, tasq.smem, tasq.stream>>>(tasq, ToX(inp), ToX(deltaIn), wX, gW, (int)nToken, 0x0);  // 3072->1024
    else
        CU_GamaBack_2<floatX><<<tasq.grid3, tasq.block3, tasq.smem, tasq.stream>>>(tasq, ToX(inp), ToX(deltaIn), wX, gW, (int)nToken, 0x0);  // 3072->1024
}

template <class Typ>
__global__ void CU_ternary2X_(const TASKA_quant<Typ> taska, const hBITARR quants, Typ* mat0, int seed) {
    int tid = threadIdx.x, idrow = blockIdx.x * blockDim.x + tid, M = taska.nG, N = taska.lG, bit = 0;
    if (idrow >= M)
        return;  // guard

    size_t offset = idrow * N;
    Typ* x0       = mat0 + offset;
    floatGama sR = 1.0, sC = 1.0, t0 = (Typ)(0);
    if (taska.rc_normal > 0) {
        sR = taska.gamaRow[idrow];
    }
    floatGama ta = taska.zero[idrow] * sR, tb = taska.step[idrow] * sR;
    // T ta = CU_Float2T<T>(average, seed), tb = CU_Float2T<T>(-average, seed);
    hBITARR tern = (hBITARR)(quants + (idrow * N) / 8);
    for (int k = 0; k < N; k += 8, tern++) {
        unsigned char tbyte = *tern;
        // #pragma unroll
        for (int bpos = 0; bpos < 8; bpos++, x0++) {
            // int idx = idrow * N + k + bpos;
            // if (idx == 0) {
            //     int debug = 0;
            // }
            bit = BYTE_bit(tbyte, bpos);  //(tbyte >> (7-bpos)) & 0x1;
            // *x0 = bit ? ta : t0;          // binary quant after Implicit RELU
            *x0 = bit ? ta : tb;
            // *x0 = bit ? (bpos%2==1 ? ta : tb) : t0;      // would explode
        }
    }
}

/**
 *  quants/mat0     [1024, 2048]
 *  zeros/scales    [8,2048]
 */
template <class Typ>
__global__ void CU_Q42X_awq(const TASKA_quant<Typ> taska, const Q4_8* zeros, const half* scales, const Q4_8* quants, Typ* mat0, int flag) {
    int tid = threadIdx.x, idrow = blockIdx.x, bit = 0, M = taska.nOut, N = taska.nIn, npt = N / blockDim.x;  // n-data per thread
    if (idrow >= M)
        return;  // guard
    if (npt % 8 != 0) {
        assert(0);
    }  // for Q4_8
    size_t offset        = idrow * N + tid * npt;
    Typ* x0              = mat0 + offset;
    const Q4_8* q_row    = quants + offset / 8;
    const half* scale8   = scales + idrow / 128 * N + tid * npt;  // 0.007359  0.009537  0.006248  0.007618  0.007339  0.006413  0.007534  0.006657
    const Q4_8* zero_row = zeros + (idrow / 128 * N + tid * npt) / 8;
    int32_t q8[8], z8[8];  //[7,7,3,11,4,12,10,15.0]   [7.0   8.0   7.0   8.0   6.0   8.0   8.0   8.0]
    for (int k = 0; k < npt / 8; k++, scale8 += 8) {
        CU_I2Q4_unpack(q_row[k], q8);
        CU_I2Q4_unpack(zero_row[k], z8);
        // if (idrow == M - 1 && tid * npt + k * 8 == N - 8) {
        //     DEBUG_HERE;
        // }
        for (int i = 0; i < 8; i++, x0++) {
            float g0 = (q8[i] - z8[i]) * (float)(scale8[i]);
            *x0      = (Typ)g0;  // CU_Float2T<T>(g0, seed);
        }
    }
}

// Deprecated
template <class T>
__global__ void CU_Q42X_RTN(floatGama* gamas, const hBITARR quants, T* mat0, int M, int N, int rc_normal, int seed) {
    int tid = threadIdx.x, idrow = blockIdx.x, bit = 0, npt = N / blockDim.x;
    if (idrow >= M)
        return;  // guard

    size_t offset      = idrow * N + tid * npt;
    T* x0              = mat0 + offset;
    hBITARR q_row      = quants + offset / 2;
    floatGama* gamaCol = gamas + M + tid * npt;
    floatGama sR = 1.0, sC = 1.0, zero = gamas[M + N + idrow * 2], step = gamas[M + N + idrow * 2 + 1];
    // zero += step/(floatGama)(2.0);
    if (rc_normal > 0) {
        sR = gamas[idrow];
    }
    for (int k = 0; k < npt / 2; k++, x0 += 2) {
        BIT_8 id0 = ((q_row[k]) >> 4) & 0x0F, id1 = (q_row[k]) & 0x0F;
        floatGama g0 = (zero + step * (floatGama)id0) * sR, g1 = (zero + step * (floatGama)id1) * sR;
        if (rc_normal == 1) {  //  NORMAL_MODE::SINKHORN
            g0 *= gamaCol[2 * k];
            g1 *= gamaCol[2 * k + 1];
        }
#ifdef USE_FP8_BASELINE
        assert(0 && "Not implemented for FP8 baseline yet");
#else
        *x0       = g0;  // CU_Float2T<T>(g0, seed);
        *(x0 + 1) = g1;  // CU_Float2T<T>(g1, seed);
#endif
    }
}

template <class Typ, int nQuant>
__global__ void CU_Q128toX_(const TASKA_quant<Typ> taska, const BIT_128* quants, Typ* mat0, int seed);

//  wFQ contains quant values but still stored in float format(not int/bit format!)
template <class Typ, int nQuant>
__global__ void CU_FQUANT_128_(const TASKA_quant<Typ> taska, const Typ* baseW, Typ* wFQ, int seed) {
    int tid = threadIdx.x, idrow = blockIdx.x * blockDim.x + tid, M = taska.nG, N = taska.lG;
    if (idrow >= M)
        return;  // guard

    size_t offset = idrow * N;
    Typ* x0       = wFQ + offset;
    // const BIT_128* q128 = quants + offset / nQuant;
    floatGama sR = 1.0, sC = 1.0, zero = taska.zero[idrow], step = taska.step[idrow];
    // float avg = (float)(taska.average[idrow]);
    if (taska.rc_normal > 0) {
        sR = taska.gamaRow[idrow];
    }

    int32_t qq[nQuant];
    for (int k = 0; k < N / nQuant; k++, x0 += nQuant) {
        // if (nQuant == 32) {
        //     UNPACK_128to4_UNSIGNED_(q128 + k, qq);
        // } else if (nQuant == 64) {
        //     UNPACK_128to2_UNSIGNED_(q128 + k, qq);
        // } else if (nQuant == 128) {
        //     UNPACK_128to1_UNSIGNED_(q128 + k, qq);
        // } else {
        //     assert(0);
        // }
        if (idrow == 0) {
            DEBUG_HERE;
        }
        for (int i = 0; i < nQuant; i++) {
            Typ w = baseW[offset + k * nQuant + i], s = (Typ)(taska.distill.lenda);
            float toq = (float)((w + zero) / step);
            qq[i]     = std::round(toq) + taska.qBias;
            if (qq[i] < taska.qMin) {
                qq[i] = taska.qMin;
            }
            if (qq[i] > taska.qMax) {
                qq[i] = taska.qMax;
            }
            floatGama g0 = (step * (floatGama)(qq[i] - taska.qBias) - zero) * sR;
            if (!CU_isValidF(&g0)) {  // extra mask
                DEBUG_HERE;
            }
            // x0[i] = w;
            // if (w != g0) {
            //     x0[i] = g0;
            // }
            x0[i] = g0;  // CU_Float2T<Typ>(g0, seed);
            // if (taska.distill.lenda > 0.0) {
            //     x0[i] = g0 * ((floatX)1.0 - s) + w * s;
            // }
        }
    }
}

floatX* GTensor::GetDataX(int flag, const string& sX) {
    if (data == nullptr)
        return nullptr;
    hOptimizer hOPT = hFish_->GetOptimizer();
    hLearnSKDU hAR_ = hOPT->hAR_quant;
    size_t dT4B = CU_T4B_SMALL, smemPB = 1024 * sizeof(float);
    size_t nEle = size();
    floatX* wX  = ToX(gBUFF->tmpTernary);  //(floatX*)(data);
    int nRow = ne[0], nCol = ne[1];
    if (hRef_ != nullptr) {
        nRow = hRef_->ne[0], nCol = hRef_->ne[1];
        DEBUG_HERE;
    }

    switch (type) {
        case typNUMBER::Q4: {
            // wX = ToX(gBUFF->tmpTernary);
            assert(gBUFF->tmpTernary->size() >= nEle);
            if (hOPT->hAR_quant != nullptr)
                hQuant_->params.distill.lenda = hOPT->DistillRate(0x0);
            dT4B = Q_nThreadOfBlock(nCol, 4);
            if (hQuant_->isRTN()) {
                if (hQuant_->params.type == RTNf) {
                    CU_Q42X_NF4<floatX><<<nRow, dT4B, 0, main_stream>>>(gama_T(), hBITARR(data), wX, nRow, nCol, disq.rc_normal, 42);
                } else if (hQuant_->params.type == RTN) {
                    // CU_Q42X_RTN<floatX><<<nRow, dT4B, 0, main_stream>>>(gama_T(), hBITARR(data), wX, spGroup[0], spGroup[1], disq.rc_normal, 42);
                    TASKA_quant<floatX> task_q(this, hQuant_, main_stream);  //, BLOCK_at_GROUP
                    if (DEBUG.verFakeQuant >= 0) {
                        T1pG(CU_FQUANT_128_<floatX, 32>, task_q, (floatX*)shadoW, wX, 0x0);
                        // PrintTensor<floatX>("shadoW", (floatX*)shadoW, true, nRow, nCol, ne[2], ne[3], -1);
                    } else {  // only reserve for older version
                        T1pG(CU_Q128toX_<floatX, 32>, task_q, (BIT_128*)(data), wX, 0x0);
                    }
                } else {  // AWQ
                    hQuant_->params.blockAt = BLOCK_at_ROW;
                    TASKA_quant<floatX> task_q(this, hQuant_, main_stream);
                    // Print(name, 0, -1);
                    // qZero->Print("qzero", 0, -1);
                    // qScale->Print("scale", 0, -1);
                    // CU_Q42X_zs_v0<floatX><<<nGroup, dT4B, 0, main_stream>>>(TO<Q4_8>(qZero), TO<half>(qScale), (Q4_8*)(data), wX, nGroup, ldGroup / 8);

                    T1pG(CU_Q42X_awq<floatX>, task_q, TO<Q4_8>(qZero_), TO<half>(qScale_), (Q4_8*)(data), wX, 0x0);
                    // CU_Q42X_awq_v0<floatX><<<task_q.grid3, task_q.block3, 0, main_stream>>>(TO<Q4_8>(qZero), TO<half>(qScale), (Q4_8*)(data), wX, task_q.nIn,
                    // task_q.nOut);
                }
            } else if (hQuant_->params.type == KV_PolarQuant) {
                assert(0);
            } else  // looking uo table
                CU_Q42X_lut<floatX><<<nRow, dT4B, 0, main_stream>>>(gama_T(), hBITARR(data), wX, nRow, nCol, disq.rc_normal, 42);
            // gBUFF->tmpTernary->Print(sX.empty() ? name : sX, 0x0, -1, nRow * nCol);
        } break;
        case typNUMBER::Q3: {
            // wX = ToX(gBUFF->tmpTernary);
            assert(gBUFF->tmpTernary->size() >= nEle);
            dT4B = Q_nThreadOfBlock(nCol, 3);  // 1 byre for 4 quant
            if (hQuant_->isRTN()) {
                if (hQuant_->params.isNormalFloat) {
                    CU_Q32X_NF3<floatX><<<nRow, dT4B, 0, main_stream>>>(gama_T(), hBITARR(data), wX, nRow, nCol, disq.rc_normal, 42);
                } else
                    CU_Q32X_RTN<floatX><<<nRow, dT4B, 0, main_stream>>>(gama_T(), hBITARR(data), wX, nRow, nCol, disq.rc_normal, 42);
            } else
                CU_Q32X_<floatX><<<nRow, dT4B, 0, main_stream>>>(gama_T(), hBITARR(data), wX, nRow, nCol, disq.rc_normal, 42);
            // gBUFF->tmpTernary->Print(sX.empty() ? name : sX, 0x0, -1, nRow*nCol);
        } break;
        case typNUMBER::BOOL1:
        case typNUMBER::T_BINARY:
        case typNUMBER::T_SIGN: {
            // wX = ToX(gBUFF->tmpTernary);
            if (hOPT->hAR_quant != nullptr)
                hQuant_->params.distill.lenda = hOPT->DistillRate(0x0);
            TASKA_quant<floatX> task_q(this, hQuant_, main_stream);
            if (type == typNUMBER::T_SIGN) {
                if (DEBUG.verFakeQuant >= 0) {
                    T1pG(CU_FQUANT_128_<floatX, 64>, task_q, (floatX*)shadoW, wX, 0x0);
                    // PrintTensor<floatX>("shadoW", (floatX*)shadoW, true, nRow, nCol, ne[2], ne[3], -1);
                } else {  // only reserve for older version
                    T1pG(CU_Q128toX_<floatX, 64>, task_q, (BIT_128*)(data), wX, 0x0);
                }
            } else {
                T1pG(CU_Q128toX_<floatX, 128>, task_q, (BIT_128*)(data), wX, 0x0);
            }

            // PrintTensor<floatX>("deQuant", wX, true, nRow, nCol, ne[2], ne[3], -1);
        } break;
        case typNUMBER::Q2: {
            // wX = ToX(gBUFF->tmpTernary);
            assert(gBUFF->tmpTernary->size() >= nEle);
            dT4B = Q_nThreadOfBlock(nCol, 2);  // 1 byre for 4 quant
            if (hQuant_->isRTN()) {
                CU_Q22X_RTN<floatX><<<nRow, dT4B, 0, main_stream>>>(gama_T(), hBITARR(data), wX, nRow, nCol, disq.rc_normal, 42);
            } else
                CU_Q22X_<floatX><<<nRow, dT4B, 0, main_stream>>>(gama_T(), hBITARR(data), wX, nRow, nCol, disq.rc_normal, 42);
            // gBUFF->tmpTernary->Print(sX.empty() ? name : sX, 0x0, -1, nRow*nCol);
        } break;

        /*case typNUMBER::T_BINARY: Deprecate!
        case typNUMBER::T_BINARY_3:
            if (DEBUG.T_ternary == 1) {          // each weight(floatX) is {-1,0,1}, no need to extract
            } else if (DEBUG.T_ternary == -1) {  // each weight {-1,0,1}
                return nullptr;
            } else {  // extract each weight {-1,0,1} to floatX
                wX = ToX(gBUFF->tmpTernary);
                TASKA_quant<floatX> task_q(this, hQuant, main_stream, BLOCK_at_GROUP);
                T1pG(CU_ternary2X_<floatX>, task_q, (hBITARR)(data), wX, 0x0);
                // CU_ternary2X_v0<floatX><<<CEIL_DIV(nRow, dT4B), dT4B, 0, main_stream>>>(gama_T(), hBITARR(data), wX, nRow, nCol, 1);
                SYNC_STREAM();
                if (flag == -1)
                    gBUFF->tmpTernary->Print(sX.empty() ? name : sX, 0x0, -1);
            }

            // PrintTensor<floatX>("wX", wX, true, nRow, nCol, ne[2], ne[3], -1);
            break;*/
        case typNUMBER::T_BINARY_TILE: {
            dim3 dBlock(THREAD_TILE_M * THREAD_TILE_N), dGrid(CEIL_DIV(nRow, THREAD_TILE_M), CEIL_DIV(nCol, THREAD_TILE_N));
            assert(nRow % THREAD_TILE_M == 0 && nCol % THREAD_TILE_N == 0);
            // wX              = ToX(gBUFF->tmpTernary);
            floatGama* gam_ = gama_T();  //
            CU_Tile2X_<floatX><<<dGrid, dBlock, smemPB, main_stream>>>(wX, gam_, 0.0, nRow, nCol, seed_);
            // SYNC_STREAM();
            if (flag == -1)
                gBUFF->tmpTernary->Print(sX.empty() ? name : sX, 0x0, -1);
        } break;
        case typNUMBER::F8E5M2: {
            // wX = ToX(gBUFF->tmpTernary);
            assert(gBUFF->tmpTernary->size() >= nEle);
            CU_F82Float<floatX><<<CEIL_DIV(nEle, CU_T4B_MIDDLE), CU_T4B_MIDDLE>>>((f8e5*)data, wX, nEle, 0, 0);
            break;
        }
        default:
            wX = (floatX*)(data);
            break;
    }
#ifndef NDEBUG
    if (DEBUG.check_tensor_quant == 666 && hQuant_ != nullptr) {  // check quant-error
        // PrintTensor<floatX>("deQuant", wX, true, nRow, nCol, ne[2], ne[3], -1);
        float err = CU_OFF_avg<floatX>((floatX*)shadoW, wX, size(), true);
        // assert(err < 0.3);
        lossQ = err;
        // _INFO("%s=%.5g\t\n", name, err);
    }
#endif
    assert(wX != nullptr);
    return wX;
}

// CUDA kernel for assigning points to clusters
template <typename T>
__global__ void CU_KMeans_asign(const T* data, const floatGama* centroids, int* assignments, int n, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    float min_dist = FLT_MAX, a = CU_T2Float(data + idx);
    int best_cluster = 0;
    for (int cluster = 0; cluster < k; cluster++) {
        float diff = fabs(a - (float)(centroids[cluster]));
        if (diff < min_dist) {
            min_dist     = diff;
            best_cluster = cluster;
        }
    }

    assignments[idx] = best_cluster;
}

template <typename T>
__global__ void CU_KMeans_update(const T* data, floatGama* centroids, const int* assignments, int* cluster_counts, int n, int k) {
    /*  Some bug here

        int cluster = blockIdx.x * blockDim.x + threadIdx.x;
        if (cluster >= k)
            return;

        centroids[cluster] = 0.0f, cluster_counts[cluster] = 0;
        for (int i = 0; i < n; i++) {
            if (assignments[i] == cluster) {
                atomicAdd(&centroids[cluster], (floatGama)CU_T2Float(data+i));
                atomicAdd(&cluster_counts[cluster], 1);
            }
        }
        // Compute new centroid (average)
        int count = cluster_counts[cluster];
        if (count > 0) {
            centroids[cluster] /= count;
        }*/
}

// row-scaling  2 thrshold
template <class T, int NUM_THREADS = CU_T4B_SMALL>
__global__ static void CU_ternary_2thrshold(floatGama* gama, T* mat, int M, int N, int update) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * NUM_THREADS + tid, ldJ = blockDim.x;
    float ta = 1.0, tb = (-1.0), t0 = 0.0;
    for (int j = tid; j < M; j += ldJ) {
        float sum_1 = 0.0f, sum_2 = 0.0f, a;
        int n_1 = 0, n_2 = 0;
        T* x0 = mat + j * N;
        for (int k = 0; k < N; k++) {
            a = CU_T2Float(x0 + k);
            if (a > 0) {
                sum_1 += a;
                n_1++;
            } else {
                sum_2 -= a;
                n_2++;
            }
        }

        // if (update == QUANT_ALG::W_SCALE) {
        // gama[j] = average;
        ta = n_1 == 0 ? t0 : (sum_1 / n_1), tb = n_2 == 0 ? t0 : (-sum_2 / n_2);
        // } else {
        //     gama[j] = 1.0f;
        // }
        T xa = (T)ta, xb = (T)tb;
        for (int k = 0; k < N; k++) {
            a = CU_T2Float(x0 + k);
            if (a > ta / 2)
                x0[k] = xa;
            else if (a < tb / 2)
                x0[k] = xb;
            else {
                x0[k] = k % 2 == 0 ? xa : xb;
            }
            // x0[k] = a > average / 2 ? ta : a < -average / 2 ? tb : t0;
        }
    }
    __syncthreads();
}

/*
template <class T>
__device__ inline void CU_ternary_row(floatGama* gama, T* row, int N, int update) {
    T ta = (T)1.0, tb = (T)(-1.0), t0 = (T)(0.0);
    float sum = 0.0f, a, average = 0.0f;
    for (int k = 0; k < N; k++) {
        a = CU_T2Float(row + k);
        sum += fabs(a);
    }
    average = (sum / (N)) + 1.0e-5;

    if (update == QUANT_ALG::W_SCALE) {
        // gama[idx] = average;
        ta = (T)(average), tb = (T)(-average);
    } else {
        // gama[idx] = 1.0f;
    }
    for (int k = 0; k < N; k++) {
        a = CU_T2Float(row + k);
        if (a > average / 2)
            row[k] = ta;
        else if (a < -average / 2)
            row[k] = tb;
        else {
            row[k] = k % 2 == 0 ? ta : tb;
        }
        // x0[k] = a > average / 2 ? ta : a < -average / 2 ? tb : t0;
    }
}*/
// row-scaling  & online update
template <class T>
__global__ void CU_ternary_online(T* mat, int M, int N, int seed) {
    int tid = threadIdx.x, idrow = blockIdx.x * blockDim.x + tid;
    if (idrow >= M)
        return;

    float sum = 0.0f, a, average = 0.0f;
    T* x0 = mat + idrow * N;
    for (int k = 0; k < N; k++) {
        a = CU_T2Float(x0 + k);
        sum += fabs(a);
    }
    average     = sum / N;
    float thrsh = average / 2;
    T ta = CU_Float2T<T>(average, seed), tb = CU_Float2T<T>(-average, seed);
    for (int k = 0; k < N; k++) {
        a = CU_T2Float(x0 + k);
        if (a > thrsh)
            x0[k] = ta;
        else if (a < -thrsh)
            x0[k] = tb;
        else {
            x0[k] = k % 2 == 0 ? ta : tb;
        }
        // x0[k] = a > average / 2 ? ta : a < -average / 2 ? tb : t0;
    }

    // __syncthreads();
}

// row-scaling  1 thrshold
template <class T>
__global__ void CU_X2ternary_(floatGama* gama, T* mat0, char* terns, int M, int N, int bpe, bool isOverwrite) {
    int tid = threadIdx.x, idrow = blockIdx.x * blockDim.x + tid, bit = 0;
    if (idrow >= M)
        return;  // guard
    CU_X2ternary_row(gama + idrow, mat0 + idrow * N, terns + (idrow * N) / 8, N, isOverwrite);

    // __syncthreads();
}

// row-scaling  1 thrshold
template <class T>
__global__ void CU_ternary2X_v0(floatGama* gama, const hBITARR terns, T* mat0, int M, int N, int seed) {
    int tid = threadIdx.x, idrow = blockIdx.x * blockDim.x + tid, bit = 0;
    if (idrow >= M)
        return;  // guard

    float average = gama[idrow];
    T* x0         = mat0 + idrow * N;
    if (average == 0) {
        memset(x0, 0x0, sizeof(T) * N);
        return;
    }
    T ta = (T)(average), tb = (T)(-average), t0 = (T)(0);
    // T ta = CU_Float2T<T>(average, seed), tb = CU_Float2T<T>(-average, seed);
    hBITARR tern = terns + (idrow * N) / 8;
    for (int k = 0; k < N; k += 8, tern++) {
        unsigned char tbyte = *tern;  // terns[(idrow * N + k) / 8];
#pragma unroll
        for (int bpos = 0; bpos < 8; bpos++, x0++) {
            // int idx = idrow * N + k + bpos;
            // if (idx == 0) {
            //     int debug = 0;
            // }
            bit = BYTE_bit(tbyte, bpos);  //(tbyte >> (7-bpos)) & 0x1;
            *x0 = bit ? ta : t0;          // binary quant after Implicit RELU
            // *x0 = bit ? ta : tb;
            // *x0 = bit ? (bpos%2==1 ? ta : tb) : t0;      // would explode
        }
    }

    // __syncthreads();
}

// rc_normal - row-scaling
template <class T>
__global__ void CU_Q42X_lut(floatGama* gamas, const hBITARR quants, T* mat0, int M, int N, int rc_normal, int seed) {
    int tid = threadIdx.x, idrow = blockIdx.x, bit = 0, npt = N / blockDim.x;
    if (idrow >= M)
        return;  // guard

    size_t offset  = idrow * N + tid * npt;
    T* x0          = mat0 + offset;
    hBITARR q_row  = quants + offset / 2;
    floatGama *lut = gamas + M + N + idrow * 16, *gamaCol = gamas + M + tid * npt;
    floatGama sR = 1.0, sC = 1.0;
    if (rc_normal > 0) {
        sR = gamas[idrow];
    }
    for (int k = 0; k < npt / 2; k++, x0 += 2) {
        BIT_8 id0 = ((q_row[k]) >> 4) & 0x0F, id1 = (q_row[k]) & 0x0F;
        floatGama g0 = lut[id0] * sR, g1 = lut[id1] * sR;
        if (rc_normal == 1) {  //  NORMAL_MODE::SINKHORN
            g0 *= gamaCol[2 * k];
            g1 *= gamaCol[2 * k + 1];
        }
        *x0       = CU_GAMA2T<T>(g0, seed);  // 0.00343
        *(x0 + 1) = CU_GAMA2T<T>(g1, seed);
    }
}

template <class T>
__global__ void CU_Q42X_NF4(floatGama* gamas, const hBITARR quants, T* mat0, int M, int N, int rc_normal, int seed) {
    int tid = threadIdx.x, idrow = blockIdx.x, bit = 0, npt = N / blockDim.x;
    if (idrow >= M)
        return;  // guard
    /*floatGama nf4[16]  = {-1.0f,
                          -0.6961928009986877f,
                          -0.5250730514526367f,
                          -0.39491748809814453f,
                          -0.28444138169288635f,
                          -0.18477343022823334f,
                          -0.09105003625154495f,
                          0.0f,
                          0.07958029955625534f,
                          0.16093020141124725f,
                          0.24611230194568634f,
                          0.33791524171829224f,
                          0.44070982933044434f,
                          0.5626170039176941f,
                          0.7229568362236023f,
                          1.0f};*/
    size_t offset      = idrow * N + tid * npt;
    T* x0              = mat0 + offset;
    hBITARR q_row      = quants + offset / 2;
    floatGama* gamaCol = gamas + M + tid * npt;
    floatGama sR = 1.0, sC = 1.0, *lut = gamas + M + N + idrow * 16;  // zero = gamas[M + N + idrow * 2], scale = gamas[M + N + idrow * 2 + 1];
    // zero += step/(floatGama)(2.0);
    if (rc_normal > 0) {
        sR = gamas[idrow];
    }
    for (int k = 0; k < npt / 2; k++, x0 += 2) {
        BIT_8 id0 = ((q_row[k]) >> 4) & 0x0F, id1 = (q_row[k]) & 0x0F;
        // floatGama g0 = (zero + nf4[id0] * scale) * sR, g1 = (zero + nf4[id1] * scale) * sR;
        floatGama g0 = lut[id0] * sR, g1 = lut[id1] * sR;
        if (rc_normal > 0) {
            g0 *= gamaCol[2 * k];
            g1 *= gamaCol[2 * k + 1];
        }
        *x0       = CU_GAMA2T<T>(g0, seed);
        *(x0 + 1) = CU_GAMA2T<T>(g1, seed);
    }
}

static constexpr uint8_t MASK_2BIT = 0x03;  // 00000011
template <class T>
__global__ void CU_Q22X_RTN(floatGama* gamas, const hBITARR quants, T* mat0, int M, int N, int rc_normal, int seed) {
    int tid = threadIdx.x, idrow = blockIdx.x, bit = 0, npt = N / blockDim.x;
    if (idrow >= M)
        return;  // guard

    size_t offset      = idrow * N + tid * npt;
    T* x0              = mat0 + offset;
    hBITARR q_row      = quants + offset / 4;
    floatGama* gamaCol = gamas + M + tid * npt;
    floatGama sR = 1.0, sC = 1.0, zero = gamas[M + N + idrow * 2], step = gamas[M + N + idrow * 2 + 1];
    // zero += step/(floatGama)(2.0);
    if (rc_normal > 0) {
        sR = gamas[idrow];
    }
    for (int k = 0; k < npt / 4; k++, x0 += 4) {
        BIT_8 id0    = static_cast<BIT_8>((q_row[k] >> 6) & MASK_2BIT);
        BIT_8 id1    = static_cast<BIT_8>((q_row[k] >> 4) & MASK_2BIT);
        BIT_8 id2    = static_cast<BIT_8>((q_row[k] >> 2) & MASK_2BIT);
        BIT_8 id3    = static_cast<BIT_8>((q_row[k]) & MASK_2BIT);
        floatGama g0 = (zero + step * (floatGama)id0) * sR, g1 = (zero + step * (floatGama)id1) * sR;
        floatGama g2 = (zero + step * (floatGama)id2) * sR, g3 = (zero + step * (floatGama)id3) * sR;
        if (rc_normal > 0) {
            g0 *= gamaCol[4 * k], g1 *= gamaCol[4 * k + 1];
            g2 *= gamaCol[4 * k + 2], g3 *= gamaCol[4 * k + 3];
        }
#ifdef USE_FP8_BASELINE
        assert(0 && "Not implemented for FP8 baseline yet");
#else
        *x0 = g0, *(x0 + 1) = g1;
        *(x0 + 2) = g2, *(x0 + 3) = g3;
#endif
    }
}
template <class T>
__global__ void CU_Q22X_(floatGama* gamas, const hBITARR quants, T* mat0, int M, int N, int rc_normal, int seed) {
    int tid = threadIdx.x, idrow = blockIdx.x, bit = 0, npt = N / blockDim.x;
    if (idrow >= M)
        return;  // guard

    size_t offset  = idrow * N + tid * npt;
    T* x0          = mat0 + offset;
    hBITARR q_row  = quants + offset / 4;
    floatGama *lut = gamas + M + N + idrow * 4, *gamaCol = gamas + M + tid * npt;
    floatGama sR = 1.0, sC = 1.0;
    if (rc_normal > 0) {
        sR = gamas[idrow];
    }
    for (int k = 0; k < npt / 4; k++, x0 += 4) {
        BIT_8 id0    = static_cast<BIT_8>((q_row[k] >> 6) & MASK_2BIT);
        BIT_8 id1    = static_cast<BIT_8>((q_row[k] >> 4) & MASK_2BIT);
        BIT_8 id2    = static_cast<BIT_8>((q_row[k] >> 2) & MASK_2BIT);
        BIT_8 id3    = static_cast<BIT_8>((q_row[k]) & MASK_2BIT);
        floatGama g0 = lut[id0] * sR, g1 = lut[id1] * sR;
        floatGama g2 = lut[id2] * sR, g3 = lut[id3] * sR;
        if (rc_normal > 0) {
            g0 *= gamaCol[4 * k], g1 *= gamaCol[4 * k + 1];
            g2 *= gamaCol[4 * k + 2], g3 *= gamaCol[4 * k + 3];
        }
#ifdef USE_FP8_BASELINE
        assert(0 && "Not implemented for FP8 baseline yet");
#else
        *x0 = g0, *(x0 + 1) = g1;
        *(x0 + 2) = g2, *(x0 + 3) = g3;
#endif
    }
}

template <class T>
__global__ void CU_Q32X_NF3(floatGama* gamas, const hBITARR quants, T* mat0, int M, int N, int rc_normal, int seed) {
    int tid = threadIdx.x, idrow = blockIdx.x, bit = 0, npt = N / blockDim.x;
    if (idrow >= M)
        return;  // guard
    assert(npt % 8 == 0);
    // floatGama lut[8]   = {-1.0, -0.5350227355957031, -0.2469314038753510, 0.0, 0.1833375245332718, 0.3819939494132996, 0.6229856610298157, 1.0};
    size_t offset      = idrow * N + tid * npt;
    T* x0              = mat0 + offset;
    hBITARR q_row      = quants + offset / 8 * 3;
    floatGama* gamaCol = gamas + M + tid * npt;
    floatGama sR = 1.0, sC = 1.0, *lut = gamas + M + N + idrow * 8;  // zero = gamas[M + N + idrow * 2], scale = gamas[M + N + idrow * 2 + 1];
    // zero += step/(floatGama)(2.0);
    if (rc_normal > 0) {
        sR = gamas[idrow];
    }
    for (int k = 0; k < npt / 8; k++, x0 += 8, q_row += 3) {
        // if(idrow==384 && tid==62){
        //     DEBUG_HERE;
        // }
        uint32_t value = (static_cast<uint32_t>(q_row[0]) << 16) | (static_cast<uint32_t>(q_row[1]) << 8) | static_cast<uint32_t>(q_row[2]);
        uint8_t ids[8] = {
            (value >> 21) & 0x7, (value >> 18) & 0x7, (value >> 15) & 0x7, (value >> 12) & 0x7,
            (value >> 9) & 0x7,  (value >> 6) & 0x7,  (value >> 3) & 0x7,  value & 0x7,
        };
        floatGama g0 = lut[ids[0]] * sR, g1 = lut[ids[1]] * sR, g2 = lut[ids[2]] * sR, g3 = lut[ids[3]] * sR, g4 = lut[ids[4]] * sR, g5 = lut[ids[5]] * sR,
                  g6 = lut[ids[6]] * sR, g7 = lut[ids[7]] * sR;

        // if (rc_normal > 0) {
        //     g0 *= gamaCol[4 * k], g1 *= gamaCol[4 * k + 1];
        //     g2 *= gamaCol[4 * k + 2], g3 *= gamaCol[4 * k + 3];
        // }
#ifdef USE_FP8_BASELINE
        assert(0 && "Not implemented for FP8 baseline yet");
#else
        *x0 = g0, *(x0 + 1) = g1, *(x0 + 2) = g2, *(x0 + 3) = g3;
        *(x0 + 4) = g4, *(x0 + 5) = g5, *(x0 + 6) = g6, *(x0 + 7) = g7;
#endif
    }
}

template <class T>
__global__ void CU_Q32X_(floatGama* gamas, const hBITARR quants, T* mat0, int M, int N, int rc_normal, int seed) {
    int tid = threadIdx.x, idrow = blockIdx.x, bit = 0, npt = N / blockDim.x;  // n quant per thread
    if (idrow >= M)
        return;  // guard
    assert(npt % 8 == 0);
    size_t offset  = idrow * N + tid * npt;
    T* x0          = mat0 + offset;
    hBITARR q_row  = quants + offset / 8 * 3;
    floatGama *lut = gamas + M + N + idrow * 8, *gamaCol = gamas + M + tid * npt;
    floatGama sR = 1.0, sC = 1.0;
    // zero += step/(floatGama)(2.0);
    if (rc_normal > 0) {
        sR = gamas[idrow];
    }
    for (int k = 0; k < npt / 8; k++, x0 += 8, q_row += 3) {
        uint32_t value             = (static_cast<uint32_t>(q_row[0]) << 16) | (static_cast<uint32_t>(q_row[1]) << 8) | static_cast<uint32_t>(q_row[2]);
        std::array<uint8_t, 8> ids = {
            (value >> 21) & 0x7, (value >> 18) & 0x7, (value >> 15) & 0x7, (value >> 12) & 0x7,
            (value >> 9) & 0x7,  (value >> 6) & 0x7,  (value >> 3) & 0x7,  value & 0x7,
        };

        floatGama g0 = lut[ids[0]] * sR, g1 = lut[ids[1]] * sR, g2 = lut[ids[2]] * sR, g3 = lut[ids[3]] * sR, g4 = lut[ids[4]] * sR, g5 = lut[ids[5]] * sR,
                  g6 = lut[ids[6]] * sR, g7 = lut[ids[7]] * sR;
        // if (rc_normal > 0) {
        //     g0 *= gamaCol[4 * k], g1 *= gamaCol[4 * k + 1];
        //     g2 *= gamaCol[4 * k + 2], g3 *= gamaCol[4 * k + 3];
        // }
#ifdef USE_FP8_BASELINE
        assert(0 && "Not implemented for FP8 baseline yet");
#else
        *x0 = g0, *(x0 + 1) = g1, *(x0 + 2) = g2, *(x0 + 3) = g3;
        *(x0 + 4) = g4, *(x0 + 5) = g5, *(x0 + 6) = g6, *(x0 + 7) = g7;
#endif
    }
}
// each 8 quants=24 bit =3 byte
template <class T>
__global__ void CU_Q32X_RTN(floatGama* gamas, const hBITARR quants, T* mat0, int M, int N, int rc_normal, int seed) {
    int tid = threadIdx.x, idrow = blockIdx.x, bit = 0, npt = N / blockDim.x;  // n quant per thread
    if (idrow >= M)
        return;  // guard
    assert(npt % 8 == 0);
    size_t offset      = idrow * N + tid * npt;
    T* x0              = mat0 + offset;
    hBITARR q_row      = quants + tid * npt / 8 * 3;
    floatGama* gamaCol = gamas + M + tid * npt;
    floatGama sR = 1.0, sC = 1.0, zero = gamas[M + N + idrow * 2], step = gamas[M + N + idrow * 2 + 1];
    floatGama step8[8] = {floatGama(0),       step, step * floatGama(2), step * floatGama(3), step * floatGama(4), step * floatGama(5), step * floatGama(6),
                          step * floatGama(7)};
    if (rc_normal > 0) {
        sR = gamas[idrow];
    }
    for (int k = 0; k < npt / 8; k++, x0 += 8, q_row += 3) {
        uint32_t value             = (static_cast<uint32_t>(q_row[0]) << 16) | (static_cast<uint32_t>(q_row[1]) << 8) | static_cast<uint32_t>(q_row[2]);
        std::array<uint8_t, 8> ids = {
            (value >> 21) & 0x7, (value >> 18) & 0x7, (value >> 15) & 0x7, (value >> 12) & 0x7,
            (value >> 9) & 0x7,  (value >> 6) & 0x7,  (value >> 3) & 0x7,  value & 0x7,
        };

        floatGama g0 = (zero + step8[ids[0]]) * sR, g1 = (zero + step8[ids[1]]) * sR, g2 = (zero + step8[ids[2]]) * sR, g3 = (zero + step8[ids[3]]) * sR,
                  g4 = (zero + step8[ids[4]]) * sR, g5 = (zero + step8[ids[5]]) * sR, g6 = (zero + step8[ids[6]]) * sR, g7 = (zero + step8[ids[7]]) * sR;

        // if (rc_normal > 0) {
        //     g0 *= gamaCol[4 * k], g1 *= gamaCol[4 * k + 1];
        //     g2 *= gamaCol[4 * k + 2], g3 *= gamaCol[4 * k + 3];
        // }
#ifdef USE_FP8_BASELINE
        assert(0 && "Not implemented for FP8 baseline yet");
#else
        *x0 = g0, *(x0 + 1) = g1, *(x0 + 2) = g2, *(x0 + 3) = g3;
        *(x0 + 4) = g4, *(x0 + 5) = g5, *(x0 + 6) = g6, *(x0 + 7) = g7;
#endif
    }
}

#define WARPS_PER_BLOCK 32
#define EMB_DIM 128

template <typename T, typename Tproj>
__global__ static void CU_QJL_key(T* key_states, uint8_t* key_quant, uint8_t* key_outlier_quant, const uint8_t* outlier_indices, const Tproj* rand_prj,
                                  T* outlier_norms, int batch_size, int head_size, int n_size, int group_size, int sketch_dim, int outlier_sketch_dim,
                                  int emb_dim, int outlier_counts) {
    size_t bhn        = blockIdx.x;
    size_t threadLane = threadIdx.x;
    size_t wIdx       = threadIdx.y;
    size_t gIdx       = blockIdx.y * WARP_SIZE;
    size_t pIdx       = blockIdx.z * WARPS_PER_BLOCK + wIdx;

    int hash_dim         = sketch_dim / 8;
    int outlier_hash_dim = outlier_sketch_dim / 8;

    int base_index_key_quant     = (bhn * group_size * hash_dim) + ((gIdx + threadLane) * hash_dim);
    int base_index_outlier_quant = (bhn * group_size * outlier_hash_dim) + ((gIdx + threadLane) * outlier_hash_dim);

    int base_index_outlier_indices = bhn * outlier_counts;
    const uint8_t* outlier_ind     = outlier_indices + base_index_outlier_indices;

    int base_index_key = (bhn * group_size * emb_dim) + (gIdx * emb_dim);
    T* key             = key_states + base_index_key;

    int base_index_rand_prj = (pIdx * emb_dim);
    const Tproj* sketch     = rand_prj + base_index_rand_prj;

    int base_index_outlier_norm = (bhn * group_size) + gIdx;
    T* key_outlier_norm         = outlier_norms + base_index_outlier_norm;

    __shared__ uint8_t shared_mask[EMB_DIM];
    size_t tIdx = wIdx * WARP_SIZE + threadLane;
#pragma unroll
    for (size_t tile_idx{tIdx}; tile_idx < EMB_DIM; tile_idx += (WARP_SIZE * WARPS_PER_BLOCK)) {
        shared_mask[tile_idx] = 0;
    }
    __syncthreads();
    if (tIdx < outlier_counts) {
        size_t otlr_idx       = outlier_ind[tIdx];
        shared_mask[otlr_idx] = 1;
    }
    __syncthreads();

    __shared__ float shared_keys[EMB_DIM][WARP_SIZE];
#pragma unroll
    for (size_t grp_tile{wIdx}; grp_tile < WARP_SIZE; grp_tile += WARPS_PER_BLOCK) {
#pragma unroll
        for (size_t chnl_tile{threadLane}; chnl_tile < EMB_DIM; chnl_tile += WARP_SIZE) {
            shared_keys[chnl_tile][grp_tile] = (float)(key[grp_tile * EMB_DIM + chnl_tile]);
        }
    }
    __syncthreads();

    float sketched_keys     = 0.0;
    float sketched_outliers = 0.0;
#pragma unroll
    for (size_t chnl_idx{0}; chnl_idx < EMB_DIM; chnl_idx++) {
        float key_proj_prod = (float)(sketch[chnl_idx]) * shared_keys[chnl_idx][threadLane];
        if (shared_mask[chnl_idx] == 0) {
            sketched_keys += key_proj_prod;
        } else {
            sketched_outliers += key_proj_prod;
        }
    }

    __shared__ float shared_outlier_norms[WARP_SIZE];
    if (blockIdx.z == 0) {
        if (wIdx == 0) {
            shared_outlier_norms[threadLane] = 0.0;
        }
        __syncthreads();

#pragma unroll
        for (size_t chnl_idx{wIdx}; chnl_idx < EMB_DIM; chnl_idx += WARPS_PER_BLOCK) {
            if (shared_mask[chnl_idx] != 0) {
                atomicAdd(&shared_outlier_norms[threadLane], pow(shared_keys[chnl_idx][threadLane], 2));
            }
        }
    }
    __syncthreads();

    __shared__ uint8_t shared_key_quant[WARP_SIZE][WARPS_PER_BLOCK];
    __shared__ uint8_t shared_key_outlier_quant[WARP_SIZE][WARPS_PER_BLOCK];
    shared_key_quant[threadLane][wIdx]         = (sketched_keys > 0 ? (1 << (wIdx % 8)) : 0);
    shared_key_outlier_quant[threadLane][wIdx] = (sketched_outliers > 0 ? (1 << (wIdx % 8)) : 0);
    __syncthreads();

    if (gIdx + threadLane >= group_size)
        return;

    if ((wIdx % 8) == 0) {
        uint8_t hashed_key = 0;
#pragma unroll
        for (int shift = 0; shift < 8; shift++) {
            hashed_key += shared_key_quant[threadLane][wIdx + shift];
        }
        key_quant[base_index_key_quant + pIdx / 8] = hashed_key;

        if (pIdx >= outlier_sketch_dim)
            return;

        uint8_t hashed_outlier = 0;
#pragma unroll
        for (int shift = 0; shift < 8; shift++) {
            hashed_outlier += shared_key_outlier_quant[threadLane][wIdx + shift];
        }
        key_outlier_quant[base_index_outlier_quant + pIdx / 8] = hashed_outlier;
    } else if ((wIdx == 1) && (blockIdx.z == 0)) {
        key_outlier_norm[threadLane] = (T)(sqrtf(shared_outlier_norms[threadLane]));
    }
    return;
}

template <typename T, typename Tproj>
__global__ void calc_score_kernel(T* query_states, const uint8_t* key_quant, const uint8_t* key_outlier_quant, T* key_norm, T* key_outlier_norm,
                                  const uint8_t* outlier_indices, const float* query_sketch, const Tproj* rand_prj, float* scores, int batch_size,
                                  int head_size, int n_size, int group_size, int sketch_dim, int outlier_sketch_dim, int emb_dim, int outlier_counts) {
    size_t bh         = blockIdx.x;
    size_t n          = blockIdx.y;
    size_t threadLane = threadIdx.x;
    size_t wIdx       = threadIdx.y;
    size_t gIdx       = blockIdx.z * WARP_SIZE;

    int hash_dim         = sketch_dim / 8;
    int outlier_hash_dim = outlier_sketch_dim / 8;

    int base_index_outlier_indices = (bh * n_size * outlier_counts) + (n * outlier_counts);
    const uint8_t* outlier_ind     = outlier_indices + base_index_outlier_indices;

    int base_index_query_sketch = (bh * sketch_dim);
    const float* q_sketch       = query_sketch + base_index_query_sketch;

    int base_index_key_quant = (bh * n_size * group_size * hash_dim) + (n * group_size * hash_dim) + (gIdx * hash_dim);
    const uint8_t* k_quant   = key_quant + base_index_key_quant;

    int base_index_outlier_quant = (bh * n_size * group_size * outlier_hash_dim) + (n * group_size * outlier_hash_dim) + (gIdx * outlier_hash_dim);
    const uint8_t* outlier_quant = key_outlier_quant + base_index_outlier_quant;

    int base_index_key_norm = (bh * n_size * group_size) + (n * group_size) + gIdx;
    const T* k_norm         = key_norm + base_index_key_norm;
    const T* outlier_norm   = key_outlier_norm + base_index_key_norm;

    int base_index_query_states = (bh * emb_dim);
    const T* query              = query_states + base_index_query_states;

    // load query states into shared memory
    __shared__ float shared_query[EMB_DIM];
    size_t tIdx = wIdx * WARP_SIZE + threadLane;
    for (size_t tile_idx{tIdx}; tile_idx < emb_dim; tile_idx += (WARP_SIZE * WARPS_PER_BLOCK)) {
        shared_query[tile_idx] = CU_T2Float<T>(query[tile_idx]);
    }
    // load outlier indices into shared buffer
    __shared__ uint8_t shared_outlier_ind[WARP_SIZE];
    for (size_t tile_idx{tIdx}; tile_idx < outlier_counts; tile_idx += (WARP_SIZE * WARPS_PER_BLOCK)) {
        shared_outlier_ind[tile_idx] = outlier_ind[tile_idx];
    }
    // allocate shared memory to inner products of quantized keys or outliers with query_sketch
    __shared__ float shared_innprod[WARP_SIZE];
    __shared__ float shared_outlier_innprod[WARP_SIZE];
    if (wIdx == 0) {
        shared_innprod[threadLane]         = 0.0;
        shared_outlier_innprod[threadLane] = 0.0;
    }
    __syncthreads();

    // reserve shared memory for a block of query sketch and query outlier sketch
    __shared__ float shared_q_sketch[WARP_SIZE][8];
    __shared__ float shared_q_outliers_sketch[WARP_SIZE][8];
    for (size_t chnl_tile{0}; chnl_tile < sketch_dim; chnl_tile += (8 * WARP_SIZE)) {
        // load a block of query sketch and compute query outlier sketch
        for (size_t q_idx{tIdx}; q_idx < (8 * WARP_SIZE); q_idx += (WARP_SIZE * WARPS_PER_BLOCK)) {
            shared_q_sketch[q_idx / 8][q_idx % 8]          = 0.0;
            shared_q_outliers_sketch[q_idx / 8][q_idx % 8] = 0.0;
            if (chnl_tile + q_idx < sketch_dim) {
                shared_q_sketch[q_idx / 8][q_idx % 8] = q_sketch[chnl_tile + q_idx];
                for (size_t i{0}; i < outlier_counts; i++) {
                    int otlr_idx = shared_outlier_ind[i];
                    shared_q_outliers_sketch[q_idx / 8][q_idx % 8] +=
                        shared_query[otlr_idx] *
                        CU_T2Float<Tproj>(rand_prj[(otlr_idx * sketch_dim) + chnl_tile + q_idx]);  // CU_T2Float(const_query[bh][otlr_idx])
                }
            }
        }

        for (size_t grp_tile{wIdx}; grp_tile < WARP_SIZE; grp_tile += WARPS_PER_BLOCK) {
            // load key quant and outlier quant
            uint8_t key_quant_buffer     = k_quant[grp_tile * hash_dim + chnl_tile / 8 + threadLane];
            uint8_t outlier_quant_buffer = 0;
            if (chnl_tile + 8 * threadLane < outlier_sketch_dim) {
                outlier_quant_buffer = outlier_quant[grp_tile * outlier_hash_dim + chnl_tile / 8 + threadLane];
            }
            __syncthreads();

            float k_inner_prod       = 0.0;
            float outlier_inner_prod = 0.0;
            for (int shift = 0; shift < 8; shift++) {
                float q_sketch_val = shared_q_sketch[threadLane][shift] - shared_q_outliers_sketch[threadLane][shift];
                k_inner_prod += (((key_quant_buffer >> shift) & 1) ? q_sketch_val : -q_sketch_val);
                if (chnl_tile + 8 * threadLane < outlier_sketch_dim) {
                    float q_otlr_sketch_val = shared_q_outliers_sketch[threadLane][shift];
                    outlier_inner_prod += (((outlier_quant_buffer >> shift) & 1) ? q_otlr_sketch_val : -q_otlr_sketch_val);
                }
            }
            __syncthreads();

            k_inner_prod       = warpReduceSum(k_inner_prod);
            outlier_inner_prod = warpReduceSum(outlier_inner_prod);
            __syncthreads();
            if (threadLane == 0) {
                shared_innprod[grp_tile] += k_inner_prod;
                shared_outlier_innprod[grp_tile] += outlier_inner_prod;
            }
        }
        __syncthreads();
    }
    __syncthreads();

    if (gIdx + threadLane >= group_size)
        return;
    if (wIdx == 0) {
        float scl       = sqrtf(M_PI_2) / static_cast<float>(sketch_dim);
        float scl_otlr  = sqrtf(M_PI_2) / static_cast<float>(outlier_sketch_dim);
        float norm_otlr = CU_T2Float<T>(outlier_norm[threadLane]);
        float norm_k    = sqrtf(pow(CU_T2Float<T>(k_norm[threadLane]), 2) - pow(norm_otlr, 2));
        float score     = scl * norm_k * shared_innprod[threadLane] + scl_otlr * norm_otlr * shared_outlier_innprod[threadLane];
        scores[(bh * n_size * group_size) + (n * group_size) + gIdx + threadLane] = score;
    }
}

template <typename T, typename Tproj>
float Q_JL<T, Tproj>::Core(shared_ptr<GTensor> hTensor, const void* cpuData, floatGama* curGama, int flag) {
    T* norms       = TO<T>(outlier_norms);
    uint8_t *quant = TO<uint8_t>(key_quant), *outlier_quant = TO<uint8_t>(key_outlier_quant);
    const uint8_t* outlier_indices;
    int outlier_sketch_dim = nOutlier;
    int sketch_dim         = hProj->shape[0];
    dim3 dimBlocks;   //(batch * head * n, blocksPerGroup, numProjBlocks);
    dim3 dimThreads;  //(WARP_SIZE, WARPS_PER_BLOCK, 1);
    /*
        norms = key_states.norm(dim=-2)
        outlier_count_general = 8
        _, outlier_indices = norms.topk(self.outliers_count, dim=-1)
        self.outlier_indices = outlier_indices.to(torch.uint8).contiguous()
    */
    // CU_QJL_key<<<dimBlocks, dimThreads>>>((T*)(tensor->data), quant, outlier_quant, outlier_indices, JL, norms, batch_size, head_size, n_size,
    //                            group_size, sketch_dim, outlier_sketch_dim, emb_dim, nOutlier);

    return 0.0;
}
template class Q_JL<float, float>;
template class Q_JL<bf16, bf16>;

template <typename T>
float Q_Cluster<T>::Update_KMeans(shared_ptr<GTensor> hTensor, int flag) {
    assert(0);  // Deprecated
    size_t nEle = hTensor->size(), dGrid = CEIL_DIV(nEle, CU_T4B_MIDDLE);
    void* quant = hTensor->BeforeQuant(this);
    T* mat0     = TO<T>(hTensor);
    int *assign = (int*)quant, *cluster_counts = nullptr;
    int nRow = hTensor->shape[0], nCol = hTensor->shape[1];
    floatGama* centroids = hTensor->gama_T();

    for (int iter = 0; iter < this->nMostLoop; iter++) {  // Save current centroids for convergence check
        // cudaMemcpy(previous_centroids, d_centroids, k * dim * sizeof(float), cudaMemcpyDeviceToHost);
        CU_KMeans_asign<<<dGrid, CU_T4B_MIDDLE>>>(mat0, centroids, assign, nCol, nCluster);
        cudaDeviceSynchronize();
        CU_KMeans_update<<<dGrid, CU_T4B_MIDDLE>>>(mat0, centroids, assign, cluster_counts, nCol, nCluster);
        cudaDeviceSynchronize();
        // Check convergence (simplified)
        // if (iter > 0 && has_converged(previous_centroids, 1e-5f)) {
        //     break;
        // }
    }
    return this->impurity;
}
template class Q_Cluster<bf16>;
template class Q_Cluster<float>;

template __global__ void CU_ternary_online<bf16>(bf16* mat, int M, int N, int seed = 0x0);
template __global__ void CU_ternary2X_v0<bf16>(floatGama* gama, const hBITARR terns, bf16* mat0, int M, int N, int seed = 0x0);
template __global__ void CU_Q42X_lut<bf16>(floatGama* gama, const hBITARR terns, bf16* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q32X_<bf16>(floatGama* gama, const hBITARR terns, bf16* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q22X_<bf16>(floatGama* gama, const hBITARR terns, bf16* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q42X_RTN<bf16>(floatGama* gama, const hBITARR terns, bf16* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q42X_NF4<bf16>(floatGama* gama, const hBITARR terns, bf16* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q32X_NF3<bf16>(floatGama* gama, const hBITARR terns, bf16* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q32X_RTN<bf16>(floatGama* gama, const hBITARR terns, bf16* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q22X_RTN<bf16>(floatGama* gama, const hBITARR terns, bf16* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_X2ternary_<bf16>(floatGama* gama, bf16* mat0, char* terns, int M, int N, int bpe, bool isOverwrite = false);

#ifdef USE_FP8_BASELINE
template __global__ void CU_Q42X_RTN<__nv_fp8_e5m2>(floatGama* gama, const hBITARR terns, __nv_fp8_e5m2* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q42X_NF4<__nv_fp8_e5m2>(floatGama* gama, const hBITARR terns, __nv_fp8_e5m2* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q32X_NF3<__nv_fp8_e5m2>(floatGama* gama, const hBITARR terns, __nv_fp8_e5m2* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q32X_RTN<__nv_fp8_e5m2>(floatGama* gama, const hBITARR terns, __nv_fp8_e5m2* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q22X_RTN<__nv_fp8_e5m2>(floatGama* gama, const hBITARR terns, __nv_fp8_e5m2* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);

template __global__ void CU_ternary2X_v0<__nv_fp8_e5m2>(floatGama* gama, const hBITARR terns, __nv_fp8_e5m2* mat0, int M, int N, int seed = 0x0);
template __global__ void CU_X2ternary_<__nv_fp8_e5m2>(floatGama* gama, __nv_fp8_e5m2* mat0, char* terns, int M, int N, int bpe, bool isOverwrite = false);
template __global__ void CU_Q42X_lut<__nv_fp8_e5m2>(floatGama* gama, const hBITARR terns, __nv_fp8_e5m2* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q32X_<__nv_fp8_e5m2>(floatGama* gama, const hBITARR terns, __nv_fp8_e5m2* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);
template __global__ void CU_Q22X_<__nv_fp8_e5m2>(floatGama* gama, const hBITARR terns, __nv_fp8_e5m2* mat0, int M, int N, int rc_normal = 0, int seed = 0x0);

#endif