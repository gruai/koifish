
/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  \brief Functions of huTensor
 *  \author Yingshi Che
 */

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "../../Shoal/Fish.hpp"
#include "../../Tensor/GTensor.hpp"
#include "../../Tensor/GeQuant.hpp"
#include "../../Utils/GST_Serialize.hpp"
#include "../../Utils/GST_log.hpp"
#include "../../Utils/GST_rander.hpp"
#include "../../Utils/GST_util.hpp"
#include "../../g_float.hpp"
#include "../Utils/rapidhash.h"
#include "./kernel/operator.cuh"
#include "./kernel/utils.cuh"
static GRander randParam;
huTensor::huTensor(Fish* fish, const string& name_, const SHAPE shape, typNUMBER tpD_, bool isAlloc, int flag, SourceLocation where)
    : GTensor(fish, shape, tpD_, false, flag) {
    size_t nEle       = size();
    MEM_STRATEGY stra = fish->config.scheduling.strategy;
    if (stra == MEM_STRATEGY::PRE_ALLOC_HOST_MAP) {
        flags |= BIT_FLAG::F_HOSTALLOC;
    } else
        flags |= BIT_FLAG::F_GPU;
    // hFish->InitGensor(nullptr,name,attn,false);
    if (!name_.empty())
        snprintf(name, sizeof(name), "%s", name_.c_str());
    else
        name[0] = '\0';
    if (BIT_TEST(flag, F_DEBUG)) {
        int need_determin = 0;
    } else {  // [todo]  if (BIT_TEST(flag, F_PARAM))
        param_seed_ = randParam.RandU32();
    }
    if (isAlloc) {
        Alloc(0x0, where, flag);
    }
}

size_t GTensor::szGlobalMaloc = 0;
size_t huTensor::mostMemory(int typ) const {
    if (BIT_TEST(flags, F_NOALLOC))
        return 0x0;
    // if(BIT_TEST(flags,F_HOSTALLOC))
    //     return 0x0;
    if (hRef_ != nullptr) {
        return 0x0;
    }
    size_t most = nByte();
    if (isParam() && hFish_->isTrain()) {
        most += nByte();                     // grad
        most += sizeof(float) * size() * 2;  // gm,gv is float array
    }
    if (isParam()) {
        most += sizeof(float) * ne[0];
    }
    return most;
}
/*
    cudaHostAlloc is a function used to allocate pinned (page-locked) host memory, which can improve data transfer performance between the host (CPU) and device
   (GPU). Pinned memory allows for faster transfers because it bypasses the operating system's virtual memory system.
*/
size_t huTensor::Alloc_1(void** dst, bool isZero, string desc, size_t sz0, SourceLocation where, int flag) {
    assert(*dst == nullptr);

    bool hostAlloc    = BIT_TEST(flags, F_HOSTALLOC);
    cudaError_t error = cudaSuccess;
    size_t szAlloc    = sz0 == 0 ? szData_ : sz0;
    assert(szAlloc > 0);
    if (!hostAlloc) {
        size_t szFree, szTotal;
        cudaError_t err = cudaMemGetInfo(&szFree, &szTotal);
        if (szAlloc > szFree) {
            hFish_->Dump(KOIFISH_OUTOF_GPUMEMORY);
            _ERROR("[CUDA Alloc] Outof GPU Memory @%s!  Free=%gM < Need=%gM.\n ----------------------- more infomation -----------------------\n", name,
                   szFree / 1.0e6, szAlloc / 1.0e6);
            K_EXIT(KOIFISH_OUTOF_GPUMEMORY);
        }
    }
    error = hostAlloc ? cudaHostAlloc(dst, szAlloc, cudaHostAllocMapped) : cudaMalloc(dst, szAlloc);  // 8420
    // strange behavior of callo
    // data = calloc(szAlloc,1);  sAlloc = "Alloc_c/cu";   //8386
    // if((uintptr_t)(*dst)==0x7ffe6c000000){
    //     DEBUG_HERE;
    // }
    if (error != cudaSuccess) {
        _ERROR("[CUDA Alloc] failed @%s, ERR=%s!\n", name, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
    if (isZero)
        cudaCheck(cudaMemset(*dst, 0, szAlloc));
    szGlobalMaloc += szAlloc;
    // SUM::mems.push_back(MEM_USAGE(szAlloc, desc, *dst));
    hFish_->memBuffer->Register(szAlloc, desc, *dst, where);
    return szAlloc;
}
size_t huTensor::Free_1(void** obj, const string& info) {
    if (G_Has_(name, {"tmpDelta2"})) {
        DEBUG_HERE;
    }
    if (BIT_TEST(flags, F_ONLYREF) || BIT_TEST(flags, F_NOALLOC))
        return 0x0;

    assert(*obj != nullptr);
    // _INFO("\t%s%s freed@%p(%.3gM)!",name,info.c_str(),*obj,(szData)/1.0e6);
    if (BIT_TEST(flags, F_HOSTALLOC))
        cudaFreeHost(*obj);
    else {
        cudaError_t error = cudaFree(*obj);
        if (error != cudaSuccess) {
            cudaError_t const last_err{cudaGetLastError()};
            // _WARN("[CUDA] free failed @\"%s\"! err=%s(%s).\n", name, cudaGetErrorString(error), cudaGetErrorString(last_err));
        }
    }
    hFish_->memBuffer->Free(*obj);
    *obj = nullptr;
    szGlobalMaloc -= szData_;

    return szGlobalMaloc;
}

// v0 - each thread for 1 group
__global__ void CU_GROUP_STAT(int bits, int ldGroup, size_t N, hBITARR qdata, hBITARR qzero, hBITARR qscale, Distri_PIPE& disq, int flag = 0x0) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx * ldGroup >= N) {
        return;
    }
    assert(128 % bits == 0);
    // int n = 128 / bits;
    double a2 = 0, a1 = 0.0, norm_1 = 0.0;
    float a, zero, scale;
    for (size_t i = 0; i < N; i++) {
        //  a = (qweight_int4 - qzeros) * scales
        for (int j = 0; j < f128::size; j++) {
            a1 += a;
            a2 += a * a;
            norm_1 += fabs(a);
        }

        // disq.sum_2 += a2;
    }

    return;
}

/**
 *  @LoadParam_
 * 1. std=0.02,expected norm ≈ √dim × 0.02. A classic GPT‑2 / NanoGPT initialization for embeddings, also de‑facto industry standard
 *
 */
bool huTensor::InitParam(int tpX) {
    bool isEmbed = ginfo_->neuronIs<TokenEmbed>();  // embed may use uniform distribution

    size_t nElem0 = size(), i, nInit = size(1);
    bool isHost = DEBUG.isInitParamHost;
    int iter    = hFish_->GetCurIter();
    floatX *tmp = nullptr, *paramDev = nullptr;
    SUM::nInitParam++;  // may skip(bias is always init to 0)

    switch (tpInit) {
        case SERIALIZE: {
            if (host_data != nullptr) {
                LoadParam(nullptr, name, nullptr, nullptr, 0x0, 0x0);
                // just call Serial_Quant_MMAP(false, false, LOAD_ONLY_W);
            }
            break;
        }
        case W_ZERO:
            break;
        case W_SKIP:
            SUM::nInitParam--;
            break;
        default: {  // if (tpInit > 0 && tpInit != SERIALIZE)
            assert(type == typNUMBER::BF16 || type == typNUMBER::I32);
            if (strcmp(name, "model.layers.0.post_attention_layernorm.weight") == 0) {  //  model.blk.34.ffn_down.weight
                DEBUG_HERE;                                                             // Print(name, 1, -1);
            }
            // _INFO("[InitParam_@%d]\t%ld-%ld@%s\n",iter,size(),nInit,name);
            if (BIT_TEST(flags, F_LORA_B)) {
                return true;
            }

            if (!isHost) {
                cudaCheck(cudaMalloc(&paramDev, sizeof(floatX) * nInit));
            }
            switch (tpInit) {
                case FIX_1:
                    tmp = new floatX[nInit];
                    for (i = 0; i < nInit; i++) tmp[i] = (floatX)(1.0);
                    break;
                case GAUSSIAN_NORMAL:
                    CU_disti_normal<floatX>(nInit, (floatX*)data, 1.0f, param_seed_);
                    break;
                default:
                    if (hQuant_ != nullptr) {
                        tmp = new floatX[nInit];
                        //  Gaussian-distributed weights need non-uniform quantization (like NF4/AWQ) or mixed-precision (like GPTQ) to preserve accuracy.
                        CU_disti_normal<floatX>(nInit, isHost ? tmp : paramDev, 0.02f * residual_scale, param_seed_, isHost);
                        hQuant_->LowBit_worker(shared_from_this(), isHost ? tmp : paramDev, isHost ? 0x0 : 0x100);
                        FREE_a(tmp);
                        // Print(name, 0x0, -1);
                    } else {
                        CU_disti_normal<floatX>(nInit, (floatX*)data, 0.02f * residual_scale, param_seed_);
                        hash64 = D2H_hash64(data, nInit * sizeof(floatX));
                    }

                    break;
            }
            if (tmp != nullptr) {
                H2D(data, tmp, K_FLOATS[type].nByte(nInit));  // BPE(type)
                delete[] tmp;
            }
            if (paramDev != nullptr) {
                cudaCheck(cudaFree(paramDev));
            }
            break;
            // Print(name,0,-1);
        }
    }
    // if (DUMP())
    //     Print(name, 0, -1);
    return true;
}

//  From:   https://stackoverflow.com/questions/57948643/whats-a-good-way-to-zero-out-cudamallocd-data
/*__global__ void clear_scratch_space_kernel(int * data, int blocks, int threads) {
    // BOZO: change the code to just error out if we're any of the border cases below
    const int idx = blockIdx.x * threads + threadIdx.x;
    long size = sizeof(int) * COUNT;
    long size_of_typical_chunk = round_up(size / (blocks * threads), GPU_CACHE_LINE_SIZE_IN_BYTES);
    // Due to truncation, the threads at the end won't have anything to do.  This is a little sloppy but costs us
    // hardly anything in performance, so we do the simpler thing.

    long this_threads_offset = idx * size_of_typical_chunk;
    if (this_threads_offset > SIZE_OF_DATA) {
        return;
    }

    long size_of_this_threads_chunk;
    if (this_threads_offset + size_of_typical_chunk >= SIZE_OF_DATA) {
        // We are the last thread, so we do a partial write
        size_of_this_threads_chunk = SIZE_OF_DATA - this_threads_offset;
    } else {
        size_of_this_threads_chunk = size_of_typical_chunk;
    }
    void * starting_address = reinterpret_cast<void *>(reinterpret_cast<char *>(data) + this_threads_offset);
    memset((void *) starting_address, 0, size_of_this_threads_chunk);
}
__global__ void clear_scratch_space_with_coalesced_writes_kernel(int * data, int blocks, int threads) {
    if (COUNT % (blocks * threads) != 0) {
        _INFO("Adjust the SIZE_OF_DATA so it's divisible by the number of (blocks * threads)\n");
    }
    const long count_of_ints_in_each_blocks_chunk = COUNT / blocks;

    int block = blockIdx.x;
    int thread = threadIdx.x;

    const long rounds_needed = count_of_ints_in_each_blocks_chunk / threads;

    const long this_blocks_starting_offset = block * count_of_ints_in_each_blocks_chunk;

    //_INFO("Clearing %li ints starting at offset %li\n", count_of_ints_in_each_blocks_chunk, this_blocks_starting_offset);

    int * this_threads_base_pointer = &data[this_blocks_starting_offset + thread];
    for (int round = 0; round < rounds_needed; ++round) {
        *this_threads_base_pointer = 0;
        this_threads_base_pointer += threads;
    }
}
void set_gpu_data_to_ones(int * data_on_gpu) {
    cudaMemset(data_on_gpu, 1, SIZE_OF_DATA);
    CUDA_CHECK_RETURN(cudaDeviceSynchronize());
}
void check_gpu_data_is_zeroes(int * data_on_gpu, char * data_on_cpu) {
    cudaMemcpy(data_on_cpu, data_on_gpu, SIZE_OF_DATA, cudaMemcpyDeviceToHost);
    for (long i = 0; i < SIZE_OF_DATA; ++i) {
        if (data_on_cpu[i] != 0) {
            _INFO("Failed to zero-out byte offset %i in the data\n", i);
        }
    }
}*/

void huTensor::Zero() {
    assert(data != nullptr);
    //  https://stackoverflow.com/questions/57948643/whats-a-good-way-to-zero-out-cudamallocd-data
    cudaCheck(cudaMemset(data, 0, szData_));
    if (grad != nullptr) {
        ZeroGrad();
    }
}
void huTensor::ZeroGrad() {
    assert(grad != nullptr);
    cudaCheck(cudaMemset(grad, 0, szData_));
    // cudaCheck(cudaMemsetAsync(ToG(tensor), 0, tensor->nByte(), main_stream));
}
bool cuClearGrad(std::vector<hGTensor> tensors, int flag) {
    for (auto tensor : tensors) {
        if (tensor->isRefer())
            continue;
        cudaCheck(cudaMemsetAsync(ToG(tensor), 0, tensor->nByte(), main_stream));
    }

    return true;
}

void D20(void* dev, size_t szData, int flag) {
    cudaError_t error = cudaMemset(dev, 0, szData);
    if (error != cudaSuccess) {
        _ERROR("[CUDA ERROR] at D20 \"%s\" (%s code=%d)\n", cudaGetErrorString(error), cudaGetErrorName(error), error);
        exit(KOIFISH_CUDA_CHECK);
    }
}

bool D2D(void* hDst, const void* hSrc, size_t szData, int flag) {
    try {
        assert(hDst != nullptr && hSrc != nullptr);
        cudaCheck(cudaMemcpy(hDst, hSrc, szData, cudaMemcpyDeviceToDevice));
        return true;
    } catch (...) {
        return false;
    }
}
bool D2H(const void* dev, void* host, size_t szData, int flag) {
    try {
        assert(host != nullptr && dev != nullptr);
        cudaError_t error = cudaMemcpy(host, dev, szData, cudaMemcpyDeviceToHost);
        if (error != cudaSuccess) {
            _WARN("[CUDA ERROR] \"%s\" (%s code=%d). @D2H sz=%ld\n", cudaGetErrorString(error), cudaGetErrorName(error), error, szData);
            return false;
        }
        return true;
    } catch (...) {
        return false;
    }
}
bool H2D(void* dev, const void* host, size_t szData, int flag) {
    try {
        assert(host != nullptr && dev != nullptr);
        cudaError_t error = cudaMemcpy(dev, host, szData, cudaMemcpyHostToDevice);
        if (error != cudaSuccess) {
            _WARN("[CUDA ERROR] \"%s\" (%s code=%d). @H2D sz=%ld\n", cudaGetErrorString(error), cudaGetErrorName(error), error, szData);
            return false;
        }
        // cudaCheck(cudaMemcpyAsync(data, host,szData, cudaMemcpyHostToDevice));
        return true;
    } catch (...) {
        return false;
    }
}

uint64_t D2H_hash64(const void* dev, size_t szData, int flag) {
    uint64_t hash64 = 0x0;
    void* host      = std::malloc(szData);
    D2H(dev, host, szData, flag);
    hash64 = rapidhash_64(host, szData);
    std::free(host);
    return hash64;
}

/**
 * 1. Gama is also part of data! "Alloc_1(&data, true, desc + suffix, szData + szGama"@huTensor::Alloc
 * 2. szGama should be same as GTensor::jDesc
 */
bool GTensor::SerialGamaData(const string& info, void* host, bool isToHost, size_t szMost, int flag) {
    try {
        if (G_Has_(name, {"model.layers.0.mlp.down_proj.weight"})) {
            // Print(name, 0x0, -1);
            DEBUG_HERE;
        }
        bool isGama = true;
        size_t szX  = isGama ? szData_ + szGama_ : szData_;
        // assert(szX <= szMost);
        if (szX > szMost) {
            szX = szMost;
        }
        if (host == nullptr) {
            assert(host_data != nullptr);
            host = host_data;
        }
        cudaError_t err = cudaSuccess;
        if (isToHost) {
            // cudaCheck(cudaMemcpyAsync(host,data, szX, cudaMemcpyDeviceToHost));
            err = cudaMemcpy(host, data, szX, cudaMemcpyDeviceToHost);  // 303332
            // if (G_Has_(name, {"model.layers.0.mlp.down_proj.weight"})) {
            //     uint64_t hash63 = rapidhash_64(host, szX);
            //     _INFO("\n\t<hash@output>%-40.40s\t0x%016llX\n", name, hash63);
            //     this->Print("hash@output", 0, -1);
            // }

        } else {
            // cudaCheck(cudaMemcpyAsync(data, host,szX, cudaMemcpyHostToDevice));
            err    = cudaMemcpy(data, host, szX, cudaMemcpyHostToDevice);
            hash64 = rapidhash_64(host, szX);
        }
        if (err != cudaSuccess) {
            _ERROR("[Serial] failed to SerialGamaData_@\"%s\"! err=\"%s\" (%s code=%d)\n", name, cudaGetErrorString(err), cudaGetErrorName(err), err);
            exit(KOIFISH_SAFETENSOR_SERIAL);
        }
        if (flag < 0) {
            char buf[1024];
            sprintf(buf, "%s:%s@%s", info.c_str(), isToHost ? "SAVE" : "LOAD", name);
            Print(buf, 0, -1);
        }

        return true;
    } catch (...) {
        return false;
    }
}

bool GTensor::SerialLoAB(const string& info, void* host, bool isToHost, size_t szMost, int flag) {
    try {
        return true;
    } catch (...) {
        return false;
    }
}

/**
 * 1. 如果CUDA支持统一内存（Unified Memory） 或GPUDirect RDMA，可以直接映射 GPU 内存到文件：
 * 2. GDS/NVMe direct I/O > MMAP(like https://github.com/xaskasdf/ntransformer)
 * */

static bool isGPUDirectMMap = true;
/*
1. Train: Fuyou would call self many times. Each tensor should have F_RELOAD flag
2. Eval: Only call once at loadCheckpoint

[fflow]
    1. LoadParam_->self
    2. Fuyou::Serialize->self
    3. RLS_BP::UpdateBackbone->self
    4. GeNeuron::ManageMemory->self

[todo]
    device_to_file   using double buffering running on the given stream.
*/
bool GTensor::Serial_Quant_MMAP(bool isSave, bool isReset, SERIAL_TYPE serial_type, int flag) {
    if (isRefer() && !BIT_TEST(flags, F_RELOAD))
        return true;

    try {
        assert(isGPUDirectMMap);
        if (hQuant_ == nullptr)  // for *.zeros/.scales
            assert(isParam());
        bool bRet       = true;
        int dumpFlag    = 0;
        hBITARR tmpData = (hBITARR)host_data;  // new char[szData];
        assert(tmpData != nullptr && "host_data@Serial_Quant_MMAP_ is nullptr!");
        floatX* x = (floatX*)(tmpData);

        if (isSave) {
            assert(data != nullptr && gm != nullptr);
            // cudaCheck(cudaMemcpyAsync(host,data, szData, cudaMemcpyDeviceToHost));
            Print("mmap_save", 0, dumpFlag);
            cudaCheck(cudaMemcpy(tmpData, data, szData_, cudaMemcpyDeviceToHost));
            if (tmpData != host_data) {
                memcpy(host_data, tmpData, szData_), msync(host_data, szData_, MS_SYNC);
            }

            cudaCheck(cudaMemcpy(tmpData + szData_, gm, szM_ + szV_, cudaMemcpyDeviceToHost));
            if (hRef_ != nullptr && isReset) {
                data = nullptr, gm = nullptr, gv = nullptr;
            }
            SUM::nSaveParam++;
            SUM::nzSaveParam += size();
        } else {  //  load
            hQUANT quant = GetDynamicQuant();
            int lay      = ginfo_->hNeron->layid - 1;
            if (quant != nullptr && (quant->params.isDequant4Generate || type == quant->bit2typ())) {
                SerialGamaData("", tmpData, false, szData_ + szGama_ + szM_ + szV_);
                if (G_Has_(name, {"model.layers.0.self_attn.v_proj.weight"}))
                    Print(name, 0, 0);
                assert(!quant->params.distill.isKeepShadoW());  //  If loaded paramter is also 2-bit, no need to keep is as shadow!
                //[todo] need refactor of InitShadoW
                InitShadoW(nullptr, true, quant->params.distill);
            } else {
                bool isAllocTmpData = quant != nullptr;
                if (isAllocTmpData) {
                    tmpData = new BIT_8[szData_ + szGama_ + szM_ + szV_];  //  mmap read need proper synchronization!
                }

                // tpInit = INIT_WEIGHT::W_SKIP;  // don't do anything @huTensor::Alloc -> InitParam
                if (hRef_ != nullptr) {  // huTensor::Alloc
                    ShareMemory(hRef_, 0x100);
                }
                assert(data != nullptr);
                SUM::szUpload += szData_;
                if (tmpData != host_data) {
                    if (serial_type == LOAD_ONLY_W)
                        SAFE_read_mmap(tmpData, (hBITARR)host_data, szData_ + szGama_);
                    else
                        SAFE_read_mmap(tmpData, (hBITARR)host_data, szData_ + szGama_ + szM_ + szV_);  // szData
                }
                if (quant != nullptr && !quant->params.isVendorQuant) { /*quant->params.type != QUANT_MODE::PRE_QUANT*/
                    double t0 = GST_ms();
                    if (quant->params.isDequant4Generate) {
                    } else if (quant->params.type == QUANT_MODE::F8Ex) {  // if (G_Has_(name, hFish->config.quant.filter_WeightF8Ex))
                        cudaCheck(cudaMemcpy(data, tmpData, szData_, cudaMemcpyHostToDevice));
                        ToF8Ex(0x0);
                    } else {
                        G_NORM_STAT<bf16>(size(), (bf16*)tmpData, disq.sum_2, disq.sum_1, disq.nrm_1);
                        quant->LowBit_worker(shared_from_this(), tmpData);
                    }
                    SUM::tQuant += GST_ms() - t0;
                } else {
                    // assert(hash64 == 0x0);
                    hash64 = rapidhash_64(tmpData, szData_);
                    assert(hash64 != 0x0);
                    H2D(data, tmpData, szData_);
                    if (G_Has_(name, {"model.layers.0.self_attn.v_proj.weight"}))
                        Print(name, 0, 0);
                    // cudaCheck(cudaMemcpy(data, tmpData, szData, cudaMemcpyHostToDevice));
                }
                if (isAllocTmpData) {
                    delete[] tmpData;
                }
                if (G_Has_(name, {"model.layers.0.mlp.down_proj.weight"})) {
                    _INFO("\n\t<hash@input>%-40.40s\t0x%016llX\n", name, hash64);
                    this->Print("hash@input", 0, 0);
                }
            }

            Print("mmap_load", 0, dumpFlag);
            if (szM_ + szV_ > 0 && serial_type != LOAD_ONLY_W) {
                H2D(gm, tmpData + szData_, szM_ + szV_);
                // cudaCheck(cudaMemcpy(gm, tmpData + szData, szM + szV, cudaMemcpyHostToDevice));
                Print("mmap_load", 3, dumpFlag), Print("mmap_load", 2, dumpFlag);
            }

            SUM::nLoadParam++, SUM::nzLoadParam += size();
        }
        // if (tmpData != host_data)
        //     delete[] tmpData;
        return bRet;
    } catch (...) {
        return false;
    }
}

bool GTensor::Serial_MMAP_x(void* xdata, bool isSave, int flag) {
    try {
        assert(isParam() && isGPUDirectMMap);
        bool bRet     = true;
        int dumpFlag  = 0;
        char* tmpData = (char*)host_data;  // new char[szData];
        assert(tmpData != nullptr);
        assert(xdata != nullptr);
        if (isSave) {
            // cudaCheck(cudaMemcpyAsync(host,data, szData, cudaMemcpyDeviceToHost));
            Print("mmap_save_x", 0, dumpFlag);
            cudaCheck(cudaMemcpy(tmpData, xdata, szData_, cudaMemcpyDeviceToHost));
            // SUM::nSaveParam++;
        } else {
            SUM::szUpload += szData_;
            cudaCheck(cudaMemcpy(xdata, tmpData, szData_, cudaMemcpyHostToDevice));
            // SUM::nLoadParam++;
        }
        return bRet;
    } catch (...) {
        return false;
    }
}

/**   this <=> Y
bool huTensor::SerialGP(void* yD, void* yG, size_t szY, bool isToY, int flag) {
    try {
        if (isToY) {
            assert(szY >= szData);
            assert(data != nullptr);
            cudaCheck(cudaMemcpy(yD, data, szY, cudaMemcpyDeviceToHost));
            if (yG != nullptr) {
                assert(grad != nullptr);
                cudaCheck(cudaMemcpy(yG, grad, szY, cudaMemcpyDeviceToHost));
            }
        } else {
            assert(szY <= szData);
            SUM::szUpload += szY;
            cudaCheck(cudaMemcpy(data, yD, szY, cudaMemcpyHostToDevice));
            if (yG != nullptr) {
                assert(grad != nullptr);
                SUM::szUpload += szY;
                cudaCheck(cudaMemcpy(grad, yG, szY, cudaMemcpyHostToDevice));
                // cudaCheck(cudaMemcpy(grad, yG, szY, cudaMemcpyHostToDevice));
            }
        }
        return true;
    } catch (...) {
        return false;
    }
}*/

//  __host__​cudaError_t cudaMemcpy ( void* dst, const void* src, size_t count, cudaMemcpyKind kind )
bool huTensor::OverWrite(hGTensor hGT, bool isSrc, int flag) {
    size_t nEle = size();
    assert(hGT->type == type);
    // assert(isSameShape(hGT) && szData > 0);
    assert(szData_ == hGT->szData_);
    if (isSrc) {  //  hGT is src
        huTensor* src = dynamic_cast<huTensor*>(hGT.get());
        if (src == nullptr)  //  hGT => this
            cudaCheck(cudaMemcpy(data, hGT->data, szData_, cudaMemcpyHostToDevice));
        else {
            cudaCheck(cudaMemcpy(data, hGT->data, szData_, cudaMemcpyDeviceToDevice));
        }
    } else {  //  this => hGT
        assert(0);
    }

    return true;
}

hGTensor huTensor::CrossEntropy(const hGTensor b, int flag) { return b; }

// static float* devBlockSum2 = nullptr;
double GTensor::Length(int type, int flag) {
    bool is_first_pass = true;
    size_t nEle        = size();
    floatX* src        = type == 1 ? (floatX*)grad : (floatX*)data;
    assert(src != nullptr);
    assert(sizeof(floatGrad) == sizeof(floatX));

    // float a = global_norm_squared((floatX*)(src), nEle, 0, 1, is_first_pass, main_stream); //0.00190092938
    float a = 0.0;

    constexpr int block_size = 512, num_slices = 1;
    auto now             = GST_us();
    const int dMaxThread = deviceProp.maxThreadsPerMultiProcessor * deviceProp.multiProcessorCount, grid_size = dMaxThread / block_size;

    using x128 = PackedN<floatX, 16 / sizeof(floatX)>;
    assert(nEle % x128::size == 0);
    double len = 0.0, *devSum2 = (double*)GTensor::stat_info;
    D20(devSum2, sizeof(double));
    CU_x2_atomic<<<CEIL_DIV(nEle / x128::size, block_size), block_size, 0, main_stream>>>(devSum2, src, nEle);
    D2e(devSum2, len, std::string(name) + "::Length");
    a = len;

    // SUM::tX1 += GST_us()-now;
    if (type == 1) {
        gnorm = sqrt(a);
        // if (fabs(gnorm) < 1.0e-10) {  //  0.0435996503
        //     Print(name, 1, -1);
        //     _INFO("\tZero |g|=%g@%s!", gnorm, name);
        // }
        if (isnan(gnorm)) {
            Print(name, 1, -1);
            _INFO("!!! NAN |g|@%s !!!\n", name), exit(KOIFISH_GRAD_EXPLODE);
        }
    } else {
        wnorm = sqrt(a);
    }
    a = sqrt(a / nEle);

    return gnorm;
}

huTensor::~huTensor() { Free(); }

template <class T, int NUM_THREADS = CU_T4B_SMALL>
__global__ static void CU_ternary_v0(float* out, T* x0, int N) {  // block version
    int tid = threadIdx.x, warp = tid / WARP_SIZE, lane = tid % WARP_SIZE;
    int idx = blockIdx.x * NUM_THREADS + tid, blockSize = blockDim.x;
    // if(idx >= N) { return; }

    __shared__ float average;
    // __shared__ T Ta,Tb;
    float sum = 0.0f, a;
    for (int j = tid; j < N; j += blockSize) {
        a = CU_T2Float(x0 + j);
        sum += fabs(a);  //	6.5
                         // sum += (float)(x0[j]);				//	6.3
    }
    float block_sum = blockReduce_v0<warpReduceSum>(sum, true);
    // if (tid == 0) atomicAdd(out, block_sum);
    // SYNC_GRID();
    if (tid == 0) {
        *out    = block_sum;
        average = (*out / (N)) + 1.0e-5;
        out[1]  = average;
        //  average = average/2;
    }
    for (int j = tid; j < N; j += blockSize) {
        a     = CU_T2Float(x0 + j);
        x0[j] = a > average / 2 ? (T)1.0 : a < -average / 2 ? (T)(-1.0) : (T)(0.0);
    }
    __syncthreads();
}

template <class T, int NUM_THREADS = CU_T4B_SMALL>
__global__ static void CU_binary_(float* out, T* x0, size_t N) {  // block version
    int tid = threadIdx.x, warp = tid / WARP_SIZE, lane = tid % WARP_SIZE;
    int idx = blockIdx.x * NUM_THREADS + tid, blockSize = blockDim.x;
    // if(idx >= N) { return; }

    __shared__ float average;
    // __shared__ T Ta,Tb;
    float sum = 0.0f, a;
    for (int j = tid; j < N; j += blockSize) {
        a = CU_T2Float(x0 + j);  //	6.5
        sum += (float)(a);       //	6.3
    }
    float block_sum = blockReduce_v0<warpReduceSum>(sum, true);
    // if (tid == 0) atomicAdd(out, block_sum);
    // SYNC_GRID();
    if (tid == 0) {
        *out    = block_sum;
        average = (*out / (N)) + 1.0e-5;
        out[1]  = average;
        //  average = average/2;
    }
    for (int j = tid; j < N; j += blockSize) {
        a     = CU_T2Float(x0 + j);
        x0[j] = a - average > 0 ? (T)1.0 : (T)(-1.0);
    }
    __syncthreads();
}

int _CheckX2Tile_(floatX* A, floatGama* hgama, int M, int N, int flag) {
    int r, c, nz = 0;
    floatGama* gama = hgama;
    float off, off_0 = FLT_MAX, off_1 = -FLT_MAX, a, average;
    for (int r0 = 0; r0 < M; r0 += THREAD_TILE_M) {
        for (int c0 = 0; c0 < N; c0 += THREAD_TILE_N, gama++) {
            float tile_sum = 0;
            for (r = r0; r < r0 + THREAD_TILE_M; r++) {
                for (c = c0; c < c0 + THREAD_TILE_N; c++) {
                    a = (float)(A[r * N + c]);
                    tile_sum += a;
                    average += fabs(a), nz++;
                }
            }
            tile_sum /= THREAD_TILE_M * THREAD_TILE_N;
            a   = *gama;
            off = fabs(tile_sum - a);                           //  0.294229507
            if (off > max(fabs(tile_sum), fabs(a)) * 1.0e-2) {  // 0.0158233643
                assert(0);
                break;
            }
            off_0 = std::min(off_0, off), off_1 = std::max(off_1, off);
        }
    }
    average /= (M * N);
    if (sizeof(floatGama) == 4)
        assert(off_1 < average * 1.0e-6);
    else
        assert(off_1 < average * 1.0e-2);
    return 0x0;
}

bool huTensor::Mutation(int flag) {
    if (!isWMAT())
        return false;
    float w0 = wnorm;
    if (0) {
        Print(name, 0, -1);
        Length(0);  //  type == 1 ? (floatX*)grad : (floatX*)data;
        assert(fabs(w0 - wnorm) < 1.0e-5 * wnorm);
    }

    int nParam = size(), dT4B = 512, M = ne[0], N = ne[1], mGRID = CEIL_DIV(M, dT4B), pGRID = CEIL_DIV(nParam, dT4B), nRander = M;
    curandState* d_states;
    cudaCheck(cudaMalloc(&d_states, nRander * sizeof(curandState)));
    int seed = 42;  // rander.RandU32();
    CU_initrand<<<CEIL_DIV(nRander, 256), 256>>>(d_states, seed, nRander);

    float T_scale = wnorm == 0 ? 1.0 : sqrt(wnorm * wnorm / M / N), T_mutation = 1.0e-5;  //  1.0e-4 would explode
    CU_mutation_<<<mGRID, dT4B, 0, main_stream>>>(d_states, T_mutation, T_scale * 0.01, (floatX*)(data), (floatX*)nullptr, nParam, N);
    cudaCheck(cudaFree(d_states));
    return true;
}

float huTensor::ToF8Ex(int tpX, int flag) {
    double t0      = GST_ms();
    void* data_fp8 = nullptr;
    /*typNUMBER oldType = type;
    Print("BF16", 0, 0);
    if (!ReShape(shape, typNUMBER::F8E5M2, F_OP_NO_REALLOC))
        return 0.0;
    */
    size_t nEle = size(), dGrid = CEIL_DIV(nEle, CU_T4B_MIDDLE);
    string desc = name, suffix = isParam() ? ".w" : ".a";
    Alloc_1(&data_fp8, true, desc + suffix, szData_ + szGama_, SRC_LOC);
    switch (type) {
        case typNUMBER::BF16:
            CU_Float2F8<bf16><<<dGrid, CU_T4B_MIDDLE>>>((bf16*)data, (f8e5*)data_fp8, nEle, 0, 0);
            break;
        default:
            assert(0);
            break;
    }
    AfterQuant(nullptr, typNUMBER::F8E5M2, data_fp8);
    /*Free_1(&data_old);
    data = data_fp8;
    Print("F8Ex", 0, 0);
    for (auto t : refered) {
        assert(t->type == oldType);
        t->type = type;
    }*/
    SUM::tF8Ex += GST_ms() - t0;
    return 1.0;
}
/*
bool huTensor::ToTernary(floatX* paramX, int flag) {
    if (!BIT_TEST(flags, GTensor::F_TERNARY))
        return false;
    size_t count = size(), dT4B = CU_T4B_SMALL, smemPB = 1024 * sizeof(float);
    bool isOverwrite = false;
    assert(this->isParam() && paramX != nullptr);
    assert(isWMAT());  // only for 2D weight
    // auto dGRID         = 1;  // hFish->curDevice()->GridDim(count);
    // void* kernelArgs[] = {(void*)&gama_T, (void*)&data, (void*)&ne[0], (void*)&ne[1], (void*)&tpQuant};
    if (type == typNUMBER::T_BINARY_TILE) {
        dim3 dBlock(THREAD_TILE_M * THREAD_TILE_N), dGrid(CEIL_DIV(ne[0], THREAD_TILE_M), CEIL_DIV(ne[1], THREAD_TILE_N));
        assert(ne[0] % THREAD_TILE_M == 0 && ne[1] % THREAD_TILE_N == 0);
        CU_X2Tile_<floatX><<<dGrid, dBlock, smemPB, main_stream>>>(paramX, gama_T(), 0.0, ne[0], ne[1], isOverwrite, 0, 0);
    } else
        CU_X2ternary_<floatX><<<CEIL_DIV(ne[0], dT4B), dT4B, smemPB, main_stream>>>(gama_T(), paramX, (char*)data, ne[0], ne[1], 1, true);
    // tNormOf();
    PrintTensor<floatX>("BitOfX0", paramX, true, ne[0], ne[1], 1, 1, 0);
    // gBUFF->tmpTernary->Print("BitOfX0", 0, -1, count);
    // D2H(gama_T(), info, sizeof(info));   // floatGama->float

    // gBUFF->tmpTernary->Print("X2T", 0, -1, count);
    if (1) {  //  only for debug
        if (type == typNUMBER::T_BINARY_TILE) {
            // GetDataX();
            floatX* hx       = new floatX[size() * 2];
            floatGama* hgama = (floatGama*)(hx + size());
            D2H(gama_T(), hgama, size() * sizeof(floatGama) / THREAD_TILE_M / THREAD_TILE_N);
            D2H(paramX, hx, size() * sizeof(floatX));
            _CheckX2Tile_(hx, hgama, ne[0], ne[1], 0x0);
            delete[] hx;
        } else {
            assert(gBUFF->tmpFF1->size() >= count);
            CU_ternary2X_v0<floatX><<<CEIL_DIV(ne[0], dT4B), dT4B, smemPB, main_stream>>>(gama_T(), (hBITARR)data, ToX(gBUFF->tmpFF1), ne[0], ne[1]);
            double off = CU_OFF_avg(paramX, ToX(gBUFF->tmpFF1), count);
            gBUFF->tmpFF1->Print("BitOfX", 0, 0, count);
            // assert(off <= 1.0e-5);
        }
    }

    // if (tpQuant == QUANT_ALG::W_NOSCALE) {
    //     assert(info[0] == 1.0);
    // }
    // Print(name,0,-1);
    if (DEBUG.T_ternary == 1) {
        cudaCheck(cudaMemcpy(data, paramX, sizeof(floatX) * count, cudaMemcpyDeviceToDevice));
    }
    return true;
}*/

GST_TensorBuffer::GST_TensorBuffer(Fish* hFis_, int flag) : hFish(hFis_) {
    try {
        assert(hFish != nullptr);

    } catch (const std::exception& e) {  // If a constructor throws an exception, the object's lifetime is considered to have never begun.​ Its destructor
                                         // will not​ be called.
        _INFO("%s", e.what());
        fflush(stdout);
        return;
    } catch (const char* info) {
        _INFO("%s", info);
        fflush(stdout);
        return;
    } catch (...) {
        _INFO("\r\n%s  Unknown exception !!!", __func__);
        fflush(stdout);
        return;
    }
}

//  [8,128,1024,1]
bool GST_TensorBuffer::Prepare(int flag) {
    try {
        auto& config = hFish->config;
        int B, T, nEmbed = config.nEmbed(), nMostChat = hFish->curChatLen(LIMIT);
        hFish->GetNeuronBT(B, T);
        int q_dim = config.Q_dim(), kv_dim = config.KV_dim(), mostC = std::max(nEmbed, q_dim);  // config.nEmbed(-1);
        assert(q_dim >= kv_dim);
        int nVocab = hFish->nClass();
        if (config.model.isPaddedCls) {
            nVocab = ceil(nVocab / 128.0) * 128;
        }
        int Vp = (int)(nVocab * 1.1), NH = config.n_head(), nFF = config.n_ff();
        size_t nFFW = (size_t)(B)*T * nFF, nPrelogist = 0;  // (size_t)(dB)*T * Vp;
        if (hFish->isTrain()) {
            int dB = config.model.preLogits_dB < 0 ? B : config.model.preLogits_dB;
            assert(B % dB == 0);
            nPrelogist = (size_t)(dB)*T * Vp;
        } else {
            nPrelogist = Vp;  // 1 token for NTP
        }
        size_t nTmp = std::max(nFFW, nPrelogist);  //
        assert(nTmp < INT_MAX);
        typNUMBER tpA = config.model.tpActivation, tpG = config.model.tpGradient, tpW = config.model.tpWeight;
        // cuLiteTest(B,T,C);

        SHAPE sp4 = {B, T, max(nFF, q_dim + kv_dim * 2)}, sp0 = {(int)nTmp}, spB = {B, 1, 1};
        SHAPE spMost    = {mostC, T, B};  //  {B, T, mostC}
        Qlen            = std::make_shared<huTensor>(hFish, "Qlen", spB, typNUMBER::I32, true, GTensor::F_DEBUG, SRC_LOC);
        KVlen           = std::make_shared<huTensor>(hFish, "KVlen", spB, typNUMBER::I32, true, GTensor::F_DEBUG, SRC_LOC);
        bt4c            = std::make_shared<huTensor>(hFish, "tmpBT4c", sp4, tpA, true);
        tmpFF1          = std::make_shared<huTensor>(hFish, "tmpFF1", sp4, tpA, true);
        SHAPE spTernary = {mostC, max(nVocab, 3 * mostC)};
        tmpTernary      = std::make_shared<huTensor>(hFish, "tmpTernary", spTernary, typNUMBER::BF16, true);  // Only weight would in ternay bit

        scratch = std::make_shared<huTensor>(hFish, "tmpScratch/output", sp0, tpA, true);  //  may reduce memory by sp0=sp0/VP

        delta = std::make_shared<huTensor>(hFish, "tmpDelta", spMost, tpG, true);

        tmpDelta = std::make_shared<huTensor>(hFish, "tmpDelta2", spMost, tpG, true);

        tmpQout = std::make_shared<huTensor>(hFish, "tmpQout", SHAPE({B, T, q_dim}), tpA, true, GTensor::F_DEBUG);
        // gBUFF->tmpQout->data = (hBITARR)GTensor::buff + offset, offset += gBUFF->tmpQout->nByte();
        tmpKout = std::make_shared<huTensor>(hFish, "tmpKout", SHAPE({B, T, kv_dim}), tpA, true, GTensor::F_DEBUG);
        // gBUFF->tmpKout->data = (hBITARR)GTensor::buff + offset, offset += gBUFF->tmpKout->nByte();

        GTensor::host_buff = new float[scratch->size()];
        if (hFish->isModel({NTP_GUPPY})) {
            tmpW = std::make_shared<huTensor>(hFish, "tmpW", SHAPE({nEmbed, nFF}), tpW, true);
        }
        if (hFish->isModel({NTP_QWEN2, NTP_QWEN3, MD_QWEN, MD_AR_QWEN})) {
            gate_delta = std::make_shared<huTensor>(hFish, "tmpGateDelta", SHAPE({B, T, nFF}), tpG, true);
        }
        switch (hFish->phase) {
            case P_CHAT_1:
                //  @KERNEL_PIPE
                outL = std::make_shared<huTensor>(hFish, "OutL_CHART_1", SHAPE({nEmbed * 3 + q_dim + nFF * 2 + NH * nMostChat * 2}), tpA, true);
                // outL = std::make_shared<huTensor>(hFish, "tmpOutL", spMost, tpA, true);
                break;
            case P_CHAT_N:
                outL = std::make_shared<huTensor>(hFish, "tmpOutL", spMost, tpA, true);
                break;
            default:
                outL = std::make_shared<huTensor>(hFish, "tmpOutL", spMost, tpA, true);
                break;
        }

        // tmpGW = std::make_shared<huTensor>(hFish, "tmpGW", SHAPE({nEmbed, nFF}), tpG, true);
        const int dMaxThread = deviceProp.maxThreadsPerMultiProcessor * deviceProp.multiProcessorCount;
        cudaCheck(cudaMalloc(&GTensor::stat_info, sizeof(float) * std::max(KOIFISH_MAX_PROBE_LEN, dMaxThread)));
        //  GTensor::buff = hCLS->preLogits->data;

        return true;
    } catch (const std::exception& e) {
        _INFO("%s", e.what());
        fflush(stdout);
        return false;
    } catch (const char* info) {
        _INFO("%s", info);
        fflush(stdout);
        return false;
    } catch (...) {
        _INFO("\r\n%s  Unknown exception !!!", __func__);
        fflush(stdout);
        return false;
    }
}

template void Distri_PIPE::OnArray<floatX>(size_t N, floatX* arr, bool, int);
// template void Distri_PIPE::OnArray<float>(size_t N, float* arr, bool, int);
template <typename T>
void Distri_PIPE::OnArray(size_t N, T* arr, bool isHost, int flag) {
    if (isHost) {
        G_NORM_STAT<bf16>(N, arr, sum_2, sum_1, nrm_1);
    } else {
        float prober[8];
        CU_NORM_STAT<bf16><<<1, 1, 0, main_stream>>>(N, arr, GTensor::stat_info);  // v0
        D2H(GTensor::stat_info, prober, sizeof(float) * 8);
        sum_2 = prober[1], sum_1 = prober[2], nrm_1 = prober[3];
        if (1) {  // Verify error
            double hmean = 0, hsum_1 = 0.0, hsum_2 = 0.0, hnrm_1 = 0.0;
            T* tmp = new T[N];
            D2H(arr, tmp, sizeof(T) * N);
            G_NORM_STAT<bf16>(N, tmp, hsum_2, hsum_1, hnrm_1);
            assert(fabs(hsum_1 - sum_1) <= 1.0e-6 * hsum_1);
            assert(fabs(hsum_2 - sum_2) <= 1.0e-6 * hsum_2);
            assert(fabs(hnrm_1 - nrm_1) <= 1.0e-6 * hnrm_1);
            delete[] tmp;
        }
    }
}

size_t cudnn_qkv_forw(Fish* hFish, int B, int Hq, int Hkv, int T, int HS, QKV_PACK qkv4dnn, bool isCausal = false, bool padding_mask = false, int flag = 0x0);
size_t cudnn_qkv_back(Fish* hFish, int B, int Hq, int Hkv, int T, int HS, QKV_PACK qkv4dnn, bool isCausal = false, bool padding_mask = false);
// int test_FA2();
bool Fish::AllocBuffer(int flag) {
    try {
#ifdef __USE_TVM__
        test_FA2();
#endif
        int B = config.n_batch(), T = curContextLen(LIMIT), NH = config.n_head(), head_dim = config.head_dim();
        int group = NH / config.n_head_kv();
        if (isLocalInfer) {
            if (config.phase == P_CHAT_1) {  // P_EVAL no need cache!
                // hCache = std::make_shared<KVCache>(this);
            }
        }
        bool isCUDNN = !isAtPhase({P_CHAT_1});
        if (isModel({MD_QWEN, MD_AR_QWEN})) {
        } else if (isModel({NTP_QWEN38_STRATA})) {
            isCUDNN = false;
        } else {
            hCache = std::make_shared<KVCache>(this);
        }

        bool isCausal = config.model.isCausalMask, padding_mask = phase == P_SFT;
        if (isCUDNN) {  // phase != P_CHAT_1 , P_EVAL_CHAT
#ifdef __USE_CUDNN__
            cudnn_qkv_forw(this, B, NH, config.n_head_kv(), T, config.head_dim(), config.model.qkv4dnn, isCausal, padding_mask);
            if (!isAtPhase({P_EVAL_, P_CHAT_N, P_EVAL_CHAT})) {
                size_t alloc = cudnn_qkv_back(this, B, NH, config.n_head_kv(), T, config.head_dim(), config.model.qkv4dnn, isCausal, padding_mask);
                _INFO("\tcudnn_qkv_back = %.5gM\n", alloc / 1.0e6);
            }
            if (isModel({MD_AR_QWEN})) {
                cudnn_qkv_forw(this, B, NH, config.n_head_kv(), T, config.head_dim(), config.model.qkv4dnn, !isCausal, padding_mask);
                if (!isAtPhase({P_EVAL_, P_CHAT_N})) {
                    size_t alloc = cudnn_qkv_back(this, B, NH, config.n_head_kv(), T, config.head_dim(), config.model.qkv4dnn, !isCausal, padding_mask);
                    _INFO("\tcudnn_qkv_back = %.5gM\n", alloc / 1.0e6);
                }
            }
#endif
            size_t mostQKV          = B * T * NH * head_dim + B * NH * T +                // dQ[[batch, seq_len, heads, dim_qk]] + Delta[batch, heads, seq_len]
                                      B * T * config.n_head_kv() * head_dim * group * 4;  // [groups, batch, seq_len, head_kv, dim_v]
            GTensor::workspace_size = std::max(GTensor::workspace_size, mostQKV * 4);     // 134742016
            GTensor::workspace_size = std::max(GTensor::workspace_size, (size_t)32 * 1024 * 1024);
            assert(GTensor::workspace_size >= 32 * 1024 * 1024);
            cudaCheck(cudaMalloc(&GTensor::qkv_workspace, GTensor::workspace_size));
        } else {
            GTensor::workspace_size = std::max(GTensor::workspace_size, (size_t)32 * 1024 * 1024);
            cudaCheck(cudaMalloc(&GTensor::qkv_workspace, GTensor::workspace_size));
        }

        return true;
    } catch (const std::exception& e) {
        _INFO("%s", e.what());
        fflush(stdout);
        return -1000;
    } catch (const char* info) {
        _INFO("%s", info);
        fflush(stdout);
        return -1001;
    } catch (...) {
        _INFO("\r\n%s  Unknown exception !!!", __func__);
        fflush(stdout);
        return -2001;
    }
}