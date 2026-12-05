/**
 *  SPDX-FileCopyrightText: Yingshi Chen <gsp.cys@gmail.com>
 *  SPDX-License-Identifier: MIT
 *
 *  Perceptrons
 *
 *  \brief Neurons & Perceptrons
 *  \author Yingshi Chen
 */
#include <set>

#include "../Shoal/gLLM.hpp"
#include "../Tensor/GeQuant.hpp"
#include "../lenda/kernel/SVD.hpp"
#include "HotPicker.hpp"
#include "Neuron.hpp"
#include "Optimizer.hpp"
#include "gLLM.hpp"

/**
 * 1. Most open‑source LLMs (LLaMA, Mistral, GPT‑J, Pythia, Falcon, etc.) do NOT use PyTorch’s default Gaussian init.
 *      for example:    nn.init.uniform_(emb.weight, -1.0 / math.sqrt(dim), 1.0 / math.sqrt(dim))
 * 2. Most diffusion LLMs use Gaussian initialization for embeddings, not uniform, because diffusion training is noise‑dominated
 * 3. Default PyTorch’s nn.Embedding would call "init.normal_(self.weight)"
 */
TokenEmbed::TokenEmbed(Fish* hG_, const std::string& key_, const JSON& jit, int flag) : SparseNeuron(key_, jit, hG_, flag) {
    auto dims = hFish->config.model.token_embeds;
    nVocab    = hG_->nClass();
    latent    = hFish->config.nEmbed(-1);
    shape.clear();
    hostID = new int[nVocab];
    rRounding.Init(20250903);
    /*if(jvals.size()==2){
        shape={(int)(jvals[0]),(int)(jvals[1])};
    }else{
        shape = {nCls,C};
    }    */
    assert(latent > 0);
    isAddPos = type_info[type_info.length() - 1] == '+';
    if (hG_->config.model.rope_type != ROPE_NONE) {
        isAddPos = false;
    }
    UpdateBucket(0x0);
}
TokenEmbed::~TokenEmbed() {
    FREE_a(workload_indices);
    FREE_a(bucket_info);
    FREE_a(hostID);
}

bool TokenEmbed::SetMAEC(hMAEC mae_, int flag) {
    maec = mae_;
    // latent = maec->nIn;
    for (auto ac : maec->codes) {  // ugly design
        SLP &up = ac->up, &down = ac->down;
        out->AddSrc({up.w, up.b, up.out, down.w, down.b, down.out});
    }
    return true;
}

/**
 * 1.   isEmbedWithNorm - Best choice is empirical, not theoretical!
 *  The norm after embedding would change/adjust the scale of the residual to the next blocks:
        If the |x = self.token_emb(idx)| is too large:
            1. attention logits explode
            2. RoPE magnitudes distort
            3. MLP activations saturate
            4. gradients become unstable
        If it’s too small:
            1. early layers learn slowly
            2. model underfits
            3. training becomes brittle
            4. Embedding norm is a cheap, single‑line fix for this.
 */
bool TokenEmbed::Build(int flag) {
    void* ctx     = hFish->GetGGCTX(1);
    hFish->hEmbed = this;
    int flagW = flag, n = nVocab;

    // InitMAC();
    assert(latent > 0);
    typNUMBER tpData = tpWeight;

    bool isTrain = hFish->isTrain();
    string sw = name + MODEL_CARD::sWeight, sb = name + ".pos";

    if (hFish->config.model.isPaddedCls) {
        flagW |= GTensor::F_PADDED;
        padded_nCls = ceil(n / 128.0) * 128;
    } else
        padded_nCls = n;
    // w = GT(hFish, tpData, {latent, padded_nCls}, flagW);  // padded_nCls
    w = GT(hFish, tpData, {padded_nCls, latent}, flagW);
    hFish->InitGensor(ctx, sw.c_str(), w, true);
    /*if (!hFish->config.model.isEmbedWeightTying) {
        wInv = GT(hFish, tpData, {padded_nCls, latent}, flagW);
        if (padded_nCls > n) {
            wInv->x_shape = {n, latent};
        }
        // sw += ".inv";
        sw = hFish->config.model.sInvEmbed + ".weight";  //"embed_inv.weight";
        hFish->InitGensor(ctx, sw.c_str(), wInv, true);
    } else {
        wInv = w;
    }*/
    if (padded_nCls > n) {
        w->x_shape = {latent, n};
    }

    if (isAddPos) {
        n  = hFish->config.n_ctx();
        b  = GT(hFish, tpData, {latent, n});
        sb = "position_embd.weight";
        hFish->InitGensor(ctx, sb.c_str(), b, true);
    }
    if (hFish->isModel({NTP_GUPPY})) {
        // lnW.BuildX(name+".norm",{padded_nCls},hFish,flag);
        // if(wInv_!=w)
        //     lnWInv.BuildX(name+".norm"+".inv",{padded_nCls},hFish,flag);
    }

    SHAPE s3 = {B, T, latent};
    out      = std::make_shared<huTensor>(hFish, name + ".batch", s3, w->type, false);
    if (hFish->config.isShareLayerOut()) {
        out->SetRefer(gBUFF->outL);
    }

    quant_params.Init4Neuron(name, hFish->config.jQuant, this);
    quant_params.spMost = w->shape;
    hQuant              = GeQuant::MakeInstance(this, name, quant_params, {this}, 0x0);  //  {Q.w,proj_cat.w}
    w->hQuant_           = hQuant;                                                        // hack for isWMAT() check
    // hFish->InitGensor(ctx,name+".batch",out,false);

    return true;
}
/*
   batch(tokens) embeddings from glob token embedding(w)
*/
hGTensor TokenEmbed::Ming(RLS_BP* ctx_, hGTensor tokens, int flag) {
    // GeNeuron::BeforeMing(ctx_,tokens,flag);
    int seed     = 0;  //  rRounding.RandInt32();       //Nearly same as 0
    string sw    = name + "_rows";
    hGTensor cur = nullptr;
    if (hFish->isSymbolic()) {
        assert(tokens->type == typNUMBER::I32);
        /*if (wInv != w)
            out->AddSrc({w, tokens, b, lnW.w, wInv});  //, lnWInv.w
        else*/
        out->AddSrc({w, tokens, b, lnW.w});
        cur = out;
    } else {
        cur = OnEmbed(tokens, seed);
    }

    cur = AfterMing(ctx_, cur, flag);
    return cur;
}
string TokenEmbed::__repr__(string& suffix, string& prefix, int flag) {
    char buf[5012]  = "\0";
    const char* tab = prefix.c_str();
    bool isSym      = hFish->config.model.isEmbedWeightTying;
    sprintf(buf + strlen(buf), "%s {EMBED n=%d %s} %s", tab, nVocab, isAddPos ? "+POS" : "", isSym ? "SYM" : "");
    if (flag > 0)
        _INFO("%s", buf);
    return buf;
};

bool TokenEmbed::AfterActivate(hGTensor t, DATA_PLACE target, int typ, int flag) {
    // if (BIT_TEST(t->flags, GTensor::F_PARAM)) {
    //     floatX* tmp = new floatX[t->size()];
    //     GRanderTorch rander(20260714);
    //     H2D(t->data, tmp, t->nByte());  // BPE(type)
    //     delete[] tmp;
    // }

    return true;
};

hGTensor VarCoder::ENC(const hGTensor x0) {
    /*hGTensor x = encode*x0;
    switch(tpNorm){
    case 0:
        x = x->Relu();
        break;
    case 1:
        x = x->Silu();
        break;
    case 2:
        x = x->Norm(1.0e-5);
        break;
    }

    if(isResi)
        resi = x;

    return x;*/
    return nullptr;
}

hGTensor VarCoder::DEC(hGTensor x) {
    if (down.Empty())  // decode==nullptr
        return x;
    if (resi != nullptr) {
        x += resi;
    }
    // x = decode*x;
    switch (tpNorm) {
        case 0:
            // x = x->Relu();
            break;
        case 1:
            // x = x->Silu();
            break;
        case 2:
            assert(0);  // x = x->Norm(1.0e-5);
            break;
    }

    return x;
}

string VarCoder::__repr__(string& suffix, string& prefix, int flag) {
    char buf[5012]  = "\0";
    const char* tab = prefix.c_str();
    sprintf(buf + strlen(buf), "\n%s\t[%d=>%d]%s resi=%d tpNorm=%d", tab, nTop, nBottom, prefix.c_str(), isResi, tpNorm);
    // _T_repr_(encode,tab,buf);
    // _T_repr_(decode,tab,buf);
    // _T_repr_(norm,tab,buf);
    // _T_repr_(resi,tab,buf);
    if (flag > 0)
        _INFO("%s", buf);
    return buf;
}

VarCoder::VarCoder(Fish* hG_, std::vector<int>& dims, int level, bool isR, bool isB, int tpN, int flag)
    : nTop(dims[level]), nBottom(dims[level + 1]), isResi(isR), tpNorm(tpN) {
    isBias = isB;
    name   = "AE_" + std::to_string(level);
    Init(hG_, 0x0);
    assert(nTop >= nBottom && nBottom > 0);
    Build(flag);
}

MAEC::MAEC(Fish* hG_, const std::string& key_, int flag) {
    name = "MAEC_";  //+key;
    Init(hG_, 0x0);
    auto dims = hFish->config.model.token_embeds;
    if (dims.size() == 1)
        return;

    nIn           = dims[0];
    nOut          = dims[dims.size() - 1];
    int reserve_x = 0;
    int nMap = dims.size() - 1, tpNorm = -1;
    assert(nMap > 0);

    isBias = false;
    codes.clear();
    for (int i = 0; i < nMap; i++) {
        hVarCoder hCoder = std::make_shared<VarCoder>(hFish, dims, i, reserve_x, isBias, tpNorm);
        codes.push_back(hCoder);
    }
    hVarCoder first = codes[0], last = codes[codes.size() - 1];
    /*if(0){
        normE.BuildX(name+"norm_E",{nIn},hFish,flag);
        first->down.out->AddSrc({normE.w,normE.b,normE.out,normE.rstd,normE.mean});
        normD.BuildX(name+"norm_D",{nIn},hFish,flag);
        last->up.out->AddSrc({normD.w,normD.b,normD.out,normD.rstd,normD.mean});
        normE.delta = gBUFF->delta;
        normD.delta = gBUFF->delta;
    }*/

    return;
}
hGTensor MAEC::ENC(hGTensor cur, int flag) {
    if (isForward()) {
        if (!normE.Empty()) {
            normE.cuFlow(cur);
            cur = normE.out;
        }
        for (auto ac : codes) {
            SLP& down = ac->down;
            //    cur->PrintX<floatX>("ac_in",0,-1);
            down.Forw(down.out, cur);
            cur = down.out;  // cur->PrintX<floatX>("ac_out",0,-1);
        }
    } else {
        for (auto it = codes.rbegin(); it != codes.rend(); ++it) {
            hVarCoder ac = *it;  // cur->PrintX<floatX>("ac_in",0,-1);
            SLP& down    = ac->down;
            assert(down.inp != nullptr);
            down.Back(down.delta, down.inp, cur, nullptr, 0);
            cur = down.delta;
        }
        if (!normE.Empty()) {
            normE.cuFlow(cur);
            cur = normE.delta;
        }
    }
    return cur;
}

hGTensor MAEC::DEC(hGTensor cur, bool isForw, int flag) {
    if (isForw) {  //  !=isForward()
        for (auto ac : codes) {
            SLP& up = ac->up;
            //    cur->PrintX<floatX>("ac_in",0,-1);
            up.Forw(up.out, cur);
            cur = up.out;  // cur->PrintX<floatX>("ac_out",0,-1);
        }
    } else {
        for (auto it = codes.rbegin(); it != codes.rend(); ++it) {
            hVarCoder ac = *it;  // cur->PrintX<floatX>("ac_in",0,-1);
            SLP& up      = ac->up;
            assert(up.inp != nullptr);
            up.Back(up.delta, up.inp, cur, nullptr, 0);
            cur = up.delta;
        }
    }
    return cur;
}
string MAEC::__repr__(string& suffix, string& prefix, int flag) {
    string p    = prefix + "\t";
    string info = p + name + "{ bias=" + std::to_string(isBias);
    info += "\n" + normE.__repr__(suffix, p, flag);
    for (auto ac : codes) {
        info += ac->__repr__(suffix, p, flag);
    }
    info += "\n" + normD.__repr__(suffix, p, flag);
    info += prefix + "\t}\n";
    return info;
};

//  https://arxiv.org/pdf/2110.08614     Spectral Embedding by GNN
SpectralEmbed::SpectralEmbed(Fish* hG_, const std::string& key_, const JSON& jit, int flag) : TokenEmbed(hG_, key_, jit, flag) {}

VarCoder::VarCoder(Fish* hG_, const std::string& key_, const JSON& jit, int flag) : SparseNeuron(key_, jit, hG_, flag) {
    if (jvals.size() >= 2) {
        shape = {(int)(jvals[0]), (int)(jvals[1])};
    } else {
        int n_ff = hFish->config.n_ff(), nEmbd = hFish->config.nEmbed();
        shape = {nEmbd, n_ff};
    }
    assert(shape[0] > 0 && shape[1] > 0);
    nBottom = shape[0], nTop = shape[1];
}

FFN::FFN(Fish* hG_, const std::string& key_, const JSON& jit, int flag) : VarCoder(hG_, key_, jit, flag) {
    remater_ffn = hFish->config.common.remater_ffn;  // false;

    up.SetDType(tpWeight, tpActivation, tpGradient);
    down.SetDType(tpWeight, tpActivation, tpGradient);
    gate.SetDType(tpWeight, tpActivation, tpGradient);
    if (hG_->config.model.isFFNWeightTying) {
        // isMirror = true;      Need more time to study its effect
    }
    isNormalDown = hFish->isModel({NLP_BITNET});
    if (hFish->config.ModelArch() == NTP_GUPPY) {  //->config.model.isFFNShareParam;
        int nSample = nTop;
        int nVocab  = hFish->nClass();
        if (nSample == nVocab) {
            // compression = SAMPLE;
            // for(int i=0;i<nSample;i++){
            //     samples[i] = i;
            // }
        } else {
            compression = SAMPLE;
        }
        hSamps = GT(hFish, typNUMBER::I32, {nSample}, 0x0);
        hSamps->Alloc();
        // GT({nSample},samples,typNUMBER::I32,0x0);
        isShareParam = true;
        isBias       = false;
    }
    tpNorm = 2;
}
bool VarCoder::Build(int flag_0) {
    int flagSLP = flag_0 | F_DELTA;  // 131072

    if (tpNorm > 0)
        norm.BuildX(_NAME(name, FFN_PRE_NORMAL), {nBottom}, hFish, flag_0 | F_DELTA);  // name + ".norm",
    if (isNormalDown) {
        normDown.BuildX(_NAME(name, FFN_NORMAL_DOWN), {nTop}, hFish, flag_0 | F_DELTA);
    }
    if (hFish->isModel({NTP_QWEN2, NTP_QWEN3, NLP_BITNET, MD_QWEN, MD_AR_QWEN})) {
        // qwen 2.5 same as qwen 3.0!
        up.BuildX(_NAME(name, FFN_UP), {nTop, nBottom}, hFish, flagSLP);
        if (hFish->config.model.isFFNGate)
            gate.BuildX(_NAME(name, FFN_GATE), {nTop, nBottom}, hFish, flag_0);
        // gate should alloc delta for its gpu memory!
        down.BuildX(_NAME(name, FFN_DOWN), {nBottom, nTop}, hFish, flagSLP);
    } else {
        down.BuildX(name + "_down", {nBottom, nTop}, hFish, flagSLP);
        up.BuildX(name + "_up", {nTop, nBottom}, hFish, flagSLP);
        if (isMirror) {
            down.w        = nullptr;
            down.w        = up.w;
            down.isTransW = true;
        }
    }
    up.SetGanglia(this);
    if (!gate.Empty())
        gate.SetGanglia(this);
    down.SetGanglia(this);

    if (!isBias) {
        up.b   = nullptr;
        down.b = nullptr;
        if (!gate.Empty())
            gate.b = nullptr;
    }

    return true;
}

void Relu::BuildX(const std::string& key_, const SHAPE& sp, Fish* hG_, int flag) {
    hFish = hG_;
    fAct  = hFish->config.model.fActFFN;

    shape = sp;
    assert(shape.size() == 3);
    B = shape[0], T = shape[1];
    size_t nz = SHAPE2NZ(shape);
    if (nz >= std::numeric_limits<int>::max() && fAct == SWIG) {
        _ERROR("Relu::swiglu input too large(%ld)", nz);
    }
    if (hFish->isTrain() && fAct == SWIG)
        version = 1;
};

FFN* FFN::first = nullptr;
bool FFN::Build(int flag_0) {
    delta        = gBUFF->delta;
    SHAPE sp     = {shape[0]}, sp2;
    void* ctx_   = hFish->GetGGCTX(1);
    bool isTrain = hFish->isTrain();
    int flag     = flag_0;
    latent       = shape[1];

    relu.BuildX(_NAME(name, FFN_RELU), {B, T, latent}, hFish, flag_0);
    relu.slp_gate = &gate;
    // flag |= GeNeuron::F_BIAS;
    // sp3 = {B, T, latent};
    sp2 = {(int)hFish->config.nEmbed(), T, B};  //{B, T, (int)hFish->config.nEmbed()};
    // dump_flag = -1;
    // relu.out = std::make_shared<huTensor>(name+"_relu",sp3,tpWeight,false);
    // gate.BuildX(name + "_gate", {shape[0], shape[1]}, hFish, flag);

    VarCoder::Build(flag);
    relu.fAct = hFish->config.model.fActFFN;
    if (isShareParam) {
        TokenEmbed* embed = hFish->GetNeuron<TokenEmbed>("TokenEmbed", 0);
        down.SetEmbed(embed, 0);  // down.isTransW = true;
        up.SetEmbed(embed, 1);
        if (layid == 1) {
            first = this;
        } else {
        }
    }

    if (gBUFF->tmpFF1 != nullptr) {
        assert(gBUFF->tmpFF1->size() >= up.out->size());
        // gelu_fusion = 1;     //  0 = none, 1 = forward, 2 = forward+backward (-1 => per-GPU default)
        if (remater_ffn) {
            BIT_SET(up.out->flags, GTensor::F_NOALLOC);
            if (!gate.Empty())
                BIT_SET(gate.out->flags, GTensor::F_NOALLOC);
            BIT_SET(down.out->flags, GTensor::F_NOALLOC);
        } else {
            // out = norm.out;     ???
        }
        out = std::make_shared<huTensor>(hFish, name + "_out", sp2, tpWeight, false);
        if (hFish->config.isShareLayerOut()) {  //  ???
            out->SetRefer(gBUFF->outL);
        }
    }

    up.w->residual_scale = hFish->config.common.residual_scale;

    if (quant_params.Init4Neuron(name, hFish->config.jQuant, this)) {
        quant_params.spMost = up.w->shape;
        hQuant              = GeQuant::MakeInstance(this, name + "_quant", quant_params, SubNeurons(flag_0), 0x0);  //  {up.w, down.w, gate.w}, down.w, gate.w
    }

    return true;
}

std::vector<GeNeuron*> FFN::SubNeurons(int flag) {
    std::vector<GeNeuron*> neurons = {&up, &down, &norm};  // gate
    if (!normDown.Empty())
        neurons.push_back(&normDown);
    if (!gate.Empty()) {
        neurons.push_back(&gate);
    }
    for (auto n : neurons) {
        assert(n->isValid() && "Invalid neuron of FNN");
    }
    return neurons;
}

hGTensor FFN::Ming(RLS_BP* ctx_, hGTensor inpL, int flag) {
    GeNeuron::BeforeMing(ctx_, inpL, flag);

    hGTensor cur      = inpL;
    hGTensor lastResi = inpL;
    if (hFish->isSymbolic()) {
        auto hX = inpL >> up >> down >> gate >> norm;
        if (isNormalDown)
            hX = hX >> normDown;
        hX = hX >> this;
        // inpL >> up >> down >> gate >> norm >> this;
        cur = out;
        out->AddSrc(up.PickGensors());  // hack
        out->AddSrc(down.PickGensors());
        if (gate.out != nullptr)
            out->AddSrc(gate.PickGensors());
    } else if (hFish->isAtPhase(LIFE_PHASE::P_CHAT_1)) {
        cur = cuInfer(cur, flag);
    } else {  //  high performance fused operator
        cur = cuFlow(cur, 0x0);
    }

    cur = AfterMing(ctx_, cur, flag);
    return cur;
}
string FFN::__repr__(string& suffix, string& prefix, int flag) {
    char buf[5012]  = "\0";
    const char* tab = prefix.c_str();
    string sS = "", sActi = relu.__repr__(suffix, prefix, flag);
    int n = 0;
    switch (compression) {
        case SAMPLE:
            n  = hSamps->size();
            sS = "SAMP_" + std::to_string(samp_1);
            break;
        default:
            sS = /*isSparse ? hPicker->__repr__(suffix, prefix, flag) :*/ "";
            break;
    }

    sprintf(buf + strlen(buf), "%s FFN {hidden=%d} %s %s %s", tab, /*name.c_str(),*/ shape[1], sActi.c_str(), isMirror ? "SYM" : "", sS.c_str());
    if (flag > 0)
        _INFO("%s", buf);
    return buf;
};

string Relu::__repr__(string& suffix, string& prefix, int flag) {
    char buf[5012] = "\0";
    string sS      = std::string(magic_enum::enum_name(fAct));  // ACTIVATION_META[fAct][0];
    sprintf(buf + strlen(buf), "Activation=%s", sS.c_str());
    if (flag > 0)
        _INFO("%s", buf);
    return buf;
}