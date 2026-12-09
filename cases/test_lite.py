import csv
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path  
import json
import argparse 
import json
import time
import math #Use math.isclose(a, b, *, rel_tol=1e-09, abs_tol=0.0)
from SweepHyParams import koifish_one,bubble_one,pangpi_one

# source /home/cys/anaconda3/bin/activate base
# clear && pytest -v -s ./cases/

sExe = "./bin/koifish "
most_iter = 10
def CheckResult(df,line,golden,title="",rel_tol=1e-05):
    if df is None:
        return
    # print(df)
    a = -1.0
    try:
        a = df["loss"][line]
        print(f"{title} loss={a} golden={golden}\n")
    except KeyError:
        print(f"{title} 'loss' column does not exist!\n")
    except IndexError:
        print(f"{title} index out of range!(line={line})\n")
    # a = df["loss"][iter]
    isClose = math.isclose(a,golden,rel_tol=rel_tol, abs_tol=0.0)
    if not isClose:
        print(f"CheckResult failed@{title}! loss={a} golden={golden}\n")
        assert(0)

def xtest_chat_strata():    
    content = bubble_one("Chat_Strata", "--strata \"/all_datasets/strata-data/qwen/IQ3_S/\" --hf_tokenizer \"./assets/tokenizer_QW38/\" --pack \"/home/cys/Github/infer/Strata-data/packs/iq3_s/\" --prompts \"Sally (a girl) has 3 brothers. Each brother has 2 sisters. How many sisters does Sally have?\" --mtp \"/home/cys/Github/infer/Strata-data/mtp/rt\" --max-context 65536 ")    
    assert "has 1 sister" in content 

def xtest_minimind_60M():    
    most_iter = 60
    title = "minimind_pretrain"    # "train_target":"gama" in json file
    dfTrain = koifish_one(title, sExe, "./cases/qwen3/qwen3_596M_q4.json", most_iter=most_iter, train_csv="./Train@[climb]_info_.csv")    
    CheckResult(dfTrain,most_iter,10.291,title=title,rel_tol=0.001)      
    
def xtest_EvalChat():    
    content = bubble_one("EvalChat on many questions", " --hf ./Models/Qwen3-0.6B/ --coral \"/all_datasets/Jev/boolq/data/validation*.parquet\"")    
    assert "does hot and sour soup have a lot of sodium?\n<|im_start|>assistant\n<think>\n\n</think>\n\ntrue   confi=1" in content


def Xtest_kicking_B8():    
    most_iter = 2000
    title = "kicking on Batch=8"
    dfTrain = koifish_one(title, sExe, "./cases/grokking.json", most_iter=most_iter, train_csv="./Eval@[math0_eval]_info_.csv", check_line=False)    
    CheckResult(dfTrain,most_iter//100-1,2.473,title=title,rel_tol=0.001)      # 

def test_chat_dcoder():  
    content = bubble_one("chat_dcoder"," --hf ./Models/dcoder/ --prompts \"Write a quick sort algorithm in c++.\" --seq_len 640 --temperature 0.5 --md_method \"dilate\"") 
    assert "This implementation ensures that the pivot is at the array, and the elements and right of the pivot are the boundaries of the sorted array."  in content


def test_qwen3_596M_q4():    
    most_iter = 60
    title = "QWen3_596M_q4_gama"    # "train_target":"gama" in json file
    dfTrain = koifish_one(title, sExe, "./cases/qwen3/qwen3_596M_q4.json", most_iter=most_iter, train_csv="./Train@[climb]_info_.csv")    
    CheckResult(dfTrain,most_iter,10.291,title=title,rel_tol=0.001)      #  7.972 7.989 8.035

# chat(dcoder): "Write a quick sort algorithm in c++."

def test_mdm_tiny():    
    most_iter = 60
    title = "MaskDiffusion tiny"
    dfTrain = koifish_one(title, sExe, "./cases/mask_diffusion/tiny.json", most_iter=most_iter, train_csv="./Train@[tiny_diffusion]_info_.csv")    
    CheckResult(dfTrain,most_iter,10.993,title=title,rel_tol=0.001)      # 

def test_mdm_coder():    
    most_iter = 60
    title = "MaskDiffusion coder"
    dfTrain = koifish_one(title, sExe, "./cases/mask_diffusion/kcoder.json", most_iter=most_iter, train_csv="./Train@[kcoder]_info_.csv")    
    CheckResult(dfTrain,most_iter,10.657,title=title,rel_tol=0.001)      # 

def test_chat_qwen3_596M():  
    content = bubble_one("chat_qwen3_596M"," --hf ./Models/Qwen3-0.6B/ --prompts \"hello\"")  #./cases/qwen3/qwen3_0.6B.json
    assert "Hello! How can I assist you today?" in content

def xtest_chat_qwen3_4B():    
    content = bubble_one("chat_qwen3_4B"," --hf ./Models/Qwen3-4B/ --prompts \"Sally (a girl) has 3 brothers. Each brother has 2 sisters. How many sisters does Sally have?\"")  #  "./cases/qwen3/qwen3_4B.json"
    assert "Answer: \\boxed{1}" in content  or "Answer: 1" in content or "Answer:1" in content or "answer:1" in content  # "Answer: 1"   "✅ Final Answer:1 ✅"  "Answer: 1 ✅"  "✅Answer: 1"
    # assert content=="Hello! How can I assist you today? 😊\n" or content=="Hello! It seems there was a small glitch. 😊 How can I assist you today?\n"

# deprecated since 20260727
def xtest_chat_qwen3_4B_1():    
    content = bubble_one("chat_qwen3_4B_1","p1  --hf ./Models/Qwen3-4B/ --prompts \"Sally (a girl) has 3 brothers. Each brother has 2 sisters. How many sisters does Sally have?\"")  
    assert "Answer: \\boxed{1}" in content  or "Answer: 1" in content or "Answer:1" in content or "answer:1" in content  # "Answer: 1"   "✅ Final Answer:1 ✅"  "Answer: 1 ✅"  "✅Answer: 1"



def xtest_ising_596M():    
    most_iter = 100
    title = "ising_596M"
    dfTrain = koifish_one(title, sExe, "./cases/qwen3/qwen3_ising.json", most_iter=most_iter, train_csv="./Train@[climb]_info_.csv")    
    CheckResult(dfTrain,most_iter,7.788,title=title,rel_tol=0.001)      #   6.942169    7.589036

def xtest_batch_qwen3_4B():  
    nlayer = 36 #   28 36
    path = "./cases/qwen3/qwen3_0.6B.json" if nlayer==28 else"./cases/qwen3/qwen3_4B.json"
    with open(path, 'r') as f:
        jConfig_0 = json.load(f)    
    start = time.time()
    for layer in range (nlayer):
        jConfig = jConfig_0
        jPath = f"./tests/qwen3_4B_layer{layer}.json"
        with open(jPath, 'w') as f:
            jConfig.setdefault("quantizer", {})["MINI"] = [f"model.layers.{layer}.mlp"]
            jConfig["debug"]["prompts"] = ["hello"]
            jConfig["gpt"]["max_seq_len"] = 128
            json.dump(jConfig, f, indent=4)  # Write JSON to file   
        print(f"\n------- @LAY_{layer} {time.time() - start :.3f}s------")    # ~5s
        content = bubble_one("chat_qwen3_4B",jPath)  
        # Hello! It seems like there might be a small mix-up. I'm Qwen, a large-scale language model developed by Alibaba Cloud. I'm here to help you with any questions or tasks you might have. How can I assist you today? 😊

def test_sft_qwen3_mimimind():    
    most_iter = 30
    title = "sft_[minimind]_QWen3_596M"
    dfTrain = koifish_one(title, sExe, "./cases/qwen3/qwen3_sft.json", most_iter=most_iter, train_csv="./Train@[Chat_JSONL]_info_.csv")    
    CheckResult(dfTrain,most_iter,0.962,title=title,rel_tol=0.001)      #   6.868(iter=180) 6.942169    7.589036

def test_qwen3_596M():    
    most_iter = 80
    title = "QWen3_596M"
    dfTrain = koifish_one(title, sExe, "./cases/qwen3/qwen3_1.json", most_iter=most_iter, train_csv="./Train@[climb]_info_.csv")    
    CheckResult(dfTrain,most_iter,7.932,title=title,rel_tol=0.001)      #   6.868(iter=180) 6.942169    7.589036 7.980

def test_qwen2_494M():    
    most_iter = 70
    title = "QWen2.5_494M"
    dfTrain = koifish_one(title, sExe, "./cases/qwen3/qwen25_1.json", most_iter=most_iter, train_csv="./Train@[shake]_info_.csv")    
    CheckResult(dfTrain,most_iter, 2.893,title=title,rel_tol=0.001)      #  2.979 2.873

def xtest_gpt2_1558M():    
    title = "1558M"
    dfTrain = koifish_one(title, sExe, "./cases/gpt2/1558M_F8_B80/F8_B32.json", most_iter=most_iter)
    CheckResult(dfTrain,most_iter,9.446,title=title) 
    
def test_gpt2_124M():    
    most_iter = 70
    title = "124M_no_fuyou"
    dfTrain = koifish_one(title, sExe, "./cases/gpt2/124M_shard50_F6_lr0.001/no_fuyou.json", most_iter=most_iter)    
    CheckResult(dfTrain,most_iter,7.425,title=title)    #=7.443  7.467 7.751

def test_gpt2_124M_fuyou6():    
    most_iter = 70
    title = "124M"
    dfTrain = koifish_one(title, sExe, "./cases/gpt2/124M_shard50_F6_lr0.001/F6_lr0.001.json", most_iter=most_iter)    
    CheckResult(dfTrain,most_iter,7.443,title=title)    #7.492 7.497 7.785

def test_grokking():    
    most_iter = 2000
    title = "grokking"
    dfTrain = koifish_one(title, sExe, "./cases/grokking.json", most_iter=most_iter, train_csv="./Eval@[math0_eval]_info_.csv", check_line=False)    
    CheckResult(dfTrain,most_iter//100-1,2.473,title=title,rel_tol=0.001)      # 2.473

def xtest_JEV():    
    most_iter = 2000
    title = "JEV"
    dfTrain = koifish_one(title, sExe, "./cases/grokking.json", most_iter=most_iter, train_csv="./Eval@[math0_eval]_info_.csv", check_line=False)    
    CheckResult(dfTrain,most_iter//100-1,2.473,title=title,rel_tol=0.001)



def xtest_gpt2_774M():    
    title = "774M"
    dfTrain = koifish_one(title, sExe, "./cases/gpt2/774M_Shard50_F6_B80/F9_B40.json", most_iter=most_iter)
    CheckResult(dfTrain,most_iter,9.409,title=title)    #   61     loss=7.318967
    # assert math.isclose(a,9.504,rel_tol=1e-05, abs_tol=0.0)     

def no_test_pp_gpt2():    
    most_iter = 70
    title = "pangpi_gpt2"
    sExe = "./bin/pangpi "
    dfLoss,exit_code = pangpi_one(title, sExe, "./hy-tmp/case/124M/GPT2_fuyou.fish --hellaswag ./cases/datasets/hellaswag_val.bin") 
    # dfLoss = pd.read_csv("/home/cys/rnd/lic/Eval_loss.csv", sep=' ',index_col=False)
    # print(dfLoss)
    CheckResult(dfLoss,0,0.2476,title=title,rel_tol=1e-03)       #   0.24766387 0.01475318    

def test_chat_qwen3_4B_awq():    
    content = bubble_one("chat_qwen3_4B_awq"," --hf ./Models/Qwen3-4B-AWQ/ --prompts \"Sally (a girl) has 3 brothers. Each brother has 2 sisters. How many sisters does Sally have?\"")  #  "./cases/qwen3/qwen3_4B.json"
    assert "Sally has 1 sister" in content  or "Answer: \\boxed{1}" in content  or "Answer: 1" in content or "Answer:1" in content or "answer:1" in content  or "answer is:1" in content # "Answer: 1"   "✅ Final Answer:1 ✅"  "Answer: 1 ✅"  "✅Answer: 1"
    # assert "3 sisters" in content
    
# def test_add_negative_numbers():
#     assert add(-1, -5) == -6

# def test_add_zero():
#     assert add(0, 7) == 7


    
if __name__ == '__main__':   
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, default="./SWEEP/",help="log path of sweep test")
    parser.add_argument("--symbol", action='store_true')    
    parser.add_argument("--json", type=str)  
    parser.add_argument("--csv", type=str, help="log path of single csv file")
    args = parser.parse_args()    
    
    sExe = "./bin/koifish "
    # test_chat_dcoder()
    # test_mdm_coder()
    # test_mdm_tiny()
    # test_gpt2_774M()
    # test_strata()
    # test_chat_qwen3_596M()
    # test_chat_qwen3_0_6B()  
    # test_sft_qwen3_mimimind() 
    # test_qwen3_596M()
    # test_ising_596M()
    # xtest_chat_qwen3_4B()
    test_chat_qwen3_4B_awq()
    # xtest_batch_qwen3_4B()

    # test_pp_gpt2()
    # test_gpt2_124M()
    # test_qwen3_596M_q4()
    # test_EvalChat()
    # test_grokking()
    # test_gpt2_124M_fuyou6()
    # test_gpt2_1558M()
    # test_chat_qwen3_4B_1()
    # test_qwen2_494M()
    # # 
    #test_gpt2_1558M()
    # koifish_one("124M", sExe, "./cases/gpt2/124M_shard50_F6_lr0.001/F6_lr0.001.json", most_iter=most_iter)
    


