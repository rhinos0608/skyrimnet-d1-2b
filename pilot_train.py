# -*- coding: utf-8 -*-
"""Quick d1-2B native decision-head LoRA pilot. NO human-review records.
Uses CUDA torch+transformers from existing ReverbTraining venv, extra packages
in sibling vendor folder. Leaves the base model and original datasets unchanged.
"""
from pathlib import Path
import sys
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/"vendor"))
import json, math, random, re, hashlib, time, gc, collections, traceback
import torch
from transformers import AutoModel
from peft import LoraConfig, get_peft_model

SEED=140126
random.seed(SEED)
torch.manual_seed(SEED)
ROOT=P/"dataset"
TRAIN_FILE=ROOT/"audit_v1"/"train_screened.jsonl"
SOURCE_MANIFEST=ROOT/"audit_v1"/"manifest.json"
OOD=ROOT/"benchmark_ood_v1"
MODEL=P/"model_compat"
OUT=P/"run_v1"
OUT.mkdir(parents=True,exist_ok=True)
torch.backends.cuda.matmul.allow_tf32=True
DEVICE="cuda"
MAXLEN=4096
TRAIN_UPDATES=48
GRAD_ACC=2
LR=9e-5
OOD_N=42

def saved(name, obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str)+"\n",encoding="utf8")
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def fam(q):return re.sub(r"(_c\d+|\d+)$","",q)
def check():
    assert torch.cuda.is_available(),"CUDA missing"
    assert (MODEL/"model.safetensors").is_file(),"Weights not downloaded; don't train yet"
    manifest=json.loads(SOURCE_MANIFEST.read_text(encoding="utf8"))
    assert hashlib.sha256(TRAIN_FILE.read_bytes()).hexdigest()==manifest["output_sha256"]["train_screened.jsonl"]
    rows=[json.loads(x) for x in TRAIN_FILE.open(encoding="utf8")]
    assert len(rows)==1934,"Unexpected screened count"
    rows=[x for x in rows if x.get("audit",{}).get("status")=="unchanged"]
    assert len(rows)==1865, "Reviewable or repaired examples leaked into pilot"
    assert not any(x["audit"].get("status")!="unchanged" for x in rows)
    print("STRICT_INPUT",len(rows),"excluded",1934-len(rows),"policy-repaired excluded",flush=True)
    return rows

def target(a,q):
    ans=a["answer"]
    if a["type"]=="noul":return [float(ans["noul"]),1-float(ans["noul"])]
    if a["type"]=="score":return [float(ans["probabilities"][str(i)]) for i in range(len(q.criteria))]
    return [float(ans["probabilities"][k]) for k in q.criteria]

def prepare(rows,eng,prompt):
    out=[];counts=collections.Counter()
    for a in rows:
        try:
            q=prompt.as_question(a["question"])
            seq=eng._sequences([(a["state"],[q],())],set_size=1)[0]
            ids=seq[2]
            if len(ids)>MAXLEN:
                counts["over_token_limit"]+=1; continue
            last=seq[5][0][0]
            token_groups=prompt.readout_ids(eng.tokenizer,q)
            tg=target(a,q)
            if len(token_groups)!=len(tg) or not .999<=sum(tg)<=1.001:
                counts["invalid_target"]+=1;continue
            if last>=len(ids) or last<0:counts["invalid_readout_slot"]+=1;continue
            out.append(dict(request_id=a["request_id"],qid=a["question_id"],family=fam(a["question_id"]),ids=ids,
                            state_len=seq[3],question=seq[4],last=last,readout_ids=token_groups,target=tg))
        except Exception as e:
            counts["preprocess_error_"+type(e).__name__]+=1
            if counts["preprocess_error_"+type(e).__name__]<4:print("PREP_ERROR",a["question_id"],repr(e)[:400],flush=True)
    print("PREPARED",len(out),"skip",dict(counts),flush=True)
    return out,counts

def soft_loss(example,eng):
    seq=(0,0,example["ids"],example["state_len"],example["question"],[[example["last"]]],{})
    qslot=[(0,(0,0),None,example["last"])]
    # Native d1 attentions/slot position (no next-token generation).
    logz,_=eng._slot_logits([seq],[0],qslot,None)
    z=logz[0].float()
    scores=torch.stack([z[torch.tensor(g,device=z.device)].max() for g in example["readout_ids"]])
    logp=torch.log_softmax(scores,dim=-1)
    t=torch.tensor(example["target"],dtype=torch.float32,device=logp.device)
    return -(t*logp).sum(),int(scores.argmax().item()),int(t.argmax().item())

def run_ood(eng,tag):
    req=[json.loads(s) for s in (OOD/"requests.jsonl").open(encoding="utf8")]
    gold={x["request_id"]:x["answers"] for x in map(json.loads,(OOD/"gold.jsonl").open(encoding="utf8"))}
    meta={x["request_id"]:x for x in map(json.loads,(OOD/"metadata.jsonl").open(encoding="utf8"))}
    # One or more requests per family, deterministic and unchanged across stages.
    by=collections.defaultdict(list)
    for x in req:by[meta[x["request_id"]]["family"]].append(x)
    selected=[]
    for f in sorted(by):
        selected.extend(by[f][:2])
    for x in req:
        if len(selected)>=OOD_N:break
        if x not in selected:selected.append(x)
    selected=selected[:OOD_N]
    pred=[];errors=[]
    eng.model.eval()
    with torch.no_grad():
        for j,x in enumerate(selected):
            try:
                result=eng.system_one(x["state"],x["questions"])
                for qid,expected in gold[x["request_id"]].items():
                    ans=result["answers"][qid]
                    kind=x["questions"][qid]["type"]
                    if kind=="choice": got=ans["choice"]
                    elif kind=="noul":got=float(ans["noul"])>=.5
                    elif kind=="score":got=int(round(float(ans["score"])))
                    else:continue
                    pred.append(dict(req=x["request_id"],qid=qid,family=meta[x["request_id"]]["family"],
                                     kind=kind,gold=expected,pred=got,correct=got==expected))
            except Exception as e:
                errors.append({"request_id":x["request_id"],"error":repr(e)[:650]})
                if isinstance(e,torch.OutOfMemoryError):torch.cuda.empty_cache()
            if j and j%12==0: print("OOD",tag,j,"/",len(selected),"decisions",len(pred),"errors",len(errors),flush=True)
    byfam=collections.defaultdict(list)
    for x in pred:byfam[x["family"]].append(x["correct"])
    acc=sum(x["correct"] for x in pred)/len(pred) if pred else None
    macro=sum(sum(v)/len(v) for v in byfam.values())/len(byfam) if byfam else None
    summ={"stage":tag,"requests":len(selected),"evaluated":len(pred),"accuracy":acc,
          "macro_family_accuracy":macro,
          "family_accuracy":{f:[sum(v),len(v)] for f,v in byfam.items()},"errors":errors}
    saved("ood_"+tag+".json",{"summary":summ,"predictions":pred})
    print("OOD_RESULT",tag,"accuracy",acc,"macro",macro,"evaluated",len(pred),"errors",len(errors),flush=True)
    return summ

def main():
    rows=check()
    print("LOAD_MODEL_BEGIN",time.strftime("%H:%M:%S"),flush=True)
    base=AutoModel.from_pretrained(str(MODEL),trust_remote_code=True,dtype=torch.bfloat16).to(DEVICE)
    print("MODEL_READY",type(base).__name__,flush=True)
    # Windows PyTorch fallback: do not auto-kernelize Liger/Triton layers.
    for m in base.modules():
        if hasattr(m,"_use_kernels"): m._use_kernels=False
    engine=base.engine
    prompt=__import__(engine.__class__.__module__.rsplit(".",1)[0]+".prompt",fromlist=["as_question"])
    items,dropped=prepare(rows,engine,prompt)
    # Hold out whole matched requests, not individual decisions.
    val=[x for x in items if int(sha(x["request_id"])[:8],16)%10==0]
    train=[x for x in items if int(sha(x["request_id"])[:8],16)%10!=0]
    if not train or not val:raise RuntimeError("No train or validation data after context cap")
    by=collections.defaultdict(list)
    for x in train:by[x["family"]].append(x)
    for v in by.values():random.shuffle(v)
    print("TRAIN_COUNTS",len(train),"VALIDATION",len(val),"families",{k:len(v) for k,v in by.items()},flush=True)
    # Baseline OOD frozen benchmark -- do not use it for training or hyperparam updates.
    before=run_ood(engine,"before")
    engmod=engine.model
    linears=collections.Counter(n.split(".")[-1] for n,m in engmod.named_modules() 
                                if isinstance(m,torch.nn.Linear) and ("language_model" in n or ".model.layers." in n))
    targets=[x for x in ["q_proj","k_proj","v_proj","o_proj","qkv_proj","gate_proj","up_proj","down_proj","in_proj","out_proj"] if linears.get(x)]
    print("LINEAR_LAYERS",linears,"LORA_TARGETS",targets,flush=True)
    if not targets:raise RuntimeError("Could not find supported language-model LoRA targets")
    # Base model is already loaded and fused the same way as production d1.
    adapter=get_peft_model(engmod,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=targets,bias="none"))
    engine.model=adapter
    adapter.train()
    print("TRAINABLE",sum(p.numel() for p in adapter.parameters() if p.requires_grad),
          "TOTAL",sum(p.numel() for p in adapter.parameters()),flush=True)
    try:
        adapter.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        adapter.enable_input_require_grads()
        print("GRADIENT_CHECKPOINTING_ON",flush=True)
    except Exception as e: print("CHECKPOINTING_NOT_AVAILABLE",repr(e)[:250],flush=True)
    optim=torch.optim.AdamW((p for p in adapter.parameters() if p.requires_grad),lr=LR,weight_decay=.01)
    # Interleave families rather than letting frequent mood examples monopolise a tiny pilot.
    schedule=[]
    while len(schedule)<TRAIN_UPDATES*GRAD_ACC:
        any_left=False
        for f in sorted(by,key=lambda k:len(by[k]),reverse=True):
            if by[f]:
                schedule.append(by[f].pop());any_left=True
                if len(schedule)>=TRAIN_UPDATES*GRAD_ACC:break
        if not any_left:break
    random.shuffle(schedule)
    print("SCHEDULED_EXAMPLES",len(schedule),"STEPS",TRAIN_UPDATES,flush=True)
    log=[]
    start=time.monotonic();optim.zero_grad(set_to_none=True)
    for i,example in enumerate(schedule):
        try:
            loss,choice,teacher=soft_loss(example,engine)
            (loss/GRAD_ACC).backward()
            if (i+1)%GRAD_ACC==0:
                torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.0)
                optim.step();optim.zero_grad(set_to_none=True)
                log.append({"step":(i+1)//GRAD_ACC,"loss":float(loss.detach()),"seconds":round(time.monotonic()-start,2),
                            "family":example["family"],"teacher_mode_match":choice==teacher})
                if len(log)%4==0:
                    print("TRAIN_STEP",len(log),"loss",round(float(loss.detach()),4),
                          "elapsed",round(time.monotonic()-start,1),"CUDA_GB",round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
        except Exception as e:
            saved("failure.json",{"index":i,"step":len(log),"error":repr(e),"traceback":traceback.format_exc(),
                                  "history":log})
            print("TRAINING_FAILED",type(e).__name__,str(e)[:650],flush=True)
            raise
    saved("train_log.json",log)
    adapter.eval()
    valres=[]
    with torch.no_grad():
        for ex in val[:min(24,len(val))]:
            loss,guess,teacher=soft_loss(ex,engine)
            valres.append({"family":ex["family"],"loss":float(loss),"mode_match":guess==teacher})
    print("VAL_AVG_CE",sum(x["loss"] for x in valres)/len(valres),flush=True)
    checkpoint=OUT/"adapter"
    adapter.save_pretrained(str(checkpoint),safe_serialization=True)
    print("ADAPTER_SAVED",checkpoint,flush=True)
    after=run_ood(engine,"after")
    saved("summary.json",{"source_rows":1934,"trainable_unchanged_rows":len(rows),"reviewable_repaired_excluded":69,
                          "prepared":len(items),"train_requests_rows":len(train),"val_rows":len(val),
                          "maxlen":MAXLEN,"training_examples":len(schedule),"steps":len(log),"lr":LR,
                          "lora_rank":8,"before":before,"after":after,"validation":valres,
                          "output":str(checkpoint),"max_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),
                          "wall_seconds":round(time.monotonic()-start,2)})
    print("COMPLETE",str(OUT/"summary.json"),flush=True)

if __name__=="__main__":main()
