# -*- coding: utf-8 -*-
"""Complete screened SkyrimNet d1-2B fine-tune, no arbitrary example/step cap.
Review-required, duplicate and policy-repaired records excluded. Never truncate.
A separate hash split holds out entire requests. Frozen OOD 154 requests / 294 decisions.
Compatibility-copy model uses memory-bounded native d1 set attention.
"""
from pathlib import Path
import sys, random, json, math, time, traceback, hashlib, shutil, gc
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/"vendor"))
import torch
from transformers import AutoModel
from peft import LoraConfig, get_peft_model
import pilot_train as p

OUT=P/"run_full_fused_v1"
OUT.mkdir(exist_ok=True)
p.OUT=OUT
p.MAXLEN=128000
p.MODEL=P/"model_memory"
p.OOD_N=154
SEED=140126
EPOCHS=3
ACCUM=4
RANK=16
LR=6e-5
random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cuda.matmul.allow_tf32=True

def save(name, data):
    target=OUT/name
    scratch=target.with_suffix(target.suffix+".tmp")
    scratch.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
    scratch.replace(target)

def reset_kernels(model):
    for m in model.modules():
        if hasattr(m,"_use_kernels"):
            m._use_kernels=False

def validate(eng, rows, tag):
    eng.model.eval()
    acc=0.0
    hits=0
    n=0
    start=time.monotonic()
    out=[]
    with torch.no_grad():
        for i,ex in enumerate(rows):
            loss,guess,teacher=p.soft_loss(ex,eng)
            v=float(loss.detach())
            acc+=v
            hits+=(guess==teacher)
            n+=1
            out.append(dict(request_id=ex["request_id"],qid=ex["qid"],family=ex["family"],
                            loss=v,mode_match=guess==teacher))
            if n%25==0:
                print("VALIDATE_PROGRESS",tag,n,"/",len(rows),round(time.monotonic()-start,1),flush=True)
    stats=dict(tag=tag,examples=n,mean_ce=acc/n,mode_match=hits/n,elapsed_s=round(time.monotonic()-start,2))
    save("val_"+tag+".json",dict(summary=stats,decisions=out))
    print("VALIDATE_RESULT",stats,flush=True)
    return stats

def optimizer_state_save(adapter, optim, sch, epoch, next_index, global_step, schedule, losses):
    # Atomic checkpoint: adapter, optimizer, LR schedule, random state, progress.
    target=OUT/"resume_current"
    target.mkdir(exist_ok=True)
    adapter.save_pretrained(str(target/"adapter"),safe_serialization=True)
    temp=target/"state.tmp"
    torch.save(dict(epoch=epoch,next_index=next_index,global_step=global_step,
                    optimizer=optim.state_dict(),scheduler=sch.state_dict(),
                    py_rng=random.getstate(),torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all(),schedule=schedule,
                    losses=losses),temp)
    temp.replace(target/"state.pt")
    save("training_status.json",dict(stage="training",epoch=epoch,next_index=next_index,
          scheduled=len(schedule),global_step=global_step,checkpoint=str(target),
          last_checkpoint_at=time.strftime("%Y-%m-%d %H:%M:%S")))
    print("CHECKPOINT_SAVED",epoch,next_index,len(schedule),global_step,flush=True)

def main():
    start=time.monotonic()
    print("FULL_RUN_START FUSED_EFFICIENT_SDPA",time.strftime("%Y-%m-%d %H:%M:%S"),flush=True)
    rows=p.check()
    print("LOADING_MODEL",flush=True)
    base=AutoModel.from_pretrained(str(p.MODEL),trust_remote_code=True,dtype=torch.bfloat16).to("cuda")
    reset_kernels(base)
    engine=base.engine
    prompt=__import__(engine.__class__.__module__.rsplit(".",1)[0]+".prompt",fromlist=["as_question"])
    items,errors=p.prepare(rows,engine,prompt)
    if len(items)!=len(rows) or errors:raise RuntimeError("No eligible example may be dropped or silently shortened: "+str(errors))
    val=[x for x in items if int(p.sha(x["request_id"])[:8],16)%10==0]
    train=[x for x in items if int(p.sha(x["request_id"])[:8],16)%10!=0]
    assert len(train)+len(val)==len(rows)
    assert set(x["request_id"] for x in train).isdisjoint(x["request_id"] for x in val)
    splits=dict(input_unchanged=len(rows),train=len(train),validation=len(val),
                excluded_repaired=69,excluded_quarantined=169,
                train_id_sha256=hashlib.sha256(("\n".join(sorted(x["request_id"]+":"+x["qid"] for x in train))).encode()).hexdigest(),
                val_id_sha256=hashlib.sha256(("\n".join(sorted(x["request_id"]+":"+x["qid"] for x in val))).encode()).hexdigest(),
                seed=SEED,epochs=EPOCHS,accum=ACCUM,rank=RANK,lr=LR,
                token_min=min(len(x["ids"]) for x in items),
                token_max=max(len(x["ids"]) for x in items))
    save("split_manifest.json",splits)
    print("FULL_DATA_ACCOUNTED_FOR",splits,flush=True)
    # Benchmark once for base checkpoint; no benchmark data in train or validation.
    if not (OUT/"ood_before.json").exists():
        p.run_ood(engine,"before")
    engmod=engine.model
    linears=set(n.split(".")[-1] for n,m in engmod.named_modules()
                if isinstance(m,torch.nn.Linear) and ("language_model" in n or ".model.layers." in n))
    targets=[x for x in ["q_proj","k_proj","v_proj","o_proj","qkv_proj","gate_proj","up_proj",
                         "down_proj","in_proj","out_proj","w2"] if x in linears]
    assert targets, "LoRA projection targets unavailable"
    adapter=get_peft_model(engmod,LoraConfig(r=RANK,lora_alpha=32,lora_dropout=.05,
                                            target_modules=targets,bias="none"))
    engine.model=adapter
    reset_kernels(adapter)
    adapter.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    adapter.enable_input_require_grads()
    params=[x for x in adapter.parameters() if x.requires_grad]
    print("LORA_TARGETS",targets,"PARAMS",sum(x.numel() for x in params),flush=True)
    optimizer=torch.optim.AdamW(params,lr=LR,weight_decay=0.01)
    total_steps=EPOCHS*math.ceil(len(train)/ACCUM)
    warmup=max(10,round(total_steps*0.03))
    def rate(s):
        if s < warmup: return max(0.001,(s+1)/warmup)
        f=min(1.0,(s-warmup)/max(1,total_steps-warmup))
        return 0.1+0.9*(0.5+0.5*math.cos(math.pi*f))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,rate)
    history=[]
    best_ce=float("inf")
    global_step=0
    resume=OUT/"resume_current"
    resumed=False
    statepath=resume/"state.pt"
    if statepath.exists():
        state=torch.load(statepath,map_location="cpu",weights_only=False)
        if (resume/"adapter"/"adapter_model.safetensors").exists():
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            set_peft_model_state_dict(adapter,load_file(str(resume/"adapter"/"adapter_model.safetensors")))
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["py_rng"])
        torch.set_rng_state(state["torch_rng"].cpu())
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        global_step=state["global_step"]
        first_epoch=state["epoch"]
        first_index=state["next_index"]
        previous_schedule=state["schedule"]
        history=state["losses"]
        for x in sorted(OUT.glob("val_epoch*.json")):
            try:best_ce=min(best_ce,json.loads(x.read_text(encoding="utf8"))["summary"]["mean_ce"])
            except Exception:pass
        resumed=True
        print("RESTORED_CHECKPOINT",first_epoch,first_index,global_step,flush=True)
    else:
        first_epoch=1
        first_index=0
        previous_schedule=[]
    by_id={x["request_id"]+":"+x["qid"]:x for x in train}
    for epoch in range(first_epoch,EPOCHS+1):
        if resumed and epoch==first_epoch:
            schedule=previous_schedule
            index=first_index
        else:
            schedule=list(by_id)
            random.shuffle(schedule)
            index=0
        if set(schedule)!=set(by_id) or len(schedule)!=len(by_id):
            raise RuntimeError("Epoch schedule does not cover every training record exactly once")
        reset_kernels(adapter)
        adapter.train()
        optimizer.zero_grad(set_to_none=True)
        t0=time.monotonic()
        print("EPOCH_START",epoch,"EXAMPLES",len(schedule),"START_INDEX",index,flush=True)
        while index < len(schedule):
            # Each update covers the next complete group; no skipping.
            end=min(index+ACCUM,len(schedule))
            block=schedule[index:end]
            total_loss=0.0
            try:
                for key in block:
                    ex=by_id[key]
                    loss,guess,teacher=p.soft_loss(ex,engine)
                    (loss/len(block)).backward()
                    total_loss+=float(loss.detach())
                torch.nn.utils.clip_grad_norm_(params,1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step+=1
                history.append(dict(epoch=epoch,step=global_step,
                          from_index=index,to_index=end,loss=total_loss/len(block),
                          lr=scheduler.get_last_lr()[0],elapsed_s=round(time.monotonic()-start,1)))
                index=end
                if global_step<=5 or global_step%25==0 or index==len(schedule):
                    print("EPOCH_PROGRESS",epoch,index,"/",len(schedule),
                          "GLOBAL_STEP",global_step,"LOSS",round(total_loss/len(block),4),
                          "PEAK_GIB",round(torch.cuda.max_memory_allocated()/2**30,2),
                          "ELAPSED",round(time.monotonic()-start,1),flush=True)
                if global_step%125==0:
                    optimizer_state_save(adapter,optimizer,scheduler,epoch,index,global_step,schedule,history)
            except BaseException as e:
                save("training_failure.json",dict(epoch=epoch,index=index,example_keys=block,
                          error=repr(e),traceback=traceback.format_exc(),
                          max_cuda_gib=round(torch.cuda.max_memory_allocated()/2**30,3)))
                print("TRAINING_ERROR",epoch,index,repr(e),flush=True)
                raise
        # Validation complete, not a 24-example sample.
        valstat=validate(engine,val,"epoch"+str(epoch))
        adapter.save_pretrained(str(OUT/("adapter_epoch"+str(epoch))),safe_serialization=True)
        print("EPOCH_COMPLETE",epoch,"VALIDATION_CE",valstat["mean_ce"],
              "ELAPSED",round(time.monotonic()-t0,1),flush=True)
        if valstat["mean_ce"] < best_ce:
            best_ce=valstat["mean_ce"]
            (OUT/"best_epoch.txt").write_text(str(epoch),encoding="utf8")
        # Full frozen evaluation, not 42 requests.
        p.run_ood(engine,"epoch"+str(epoch))
        save("training_history.json",history)
        if epoch < EPOCHS:
            following=list(by_id)
            random.shuffle(following)
            # Actual RNG state + planned next epoch saved to avoid lost work.
            optimizer_state_save(adapter,optimizer,scheduler,epoch+1,0,global_step,following,history)
    save("complete.json",dict(status="completed",epochs=EPOCHS,train=len(train),validation=len(val),
         examples_seen=EPOCHS*len(train),optimizer_steps=global_step,
         best_epoch=(OUT/"best_epoch.txt").read_text(encoding="utf8"),
         best_validation_ce=best_ce,wall_seconds=round(time.monotonic()-start,1)))
    print("FULL_FINISHED",EPOCHS,global_step,flush=True)
if __name__=="__main__":
    try: main()
    except BaseException:
        print(traceback.format_exc(),flush=True)
        raise
