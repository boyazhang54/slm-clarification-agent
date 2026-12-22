"""Two matched LoRA SFT runs, epoch validation, and a frozen final evaluation."""
import argparse
import gc
import hashlib
import json
import math
import random
import sys
import time
import uuid
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from common import read_jsonl, write_jsonl_row, validate_dataset
from prompts import messages_for, VARIANTS
from run_pilot import result_row, DECODE
from local_backend import LocalModel
from stage_a import score

MODEL='Qwen/Qwen2.5-1.5B-Instruct'
MODEL_PATH=ROOT/'models'/MODEL.split('/')[1]
DATA=ROOT/'formal_data_v2'
CONFIG={'model':MODEL,'epochs':3,'batch_size':2,'gradient_accumulation':4,'effective_batch':8,'learning_rate':1e-4,'weight_decay':0.01,'max_grad_norm':1.0,'warmup_steps':8,'total_steps':150,'scheduler':'cosine','max_length':1024,'precision':'bfloat16','evaluation_precision':'float32','seed':42,'lora':{'r':8,'lora_alpha':16,'lora_dropout':0.05,'target_modules':['q_proj','v_proj'],'task_type':'CAUSAL_LM'},'selection':['pair_accuracy','tool_outcome_accuracy','decision_accuracy','earlier_epoch'],'eval_decode':DECODE,'training_prompt':'vanilla','evaluation_prompt':'vanilla'}

def atomic_json(path, obj):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)

def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def capture_rng():
    return {'python':random.getstate(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}

def restore_rng(state):
    random.setstate(state['python']); torch.set_rng_state(state['torch']); torch.cuda.set_rng_state_all(state['cuda'])

def release():
    gc.collect(); torch.cuda.empty_cache()

def data_hash(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def load_split(split):
    samples=read_jsonl(DATA/split/'inputs.jsonl'); gold=read_jsonl(DATA/split/'labels.jsonl')
    validate_dataset(samples,gold)
    return samples,{r['sample_id']:r for r in gold}

def load_train(arm,tok):
    records=read_jsonl(DATA/'train'/f'train_{arm}.jsonl')
    result=[]
    for row in records:
        msgs=row['messages']; assert [m['role'] for m in msgs]==['system','user','assistant']
        assert msgs[0]['content']==VARIANTS['vanilla']
        full=tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=False)
        prefix=tok.apply_chat_template(msgs[:-1],tokenize=True,add_generation_prompt=True)
        assert full[:len(prefix)]==prefix and len(full)<=CONFIG['max_length'] and len(full)>len(prefix)
        result.append((full,[-100]*len(prefix)+full[len(prefix):]))
    assert len(result)==400
    return result

def collate(items,pad_id):
    n=max(len(ids) for ids,_ in items)
    ids=[]; masks=[]; labels=[]
    for x,y in items:
        pad=n-len(x); ids.append(x+[pad_id]*pad); masks.append([1]*len(x)+[0]*pad); labels.append(y+[-100]*pad)
    return {k:torch.tensor(v,device='cuda',dtype=torch.long) for k,v in [('input_ids',ids),('attention_mask',masks),('labels',labels)]}

def evaluate_group(folder,samples,gold,variant,adapter=None):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'predictions.jsonl'; metrics_file=folder/'metrics.json'
    if metrics_file.exists(): return json.loads(metrics_file.read_text(encoding='utf-8'))
    existing=read_jsonl(path) if path.exists() else []
    done={r['sample_id'] for r in existing}; assert len(done)==len(existing)
    model=LocalModel(MODEL,ROOT/'models',4,device='cuda')
    if adapter:
        model.model=PeftModel.from_pretrained(model.model,adapter,is_trainable=False).eval()
    rows=list(existing)
    with path.open('a',encoding='utf-8') as f:
        for s in samples:
            if s['sample_id'] in done: continue
            response=model.request(messages_for(s,variant),DECODE['max_tokens'])
            row=result_row(s,MODEL,variant,response)
            row['adapter']=str(adapter.relative_to(ROOT)) if adapter else None
            if row.get('error') is not None:
                # Record separately; don't treat infrastructure errors as model decisions.
                with (folder/'infrastructure_errors.jsonl').open('a',encoding='utf-8') as err: write_jsonl_row(err,row)
                raise RuntimeError(f'Evaluation inference failed: {row["sample_id"]}: {row["error"]}')
            write_jsonl_row(f,row); rows.append(row)
            if len(rows)%10==0: print('EVAL',folder.parent.name,folder.name,len(rows),'/',len(samples),flush=True)
    assert len(rows)==len(samples)
    result=score(rows,gold,{s['sample_id']:s for s in samples})
    result['adapter']=str(adapter.relative_to(ROOT)) if adapter else None
    atomic_json(metrics_file,result)
    del model; release()
    return result

def train_arm(arm,out,adapters,tok,validation,gold):
    folder=out/arm; folder.mkdir(exist_ok=True)
    ad=adapters/arm; ad.mkdir(parents=True,exist_ok=True)
    bestfile=folder/'best.json'
    if bestfile.exists(): return json.loads(bestfile.read_text(encoding='utf-8'))
    data=load_train(arm,tok)
    set_seed(CONFIG['seed']); base=AutoModelForCausalLM.from_pretrained(MODEL_PATH,use_safetensors=True,local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16)
    base.config.use_cache=False
    complete=[e for e in range(1,4) if (ad/f'epoch-{e:02}'/'train_state.pt').is_file()]
    start=max(complete,default=0)
    if start:
        model=PeftModel.from_pretrained(base,ad/f'epoch-{start:02}',is_trainable=True).to('cuda').train()
    else: model=get_peft_model(base,LoraConfig(**CONFIG['lora'])).to('cuda').train()
    trainable=[p for p in model.parameters() if p.requires_grad]
    atomic_json(folder/'model_info.json',{'trainable_parameters':sum(p.numel() for p in trainable),'all_parameters':sum(p.numel() for p in model.parameters()),'base_dtype':str(next(base.parameters()).dtype),'samples':len(data),'arm':arm})
    optim=torch.optim.AdamW(trainable,lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
    scheduler=get_cosine_schedule_with_warmup(optim,num_warmup_steps=8,num_training_steps=150)
    step=start*50
    if start:
        state=torch.load(ad/f'epoch-{start:02}'/'train_state.pt',map_location='cpu',weights_only=False)
        optim.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler']); restore_rng(state['rng']); assert state['step']==step
    logs=folder/'training.jsonl'
    # A killed, uncheckpointed epoch may leave partial observations. Keep those as an archived log, then resume at epoch boundary.
    if logs.exists():
        old=read_jsonl(logs)
        if any(r['step']>step for r in old):
            logs.rename(folder/f'training-interrupted-{uuid.uuid4().hex[:8]}.jsonl')
            with logs.open('w',encoding='utf-8') as f:
                for r in old:
                    if r['step']<=step: write_jsonl_row(f,r)
    vals=[]
    for epoch in range(1,4):
        checkpoint=ad/f'epoch-{epoch:02}'
        if epoch>start:
            model.train(); order=list(range(400)); random.Random(42+epoch).shuffle(order)
            torch.cuda.synchronize(); epoch_start=time.monotonic()
            with logs.open('a',encoding='utf-8') as log:
                for offset in range(0,400,8):
                    torch.cuda.reset_peak_memory_stats(); before=time.monotonic(); optim.zero_grad(set_to_none=True); losses=[]; tokens=0
                    lr=optim.param_groups[0]['lr']
                    for j in range(offset,offset+8,2):
                        batch=collate([data[i] for i in order[j:j+2]],tok.pad_token_id)
                        tokens+=int(batch['attention_mask'].sum().item())
                        loss=model(**batch).loss
                        value=loss.detach().item()
                        if not math.isfinite(value): raise RuntimeError(f'Nonfinite loss {arm} epoch {epoch} step {step}')
                        (loss/4).backward(); losses.append(value)
                    norm=torch.nn.utils.clip_grad_norm_(trainable,1.0).item(); optim.step(); scheduler.step(); step+=1
                    torch.cuda.synchronize(); elapsed=time.monotonic()-before
                    row={'arm':arm,'epoch':epoch,'step':step,'loss':sum(losses)/len(losses),'lr':lr,'grad_norm':norm,'elapsed_s':elapsed,'tokens':tokens,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20}
                    write_jsonl_row(log,row)
                    if step%5==0: print('TRAIN',arm,'epoch',epoch,'step',step,'loss',round(row['loss'],4),'peak MiB',round(row['peak_allocated_mib']),flush=True)
            tmp=ad/f'epoch-{epoch:02}.pending-{uuid.uuid4().hex[:8]}'
            model.save_pretrained(tmp,safe_serialization=True)
            torch.save({'optimizer':optim.state_dict(),'scheduler':scheduler.state_dict(),'rng':capture_rng(),'step':step},tmp/'train_state.pt')
            atomic_json(tmp/'epoch_info.json',{'epoch':epoch,'step':step,'train_elapsed_s':time.monotonic()-epoch_start})
            tmp.rename(checkpoint)
            print('CHECKPOINT',arm,epoch,checkpoint,flush=True)
        rng=capture_rng(); torch.cuda.empty_cache()
        val=evaluate_group(out/'validation'/arm/f'epoch-{epoch:02}',validation,gold,'vanilla',checkpoint)
        restore_rng(rng)
        vals.append({'epoch':epoch,'adapter':str(checkpoint.relative_to(ROOT)),**val})
        print('VALIDATION',arm,epoch,{k:val[k]['value'] for k in ('pair_accuracy','decision_accuracy','clarification_recall','overasking_rate','tool_outcome_accuracy','format_validity')},flush=True)
    assert step==150
    best=max(vals,key=lambda v:(v['pair_accuracy']['value'],v['tool_outcome_accuracy']['value'],v['decision_accuracy']['value'],-v['epoch']))
    atomic_json(folder/'validation_summary.json',vals); atomic_json(bestfile,best)
    del model,base,optim,scheduler,trainable; release()
    print('BEST',arm,best['epoch'],best['adapter'],flush=True)
    return best

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--run-id',required=True); args=parser.parse_args()
    assert args.run_id.isalnum() or all(x.isalnum() or x in '-_' for x in args.run_id)
    assert torch.cuda.is_available()
    out=ROOT/'results'/args.run_id; out.mkdir(parents=True,exist_ok=True)
    adapters=ROOT/'adapters'/args.run_id; adapters.mkdir(parents=True,exist_ok=True)
    config={**CONFIG,'dataset_manifest_sha256':data_hash(DATA/'TRANSFER_SHA256SUMS'),'train_standard_sha256':data_hash(DATA/'train/train_standard.jsonl'),'train_paired_sha256':data_hash(DATA/'train/train_paired.jsonl'),'validation_inputs_sha256':data_hash(DATA/'validation/inputs.jsonl'),'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__}
    if (out/'config.json').exists(): assert json.loads((out/'config.json').read_text(encoding='utf-8'))==config
    else: atomic_json(out/'config.json',config)
    tok=AutoTokenizer.from_pretrained(MODEL_PATH,local_files_only=True,trust_remote_code=False)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    validation,vgold=load_split('validation'); assert len(validation)==50
    best={}
    for arm in ('standard','paired'):
        atomic_json(out/'status.json',{'phase':'training','arm':arm})
        best[arm]=train_arm(arm,out,adapters,tok,validation,vgold)
    atomic_json(out/'status.json',{'phase':'final_evaluation','best':{k:v['epoch'] for k,v in best.items()}})
    # This is the sole read of the held-out test data, after both best checkpoints are frozen.
    test,tgold=load_split('test'); assert len(test)==100
    final=[]
    for group,variant,adapter in [('base_vanilla','vanilla',None),('base_enhanced','enhanced',None),('standard','vanilla',ROOT/best['standard']['adapter']),('paired','vanilla',ROOT/best['paired']['adapter'])]:
        metrics=evaluate_group(out/'final'/group,test,tgold,variant,adapter)
        final.append({'group':group,**metrics}); print('FINAL',group,{k:metrics[k]['value'] for k in ('pair_accuracy','decision_accuracy','clarification_recall','overasking_rate','tool_outcome_accuracy','format_validity')},flush=True)
    atomic_json(out/'final_metrics.json',final)
    atomic_json(out/'status.json',{'phase':'complete','best':{k:v['epoch'] for k,v in best.items()},'test_samples_per_group':len(test)})

if __name__=='__main__': main()

