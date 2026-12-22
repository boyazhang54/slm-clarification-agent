"""One existing model, 50 pilot samples, unchanged original prompt conditions."""
import sys, pathlib, json, random, hashlib
from datetime import datetime,timezone
from collections import Counter
P=pathlib.Path(__file__).resolve().parent
ROOT=P.parent
sys.path.insert(0,str(ROOT))
from common import read_jsonl,validate_dataset,write_jsonl_row
from prompts import messages_for,VARIANTS
from run_pilot import DECODE,result_row
from local_backend import LocalModel
from stage_a import score

def main():
    inputs=read_jsonl(P/'pilot50_inputs.jsonl'); gold=read_jsonl(P/'pilot50_labels.jsonl')
    stats=validate_dataset(inputs,gold); byid={s['sample_id']:s for s in inputs}; labels={g['sample_id']:g for g in gold}
    original=read_jsonl(ROOT/'data/pilot_inputs.jsonl'); original_gold=read_jsonl(ROOT/'data/pilot_labels.jsonl')
    assert all(byid[x['sample_id']]==x for x in original)
    assert all(labels[x['sample_id']]==x for x in original_gold)
    assert stats=={'samples':50,'pairs':25,'ask':25,'act':25}
    assert set(Counter(s['category'] for s in inputs).values())=={10}
    model_id='Qwen/Qwen2.5-1.5B-Instruct'
    out=ROOT/'results'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-pilot50')
    out.mkdir(exist_ok=False)
    config={'model':model_id,'device':'cuda','precision':'float32','decode':DECODE,'system_prompts':VARIANTS,'seed':42,'original_samples':10,'new_samples':40,'input_sha256':hashlib.sha256((P/'pilot50_inputs.jsonl').read_bytes()).hexdigest(),'label_sha256':hashlib.sha256((P/'pilot50_labels.jsonl').read_bytes()).hexdigest()}
    (out/'config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    random.Random(42).shuffle(inputs)
    model=LocalModel(model_id,ROOT/'models',4,device='cuda')
    results=[]
    with (out/'predictions.jsonl').open('w',encoding='utf-8') as f:
        for variant in VARIANTS:
            for s in inputs:
                r=result_row(s,model_id,variant,model.request(messages_for(s,variant),DECODE['max_tokens']))
                write_jsonl_row(f,r); results.append(r)
                if len(results)%5==0: print(f'{len(results)}/100 {variant}',flush=True)
    report=[]
    initial={s['sample_id'] for s in original}
    for v in VARIANTS:
        subset=[r for r in results if r['variant']==v]
        for section,rs in [('all',subset),('original10',[r for r in subset if r['sample_id'] in initial]),('new40',[r for r in subset if r['sample_id'] not in initial])]+[(cat,[r for r in subset if r['category']==cat]) for cat in sorted({r['category'] for r in subset})]:
            report.append(dict(variant=v,section=section,**score(rs,labels,byid)))
    (out/'metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('RESULTS',out,flush=True)
    for r in report:
        print(r['variant'],r['section'],{k:v['value'] for k,v in r.items() if isinstance(v,dict)},flush=True)

if __name__=='__main__': main()
