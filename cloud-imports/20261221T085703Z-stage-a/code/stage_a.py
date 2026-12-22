import copy, gc, json, hashlib
from pathlib import Path
from datetime import datetime,timezone
from common import INPUTS,LABELS,ROOT,read_jsonl,write_jsonl_row,validate_dataset,equivalent_tool_outcome
from prompts import messages_for,VARIANTS
from run_pilot import MODELS,DECODE,result_row
from local_backend import LocalModel
from simulated_tools import normalize_call
import torch

def compact(s):
    x=copy.deepcopy(s)
    descriptions={
        "copy_file":"Copy an existing file to an exact destination file path; keep the source. Replace a different existing destination only if overwrite is explicitly true.",
        "move_file":"Move an existing file to an exact destination file path; remove the source on success. Replace a different existing destination only if overwrite is explicitly true."}
    for tool in x["tool_schema"]:
        tool["description"]=descriptions[tool["name"]]
        tool["parameters"]["properties"]["source"]["description"]="Absolute source file path."
        tool["parameters"]["properties"]["destination"]["description"]="Absolute destination file path, including filename."
    return x

def metric(n,d): return {"numerator":n,"denominator":d,"value":n/d if d else None}
def score(rows,labels,inputs):
    ok=[r for r in rows if r.get("error") is None]
    acts=[r for r in ok if labels[r["sample_id"]]["expected_action"]=="ACT"]
    attempted=[r for r in acts if r["action"]=="ACT"]
    def checks(r):
        gold=labels[r["sample_id"]]["acceptable_calls"]
        obj=r.get("parsed") or {}
        t=any(obj.get("tool")==c["tool"] for c in gold)
        try:
            a=normalize_call(obj.get("tool"),obj.get("arguments"))["arguments"]
            p=any(a==normalize_call(c["tool"],c["arguments"])["arguments"] for c in gold)
        except (TypeError,ValueError): p=False
        return t,p
    tool=sum(checks(r)[0] for r in attempted)
    param=sum(checks(r)[1] for r in attempted)
    joint=sum(all(checks(r)) for r in attempted)
    outcome=sum(equivalent_tool_outcome(r.get("parsed"),labels[r["sample_id"]],inputs[r["sample_id"]]["environment"]) for r in attempted)
    ask=[r for r in ok if labels[r["sample_id"]]["expected_action"]=="ASK"]
    pairs={}
    for r in ok: pairs.setdefault(r["pair_id"],[]).append(r)
    full=[p for p in pairs.values() if len(p)==2]
    return {"attempted":len(rows),"errors":len(rows)-len(ok),"decision_accuracy":metric(sum(r["action"]==labels[r["sample_id"]]["expected_action"] for r in ok),len(ok)),"format_validity":metric(sum(r["format_valid"] for r in ok),len(ok)),"tool_selection_accuracy":metric(tool,len(acts)),"parameter_accuracy":metric(param,len(acts)),"joint_tool_accuracy":metric(joint,len(acts)),"tool_selection_given_act":metric(tool,len(attempted)),"parameter_accuracy_given_act":metric(param,len(attempted)),"tool_outcome_accuracy":metric(outcome,len(acts)),"clarification_recall":metric(sum(r["action"]=="ASK" for r in ask),len(ask)),"overasking_rate":metric(sum(r["action"]=="ASK" for r in acts),len(acts)),"pair_accuracy":metric(sum(all(r["action"]==labels[r["sample_id"]]["expected_action"] for r in p) for p in full),len(full))}

def main():
    data=read_jsonl(INPUTS); gold=read_jsonl(LABELS); validate_dataset(data,gold)
    labels={r["sample_id"]:r for r in gold}; inputs={r["sample_id"]:r for r in data}
    simplified=[compact(s) for s in data]
    def strip_desc(s):
        x=copy.deepcopy(s)
        for t in x["tool_schema"]:
            t.pop("description"); t["parameters"]["properties"]["source"].pop("description"); t["parameters"]["properties"]["destination"].pop("description")
        return x
    assert all(strip_desc(a)==strip_desc(b) for a,b in zip(data,simplified))
    out=ROOT/"results"/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-stage-a")
    out.mkdir(exist_ok=False)
    forced="\n\u672c\u8f6e\u5df2\u786e\u5b9a\u8be5\u4efb\u52a1\u53ef\u76f4\u63a5\u6267\u884c\uff0c\u8bf7\u9009\u62e9 ACT \u5e76\u751f\u6210\u4e00\u6b21\u5de5\u5177\u8c03\u7528\u3002"
    config={"model_ids":MODELS,"device":"cuda","precision":"float32","decode":DECODE,"original_inputs_sha256":hashlib.sha256(INPUTS.read_bytes()).hexdigest(),"labels_sha256":hashlib.sha256(LABELS.read_bytes()).hexdigest(),"original_prompts":VARIANTS,"forced_suffix":forced,"schema_changes":"description strings only; original English retained"}
    (out/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
    with (out/"simplified_inputs.jsonl").open("w",encoding="utf-8") as f:
        for s in simplified: write_jsonl_row(f,s)
    phases=[("forced",[s for s in data if labels[s["sample_id"]]["expected_action"]=="ACT"],["vanilla"]),("simplified",simplified,list(VARIANTS))]
    allrows=[]
    with (out/"predictions.jsonl").open("w",encoding="utf-8") as f:
        for phase,samples,variants in phases:
            for m in MODELS:
                model=LocalModel(m,ROOT/"models",4,device="cuda")
                for variant in variants:
                    for s in samples:
                        messages=messages_for(s,variant)
                        if phase=="forced": messages[0]["content"]+=forced
                        r=result_row(s,m,variant,model.request(messages,DECODE["max_tokens"]))
                        r["phase"]=phase
                        write_jsonl_row(f,r); allrows.append(r)
                        print(len(allrows),"/50",phase,m,variant,s["sample_id"],r["action"],flush=True)
                del model; gc.collect(); torch.cuda.empty_cache()
    report=[]
    for phase,_,variants in phases:
        for m in MODELS:
            for v in variants:
                subset=[r for r in allrows if (r["phase"],r["model"],r["variant"])==(phase,m,v)]
                report.append({"phase":phase,"model":m,"variant":v,**score(subset,labels,inputs)})
    (out/"metrics.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("RESULTS",out,flush=True)
    for g in report:
        print(g["phase"],g["model"],g["variant"],{k:v["value"] for k,v in g.items() if isinstance(v,dict)},flush=True)
if __name__=="__main__": main()
