"""Count exact Qwen chat-template tokens; this does not load model weights or train."""
import json, statistics
from pathlib import Path
from transformers import AutoTokenizer

ROOT=Path(__file__).resolve().parent
tokenizer=AutoTokenizer.from_pretrained(ROOT.parent/'models'/'Qwen2.5-1.5B-Instruct',local_files_only=True,trust_remote_code=False)
report={}
for name in ('train_standard','train_paired'):
    full=[]; target=[]
    for line in (ROOT/'train'/(name+'.jsonl')).open(encoding='utf-8'):
        messages=json.loads(line)['messages']
        ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=False)
        prefix=tokenizer.apply_chat_template(messages[:-1],tokenize=True,add_generation_prompt=True)
        assert ids[:len(prefix)]==prefix, 'Assistant mask boundary mismatch'
        full.append(len(ids)); target.append(len(ids)-len(prefix))
    report[name]={'samples':len(full),'total_tokens':sum(full),'assistant_tokens':sum(target),'average_tokens':round(statistics.mean(full),2),'max_tokens':max(full),'min_tokens':min(full),'assistant_average_tokens':round(statistics.mean(target),2),'assistant_max_tokens':max(target)}
report['difference']={'total_tokens_absolute':abs(report['train_standard']['total_tokens']-report['train_paired']['total_tokens']),'assistant_tokens_absolute':abs(report['train_standard']['assistant_tokens']-report['train_paired']['assistant_tokens'])}
(ROOT/'audit'/'token_stats.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
