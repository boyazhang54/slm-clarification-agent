"""Cross-split comparison independent of path roots, IDs, and list ordering."""
import json, re, hashlib
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent if ROOT.name=='audit' else ROOT/'formal_data_v1'
rows=[]
for path in (DATA/'audit').glob('*_audit.jsonl'):
    rows.extend(json.loads(line) for line in path.open(encoding='utf-8'))
assert len(rows)==950

def normalized(r):
    v=r['visible']; e=v['environment']; root='/'.join(e['directories'][0].split('/')[:3]); topic=root.split('-')[-1]
    def s(text):
        return re.sub(r'\b'+re.escape(topic)+r'(?=\.|-checked\.|-revised\.|\b)', 'NAME', text.replace(root,'/WORKSPACE'))
    def transform(x):
        if isinstance(x,str): return s(x)
        if isinstance(x,list): return [transform(v) for v in x]
        if isinstance(x,dict): return {s(k):transform(v) for k,v in x.items()}
        return x
    norm=transform(e)
    norm['files']=sorted([{'path':f['path']} for f in norm['files']],key=lambda f:f['path'])
    norm['directories']=sorted(norm['directories'])
    request=s(v['user_request'])
    # Eliminate extension variation introduced solely by file-name generation.
    all_ext=sorted(set(re.findall(r'\bNAME(?:-checked|-revised)?\.([a-z0-9]+)\b',json.dumps(norm))))
    # Preserve distinction for two extensions, but not arbitrary extension identities.
    def extnorm(t):
        return re.sub(r'(\bNAME(?:-checked|-revised)?\.)([a-z0-9]+)\b',lambda m:m.group(1)+'EXT'+str(all_ext.index(m.group(2))) if m.group(2) in all_ext else m.group(0),t)
    req=extnorm(request)
    state=extnorm(json.dumps(norm,ensure_ascii=False,sort_keys=True,separators=(',',':')))
    return req,req+'\n'+state

signatures=defaultdict(set); requests=defaultdict(set)
for r in rows:
    req,both=normalized(r); signatures[both].add(r['split']); requests[req].add(r['split'])
cross=[k for k,v in signatures.items() if len(v)>1]
cross_req=[k for k,v in requests.items() if len(v)>1]
report={'samples_checked':len(rows),'normalization':'Remove project root and generated basename, map extensions, discard opaque content IDs, sort file/directory lists, canonicalize metadata, ignore constant schema.','cross_split_normalized_request_and_environment_matches':len(cross),'cross_split_normalized_request_matches':len(cross_req),'distinct_normalized_images':len(signatures),'distinct_normalized_requests':len(requests),'note':'Distinct task families and semantic template clusters are assigned before generation. Similar high-level copy/move and clarification mechanisms intentionally remain in all splits; no claim of natural-language corpus decontamination.'}
assert not cross, ('cross split normalized input',cross[:3])
assert not cross_req, ('cross split normalized request',cross_req[:3])
(DATA/'audit'/'isolation_recheck.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
