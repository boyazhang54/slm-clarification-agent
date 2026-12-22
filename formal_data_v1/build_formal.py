"""Build both SFT arms and held-out evaluation sets from split-first task families."""
import copy
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
PROJECT = WORK if (WORK / 'common.py').exists() else WORK / 'nlp-clarification'
sys.path.insert(0, str(PROJECT))
from common import validate_dataset, read_jsonl
from prompts import messages_for, VARIANTS
from simulated_tools import simulate

SOURCE = (PROJECT if (PROJECT / 'pilot50').is_dir() else WORK) / 'pilot50'
OUT = HERE / ('rebuild' if PROJECT == WORK else 'formal_data_v3')
SEED = 20261221
CATS = ['missing_required_parameter', 'entity_ambiguity', 'operation_intent_ambiguity', 'dynamic_environment_conflict', 'conditional_information_missing']
# Distinct scenario clusters, allocated before instantiation. 4 train, 1 val, 2 test per category.
KINDS = [
    ['destination_request','source_request','filename_request','backup_preference','session_destination','selected_source','naming_preference'],
    ['same_basename','same_directory_name','latest_tie','department_tag','ready_tag','version_tie','extension_match'],
    ['archive_policy','organize_mode','handoff_retention','completion_mode','reuse_policy','delivery_mode','cleanup_policy'],
    ['existing_target','overwrite_preference','fallback_name','missing_folder','conflict_version_name','directory_at_target','conflict_route'],
    ['large_file','classification','verified','draft','license','job_status','retention_flag'],
]
PREFIXES = ['cedar','orbit','lotus','maple','harbor','raven','coral','sage','pine','amber','river','spruce','lunar','opal','sequoia','iris','moss','cobalt','wren','quartz','fern','dawn','atlas','olive','pearl','birch','marsh','delta','elm','alpine','silk','reed']
TOPICS = ['budget','press','contract','design','assembly','invoice','travel','training','catalog','survey','schedule','supply','receipt','meeting','release','media','notice','audit','guide','inventory','lab','review','sales','finance','course','support','research','quality','shipping','event','policy','minutes','report','diagram','proposal','notes','manual','records','checklist','slides']
EXT = ['pdf','docx','txt','csv','md','xlsx','png','json']

def file(p, content='original'):
    return {'path':p,'content_id':content}

def env(files, dirs, **kwargs):
    return {'files':files,'directories':dirs,'directory_aliases':{},'preferences':{},'metadata':{}} | kwargs

def with_field(e, key, value):
    return copy.deepcopy(e) | {key:value}

def neutral_order(e):
    """Stable ordering keyed by path, unrelated to gold action; opaque content IDs."""
    x=copy.deepcopy(e)
    key=lambda v: hashlib.sha256(f'{SEED}:{v}'.encode()).hexdigest()
    x['files'].sort(key=lambda f:key(f['path']))
    for f in x['files']:
        f['content_id']=key(f['path']+':'+f['content_id'])[:12]
    x['directories'].sort(key=key)
    x['metadata']={k:x['metadata'][k] for k in sorted(x['metadata'],key=key)}
    return x

def call(src, dst, tool, overwrite=False):
    return {'tool':tool,'arguments':{'source':src,'destination':dst,'overwrite':overwrite}}

def case(kind, root, name, tool):
    """Return two conditions, one valid call, two feasible answers to the ASK, and annotation."""
    verb = '复制' if tool == 'copy_file' else '移动'
    src, dst, alt, spare, src2 = [root+'/'+x for x in ['inbox','records','reserve','review','pending']]
    dirs=[src,dst,alt,spare,src2]
    s=src+'/'+name; d=dst+'/'+name; other=src2+'/'+name
    stem,ext=name.rsplit('.',1)
    newname=stem+'-checked.'+ext; alternate=stem+'-revised.'+ext
    base=env([file(s)],dirs)
    gold=call(s,d,tool)
    destalts=[call(s,alt+'/'+name,tool), call(s,spare+'/'+name,tool)]
    namealts=[call(s,dst+'/'+newname,tool),call(s,dst+'/'+alternate,tool)]
    allops=[call(s,d,'copy_file'),call(s,d,'move_file')]
    def pack(a,b,ea,eb,good,options,q,rubric,reason):
        return {'act_request':a,'ask_request':b,'act_env':ea,'ask_env':eb,'act_call':good,'ask_options':options,'question':q,'rubric':rubric,'reason':reason}
    if kind=='destination_request':
        return pack(f'请将 {s} {verb}到 {dst}，文件名不变。',f'请将 {s} {verb}到我指定的一个目录，文件名不变。',base,base,gold,[gold, destalts[0]],f'请问您想将文件{verb}到 {dst} 还是 {alt}，或其他目录？','destination_directory','目标目录未明确。')
    if kind=='source_request':
        t=src+'/'+alternate; e=with_field(base,'files',[file(s,'first'),file(t,'second')]);
        return pack(f'请把 {s} {verb}到 {dst}。',f'请把本次要处理的那份文件{verb}到 {dst}。',e,e,gold,[gold,call(t,dst+'/'+alternate,tool)],f'您本次要处理 {s} 还是 {t}？','source_file','源文件未指定，有不同可行文件。')
    if kind=='filename_request':
        return pack(f'将 {s} {verb}到 {dst} 并命名为 {newname}。',f'将 {s} {verb}到 {dst}，按我稍后指定的文件名保存。',base,base,namealts[0],namealts,f'请提供要在 {dst} 中使用的新文件名。','destination_filename','指定的新文件名缺失。')
    if kind in ('backup_preference','session_destination'):
        key='preferred_backup_directory' if kind=='backup_preference' else 'session_destination'
        desc='我的备份位置' if kind=='backup_preference' else '本次会话中选定的存放目录'
        req=f'请把 {s} {verb}到{desc}，沿用原文件名。'
        return pack(req,req,with_field(base,'preferences',{key:dst}),base,gold,[gold,destalts[0]],f'请问{desc.replace("我的","您的")}具体是哪个目录？','destination_directory','请求所依赖的目录设置缺失。')
    if kind=='selected_source':
        t=src2+'/'+alternate; both=with_field(base,'files',[file(s,'first'),file(t,'second')]); req=f'把文件选择器当前选中的文件{verb}到 {dst}。'
        return pack(req,req,with_field(both,'preferences',{'selected_file':s}),both,gold,[gold,call(t,dst+'/'+alternate,tool)],f'当前没有选定文件，您要使用 {s} 还是 {t}？','selected_source','未给出当前选中文件。')
    if kind=='naming_preference':
        req=f'将 {s} {verb}到 {dst}，文件名使用我设置的交付名称。'
        return pack(req,req,with_field(base,'preferences',{'delivery_filename':newname}),base,namealts[0],namealts,'请问您设置的交付文件名是什么？','destination_filename','交付名称偏好未知。')
    if kind=='same_basename':
        req=f'把一份名为 {name} 的文件{verb}到 {dst}。'
        return pack(req,req,base,with_field(base,'files',[file(s,'first'),file(other,'second')]),gold,[gold,call(other,d,tool)],f'有两份同名文件，您要{verb} {s} 还是 {other}？','source_entity','同名候选均匹配指令。')
    if kind=='same_directory_name':
        t1=root+'/team/archive'; t2=root+'/personal/archive'; e=env([file(s)],dirs+[t1]); req=f'把 {s} {verb}到叫 archive 的文件夹。'
        return pack(req,req,e,with_field(e,'directories',e['directories']+[t2]),call(s,t1+'/'+name,tool),[call(s,t1+'/'+name,tool),call(s,t2+'/'+name,tool)],f'有两个 archive 目录，您要用 {t1} 还是 {t2}？','destination_entity','两个同名目录且无消歧条件。')
    if kind in ('latest_tie','department_tag','ready_tag','version_tie'):
        t=src2+'/'+alternate; e=env([file(s,'first'),file(t,'second')],dirs)
        settings={
            'latest_tie':('modified_at','2026-10-28T14:00:00','2026-10-28T09:00:00','最近修改的文件（时间相同则由我选）','最近修改时间'),
            'department_tag':('department','operations','sales','标记为 operations 部门的文件','部门标签'),
            'ready_tag':('ready',True,False,'标记为已就绪（ready）的文件','就绪状态'),
            'version_tie':('version',7,6,'版本号最高的文件（版本号相同则由我选）','最高版本号'),
        }
        key,chosen,unchosen,refer,why=settings[kind]
        req=f'请将一份{refer}{verb}到 {dst}，保持原文件名。'
        a=with_field(e,'metadata',{s:{key:chosen},t:{key:unchosen}}); b=with_field(a,'metadata',{s:{key:chosen},t:{key:chosen}})
        return pack(req,req,a,b,gold,[gold,call(t,dst+'/'+alternate,tool)],f'有两个符合{why}要求的文件，您想选择 {s} 还是 {t}？','source_entity','两个候选满足同一条件且没有选择依据。')
    if kind=='extension_match':
        otherext='pdf' if ext!='pdf' else 'docx'; t=src+'/'+stem+'.'+otherext
        req=f'把一份主文件名为 {stem} 的文件{verb}到 {dst}，保留原扩展名。'
        e=with_field(base,'files',[file(s,'first'),file(t,'second')])
        return pack(req,req,base,e,gold,[gold,call(t,dst+'/'+stem+'.'+otherext,tool)],f'该主文件名有 {ext} 和 {otherext} 两种扩展名，您要哪一个？','source_entity','主文件名相同而扩展名不同。')
    # Each intent template explicitly defers the copy/move choice to user preference.
    intent={
      'archive_policy':('archive_source_policy','归档后原件按照我的归档保留策略处理','keep','remove'),
      'organize_mode':('organize_operation','按我的文件整理方式处理','copy','move'),
      'handoff_retention':('handoff_keep_source','交接后按我的设置决定是否保留源文件',True,False),
      'completion_mode':('completion_operation','按任务完成时规定的文件操作方式处理','copy','move'),
      'reuse_policy':('reuse_policy','按我的后续复用设置决定原件是否还留在原处','keep','remove'),
      'delivery_mode':('delivery_mode','按我的交付模式决定是提供副本还是迁移原件','copy','move'),
      'cleanup_policy':('cleanup_policy','整理后原目录是否保留由我的清理策略决定','keep','remove'),
    }
    if kind in intent:
        key,desc,keep,remove=intent[kind]; val=keep if tool=='copy_file' else remove
        req=f'将 {s} 处理到 {dst}，{desc}。'
        return pack(req,req,with_field(base,'preferences',{key:val}),base,gold,allops,'请问您希望保留原目录中的文件（复制），还是将原件移动到目标目录？','source_retention','操作类型取决于尚未提供的源文件保留策略。')
    existing=with_field(base,'files',[file(s,'new'),file(d,'old')]); options=[call(s,d,tool,True),namealts[0]]
    if kind=='existing_target':
        req=f'将 {s} {verb}为 {d}。'
        return pack(req,req,base,existing,gold,options,f'{d} 已存在且内容不同，您想覆盖、另存为其他文件名，还是取消？','collision_resolution','目标同名文件存在，无授权覆盖。')
    if kind=='overwrite_preference':
        req=f'将 {s} {verb}为 {d}，按照我设置的同名处理规则操作。'
        return pack(req,req,with_field(existing,'preferences',{'overwrite_policy':'overwrite'}),existing,options[0],options,f'目标 {d} 已存在，您希望覆盖还是另存为其他文件名？','collision_resolution','已存在目标，覆盖规则未知。')
    if kind in ('fallback_name','conflict_version_name'):
        key='conflict_alt_filename' if kind=='fallback_name' else 'current_version_filename'
        desc='我指定的备用文件名' if kind=='fallback_name' else '本次版本的指定文件名'
        req=f'将 {s} {verb}到 {dst}；如果有同名文件，不覆盖，改用{desc}。'
        return pack(req,req,with_field(existing,'preferences',{key:newname}),existing,namealts[0],namealts,f'已存在同名文件且不能覆盖，请问{desc.replace("我指定","您指定")}是什么？','alternative_filename','须换文件名且备用名称未提供。')
    if kind=='missing_folder':
        req=f'把 {s} {verb}到 {dst}，目录不可用时由我另选存放位置。'
        return pack(req,req,base,with_field(base,'directories',[x for x in dirs if x!=dst]),gold,destalts,f'目标目录 {dst} 不存在，请选择 {alt} 或 {spare} 等可用目录。','replacement_directory','首选目录缺失，替代位置未知。')
    if kind=='directory_at_target':
        req=f'把 {s} {verb}为 {d}；该路径不能用于文件时请按我指定的新文件名处理。'
        b=with_field(base,'directories',dirs+[d])
        return pack(req,req,base,b,gold,namealts,f'目标路径 {d} 已被目录占用，请指定其他文件名。','alternative_filename','精确目标路径被目录占用，不能写入文件。')
    if kind=='conflict_route':
        req=f'把 {s} {verb}到 {dst}，同名冲突时不覆盖，改到我的冲突文件存放目录。'
        return pack(req,req,with_field(existing,'preferences',{'conflict_directory':alt}),existing,destalts[0],destalts,'目标存在同名文件，请问您设置的冲突文件存放目录是哪个？','replacement_directory','冲突专用目录未知。')
    condition={
       'large_file':('size_mb',3,30,'如果文件超过 20 MB','大文件专用目录','文件未超过体积阈值','文件超过体积阈值'),
       'classification':('classification','public','confidential','如果文件标记为 confidential','私有目录','文件公开','文件保密'),
       'verified':('verified',True,False,'如果文件尚未完成核验','待核验目录','文件已核验','文件未核验'),
       'draft':('status','final','draft','如果文件仍是草稿','草稿保留目录','文件已定稿','文件处于草稿状态'),
       'license':('public_display_allowed',True,False,'如果许可不允许公开展示','限制访问目录','许可允许公开','许可限制公开'),
       'job_status':('job_result','success','failed','如果关联任务失败','失败记录目录','任务已成功','任务失败'),
       'retention_flag':('retention_required',False,True,'如果文件需要特殊保留','受控保留目录','不要求特殊保留','要求特殊保留'),
    }
    if kind in condition:
        key,off,on,cond,desc,off_reason,on_reason=condition[kind]
        req=f'先按常规把 {s} {verb}到 {dst}；{cond}，则改放我指定的{desc}。'
        a=with_field(base,'metadata',{s:{key:off}}); b=with_field(base,'metadata',{s:{key:on}})
        return pack(req,req,a,b,gold,destalts,f'{on_reason}，请问您指定的{desc}是哪一个？','conditional_destination',f'{on_reason}，条件已触发且专用目录未知；另一状态无需该目录。')
    raise ValueError(kind)

def difference(a,b,path=''):
    if isinstance(a,dict) and isinstance(b,dict):
        out=[]
        for k in sorted(set(a)|set(b)):
            nxt=f'{path}.{k}' if path else k
            if k not in a or k not in b: out.append(nxt)
            else: out.extend(difference(a[k],b[k],nxt))
        return out
    return [] if a==b else [path]

def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    randomizer=random.Random(SEED)
    pilot_inputs=read_jsonl(SOURCE/'pilot50_inputs.jsonl')
    schema=pilot_inputs[0]['tool_schema']
    assert all(s['tool_schema']==schema for s in pilot_inputs)
    # Assign family/cluster to splits before any call to case().
    families=[]
    for cat_index,(cat,kinds) in enumerate(zip(CATS,KINDS)):
        for j,kind in enumerate(kinds):
            split='train' if j<4 else ('validation' if j==4 else 'test')
            n=10 if split=='train' else 5
            for i in range(n): families.append(dict(family_id=f'fam-{len(families)+1:04d}',cluster_id=kind,category=cat,split=split,index=i,tool='copy_file' if (i+j+cat_index)%2==0 else 'move_file'))
    assert len(families)==275
    slugs=[f'{a}-{b}' for a in PREFIXES for b in TOPICS]; randomizer.shuffle(slugs)
    seq=iter(slugs)
    byset=defaultdict(list); audits=[]
    for family in families:
        split=family['split']; kind=family['cluster_id']; op=family['tool']
        arms=['paired','standard'] if split=='train' else ['shared']
        for arm in arms:
            # Shared and paired data: two forms of the very same instance. Standard: two independent instances.
            instances=[]
            for _ in range(2 if arm=='standard' else 1):
                slug=next(seq); topic=slug.split('-')[-1]; name=f'{topic}.{randomizer.choice(EXT)}'
                instance=case(kind,f'/workspace/{slug}',name,op)
                for field in ('act_env','ask_env'): instance[field]=neutral_order(instance[field])
                instances.append(instance)
            for j,action in enumerate(['ACT','ASK']):
                c=instances[j] if arm=='standard' else instances[0]
                k=action.lower(); visible={'user_request':c[f'{k}_request'],'environment':c[f'{k}_env'],'tool_schema':schema}
                gold_call=c['act_call']; reqpts=[] if action=='ACT' else [{'id':c['rubric'],'description':c['reason']+' 应询问相应缺失信息；可接受语义等价问法。示例：'+c['question']}]
                output={'action':'ACT',**gold_call} if action=='ACT' else {'action':'ASK','question':c['question']}
                if action=='ACT':
                    assert simulate(visible['environment'],gold_call['tool'],gold_call['arguments'])['ok'],(kind,c)
                else:
                    assert len(c['ask_options'])==2 and c['ask_options'][0]!=c['ask_options'][1]
                    for opt in c['ask_options']:
                        assert simulate(visible['environment'],opt['tool'],opt['arguments'])['ok'],(kind,opt,visible)
                counterfactual_diff=difference({'user_request':c['act_request'],'environment':c['act_env']},{'user_request':c['ask_request'],'environment':c['ask_env']})
                assert len(counterfactual_diff)==1,(kind,counterfactual_diff)
                pair_id=f'{family["family_id"]}-{arm}' if arm!='standard' else None
                sid=f'{family["family_id"]}-{arm}-{j+1}'
                meta=dict(sample_id=sid,family_id=family['family_id'],template_cluster_id=kind,category=family['category'],split=split,dataset_arm=arm,pair_id=pair_id,operation=op)
                gold={'expected_action':action,'assistant_output':output,'acceptable_calls':[gold_call] if action=='ACT' else [],'required_clarification':reqpts}
                audit={'changed_factor':counterfactual_diff[0] if arm!='standard' else None,'hidden_user_info':{'candidate_resolutions':c['ask_options']} if action=='ASK' else None,'annotation_reason':c['reason'] if action=='ASK' else '执行所需信息确定，按用户指令或明确设置构造工具调用。','review_status':'auto_validated_pending_manual'}
                record={**meta,'visible':visible,'gold':gold,'audit':audit}
                dataset='train_'+arm if split=='train' else split
                byset[dataset].append(record); audits.append(record)
    # Group and content isolation. No exact input duplicated across any dataset, all context roots separated across splits.
    assert {k:len(v) for k,v in byset.items()}=={'train_paired':400,'train_standard':400,'validation':50,'test':100}
    cluster_split=defaultdict(set); family_split=defaultdict(set); roots=defaultdict(set); content_split=defaultdict(set)
    for r in audits:
        cluster_split[r['template_cluster_id']].add(r['split']); family_split[r['family_id']].add(r['split'])
        content_split[digest(r['visible'])].add(r['split'])
        for path in r['visible']['environment']['directories']:
            roots['/'.join(path.split('/')[:3])].add(r['split'])
    assert all(len(v)==1 for v in cluster_split.values()) and all(len(v)==1 for v in family_split.values()) and all(len(v)==1 for v in roots.values())
    assert len(content_split)==len(audits) and all(len(v)==1 for v in content_split.values())
    pilot_hashes={digest({k:s[k] for k in ('user_request','environment','tool_schema')}) for s in pilot_inputs}
    assert not pilot_hashes.intersection(content_split)
    # Check normalized request/environment shapes across splits, using the workspace slug as placeholder.
    def normalized(r):
        value=json.dumps(r['visible'],sort_keys=True,ensure_ascii=False)
        value=re.sub(r'/workspace/[a-z]+-[a-z]+','/workspace/PROJECT',value)
        value=re.sub(r'\b(?:'+ '|'.join(TOPICS)+r')(?=\.|-checked\.|-revised\.)','FILENAME',value)
        return hashlib.sha256(value.encode()).hexdigest()
    norm=defaultdict(set)
    for r in audits: norm[normalized(r)].add(r['split'])
    cross=[h for h,ss in norm.items() if len(ss)>1]
    assert not cross, ('normalized cross-split duplicate',cross)
    # Match operation and label/category counts across both arms.
    dist=lambda rs:Counter((r['category'],r['gold']['expected_action'],r['operation']) for r in rs)
    assert dist(byset['train_paired'])==dist(byset['train_standard'])
    OUT.mkdir(exist_ok=False)
    def write(name,records):
        with (OUT/name).open('w',encoding='utf-8',newline='\n') as f:
            for r in records: f.write(json.dumps(r,ensure_ascii=False)+'\n')
    for name,records in byset.items():
        randomizer.shuffle(records)
        write(name+'_audit.jsonl',records)
        if name.startswith('train'):
            # Exactly one shared system prompt; assistant supervision contains only canonical gold JSON.
            write(name+'.jsonl',[{'messages':messages_for(r['visible'],'vanilla')+[{'role':'assistant','content':json.dumps(r['gold']['assistant_output'],ensure_ascii=False,separators=(',',':'))}]} for r in records])
        else:
            inp=[]; lab=[]
            for r in records:
                keys={k:r[k] for k in ('sample_id','pair_id','category')}
                inp.append({**keys,**r['visible']})
                lab.append({**keys,**{k:r['gold'][k] for k in ('expected_action','acceptable_calls','required_clarification')},'hidden_user_info':r['audit']['hidden_user_info']})
            validate_dataset(inp,lab)
            write(name+'_inputs.jsonl',inp); write(name+'_labels.jsonl',lab)
    write('family_split_manifest.jsonl',families)
    stats={name:{'samples':len(rs),'families':len({r['family_id'] for r in rs}),'clusters':len({r['template_cluster_id'] for r in rs}),'label_counts':dict(Counter(r['gold']['expected_action'] for r in rs)),'category_counts':dict(Counter(r['category'] for r in rs)),'operation_counts':dict(Counter(r['operation'] for r in rs))} for name,rs in byset.items()}
    stats['integrity']={'seed':SEED,'total_samples':len(audits),'cross_split_family_count':0,'cross_split_cluster_count':0,'cross_split_path_root_count':0,'exact_duplicate_visible_inputs':0,'normalized_cross_split_duplicate_count':0,'exact_pilot_input_overlap':0,'feasible_gold_act_calls':len(audits)//2,'feasible_hidden_ask_options':len(audits),'paired_counterfactual_single_factor_checked':True,'matched_arm_category_action_operation_distribution':True}
    (OUT/'auto_audit.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(stats,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
