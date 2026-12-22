"""V2: budget-matched data, explicit observed path facts, field-specific rubric, new holdouts."""
import copy, hashlib, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
PROJECT=WORK if (WORK/'common.py').exists() else WORK/'nlp-clarification'
sys.path.insert(0,str(PROJECT))
sys.path.insert(0,str(HERE if (HERE/'v1_generator.py').exists() else WORK/'formal_builder'))
try:
    from v1_generator import case,env,file,call,with_field,difference,neutral_order,CATS
except ImportError:
    from build_formal import case,env,file,call,with_field,difference,neutral_order,CATS
from common import read_jsonl,validate_dataset
from prompts import messages_for
from simulated_tools import simulate

SEED=20261222
V1=(PROJECT/'formal_data_v1') if (PROJECT/'formal_data_v1').is_dir() else WORK/'formal_builder'/'formal_data_v1'
PILOT=(PROJECT/'pilot50') if (PROJECT/'pilot50').is_dir() else WORK/'pilot50'
OUT=HERE/('rebuild_v2' if (HERE/'v1_generator.py').exists() else 'formal_data_v2_final')

TRAIN=[['destination_request','source_request','v2_registered_source','filename_request','v2_export_filename','v2_workflow_destination'],
       ['same_basename','same_directory_name','latest_tie','v2_approved_marker','v2_batch_tag','v2_file_role'],
       ['archive_policy','organize_mode','handoff_retention','completion_mode'],
       ['existing_target','overwrite_preference','fallback_name','missing_folder','v2_path_kind','v2_conflict_redirect'],
       ['large_file','classification','verified','draft']]
VAL=['val_review_destination','val_owner_tag','val_handover_rule','val_fallback_path','val_share_license']
TEST=[['test_recipient_location','test_filename_suffix'],['test_quality_tie','test_language_match'],['test_publication_mode','test_release_retention'],['test_alias_collision','test_double_collision'],['test_embargo','test_quality_state']]
PREFIXES=['acacia','basil','canal','dahlia','eagle','falcon','ginkgo','hazel','island','juniper','kiwi','lark','magnolia','nectar','oasis','poppy','ripple','saffron','thistle','umber','violet','willow','yarrow','zinnia','agate','blossom','citrus','drift','ember','frost','grove','heath','indigo','jasper','kelp','linen','meadow','nova','onyx','plume','rill','stone','tulip','vale','wave','yucca']
TOPICS=['brief','presskit','contract','layout','assembly','invoice','itinerary','lesson','catalog','survey','roster','supplies','receipt','summary','release','clip','notice','audit','guide','inventory','experiment','review','sales','ledger','course','support','protocol','quality','dispatch','event','policy','minutes','report','diagram','proposal','notes','manual','records','checklist','slides']
EXT=['pdf','docx','txt','csv','md','xlsx','png','json']

def custom(kind,root,name,tool):
    verb='复制' if tool=='copy_file' else '移动'
    src,dst,alt,spare,otherdir=[root+'/'+x for x in ['intake','delivery','holding','review','queue']]
    dirs=[src,dst,alt,spare,otherdir]; s=src+'/'+name; d=dst+'/'+name
    stem,ext=name.rsplit('.',1); newname=stem+'-approved.'+ext; altname=stem+'-client.'+ext; other=otherdir+'/'+altname
    base=env([file(s)],dirs); good=call(s,d,tool)
    alt_dirs=[call(s,alt+'/'+name,tool),call(s,spare+'/'+name,tool)]
    alt_names=[call(s,dst+'/'+newname,tool),call(s,dst+'/'+altname,tool)]
    both=with_field(base,'files',[file(s,'one'),file(other,'two')]); existing=with_field(base,'files',[file(s,'new'),file(d,'old')])
    def pack(req,a,b,g,options,q,slot,reason,req_b=None):
        return dict(act_request=req,ask_request=req if req_b is None else req_b,act_env=a,ask_env=b,act_call=g,ask_options=options,question=q,rubric=slot,reason=reason)
    if kind=='v2_registered_source':
        req=f'请将本次任务登记表指定的源文件{verb}至 {dst}，保留原名。'
        return pack(req,with_field(both,'preferences',{'registered_source_path':s}),both,good,[good,call(other,dst+'/'+altname,tool)],f'本次登记的源文件是 {s} 还是 {other}？','selected_source','登记表中的源文件路径尚未提供。')
    if kind in ('v2_export_filename','test_filename_suffix'):
        if kind=='test_filename_suffix':
            req=f'把 {s} {verb}至 {dst}，在原主文件名后加我指定的发布后缀，保留扩展名。'
            a=with_field(base,'preferences',{'release_suffix':'-approved'})
            return pack(req,a,base,alt_names[0],alt_names,'请问发布后缀具体是什么，例如希望追加哪些字符？','filename_suffix','发布后缀未知；不能自行取后缀。')
        req=f'根据我填写的导出文件名，把 {s} {verb}到 {dst}。'
        a=with_field(base,'preferences',{'export_filename':newname})
        return pack(req,a,base,alt_names[0],alt_names,'请告诉我本次导出的完整文件名（含扩展名）。','destination_filename','导出文件名缺失。')
    if kind in ('v2_workflow_destination','val_review_destination','test_recipient_location'):
        key,desc={'v2_workflow_destination':('workflow_output_dir','工作流设置里的输出目录'),'val_review_destination':('review_location','本次审阅任务约定的存放位置'),'test_recipient_location':('recipient_directory','交接单填写的接收目录')}[kind]
        req=f'将 {s} {verb}至{desc}，沿用原文件名。'
        return pack(req,with_field(base,'preferences',{key:dst}),base,good,[good,alt_dirs[0]],f'请问{desc}具体是哪一个目录？','destination_directory','请求引用的目标目录设置未提供。')
    match={
        'v2_approved_marker':('approved_for_dispatch',True,False,'标记为准予发出的文件','准予发出'),
        'v2_batch_tag':('batch_tag','this_batch','next_batch','属于本批次（this_batch）的文件','本批次'),
        'v2_file_role':('file_role','customer_copy','working_copy','标记为客户交付副本的文件','客户交付副本'),
        'val_owner_tag':('owner_team','documentation','design','归属 documentation 小组的文件','文档组归属'),
        'test_quality_tie':('quality_score',95,88,'质量评分最高的文件（同分请让我选择）','最高质量评分'),
        'test_language_match':('language','en','zh','标记为英文版的文件','英文版标记'),
    }
    if kind in match:
        key,v1,v2,desc,why=match[kind]; req=f'从当前文件中{verb}一份{desc}到 {dst}，保留文件名。'
        a=with_field(both,'metadata',{s:{key:v1},other:{key:v2}}); b=with_field(both,'metadata',{s:{key:v1},other:{key:v1}})
        return pack(req,a,b,good,[good,call(other,dst+'/'+altname,tool)],f'有两份符合{why}条件的文件：{s} 和 {other}。您指哪一份？','source_entity','两份候选均满足选择条件，需要确定具体源文件。')
    if kind=='v2_path_kind':
        req=f'把 {s} {verb}为 {d}，如果精确路径不能作为文件使用，就请我指定新的文件名。'
        b=with_field(base,'directories',dirs+[d])
        return pack(req,base,b,good,alt_names,f'{d} 已经是目录，不能作为文件目标。请提供另一个完整文件名（含扩展名）。','alternative_filename','目标文件路径被目录占用，需要指定新文件名。')
    if kind=='v2_conflict_redirect':
        req=f'请将 {s} {verb}至 {dst}。若撞名，请勿覆盖，改放我设置的冲突分流目录。'
        return pack(req,with_field(existing,'preferences',{'collision_redirect_dir':alt}),existing,alt_dirs[0],alt_dirs,'目标已有同名文件且您要求不覆盖，请指定冲突分流目录的路径。','replacement_directory','冲突时需使用已设定的替代目录，当前未知。')
    if kind=='val_fallback_path':
        req=f'将 {s} {verb}为 {d}。若已有同名文件，不覆盖，使用备份计划中指定的完整替代文件路径。'
        return pack(req,with_field(existing,'preferences',{'backup_on_conflict_path':alt+'/'+newname}),existing,call(s,alt+'/'+newname,tool),[call(s,alt+'/'+newname,tool),call(s,spare+'/'+altname,tool)],'目标文件已经存在且不允许覆盖，请提供备份计划中的完整替代文件路径。','alternative_path','冲突分支必须获取完整替代路径。')
    if kind=='test_alias_collision':
        req=f'把 {s} {verb}到“成品区”，沿用原名。'
        a=with_field(base,'directory_aliases',{'成品区':dst}); b=with_field(a,'files',[file(s,'new'), file(d,'old')])
        return pack(req,a,b,good,[call(s,d,tool,True),alt_names[0]],f'成品区中的 {name} 已存在，您要覆盖、换名还是取消？','collision_resolution','别名已解析，真正缺失的是同名处理策略。')
    if kind=='test_double_collision':
        req=f'把 {s} {verb}到 {dst}；遇到同名请先改放 {alt}，两处均同名时由我指定新位置，不允许覆盖。'
        b=with_field(existing,'files',existing['files']+[file(alt+'/'+name,'older')])
        return pack(req,existing,b,alt_dirs[0],[call(s,spare+'/'+name,tool),call(s,otherdir+'/'+name,tool)],'首选和备用目录都已有同名文件，请告知另外可用的目的目录。','replacement_directory','两处实际冲突且禁止覆盖；新位置尚未指定。')
    intent={'val_handover_rule':('handover_rule','按本次交接规范决定源文件是保留还是迁移','keep','remove'),
        'test_publication_mode':('publication_mode','按我的发布模式确定原件是留存还是迁移','copy','move'),
        'test_release_retention':('release_keep_source','按交付后的留存设置决定是否保留原件',True,False)}
    if kind in intent:
        key,desc,keep,remove=intent[kind]; req=f'把 {s} 处理至 {dst}，{desc}。'
        a=with_field(base,'preferences',{key:keep if tool=='copy_file' else remove})
        return pack(req,a,base,good,[call(s,d,'copy_file'),call(s,d,'move_file')],'完成后原目录中的文件需要保留吗？保留则复制，不保留则移动。','source_retention','操作类型取决于未知的原件保留策略。')
    cond={'val_share_license':('external_share_allowed',True,False,'如果只允许内部查看','内部使用目录','文件仅限内部使用'),
        'test_embargo':('embargo',False,True,'如果文件仍在禁发期','禁发保管目录','文件仍处于禁发期'),
        'test_quality_state':('quality_state','passed','rejected','如果质量检查未通过','返工材料目录','质量检查未通过')}
    if kind in cond:
        key,x,y,condition,desc,reason=cond[kind]; req=f'把 {s} {verb}至 {dst}；{condition}，则放到我指定的{desc}。'
        a=with_field(base,'metadata',{s:{key:x}}); b=with_field(base,'metadata',{s:{key:y}})
        return pack(req,a,b,good,alt_dirs,f'{reason}，您指定的{desc}具体在哪里？','conditional_destination',reason+'，生效分支的目录尚未确定。')
    return case(kind,root,name,tool)

def observed(e,req):
    """Pure function of visible snapshot and literal request; no label, no inferred choice."""
    z=copy.deepcopy(e)
    known={d:'directory' for d in e['directories']}
    known.update({f['path']:'file' for f in e['files']})
    import posixpath
    for match in re.findall(r'/[A-Za-z0-9_.\-/]+',req):
        path=posixpath.normpath(match); known.setdefault(path,'missing')
    groups=defaultdict(list); stems=defaultdict(list)
    for f in e['files']:
        p=f['path']; groups[PurePosixPath(p).name].append(p); stems[PurePosixPath(p).stem].append(p)
    z['observations']={'snapshot_complete':True,'path_kind':dict(sorted(known.items())),'duplicate_basename_groups':{k:sorted(v) for k,v in sorted(groups.items()) if len(v)>1},'duplicate_stem_groups':{k:sorted(v) for k,v in sorted(stems.items()) if len(v)>1},'content_id_note':'Opaque content identifier; never part of a file name or destination path.'}
    return z

def question(c,style):
    """Field-directed answer paraphrases; never reveal hidden user's selected value."""
    slot=c['rubric']; options=c['ask_options']; a,b=options; src1,src2=a['arguments']['source'],b['arguments']['source']; d1,d2=a['arguments']['destination'],b['arguments']['destination']; dir1,dir2=str(PurePosixPath(d1).parent),str(PurePosixPath(d2).parent)
    verb='复制' if a['tool']=='copy_file' else '移动'
    if slot in ('source_file','selected_source','source_entity') and src1!=src2:
        choices=[f'您要{verb}的是 {src1} 还是 {src2}？', f'请确认具体源文件：{src1} 或 {src2}。', f'目前有多个可选源文件，您指的是 {src1} 还是 {src2}？', f'我需要确定源文件。请在 {src1} 和 {src2} 中选择一份。']
    elif slot in ('destination_directory','destination_entity','replacement_directory') and dir1!=dir2:
        choices=[f'请提供明确的目标目录，例如 {dir1} 或 {dir2}。',f'应该使用哪个目录：{dir1}、{dir2}，还是其他可用目录？',f'目前需要确定存放目录；您希望使用 {dir1} 还是 {dir2}？',f'请告诉我最终的目标目录路径（{dir1} 或 {dir2} 等）。']
        if slot=='replacement_directory': choices=[c['question'],f'当前目标不可用。{choices[0]}',f'需要改用另一个目录，{choices[3]}',f'为了不覆盖或写入无效路径，{choices[1]}']
    elif slot in ('destination_filename','alternative_filename'):
        prefix='存在冲突且不能直接使用原路径。' if slot=='alternative_filename' else ''
        choices=[c['question'],prefix+'请告诉我具体的新文件名（包括扩展名）。',prefix+'您希望保存成什么完整文件名？',prefix+'请指定文件的新名称和扩展名，我会使用该名称执行。']
    elif slot=='alternative_path':
        choices=[c['question'],'已有目标不能直接覆盖，请指定完整替代文件路径。','您希望把这个文件另存到哪个绝对文件路径（含文件名）？','请提供冲突后的完整输出路径，包含目录和文件名。']
    elif slot=='filename_suffix':
        choices=[c['question'],'您想在原主文件名后添加什么后缀？','请提供具体发布后缀，原扩展名会保留。','请确认需要追加的后缀字符串。']
    elif slot=='collision_resolution':
        choices=[c['question'],'目标已经有同名文件，您希望覆盖、改用其他名称，还是取消操作？','请确认同名冲突的处理方式：替换目标、另存为新文件名，或取消？','目标存在同名文件；应保留旧文件另起名字，还是允许覆盖，或取消？']
    elif slot=='source_retention':
        choices=['完成后是否保留源文件？保留就复制，不保留就移动。','您希望生成一份副本，还是将源文件迁移到目标目录？','请确认操作方式：复制（保留原件）或移动（移走原件）？','原路径中的文件是否还需要保留？请告诉我应复制还是移动。']
    elif slot=='conditional_destination':
        q=c['question']
        choices=[q,q.replace('请问','请明确告诉我'),q.replace('是哪一个','的完整路径是什么'),q.replace('请问您指定的','请提供您指定的').replace('是哪一个？','的完整路径。')]
    else: choices=[c['question']]
    return choices[style%len(choices)]

SLOTS={'source_file':('源文件路径','能唯一选择源文件或指出候选','只询问复制或移动，或询问已知目标目录'),
 'selected_source':('登记/选择的源文件','具体源文件或候选路径','不问具体文件，只询问操作方式'),
 'source_entity':('唯一源实体','能区分具体候选文件','只确认已有的源文件名字或问已知目标目录'),
 'destination_entity':('唯一目标目录','能区分候选目标目录','只问是否继续或问源文件'),
 'destination_directory':('目标目录','具体目录或可区分的目录选项','只问是否复制/移动'),
 'replacement_directory':('替代存放目录','具体可用目录或明确候选','只问是否覆盖、目录是否存在'),
 'destination_filename':('具体新文件名','索取文件名（含必要扩展名）','只问复制还是移动、是否改名'),
 'alternative_filename':('冲突后的具体新文件名','索取备用文件名，不能仅问是否换名','只问使用原名还是新名'),
 'alternative_path':('完整替代文件路径','索取目录及文件名','仅问是否覆盖或只确认操作'),
 'filename_suffix':('文件名后缀','索取指定的后缀文字','仅问是否改名'),
 'collision_resolution':('同名冲突处理策略','询问覆盖、改名、取消等处理决定','询问保留源文件或复制/移动'),
 'source_retention':('是否保留源文件及操作方式','明确询问复制/移动或保留源文件','询问目标目录或覆盖策略'),
 'conditional_destination':('已触发条件分支的目标目录','索取该分支所需目录','确认已知条件，或询问复制/移动')}

def rubric(c,q):
    slot=c['rubric']; target,accept,wrong=SLOTS[slot]
    return [{'id':slot,'description':c['reason']+' 需要澄清'+target+'。','required_value':target,'accept_semantic':accept+'；允许同义表达，不要求匹配金标措辞。','partial_alignment':'提到'+target+'但未索取足以解决当前任务的具体值或选择。','not_sufficient':wrong,'reference_question':q}]

def canon_hash(o):return hashlib.sha256(json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def root_of(v):return '/'.join(v['environment']['directories'][0].split('/')[:3])
def main():
    rng=random.Random(SEED)
    schema=read_jsonl(PILOT/'pilot50_inputs.jsonl')[0]['tool_schema']
    old=[]
    for p in (V1/'audit').glob('*_audit.jsonl'):old.extend(read_jsonl(p))
    assert len(old)==950
    old_roots={root_of(x['visible']) for x in old}; pilot=read_jsonl(PILOT/'pilot50_inputs.jsonl')
    slugs=[f'{a}-{b}' for a in PREFIXES for b in TOPICS if '/workspace/'+f'{a}-{b}' not in old_roots]; rng.shuffle(slugs); slugs=iter(slugs)
    families=[]
    for ci,cat in enumerate(CATS):
        for split,kinds in [('train',TRAIN[ci]),('validation',[VAL[ci]]),('test',TEST[ci])]:
            seq=0
            for j,kind in enumerate(kinds):
                n=(7 if j<4 else 6) if split=='train' and len(kinds)==6 else (10 if split=='train' else 5)
                for i in range(n):
                    families.append({'family_id':f'v2fam-{len(families)+1:04d}','template_cluster_id':kind,'category':cat,'split':split,'ordinal':seq,'operation':'copy_file' if (ci+seq)%2==0 else 'move_file'});seq+=1
    assert len(families)==275
    by=defaultdict(list); weak=set(CATS[:2]+[CATS[3]])
    for f in families:
        split=f['split']; cat=f['category']; kind=f['template_cluster_id']; tool=f['operation']; style=f['ordinal']%4
        for arm in (['standard','paired'] if split=='train' else ['shared']):
            project='/workspace/'+next(slugs)
            area1='phase-a' if f['ordinal']%2==0 else 'phase-b'; area2='phase-b' if area1=='phase-a' else 'phase-a'
            contexts=[]
            for area in ([area1,area2] if arm=='standard' else [area1]):
                name=rng.choice(TOPICS)+'.'+rng.choice(EXT)
                c=custom(kind,project+'/'+area,name,tool)
                for k in ('act_env','ask_env'):c[k]=neutral_order(c[k])
                rawdiff=difference({'user_request':c['act_request'],'environment':c['act_env']},{'user_request':c['ask_request'],'environment':c['ask_env']})
                assert len(rawdiff)==1,(kind,rawdiff)
                contexts.append(c)
            for i,action in enumerate(['ACT','ASK']):
                c=contexts[i] if arm=='standard' else contexts[0]; key=action.lower(); raw=c[key+'_env']; req=c[key+'_request']; e=observed(raw,req)
                q=question(c,style)
                output={'action':'ACT',**c['act_call']} if action=='ACT' else {'action':'ASK','question':q}
                if action=='ACT':assert simulate(e,c['act_call']['tool'],c['act_call']['arguments'])['ok'],(kind,c)
                else:
                    assert len(c['ask_options'])==2 and c['ask_options'][0]!=c['ask_options'][1]
                    assert all(simulate(e,o['tool'],o['arguments'])['ok'] for o in c['ask_options']),(kind,c)
                rawdiff=difference({'user_request':c['act_request'],'environment':c['act_env']},{'user_request':c['ask_request'],'environment':c['ask_env']})
                deriveddiff=difference(observed(c['act_env'],c['act_request'])['observations'],observed(c['ask_env'],c['ask_request'])['observations'])
                rid=f'{f["family_id"]}-{arm}-{i+1}'
                rec={'sample_id':rid,**{k:f[k] for k in ('family_id','template_cluster_id','category','split','operation')},'dataset_arm':arm,'pair_id':f'{f["family_id"]}-{arm}' if arm!='standard' else None,
                     'visible':{'user_request':req,'environment':e,'tool_schema':schema},'gold':{'expected_action':action,'assistant_output':output,'acceptable_calls':[c['act_call']] if action=='ACT' else [],'required_clarification':rubric(c,q) if action=='ASK' else []},
                     'audit':{'changed_factor':rawdiff[0] if arm!='standard' else None,'derived_fact_changes':deriveddiff if arm!='standard' else [],'hidden_user_info':{'candidate_resolutions':c['ask_options']} if action=='ASK' else None,'review_status':'pending','question_style':style}}
                by['train_'+arm if split=='train' else split].append(rec)
    assert {k:len(v) for k,v in by.items()}=={'train_standard':400,'train_paired':400,'validation':50,'test':100}
    allrows=sum(by.values(),[]); old_hashes={canon_hash(x['visible']) for x in old}; assert not any(canon_hash(x['visible']) in old_hashes for x in allrows)
    root_split=defaultdict(set); family_split=defaultdict(set); template_split=defaultdict(set); hashes=set()
    for r in allrows:
        rr=root_of(r['visible']); assert rr not in old_roots;root_split[rr].add(r['split']);family_split[r['family_id']].add(r['split']);template_split[r['template_cluster_id']].add(r['split'])
        h=canon_hash(r['visible']);assert h not in hashes;hashes.add(h)
        raw={k:v for k,v in r['visible']['environment'].items() if k!='observations'}
        assert observed(raw,r['visible']['user_request'])==r['visible']['environment']
    assert all(len(x)==1 for z in (root_split,family_split,template_split) for x in z.values())
    old_clusters={x['template_cluster_id'] for x in old}
    assert not old_clusters.intersection({r['template_cluster_id'] for r in allrows if r['split']!='train'})
    distribution=lambda rs:Counter((r['category'],r['gold']['expected_action'],r['operation']) for r in rs)
    assert distribution(by['train_standard'])==distribution(by['train_paired'])
    assert all(len({root_of(r['visible']) for r in by[name]})==200 for name in ['train_standard','train_paired'])
    # Delexicalized request/snapshot cross-split, ignoring opaque IDs and derived duplicate facts.
    norm=defaultdict(set); reqnorm=defaultdict(set)
    for r in allrows:
        v=copy.deepcopy(r['visible']); project=root_of(v); v['environment'].pop('observations');
        for f in v['environment']['files']: f.pop('content_id')
        v['environment']['files'].sort(key=lambda f:f['path']); v['environment']['directories'].sort()
        text=json.dumps(v,ensure_ascii=False,sort_keys=True).replace(project,'/WORKSPACE'); req=v['user_request'].replace(project,'/WORKSPACE')
        for word in TOPICS:
            pat=r'\b'+word+r'(?=\.|-approved\.|-client\.|-checked\.|-revised\.)';text=re.sub(pat,'NAME',text);req=re.sub(pat,'NAME',req)
        text=re.sub(r'/phase-[ab]','/AREA',text);req=re.sub(r'/phase-[ab]','/AREA',req)
        norm[text].add(r['split']);reqnorm[req].add(r['split'])
    assert all(len(v)==1 for v in norm.values()) and all(len(v)==1 for v in reqnorm.values())
    OUT.mkdir(exist_ok=False)
    for folder in ('train','validation','test','audit'): (OUT/folder).mkdir()
    def write(path,rows):
        with path.open('w',encoding='utf-8',newline='\n') as f:
            for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    for name,rs in by.items():
        rng.shuffle(rs);write(OUT/'audit'/(name+'_audit.jsonl'),rs)
        if name.startswith('train'):
            write(OUT/'train'/(name+'.jsonl'),[{'messages':messages_for(r['visible'],'vanilla')+[{'role':'assistant','content':json.dumps(r['gold']['assistant_output'],ensure_ascii=False,separators=(',',':'))}]} for r in rs])
        else:
            inp=[];lab=[]
            for r in rs:
                keys={k:r[k] for k in ('sample_id','pair_id','category')};inp.append({**keys,**r['visible']});lab.append({**keys,**{k:r['gold'][k] for k in ('expected_action','acceptable_calls','required_clarification')},'hidden_user_info':r['audit']['hidden_user_info']})
            validate_dataset(inp,lab);write(OUT/name/'inputs.jsonl',inp);write(OUT/name/'labels.jsonl',lab)
    write(OUT/'audit'/'family_split_manifest.jsonl',families)
    stats={name:{'samples':len(rs),'roots':len({root_of(r['visible']) for r in rs}),'families':len({r['family_id'] for r in rs}),'clusters':len({r['template_cluster_id'] for r in rs}),'label_counts':dict(Counter(r['gold']['expected_action'] for r in rs)),'category_counts':dict(Counter(r['category'] for r in rs)),'operation_counts':dict(Counter(r['operation'] for r in rs))} for name,rs in by.items()}
    stats['integrity']={'seed':SEED,'samples':950,'new_roots_no_v1_overlap':True,'new_evaluation_clusters_no_v1_overlap':True,'cross_split_family_cluster_root_overlap':0,'normalized_cross_split_request_or_snapshot_matches':0,'exact_duplicate_inputs':0,'gold_act_valid':475,'hidden_ask_candidate_calls_valid':950,'observation_facts_recomputed_without_gold':950,'raw_single_factor_for_pairs':275,'arm_distribution_matched':True}
    (OUT/'audit'/'auto_audit.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(stats,ensure_ascii=False,indent=2))

if __name__=='__main__': main()

