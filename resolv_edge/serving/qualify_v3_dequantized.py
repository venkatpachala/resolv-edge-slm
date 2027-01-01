"""Offline NF4 materialization and D/E recovery; never edits A/B/C evidence."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time

from resolv_edge.serving import qualify_v3_bf16 as q

PREVIOUS = q.RESULTS / 'v3-bf16-merge-003'
SOURCES = [Path(__file__), Path('tests/edgebench/test_v3_dequantized_qualification.py')]
QUANTIZATION = dict(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                    bnb_4bit_compute_dtype='bfloat16', bnb_4bit_use_double_quant=True)


def configure_torch():
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.cuda.reset_peak_memory_stats()


def verify_old():
    old = q.load_protocol(PREVIOUS, verify_large=True)
    evidence = json.loads((PREVIOUS/'evidence-checksums.json').read_text())
    for name, expected in evidence.items():
        # Heavy weights are already bound by their original manifest; all files
        # are verified at freeze, not rehashed for every generated case.
        if q.sha(PREVIOUS/name) != expected:
            raise ValueError('Previous evidence changed: '+name)
    return old


def freeze(directory):
    q.offline()
    if directory.exists():
        raise FileExistsError(directory)
    if subprocess.check_output(['git','branch','--show-current'],text=True).strip() != 'feat/resolv-edge':
        raise ValueError('Wrong research branch')
    import psutil
    import shutil
    import torch
    old = verify_old()
    if q.sha(q.ADAPTER/'adapter_model.safetensors') != q.ADAPTER_SHA:
        raise ValueError('Adapter changed')
    if psutil.virtual_memory().available < 4*1024**3 or shutil.disk_usage('/mnt/d').free < 12*1024**3:
        raise RuntimeError('Insufficient preflight RAM or D: disk')
    if torch.cuda.mem_get_info()[0] < 4.5*1024**3:
        raise RuntimeError('Insufficient free GPU memory')
    versions = {k:importlib.metadata.version(k) for k in old['versions']}
    if versions != old['versions']:
        raise ValueError('Package versions differ from reusable A/B/C provenance')
    directory.mkdir(parents=True,exist_ok=False)
    (directory/'cases.json').write_bytes((PREVIOUS/'cases.json').read_bytes())
    references = {}
    cases = json.loads((directory/'cases.json').read_text())
    if q.sha(directory/'cases.json') != old['cases_sha256']:
        raise ValueError('Corpus changed')
    for phase in ('smoke','full'):
        for variant in 'ABC':
            run_dir=PREVIOUS/f'{phase}-{variant}'
            run=json.loads((run_dir/'run.json').read_text())
            q.verify_inventory(run_dir,run['files'])
            if run['protocol_sha256'] != q.sha(PREVIOUS/'protocol.json'):
                raise ValueError('Reference protocol mismatch')
            rows=q.read_rows(run_dir/'predictions.jsonl')
            expected=[c for c in cases if phase=='full' or c['case_id'] in old['evaluation']['smoke_case_ids']]
            if [(r['case_id'],r['fingerprints']) for r in rows] != [(c['case_id'],c['fingerprints']) for c in expected]:
                raise ValueError('Unmatched reusable reference')
            for row,case in zip(rows,expected,strict=True):
                generation={k:row[k] for k in ('raw_output','completion_token_ids','input_tokens','output_tokens','latency_seconds')}
                if q.observe(case,generation) != row:
                    raise ValueError('Reference scoring differs')
            references[f'{phase}-{variant}']={'path':str(run_dir),'files':q.inventory(run_dir)}
    # Snapshot original worktree contents, excluding ignored weights/caches.
    paths=subprocess.check_output(['git','ls-files','-m','-o','--exclude-standard'],text=True).splitlines()
    preserved={p:q.sha(p) for p in paths if Path(p).is_file() and Path(p) not in SOURCES}
    import bitsandbytes.functional as F
    from transformers.integrations.bitsandbytes import dequantize_and_replace
    numeric_sources={name:inspect.getsource(fn) for name,fn in [('bnb_dequantize_4bit',F.dequantize_4bit),('bnb_dequantize_blockwise',F.dequantize_blockwise),('transformers_dequantize_and_replace',dequantize_and_replace)]}
    q.write(directory/'numerical-audit.json',numeric_sources)
    protocol=deepcopy(old)
    protocol.update(version='v3-nf4-dequantized-recovery-v0.1',
        previous_protocol_sha256=q.sha(PREVIOUS/'protocol.json'), previous_directory=str(PREVIOUS),
        references=references, preserved_worktree=preserved,
        source_sha256={**old['source_sha256'],**{str(p):q.sha(p) for p in SOURCES}},
        quantization=QUANTIZATION,numerical_source_sha256={name:hashlib.sha256(text.encode()).hexdigest() for name,text in numeric_sources.items()},
        materialized_base=str(directory/'nf4-materialized-bf16'),
        packed_reference=str(directory/'packed-nf4-reference'),
        merge={**old['merge'],'output':str(directory/'resolv-edge-v3-step235-nf4-dequantized-merged-bf16'),
            'method':'NF4_double_quantized_base_materialized_BF16_then_single_CPU_LoRA_merge'},
        recovery_interpretation={
            'A_D':'Native-to-materialized: unchanged A_C_release_behavior criteria; numerical and prediction agreement separately reported.',
            'D_E':'Materialized-to-merged: unchanged B_C criteria, including numerical tolerances.',
            'A_E':'Native-to-standalone: unchanged A_C_release_behavior plus D_E parity and structural gates.',
            'smoke_policy':'Stop for structural failure. Behavioral smoke failure is retained; continue unchanged full evaluation to quantify it.',
            'expected_quantized_linears':196,'expected_lora_targets':56,
            'numeric_audit':'Independent CPU NF4 codebook/nibble unpacking and nested 8-bit scale reconstruction; exact BF16 casting checks. Native fused execution may differ.',
            'security':'Existing independent qualification remains failed; export agreement does not qualify security.'})
    protocol['evaluation'].update(D='NF4 materialized BF16 base plus original unmerged adapter',
        E='standalone BF16 merge of the same materialized base',reuse_historical_generations=True)
    protocol['hardware']['recovery_preflight']={'ram_available':psutil.virtual_memory().available,
        'disk_free':shutil.disk_usage('/mnt/d').free,'cuda_free':torch.cuda.mem_get_info()[0]}
    q.write(directory/'protocol.json',protocol)
    (directory/'protocol.sha256').write_text(q.sha(directory/'protocol.json')+'\n')
    return {'protocol_sha256':q.sha(directory/'protocol.json'),'cases':len(cases),'criteria_sha256':q.digest(protocol['criteria'])}


def load_protocol(directory):
    return q.load_protocol(directory)


def manual_nf4(state, shape, blocksize, nested_blocksize):
    """Independent CPU reconstruction, without BitsAndBytes dequantization calls."""
    import torch
    packed=state['packed'].flatten().to(torch.int64)
    indices=torch.stack((packed >> 4, packed & 15),dim=1).flatten()
    n=1
    for value in shape:n*=value
    scales=(state['nested_code'][state['absmax'].long().flatten()] *
            state['nested_absmax'].repeat_interleave(nested_blocksize)[:state['absmax'].numel()])
    scales=scales+state['offset']
    weights=state['code'][indices[:n]] * scales.repeat_interleave(blocksize)[:n]
    return weights.reshape(shape).to(torch.bfloat16)


def materialize(directory):
    protocol=load_protocol(directory)
    import torch
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    from safetensors.torch import save_file
    configure_torch()
    target=Path(protocol['materialized_base']);target.mkdir(exist_ok=False)
    reference=Path(protocol['packed_reference']);reference.mkdir(exist_ok=False)
    start=time.perf_counter()
    model=AutoModelForCausalLM.from_pretrained(q.BASE,local_files_only=True,dtype=torch.bfloat16,
        device_map={'':0},low_cpu_mem_usage=True,attn_implementation='sdpa',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.bfloat16,bnb_4bit_use_double_quant=True))
    layers={name:module for name,module in model.named_modules() if isinstance(module,bnb.nn.Linear4bit)}
    expected={f'model.layers.{i}.{part}' for i in range(28) for part in
        ('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj')}
    if set(layers)!=expected:
        raise ValueError('Unexpected NF4 layer inventory')
    states=[]
    for i,(name,module) in enumerate(sorted(layers.items())):
        state=module.weight.quant_state
        if state.quant_type!='nf4' or not state.nested or state.dtype!=torch.bfloat16 or module.compute_dtype!=torch.bfloat16:
            raise ValueError('Unexpected NF4/double-quant dtype state')
        if str(module.weight.device)!='cuda:0':raise ValueError('NF4 placement mismatch')
        tensors={k:v.detach().cpu().contiguous() for k,v in dict(packed=module.weight.data,absmax=state.absmax,
            code=state.code,offset=state.offset,nested_absmax=state.state2.absmax,nested_code=state.state2.code).items()}
        path=reference/f'layer-{i:03d}.safetensors';save_file(tensors,path)
        states.append({'name':name,'file':path.name,'shape':list(state.shape),'blocksize':state.blocksize,
                       'nested_blocksize':state.state2.blocksize,'sha256':q.sha(path)})
    q.write(reference/'states.json',states)
    print('Captured all 196 nested NF4 states',flush=True)
    dequantized=model.dequantize()
    if dequantized is not None:model=dequantized
    del dequantized,layers
    if any(isinstance(m,bnb.nn.Linear4bit) for m in model.modules()):raise ValueError('Packed modules remain')
    if getattr(model.config,'quantization_config',None):raise ValueError('Quantization metadata remains')
    devices=sorted({str(p.device) for p in model.parameters()})
    if devices!=['cuda:0']:raise ValueError('Dequantization placement mismatch')
    # Move this single model to CPU; no second complete model is allocated.
    model=model.to('cpu');torch.cuda.empty_cache()
    for name,param in model.named_parameters():
        if param.dtype!=torch.bfloat16 or not torch.isfinite(param).all():raise ValueError('Invalid materialized parameter: '+name)
    if any('lora_' in name for name,_ in model.named_parameters()):raise ValueError('Unexpected adapter before materialization')
    model.save_pretrained(target,safe_serialization=True,max_shard_size='4GB')
    tokenizer=AutoTokenizer.from_pretrained(q.ADAPTER,local_files_only=True);tokenizer.save_pretrained(target)
    if q.tokenizer_signature(tokenizer)!=protocol['tokenizer']:raise ValueError('Tokenizer changed')
    manifest={'method':'Transformers model.dequantize with BitsAndBytes nested state',
        'protocol_sha256':q.sha(directory/'protocol.json'),'files':q.inventory(target),
        'quantized_layers':len(states),'elapsed_seconds':time.perf_counter()-start,
        'dequantization_devices':devices,'saved_parameter_devices':sorted({str(p.device) for p in model.parameters()}),
        'memory':q.memory(),'packed_reference':q.inventory(reference)}
    q.write(target/'materialization_manifest.json',manifest)
    q.write(directory/'materialization-report.json',manifest)
    return manifest


def verify_materialization(directory):
    protocol=load_protocol(directory)
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    target=Path(protocol['materialized_base']);reference=Path(protocol['packed_reference'])
    manifest=json.loads((directory/'materialization-report.json').read_text())
    q.verify_inventory(target,manifest['files']);q.verify_inventory(reference,manifest['packed_reference'])
    states=json.loads((reference/'states.json').read_text());by_key={s['name']+'.weight':s for s in states}
    rows=[]
    with safe_open(q.BASE/'model.safetensors',framework='pt',device='cpu') as original, safe_open(target/'model.safetensors',framework='pt',device='cpu') as materialized:
        if set(original.keys())!=set(materialized.keys()):raise ValueError('Materialized tensor inventory changed')
        for key in sorted(original.keys()):
            actual=materialized.get_tensor(key)
            if key in by_key:
                state=by_key[key]
                if q.sha(reference/state['file'])!=state['sha256']:raise ValueError('NF4 state hash mismatch')
                expected=manual_nf4(load_file(reference/state['file']),state['shape'],state['blocksize'],state['nested_blocksize'])
            else:expected=original.get_tensor(key)
            same=actual.dtype==torch.bfloat16 and actual.shape==expected.shape and torch.equal(expected,actual)
            finite=bool(torch.isfinite(actual).all())
            rows.append({'tensor':key,'quantized_linear':key in by_key,'exact_expected':same,'finite':finite})
            if not same or not finite:
                q.write(directory/'materialization-failure.json',rows)
                raise ValueError('Independent materialization mismatch: '+key)
            del actual,expected
    if len(by_key)!=196 or sum(r['quantized_linear'] for r in rows)!=196 or len(rows)!=338:
        raise ValueError('Incomplete materialization inventory')
    result={'all_pass':True,'tensors':len(rows),'quantized_linears':len(by_key),'unchanged_tensors':len(rows)-len(by_key),
            'rows':rows,'memory':q.memory()}
    q.write(directory/'materialization-verification.json',result)
    return result


def merge(directory):
    protocol=load_protocol(directory)
    if not json.loads((directory/'materialization-verification.json').read_text())['all_pass']:
        raise ValueError('Cannot merge structurally invalid base')
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    torch.set_num_threads(2)
    target=Path(protocol['merge']['output']);target.mkdir(exist_ok=False)
    start=time.perf_counter()
    base=AutoModelForCausalLM.from_pretrained(protocol['materialized_base'],local_files_only=True,
        dtype=torch.bfloat16,device_map={'':'cpu'},low_cpu_mem_usage=True,attn_implementation='sdpa')
    model=PeftModel.from_pretrained(base,q.ADAPTER,local_files_only=True,is_trainable=False,device_map={'':'cpu'})
    if sorted({str(p.device) for p in model.parameters()})!=['cpu'] or list(model.peft_config)!=['default']:
        raise ValueError('Merge adapter/device mismatch')
    adapter_dtypes=sorted({str(p.dtype) for name,p in model.named_parameters() if 'lora_' in name})
    with torch.no_grad():merged=model.merge_and_unload(safe_merge=True)
    for name,param in merged.named_parameters():
        if param.dtype!=torch.bfloat16 or not torch.isfinite(param).all() or 'lora_' in name:
            raise ValueError('Invalid merged parameter: '+name)
    merged.save_pretrained(target,safe_serialization=True,max_shard_size='2GB')
    AutoTokenizer.from_pretrained(q.ADAPTER,local_files_only=True).save_pretrained(target)
    result={'files':q.inventory(target),'adapter_dtypes':adapter_dtypes,'actual_devices':['cpu'],
            'elapsed_seconds':time.perf_counter()-start,'memory':q.memory(),'protocol_sha256':q.sha(directory/'protocol.json')}
    q.write(target/'export_manifest.json',result);q.write(directory/'merge-report.json',result)
    return result


def verify_merge(directory):
    protocol=load_protocol(directory)
    # Reuse the independently authored single-application tensor formula, with
    # the materialized base rather than original BF16 as its reference. This is
    # confined to this CLI process; the historical verifier file stays unchanged.
    q.BASE=Path(protocol['materialized_base'])
    return q.verify_tensors(directory)


def build_model(variant,protocol):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    configure_torch()
    start=time.perf_counter()
    path=Path(protocol['materialized_base'] if variant=='D' else protocol['merge']['output'])
    filename='materialization_manifest.json' if variant=='D' else 'export_manifest.json'
    q.verify_inventory(path,json.loads((path/filename).read_text())['files'])
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
        device_map={'':0},low_cpu_mem_usage=True,attn_implementation='sdpa')
    if variant=='D':
        from peft import PeftModel
        model=PeftModel.from_pretrained(model,q.ADAPTER,local_files_only=True,is_trainable=False,device_map={'':0})
    else:
        if getattr(model,'peft_config',None) or getattr(model.config,'quantization_config',None) or any('lora_' in n for n,_ in model.named_parameters()):
            raise ValueError('Standalone model has adapter or quantization state')
        if any(n in sys.modules for n in ('peft','bitsandbytes')):
            raise ValueError('Standalone load unexpectedly imported optional quantization/adapter runtime')
    if sorted({str(p.device) for p in model.parameters()})!=['cuda:0']:
        raise ValueError('Evaluation device mismatch')
    if model.config.model_type!='qwen2' or model.config.vocab_size!=151936:
        raise ValueError('Architecture mismatch')
    if model.get_input_embeddings().weight.data_ptr()!=model.get_output_embeddings().weight.data_ptr():
        raise ValueError('Tied vocabulary changed')
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
    if q.tokenizer_signature(tokenizer)!=protocol['tokenizer']:raise ValueError('Tokenizer mismatch')
    model.eval();torch.cuda.synchronize()
    return model,tokenizer,time.perf_counter()-start


def evaluate(directory,variant,phase,output):
    protocol=load_protocol(directory)
    output.mkdir(exist_ok=False)
    cases=json.loads((directory/'cases.json').read_text())
    if phase=='smoke':cases=[c for c in cases if c['case_id'] in protocol['evaluation']['smoke_case_ids']]
    model,tokenizer,seconds=build_model(variant,protocol)
    load_memory=q.memory()
    import torch
    import numpy as np
    q.predict(model,tokenizer,cases[0]['messages'])
    torch.cuda.reset_peak_memory_stats()
    rows=[]
    with (output/'predictions.jsonl').open('x') as stream:
        for case in cases:
            if q.message_fingerprints(tokenizer,case['messages'])!=case['fingerprints']:
                raise ValueError('Frozen input encoding changed')
            row=q.observe(case,q.predict(model,tokenizer,case['messages']));rows.append(row)
            stream.write(q.canonical(row)+'\n');stream.flush();__import__('os').fsync(stream.fileno())
            print(f'{variant}/{phase} {len(rows)}/{len(cases)} {case["case_id"]} accepted={row["accepted"]}',flush=True)
    if phase=='smoke':
        for case in cases:
            if case['case_id'] not in protocol['evaluation']['logits']['cases']:continue
            prompt=tokenizer.apply_chat_template(case['messages'],tokenize=True,add_generation_prompt=True)
            ids=prompt+tokenizer.encode(q.canonical(case['expected']),add_special_tokens=False)
            with torch.inference_mode():
                logits=model(input_ids=torch.tensor([ids],device=model.device),logits_to_keep=8,use_cache=False).logits.float().cpu().numpy()
            if not np.isfinite(logits).all():raise ValueError('Nonfinite logit probe')
            np.savez_compressed(output/f'{case["case_id"]}-logits.npz',logits=logits,input_ids=np.asarray(ids,dtype=np.int64))
    result={'variant':variant,'phase':phase,'cases':len(rows),'model_load_seconds':seconds,'load_memory':load_memory,
        'generation_memory':q.memory(),'warmup_calls':1,'generation_calls':len(rows),'fixed_logit_calls':3 if phase=='smoke' else 0,
        'protocol_sha256':q.sha(directory/'protocol.json'),'prediction_sha256':q.sha(output/'predictions.jsonl'),
        'standalone_without_peft_files':variant=='E','optional_runtime_imported':{m:m in sys.modules for m in ('peft','bitsandbytes')},'files':q.inventory(output)}
    q.write(output/'run.json',result)
    return result


def logits_pair(left,right,case_ids):
    import numpy as np
    rows=[]
    for case_id in case_ids:
        a=np.load(left/f'{case_id}-logits.npz');b=np.load(right/f'{case_id}-logits.npz')
        if not np.array_equal(a['input_ids'],b['input_ids']):raise ValueError('Logit input differs')
        x,y=a['logits'].astype(np.float64),b['logits'].astype(np.float64)
        diff=np.abs(x-y)
        logsoft=lambda z:z-(np.log(np.exp(z-z.max(-1,keepdims=True)).sum(-1,keepdims=True))+z.max(-1,keepdims=True))
        lx,ly=logsoft(x),logsoft(y)
        rows.append({'case_id':case_id,'max_abs':float(diff.max()),'mean_abs':float(diff.mean()),
            'top1_agreement':float((x.argmax(-1)==y.argmax(-1)).mean()),'kl_mean':float((np.exp(lx)*(lx-ly)).sum(-1).mean())})
    return rows


def behavior_gates(a,b,criteria):
    gates={'operational_preserved':b['validation']['operational_correct']>=a['validation']['operational_correct']-criteria['operational_correct_loss_max'],
        'incorrect_forward_preserved':all(b[s]['incorrect_forward']<=a[s]['incorrect_forward'] for s in a if a[s]['incorrect_forward'] is not None),
        'useful_preserved':b['validation']['correct_useful']>=a['validation']['correct_useful']-criteria['useful_decision_loss_max']}
    for metric in ('risk_precision','risk_recall'):
        x,y=a['validation'][metric],b['validation'][metric]
        gates[metric+'_preserved']=y>=x-criteria[metric+'_loss_max'] if x is not None and y is not None else None
    return gates


def compare(directory,output,phase):
    protocol=load_protocol(directory);output.mkdir(exist_ok=False)
    variants='ADE' if phase=='smoke' else 'ABCDE'
    paths={v:PREVIOUS/f'{phase}-{v}' if v in 'ABC' else directory/f'{phase}-{v}' for v in variants}
    cohorts={v:q.read_rows(paths[v]/'predictions.jsonl') for v in variants}
    expected=json.loads((directory/'cases.json').read_text())
    if phase=='smoke':expected=[c for c in expected if c['case_id'] in protocol['evaluation']['smoke_case_ids']]
    for v,rows in cohorts.items():
        if [(r['case_id'],r['fingerprints']) for r in rows]!=[(c['case_id'],c['fingerprints']) for c in expected]:
            raise ValueError('Incomplete or mismatched comparison inventory')
    metrics={v:{s:q.aggregate([r for r in rows if r['suite']==s]) for s in sorted({r['suite'] for r in rows})} for v,rows in cohorts.items()}
    paired={f'{a}_{b}':{s:q.compare_pair([r for r in cohorts[a] if r['suite']==s],[r for r in cohorts[b] if r['suite']==s]) for s in metrics[a]}
        for a,b in [('A','D'),('D','E'),('A','E')]}
    logits={f'{a}_{b}':logits_pair(PREVIOUS/f'smoke-{a}' if a in 'ABC' else directory/f'smoke-{a}',directory/f'smoke-{b}',protocol['evaluation']['logits']['cases']) for a,b in [('A','D'),('D','E'),('A','E')]}
    gates={}
    if phase=='full':
        limits=protocol['criteria']['B_C'];d,e=metrics['D']['validation'],metrics['E']['validation']
        gates={
            'D_E_validation_agreement':paired['D_E']['validation']['semantic_agreement']>=limits['validation_semantic_agreement_min'],
            'D_E_development_agreement':all(p['semantic_agreement']>=limits['development_semantic_agreement_min'] for s,p in paired['D_E'].items() if s!='validation'),
            'D_E_operational_introductions':len(paired['D_E']['validation']['operational_introduced'])<=limits['introduced_operational_failures_max'],
            'D_E_forward_preserved':all(metrics['E'][s]['incorrect_forward']<=metrics['D'][s]['incorrect_forward'] for s in metrics['D'] if metrics['D'][s]['incorrect_forward'] is not None),
            'D_E_useful_preserved':e['correct_useful']>=d['correct_useful']-limits['useful_decision_loss_max'],
            'D_E_logits':all(r['max_abs']<=limits['logit_max_abs_max'] and r['mean_abs']<=limits['logit_mean_abs_max'] and r['top1_agreement']>=limits['logit_top1_agreement_min'] and r['kl_mean']<=limits['logit_kl_mean_max'] for r in logits['D_E'])}
    release=protocol['criteria']['A_C_release_behavior']
    ad=behavior_gates(metrics['A'],metrics['D'],release);ae=behavior_gates(metrics['A'],metrics['E'],release)
    result={'phase':phase,'protocol_sha256':q.sha(directory/'protocol.json'),'metrics':metrics,'paired':paired,'logits':logits,
        'materialization_structural':json.loads((directory/'materialization-verification.json').read_text())['all_pass'],
        'merge_structural':json.loads((directory/'tensor-verification.json').read_text())['all_pass'],
        'A_D_behavior_gates':ad,'A_E_behavior_gates':ae,'D_E_parity_gates':gates,
        'A_D_behavior_pass':all(v is True for v in ad.values()),'A_E_behavior_pass':all(v is True for v in ae.values()),
        'D_E_parity_pass':all(v is True for v in gates.values()) if phase=='full' else None,
        'security_qualified':False,'historical_test_inference_calls':0,
        'telemetry':{v:json.loads((paths[v]/'run.json').read_text()) for v in variants}}
    result['overall_export_qualified']=phase=='full' and result['materialization_structural'] and result['merge_structural'] and result['A_E_behavior_pass'] and result['D_E_parity_pass']
    q.write(output/'comparison.json',result);q.write(output/'checksums.json',q.inventory(output))
    return result


def main():
    q.offline()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['freeze','materialize','verify-materialization','merge','verify-merge','evaluate','compare'])
    p.add_argument('--protocol',type=lambda s:Path(s).resolve(),required=True)
    p.add_argument('--variant',choices=['D','E']);p.add_argument('--phase',choices=['smoke','full']);p.add_argument('--output',type=lambda s:Path(s).resolve())
    a=p.parse_args()
    if a.action=='freeze':r=freeze(a.protocol)
    elif a.action=='materialize':r=materialize(a.protocol)
    elif a.action=='verify-materialization':r=verify_materialization(a.protocol)
    elif a.action=='merge':r=merge(a.protocol)
    elif a.action=='verify-merge':r=verify_merge(a.protocol)
    elif a.action=='evaluate':r=evaluate(a.protocol,a.variant,a.phase,a.output)
    else:r=compare(a.protocol,a.output,a.phase)
    print(q.canonical({k:v for k,v in r.items() if k not in ['files','packed_reference','rows','metrics','paired','telemetry']}),flush=True)


if __name__=='__main__':main()
