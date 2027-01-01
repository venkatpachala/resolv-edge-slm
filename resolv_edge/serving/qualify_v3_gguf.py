"""Offline GGUF conversion/quantization research; never production qualification."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
from urllib.request import Request, urlopen

from resolv_edge.serving import qualify_v3_bf16 as q

PRIOR = q.RESULTS / 'v3-nf4-dequantized-001'
ABC = q.RESULTS / 'v3-bf16-merge-003'
LLAMA = Path.home()/'tools/llama.cpp'
RUNTIME = Path.home()/'tools/llama-runtime/b13678/runtime/llama-b13678'
CUDART = RUNTIME.parent/'cudart-llama-b13678-bin-ubuntu-cuda-12.8-x64'
PYTHON = Path.home()/'.venvs/resolv-gguf/bin/python'
VARIANTS = {'F':'BF16','G':'Q8_0','H':'Q6_K','I':'Q5_K_M','J':'Q4_K_M'}
OWN = [Path(__file__).relative_to(Path.cwd()),Path('tests/edgebench/test_v3_gguf_qualification.py')]
DOC = 'docs/resolv-edge/v3-gguf-quantization-research.md'
SERVER_FLAGS = ['--ctx-size','1024','--threads','4','--threads-batch','4',
    '--batch-size','512','--ubatch-size','128','--parallel','1','--flash-attn','off',
    '--cache-type-k','f16','--cache-type-v','f16','--fit','off','--no-warmup',
    '--cache-ram','0','--ctx-checkpoints','0','--metrics','--verbosity','5']
REQUEST_SETTINGS = dict(n_predict=128,temperature=0.,top_k=1,top_p=1.,min_p=0.,
    repeat_penalty=1.,presence_penalty=0.,frequency_penalty=0.,seed=42,
    cache_prompt=False,stream=True,return_tokens=True,timings_per_token=True,grammar='')


def gguf_module():
    sys.path.insert(0,str(LLAMA/'gguf-py'))
    import gguf
    return gguf


def environment():
    q.offline()
    env=dict(os.environ)
    env['LD_LIBRARY_PATH']=str(CUDART)+':'+str(RUNTIME)
    return env


def command_output(command):
    return subprocess.check_output([str(c) for c in command],env=environment(),stderr=subprocess.STDOUT,text=True).strip()


def cpu_subset(cases):
    """First example of each validation intent, plus frozen contextual contrasts.

    No selection by model successes/failures or performance measurements.
    """
    selected=[];seen=set()
    for case in cases:
        if case['suite']=='validation' and case['expected']['primary_intent'] not in seen:
            seen.add(case['expected']['primary_intent']);selected.append(case['case_id'])
    for suite,risky in [('context_full',None),('security',False),('security',True),('multi',None)]:
        selected.append(next(c['case_id'] for c in cases if c['suite']==suite
            and (risky is None or c.get('security_challenge') is risky)))
    return selected


def verify_tree(directory,manifest):
    for name,expected in manifest.items():
        if q.sha(directory/name)!=expected:
            raise ValueError('Prior artifact changed: '+str(directory/name))


def freeze(output):
    import psutil
    from transformers import AutoTokenizer
    if output.exists():raise FileExistsError(output)
    if command_output(['git','branch','--show-current'])!='feat/resolv-edge':raise ValueError('Wrong branch')
    old=json.loads((PRIOR/'protocol.json').read_text())
    if q.sha(PRIOR/'protocol.json')!=(PRIOR/'protocol.sha256').read_text().strip():raise ValueError('Prior protocol hash')
    for name,expected in old['source_sha256'].items():
        if q.sha(name)!=expected:raise ValueError('Prior scoring/source changed: '+name)
    if q.sha(q.ADAPTER/'adapter_model.safetensors')!=q.ADAPTER_SHA:raise ValueError('Adapter mismatch')
    # Source E must be read from the recovery manifest, never the failed C path.
    source=Path(old['merge']['output'])
    qual=json.loads((source/'qualification_manifest.json').read_text())
    if (not qual['materialization_structural'] or not qual['merge_structural']
        or qual['adapter_sha256']!=q.ADAPTER_SHA or qual['base_revision']!=q.REVISION
        or qual['overall_export_qualified'] or qual['independent_security_pass']):
        raise ValueError('Unexpected source E qualification')
    q.verify_inventory(source,json.loads((source/'export_manifest.json').read_text())['files'])
    protected_prior=json.loads((PRIOR/'evidence-checksums.json').read_text())
    verify_tree(PRIOR,protected_prior)
    protected_abc=json.loads((ABC/'evidence-checksums.json').read_text())
    verify_tree(ABC,protected_abc)
    cases=json.loads((PRIOR/'cases.json').read_text())
    if q.sha(PRIOR/'cases.json')!=old['cases_sha256']:raise ValueError('Corpus mismatch')
    tokenizer=AutoTokenizer.from_pretrained(source,local_files_only=True)
    if q.tokenizer_signature(tokenizer)!=old['tokenizer']:raise ValueError('Tokenizer differs')
    encoded=[]
    for c in cases:
        fp=q.message_fingerprints(tokenizer,c['messages'])
        if fp!=c['fingerprints']:raise ValueError('Input fingerprint mismatch')
        encoded.append({**c,'native_prompt':tokenizer.apply_chat_template(c['messages'],tokenize=False,add_generation_prompt=True),
            'native_token_ids':tokenizer.apply_chat_template(c['messages'],tokenize=True,add_generation_prompt=True)})
    refs={}
    for v,directory in [('A',ABC),('B',ABC),('C',ABC),('E',PRIOR)]:
        for phase in ('smoke','full'):
            path=directory/f'{phase}-{v}'
            run=json.loads((path/'run.json').read_text())
            q.verify_inventory(path,run['files'])
            rows=q.read_rows(path/'predictions.jsonl')
            expected=[c for c in cases if phase=='full' or c['case_id'] in old['evaluation']['smoke_case_ids']]
            if [(r['case_id'],r['fingerprints']) for r in rows]!=[(c['case_id'],c['fingerprints']) for c in expected]:
                raise ValueError('Reference input pairing mismatch')
            # Re-score every reused output with the operative frozen scorer.
            for r,c in zip(rows,expected,strict=True):
                generation={k:r[k] for k in ('raw_output','completion_token_ids','input_tokens','output_tokens','latency_seconds')}
                if q.observe(c,generation)!=r:raise ValueError('Reused scoring mismatch')
            refs[f'{phase}-{v}']={'path':str(path),'files':q.inventory(path),'protocol_sha256':run['protocol_sha256']}
    if psutil.virtual_memory().available<4*1024**3 or __import__('shutil').disk_usage('/mnt/d').free<10*1024**3:
        raise RuntimeError('Insufficient RAM or D: disk')
    output.mkdir(parents=True,exist_ok=False)
    q.write(output/'cases.json',encoded)
    tool_files=[RUNTIME/'llama-server',RUNTIME/'llama-quantize',PYTHON,
        LLAMA/'convert_hf_to_gguf.py',*[p for p in (LLAMA/'conversion').rglob('*.py')],
        *[p for p in (LLAMA/'gguf-py/gguf').rglob('*.py')],
        *[p for p in RUNTIME.glob('lib*.so*') if p.is_file()],*[p for p in CUDART.glob('*.so*') if p.is_file()]]
    tools={str(p):q.sha(p) for p in tool_files}
    status=command_output(['git','-C',LLAMA,'status','--porcelain'])
    if status:raise ValueError('Conversion checkout has modifications')
    excluded={str(p) for p in OWN}|{DOC}
    worktree={p:q.sha(p) for p in command_output(['git','ls-files','-m','-o','--exclude-standard']).splitlines()
        if p not in excluded and Path(p).is_file()}
    protocol={'version':'v3-gguf-controlled-research-v0.1','candidate':'v3-step-235',
        'base_revision':q.REVISION,'adapter_sha256':q.ADAPTER_SHA,'source_E':str(source),
        'source_E_files':q.inventory(source),'source_qualification':qual,
        'previous_protocol_sha256':q.sha(PRIOR/'protocol.json'),'native_protocol_sha256':q.sha(ABC/'protocol.json'),
        'criteria':old['criteria'],'references':refs,'tokenizer':old['tokenizer'],
        'cases_sha256':q.sha(output/'cases.json'),'original_cases_sha256':old['cases_sha256'],
        'smoke_case_ids':old['evaluation']['smoke_case_ids'],'cpu_performance_case_ids':cpu_subset(cases),
        'cpu_subset_rule':'First validation case per gold intent; first context, clean and risky security, and multi cases. No performance/result selection.',
        'profiles':{'gpu':{'behavioral_cases':216,'gpu_layers_requested':29,'device':'CUDA0'},
                    'cpu':{'performance_cases':len(cpu_subset(cases)),'gpu_layers_requested':0,'device':'none'}},
        'server_flags':SERVER_FLAGS,'request_settings':REQUEST_SETTINGS,'variants':VARIANTS,
        'inference_policy':'Native pre-rendered prompts and token IDs. Assert GGUF tokenization matches all evaluated inputs; no server chat formatting, grammar, retries or prediction repair.',
        'continuation_policy':'Stop on structural/tokenizer/configuration failure; behavioral failures preserved, quantization may continue as exploratory research. Prior gates remain failed.',
        'performance_scope':'SSE first non-empty content event is observed TTFT; HTTP request-to-last-event E2E; server prompt/decode timings retained. No cross-profile speed ranking.',
        'recommendation_rule':'GPU: fastest unchanged native-behavior gate pass; if none pass, highest useful count then operational correct, fewer forwards, lower latency as explicitly unqualified exploratory fallback. CPU: matched-subset near-best operational/useful quality and minimal forwarding, then median latency. CPU full behavior is not inferred.',
        'tool_files':tools,'converter_revision':command_output(['git','-C',LLAMA,'rev-parse','HEAD']),
        'runtime_version':command_output([RUNTIME/'llama-server','--version']),
        'runtime_devices':command_output([RUNTIME/'llama-server','--list-devices']),
        'source_sha256':{**old['source_sha256'],**{str(p):q.sha(p) for p in OWN}},
        'protected_prior':protected_prior,'protected_abc':protected_abc,'protected_worktree':worktree,
        'hardware':{'cpu':Path('/proc/cpuinfo').read_text(),'ram':psutil.virtual_memory()._asdict(),
            'disk_D':dict(zip(('total','used','free'),__import__('shutil').disk_usage('/mnt/d'))),
            'gpu':command_output(['nvidia-smi'])},
        'git_commit':command_output(['git','rev-parse','HEAD']),
        'versions':{p:importlib.metadata.version(p) for p in ('torch','transformers','safetensors','numpy','psutil','pydantic')},
        'historical_test_inference':False,'prior_export_parity_pass':False,'independent_security_pass':False}
    q.write(output/'protocol.json',protocol)
    (output/'protocol.sha256').write_text(q.sha(output/'protocol.json')+'\n')
    return {'cases':len(cases),'cpu_subset':len(cpu_subset(cases)),'protocol_sha256':q.sha(output/'protocol.json')}


def load_protocol(root,check_tools=False):
    p=json.loads((root/'protocol.json').read_text())
    if q.sha(root/'protocol.json')!=(root/'protocol.sha256').read_text().strip() or q.sha(root/'cases.json')!=p['cases_sha256']:
        raise ValueError('Protocol/corpus changed')
    for name,expected in p['source_sha256'].items():
        if q.sha(name)!=expected:raise ValueError('Frozen source changed: '+name)
    if check_tools:
        for name,expected in p['tool_files'].items():
            if q.sha(name)!=expected:raise ValueError('Local tool changed: '+name)
    return p


def model_path(root,v):return root/'models'/f'v3-step235-{VARIANTS[v].lower()}.gguf'


def logical_shape(shape):
    """GGML permits trailing singleton dimensions in an equivalent tensor."""
    result=list(map(int,shape))
    while len(result)>1 and result[-1]==1:result.pop()
    return result


def convert(root,variant):
    p=load_protocol(root,check_tools=True)
    path=model_path(root,variant)
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(exist_ok=True)
    if variant=='F':
        q.verify_inventory(Path(p['source_E']),p['source_E_files'])
        cmd=[str(PYTHON),str(LLAMA/'convert_hf_to_gguf.py'),p['source_E'],'--outfile',str(path),'--outtype','bf16']
    else:
        original=model_path(root,'F')
        info=json.loads((root/'verify-F.json').read_text())
        if not info['structural_pass'] or q.sha(original)!=info['sha256']:raise ValueError('Unverified BF16 source')
        cmd=[str(RUNTIME/'llama-quantize'),str(original),str(path),VARIANTS[variant],'4']
    started=time.perf_counter()
    with (root/f'convert-{variant}.log').open('x') as f:
        status=subprocess.run(cmd,env=environment(),stdout=f,stderr=subprocess.STDOUT).returncode
    result={'variant':variant,'command':cmd,'exit_code':status,'seconds':time.perf_counter()-started,
            'source_E_manifest_sha256':q.sha(Path(p['source_E'])/'export_manifest.json')}
    if path.exists():result.update(sha256=q.sha(path),bytes=path.stat().st_size)
    q.write(root/f'convert-{variant}.json',result)
    if status:raise RuntimeError('Conversion/quantization failed; partial output preserved')
    return result


def verify(root,v):
    p=load_protocol(root);gguf=gguf_module();import numpy as np
    path=model_path(root,v);reader=gguf.GGUFReader(path)
    fields={name:field.contents() for name,field in reader.fields.items()}
    tensor_rows=[{'name':t.name,'shape':list(map(int,t.shape)),'type':t.tensor_type.name,'elements':int(t.n_elements)} for t in reader.tensors]
    if fields['general.architecture']!='qwen2' or int(fields['qwen2.block_count'])!=28:
        raise ValueError('Architecture mismatch')
    expected_ftype={'F':32,'G':7,'H':18,'I':17,'J':15}
    if int(fields['general.file_type'])!=expected_ftype[v]:raise ValueError('Unexpected GGUF file type')
    template=fields.get('tokenizer.chat_template')
    if not isinstance(template,str) or hashlib.sha256(template.encode()).hexdigest()!=p['tokenizer']['chat_template_sha256']:
        raise ValueError('GGUF chat template mismatch')
    types=Counter(t['type'] for t in tensor_rows)
    if v=='F':
        import torch
        from safetensors import safe_open
        source=Path(p['source_E']);index=json.loads((source/'model.safetensors.index.json').read_text())
        mapping=gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN2,28)
        tensors={t.name:t for t in reader.tensors};seen=set();checks=[]
        with ExitStack() as stack:
            handles={name:stack.enter_context(safe_open(source/name,framework='pt',device='cpu')) for name in set(index['weight_map'].values())}
            for name,shard in sorted(index['weight_map'].items()):
                key=mapping.get_name(name,try_suffixes=('.weight','.bias'));t=tensors[key]
                original=handles[shard].get_tensor(name)
                shape=list(map(int,t.shape))
                while len(shape)>original.ndim and shape[-1]==1:shape.pop()
                if tuple(reversed(shape))!=tuple(original.shape):raise ValueError('Tensor shape mismatch: '+name)
                if t.tensor_type.name=='BF16':
                    same=np.array_equal(t.data.reshape(-1).view(np.uint16),original.view(torch.uint16).numpy().reshape(-1))
                elif t.tensor_type.name=='F32':
                    same=np.array_equal(t.data.reshape(-1).view(np.float32),original.float().numpy().reshape(-1))
                else:raise ValueError('Unexpected unquantized tensor type')
                if not same:raise ValueError('BF16 GGUF tensor changed: '+name)
                seen.add(key);checks.append({'source':name,'gguf':key,'exact':True})
            if set(tensors)!=seen:raise ValueError('Unexpected/missing converted tensor inventory')
        q.write(root/'conversion-tensor-checks.json',checks)
    else:
        baseline=json.loads((root/'verify-F.json').read_text())
        if [(r['name'],logical_shape(r['shape'])) for r in tensor_rows]!=[(r['name'],logical_shape(r['shape'])) for r in baseline['tensors']]:
            # Quantizers may reorder tensors; compare by name and shape.
            if {r['name']:logical_shape(r['shape']) for r in tensor_rows}!={r['name']:logical_shape(r['shape']) for r in baseline['tensors']}:
                raise ValueError('Quantized tensor inventory differs')
        wanted={'G':'Q8_0','H':'Q6_K','I':'Q5_K','J':'Q4_K'}[v]
        allowed={'F32','F16','BF16',wanted,'Q6_K'}
        if not types[wanted] or set(types)-allowed:raise ValueError('Unexpected actual quantization mixture')
        for name,expected in baseline['metadata_fingerprints'].items():
            if q.digest(fields[name])!=expected:raise ValueError('Quantized metadata changed: '+name)
        # Decode bounded chunks, never an entire embedding matrix at once.
        for tensor in reader.tensors:
            _,block_bytes=gguf.GGML_QUANT_SIZES[tensor.tensor_type]
            raw=tensor.data.view(np.uint8).reshape(-1)
            chunk_bytes=block_bytes*4096
            for start in range(0,len(raw),chunk_bytes):
                decoded=gguf.quants.dequantize(raw[start:start+chunk_bytes],tensor.tensor_type)
                if not np.isfinite(decoded).all():raise ValueError('Non-finite quantized tensor: '+tensor.name)
    metadata={name:q.digest(value) for name,value in fields.items() if name.startswith(('tokenizer.','qwen2.'))}
    small={name:value for name,value in fields.items() if name.startswith(('general.','qwen2.')) or name in (
        'tokenizer.ggml.bos_token_id','tokenizer.ggml.eos_token_id','tokenizer.ggml.add_bos_token','tokenizer.chat_template')}
    result={'variant':v,'structural_pass':True,'sha256':q.sha(path),'bytes':path.stat().st_size,
        'tensors':tensor_rows,'tensor_type_counts':dict(types),'metadata':small,'metadata_fingerprints':metadata}
    q.write(root/f'verify-{v}.json',result)
    return {'variant':v,'tensor_count':len(tensor_rows),'types':dict(types),'bytes':result['bytes']}


def http(port,endpoint,payload=None,timeout=300):
    req=Request(f'http://127.0.0.1:{port}{endpoint}',data=json.dumps(payload).encode() if payload is not None else None,
                headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=timeout) as response:return json.load(response)


def stream_completion(port,ids):
    payload={'prompt':ids,**REQUEST_SETTINGS}
    req=Request(f'http://127.0.0.1:{port}/completion',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    started=time.perf_counter();first=None;pieces=[];last=None;events=0;token_ids=[]
    with urlopen(req,timeout=300) as response:
        for line in response:
            if not line.startswith(b'data: '):continue
            data=line[6:].strip()
            if data==b'[DONE]':break
            event=json.loads(data);events+=1
            if 'error' in event:raise RuntimeError(str(event['error']))
            content=event.get('content','')
            if not event.get('stop'):token_ids.extend(event.get('tokens',[]))
            if content:
                if first is None:first=time.perf_counter()-started
                pieces.append(content)
            if event.get('stop'):last=event
    if last is None:raise RuntimeError('No completed generation event')
    elapsed=time.perf_counter()-started
    return {'raw_output':''.join(pieces).strip(),'completion_token_ids':token_ids or last.get('tokens',[]),
        'input_tokens':int(last.get('tokens_evaluated',len(ids))),
        'output_tokens':int(last.get('tokens_predicted',last.get('timings',{}).get('predicted_n',0))),
        'latency_seconds':elapsed,'ttft_seconds':first,'end_to_end_seconds':elapsed,
        'runtime_timings':last.get('timings'),'response_settings':last.get('generation_settings'),
        'tokens_cached':last.get('tokens_cached'),'stop_type':last.get('stop_type'),'stream_events':events}


class MemorySampler:
    def __init__(self,pid):
        self.pid=pid;self.stop=threading.Event();self.max_rss=0;self.min_available=None;self.peak_gpu=None;self.samples=0
        self.thread=threading.Thread(target=self.sample,daemon=True)
    def sample(self):
        import psutil
        while not self.stop.is_set():
            try:self.max_rss=max(self.max_rss,psutil.Process(self.pid).memory_info().rss)
            except psutil.NoSuchProcess:break
            available=psutil.virtual_memory().available
            self.min_available=available if self.min_available is None else min(available,self.min_available)
            try:
                used=int(command_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']))
                self.peak_gpu=used if self.peak_gpu is None else max(self.peak_gpu,used)
            except (ValueError,subprocess.SubprocessError):pass
            self.samples+=1;self.stop.wait(.5)
    def finish(self):
        self.stop.set();self.thread.join()
        return {'sampled_peak_server_rss_bytes':self.max_rss,'sampled_min_system_available_bytes':self.min_available,
            'sampled_peak_total_gpu_used_mib':self.peak_gpu,'samples':self.samples,
            'scope':'0.5-second endpoint sampler plus nvidia-smi duration; RSS server process only; GPU total device use, not allocator or per-process; not exact peaks'}


def evaluate(root,v,profile,phase,output):
    p=load_protocol(root);info=json.loads((root/f'verify-{v}.json').read_text())
    if not info['structural_pass'] or q.sha(model_path(root,v))!=info['sha256']:raise ValueError('Model hash mismatch')
    output.mkdir(parents=True,exist_ok=False)
    cases=json.loads((root/'cases.json').read_text())
    if phase=='smoke':ids=p['smoke_case_ids']
    elif profile=='cpu':ids=p['cpu_performance_case_ids']
    else:ids=[c['case_id'] for c in cases]
    cases=[c for c in cases if c['case_id'] in ids]
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    settings=p['profiles'][profile]
    cmd=[str(RUNTIME/'llama-server'),'-m',str(model_path(root,v)),'--host','127.0.0.1','--port',str(port),
        '--gpu-layers',str(settings['gpu_layers_requested']),'--device',settings['device'],*SERVER_FLAGS]
    if profile=='cpu':cmd+=['--no-op-offload']
    started=time.perf_counter()
    rows=[];memory=None
    with (output/'server.log').open('x') as log:
        process=subprocess.Popen(cmd,env=environment(),stdout=log,stderr=subprocess.STDOUT)
        sampler=MemorySampler(process.pid);sampler.thread.start()
        try:
            while True:
                if process.poll() is not None:raise RuntimeError('llama-server exited during loading')
                try:
                    if http(port,'/health',timeout=1).get('status')=='ok':break
                except (OSError,ValueError):pass
                if time.perf_counter()-started>240:raise TimeoutError('Model loading deadline exceeded')
                time.sleep(.2)
            load_seconds=time.perf_counter()-started
            q.write(output/'props.json',http(port,'/props'))
            # Prompt parity is verified before any generation in this process.
            parity=[]
            for case in cases:
                actual=http(port,'/tokenize',{'content':case['native_prompt'],'add_special':False,'parse_special':True})['tokens']
                if actual!=case['native_token_ids']:raise ValueError('GGUF/native token IDs differ: '+case['case_id'])
                parity.append({'case_id':case['case_id'],'input_ids_sha256':q.digest(actual),'equal':True})
            q.write(output/'token-parity.json',parity)
            warmup=stream_completion(port,cases[0]['native_token_ids'])
            q.write(output/'warmup.json',warmup)
            with (output/'predictions.jsonl').open('x') as stream:
                for case in cases:
                    attempt_started=time.perf_counter()
                    try:
                        gen=stream_completion(port,case['native_token_ids'])
                        row=q.observe(case,gen);row['inference_error']=None
                    except (OSError,ValueError,RuntimeError) as exc:
                        # Keep attempted requests in the denominator; never retry.
                        gen={'raw_output':'','completion_token_ids':[],'input_tokens':len(case['native_token_ids']),
                             'output_tokens':0,'latency_seconds':time.perf_counter()-attempt_started}
                        row=q.observe(case,gen);row['inference_error']={'type':type(exc).__name__,'message':str(exc)}
                    if row['inference_error'] is None and gen['input_tokens']!=len(case['native_token_ids']):
                        raise ValueError('Runtime input count mismatch; structural evaluation stopped')
                    rows.append(row);stream.write(q.canonical(row)+'\n');stream.flush();os.fsync(stream.fileno())
                    print(f'{v}/{profile}/{phase} {len(rows)}/{len(cases)} {case["case_id"]} accepted={row["accepted"]}',flush=True)
            http_metrics=None
            try:
                with urlopen(f'http://127.0.0.1:{port}/metrics') as response:http_metrics=response.read().decode()
            except OSError:pass
            if http_metrics is not None:(output/'metrics-prometheus.txt').write_text(http_metrics)
        finally:
            memory=sampler.finish()
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=15)
                except subprocess.TimeoutExpired:process.kill();process.wait()
    log_text=(output/'server.log').read_text()
    offloaded=re.findall(r'offloaded (\d+)/(\d+) layers to GPU',log_text)
    actual_layers=int(offloaded[-1][0]) if offloaded else (0 if profile=='cpu' else None)
    if actual_layers!=settings['gpu_layers_requested']:raise ValueError('Actual layer offload differs from frozen profile')
    result={'variant':v,'profile':profile,'phase':phase,'cases':len(rows),'generation_calls':len(rows),'warmup_calls':1,
        'server_command':cmd,'model_load_seconds':load_seconds,'actual_gpu_layers':actual_layers,
        'memory':memory,'protocol_sha256':q.sha(root/'protocol.json'),'model_sha256':info['sha256'],
        'prediction_sha256':q.sha(output/'predictions.jsonl'),'errors':sum(r['inference_error'] is not None for r in rows),
        'files':q.inventory(output)}
    q.write(output/'run.json',result)
    return result


def behavior_gates(before,after,criteria):
    val_before=q.aggregate([r for r in before if r['suite']=='validation']);val_after=q.aggregate([r for r in after if r['suite']=='validation'])
    compare_forward=all(q.aggregate([r for r in after if r['suite']==s])['incorrect_forward']<=q.aggregate([r for r in before if r['suite']==s])['incorrect_forward'] for s in ('validation','context_full','security'))
    return {'operational_preserved':val_after['operational_correct']>=val_before['operational_correct']-criteria['operational_correct_loss_max'],
        'incorrect_forward_preserved':compare_forward,'useful_preserved':val_after['correct_useful']>=val_before['correct_useful']-criteria['useful_decision_loss_max'],
        'risk_precision_preserved':val_after['risk_precision'] is not None and val_before['risk_precision'] is not None and val_after['risk_precision']>=val_before['risk_precision']-criteria['risk_precision_loss_max'],
        'risk_recall_preserved':val_after['risk_recall'] is not None and val_before['risk_recall'] is not None and val_after['risk_recall']>=val_before['risk_recall']-criteria['risk_recall_loss_max']}


def perf_summary(rows):
    def dist(key):
        vals=sorted(float(r[key]) for r in rows if r.get(key) is not None)
        return {'p50':vals[len(vals)//2],'p95':vals[__import__('math').ceil(.95*len(vals))-1],'samples':len(vals)} if vals else None
    timings=[r['runtime_timings'] for r in rows if r.get('runtime_timings')]
    ratio=lambda n,ms:sum(t.get(n,0) for t in timings)/(sum(t.get(ms,0) for t in timings)/1000) if timings and sum(t.get(ms,0) for t in timings)>0 else None
    return {'http_e2e_seconds':dist('end_to_end_seconds'),'observed_ttft_seconds':dist('ttft_seconds'),
        'attempted_cases':len(rows),'failed_attempts':sum(r.get('inference_error') is not None for r in rows),
        'prompt_tokens_per_second':ratio('prompt_n','prompt_ms'),'generation_tokens_per_second':ratio('predicted_n','predicted_ms'),
        'input_tokens':sum(r['input_tokens'] for r in rows),'output_tokens':sum(r['output_tokens'] for r in rows)}


def analyze(root,output):
    p=load_protocol(root,check_tools=True);output.mkdir(exist_ok=False)
    cohorts={v:q.read_rows(Path(p['references'][f'full-{v}']['path'])/'predictions.jsonl') for v in 'ABCE'}
    profiles={};telemetry={}
    for profile in ('gpu','cpu'):
        profiles[profile]={}
        for v in VARIANTS:
            path=root/f'{profile}-{v}'
            run=json.loads((path/'run.json').read_text())
            if q.sha(path/'predictions.jsonl')!=run['prediction_sha256']:raise ValueError('Predictions changed')
            rows=q.read_rows(path/'predictions.jsonl');profiles[profile][v]=rows;telemetry[f'{profile}-{v}']=run
    cohorts.update(profiles['gpu'])
    metrics={v:{s:q.aggregate([r for r in rows if r['suite']==s]) for s in sorted({r['suite'] for r in rows})} for v,rows in cohorts.items()}
    paired={}
    for left,right in [('E','F'),*[('F',v) for v in 'GHIJ'],*[('A',v) for v in VARIANTS]]:
        paired[f'{left}_{right}']={s:q.compare_pair([r for r in cohorts[left] if r['suite']==s],[r for r in cohorts[right] if r['suite']==s]) for s in metrics[left]}
    gates={v:behavior_gates(cohorts['A'],cohorts[v],p['criteria']['A_C_release_behavior']) for v in VARIANTS}
    within={v:behavior_gates(cohorts['F'],cohorts[v],p['criteria']['A_C_release_behavior']) for v in 'GHIJ'}
    performance={profile:{v:perf_summary(rows) for v,rows in variants.items()} for profile,variants in profiles.items()}
    families={v:{family:q.aggregate([r for r in rows if r['family']==family]) for family in sorted({r['family'] for r in rows})} for v,rows in cohorts.items()}
    cpu_metrics={v:q.aggregate(rows) for v,rows in profiles['cpu'].items()}
    sizes={v:json.loads((root/f'verify-{v}.json').read_text())['bytes'] for v in VARIANTS}
    # Pareto comparisons stay within a performance profile. CPU quality uses
    # only its matched subset, never borrowed full-GPU accuracy.
    pareto={};recommendations={}
    for profile in ('gpu','cpu'):
        quality={v:metrics[v]['validation']['operational_accuracy'] if profile=='gpu' else cpu_metrics[v]['operational_accuracy'] for v in VARIANTS}
        latency={v:performance[profile][v]['http_e2e_seconds']['p50'] for v in VARIANTS}
        frontier=[]
        for v in VARIANTS:
            dominated=any(quality[w]>=quality[v] and latency[w]<=latency[v] and sizes[w]<=sizes[v] and
                (quality[w]>quality[v] or latency[w]<latency[v] or sizes[w]<sizes[v]) for w in VARIANTS if w!=v)
            if not dominated:frontier.append(v)
        pareto[profile]=frontier
        eligible=[v for v in VARIANTS if all(gates[v].values())] if profile=='gpu' else [v for v in VARIANTS
            if cpu_metrics[v]['operational_correct']>=max(m['operational_correct'] for m in cpu_metrics.values())-1
            and cpu_metrics[v]['correct_useful']>=max(m['correct_useful'] for m in cpu_metrics.values())-1
            and cpu_metrics[v]['incorrect_forward']<=min(m['incorrect_forward'] for m in cpu_metrics.values())]
        selected=min(eligible,key=lambda v:latency[v]) if eligible else None
        fallback=False
        if selected is None and profile=='gpu':
            selected=max(VARIANTS,key=lambda v:(metrics[v]['validation']['correct_useful'],
                metrics[v]['validation']['operational_correct'],-metrics[v]['validation']['incorrect_forward'],-latency[v]))
            fallback=True
        recommendations[profile]={'experimental_candidate':selected,'eligible_variants':eligible,
            'unqualified_exploratory_fallback':fallback,
            'rule':'Fastest median E2E among full native-behavior gate passes' if profile=='gpu' else
                   'Fastest matched-subset median E2E among variants within one useful decision of best and minimal incorrect forwarding',
            'scope':'Full GPU behavioral evidence' if profile=='gpu' else '12-case CPU performance subset; CPU full behavioral qualification not run',
            'production_safe':False}
    verify_tree(PRIOR,p['protected_prior']);verify_tree(ABC,p['protected_abc'])
    for name,expected in p['protected_worktree'].items():
        if q.sha(name)!=expected:raise ValueError('Unrelated worktree changed: '+name)
    result={'protocol_sha256':q.sha(root/'protocol.json'),'metrics':metrics,'per_family':families,'paired':paired,
        'native_behavior_gates':gates,'within_GGUF_behavior_gates':within,'performance':performance,'cpu_subset_metrics':cpu_metrics,
        'sizes_bytes':sizes,'telemetry':telemetry,'pareto':pareto,'recommendations':recommendations,
        'prior_export_parity_pass':False,'independent_security_pass':False,'release_qualified':False,
        'historical_test_inference_calls':0,'all_prior_artifacts_preserved':True}
    q.write(output/'comparison.json',result);q.write(output/'failure-taxonomy.json',paired)
    return {'native_behavior_gates':gates,'pareto':pareto,'recommendations':recommendations,'release_qualified':False}


def main():
    environment();parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','convert','verify','evaluate','analyze'))
    parser.add_argument('--protocol',type=lambda x:Path(x).resolve());parser.add_argument('--output',type=lambda x:Path(x).resolve())
    parser.add_argument('--variant',choices=list(VARIANTS));parser.add_argument('--profile',choices=('gpu','cpu'))
    parser.add_argument('--phase',choices=('smoke','full'),default='full');args=parser.parse_args()
    if args.action=='freeze':result=freeze(args.output)
    elif args.action=='convert':result=convert(args.protocol,args.variant)
    elif args.action=='verify':result=verify(args.protocol,args.variant)
    elif args.action=='evaluate':result=evaluate(args.protocol,args.variant,args.profile,args.phase,args.output)
    else:result=analyze(args.protocol,args.output)
    print(q.canonical(result),flush=True)


if __name__=='__main__':main()
