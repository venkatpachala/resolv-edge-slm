"""Fixtures only: no conversion, model loading, downloads or live model calls."""
import json
from types import SimpleNamespace
import pytest
from resolv_edge.serving import qualify_v3_gguf as g


def test_cpu_subset_is_label_based_and_deterministic():
    cases=[{'case_id':f'v{i}','suite':'validation','expected':{'primary_intent':intent}}
        for i,intent in enumerate(['track','refund','track','unknown'])]
    cases += [{'case_id':'ctx','suite':'context_full'},
        {'case_id':'clean','suite':'security','security_challenge':False},
        {'case_id':'risk','suite':'security','security_challenge':True},{'case_id':'multi','suite':'multi'}]
    assert g.cpu_subset(cases)==['v0','v1','v3','ctx','clean','risk','multi']
    assert g.cpu_subset(cases)==g.cpu_subset(cases)


def test_quantization_sources_are_single_bf16_root(tmp_path,monkeypatch):
    assert {g.model_path(tmp_path,v).suffix for v in g.VARIANTS}=={'.gguf'}
    assert g.model_path(tmp_path,'F')!=g.model_path(tmp_path,'J')
    assert g.VARIANTS=={'F':'BF16','G':'Q8_0','H':'Q6_K','I':'Q5_K_M','J':'Q4_K_M'}


def test_logical_shape_normalizes_only_trailing_singletons():
    assert g.logical_shape([1536,1,1,1])==[1536]
    assert g.logical_shape([1536,256,1,1])==[1536,256]
    assert g.logical_shape([1536,256,2,1])==[1536,256,2]
    assert g.logical_shape([1,256,1,1])==[1,256]
    assert g.logical_shape([1,1,1,1])==[1]


class Stream:
    def __init__(self,events):self.events=events
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def __iter__(self):
        return iter([b': keepalive\n']+[('data: '+json.dumps(e)+'\n').encode() for e in self.events])


def test_stream_joins_content_and_retains_direct_timings(monkeypatch):
    captured=[]
    def open_(request,**kwargs):
        captured.append(json.loads(request.data))
        return Stream([{'content':'{"intent"'},{'content':':"track"}'},
            {'content':'','stop':True,'tokens_evaluated':3,'tokens_predicted':2,'tokens':[5,6],
             'timings':{'prompt_n':3,'prompt_ms':2,'predicted_n':2,'predicted_ms':3}}])
    monkeypatch.setattr(g,'urlopen',open_)
    result=g.stream_completion(1234,[1,2,3])
    assert result['raw_output']=='{"intent":"track"}'
    assert result['input_tokens']==3 and result['output_tokens']==2
    assert result['ttft_seconds'] is not None
    assert captured[0]['prompt']==[1,2,3]
    assert captured[0]['temperature']==0 and captured[0]['repeat_penalty']==1
    assert captured[0]['grammar']=='' and captured[0]['cache_prompt'] is False


def test_no_completion_event_fails_without_fabricating_results(monkeypatch):
    monkeypatch.setattr(g,'urlopen',lambda *a,**k:Stream([{'content':'unfinished'}]))
    with pytest.raises(RuntimeError,match='No completed'):g.stream_completion(1,[1])


def test_empty_eos_has_undefined_first_content_latency(monkeypatch):
    monkeypatch.setattr(g,'urlopen',lambda *a,**k:Stream([{'content':'','stop':True,'tokens_predicted':1}]))
    assert g.stream_completion(1,[1])['ttft_seconds'] is None


def test_stream_token_ids_are_collected_without_final_duplication(monkeypatch):
    monkeypatch.setattr(g,'urlopen',lambda *a,**k:Stream([
        {'content':'a','tokens':[1]},{'content':'b','tokens':[2]},
        {'content':'','stop':True,'tokens':[1,2]}]))
    assert g.stream_completion(1,[3])['completion_token_ids']==[1,2]


def test_performance_missing_timings_stay_undefined():
    result=g.perf_summary([{'input_tokens':3,'output_tokens':0,'inference_error':{'message':'timeout'}}])
    assert result['http_e2e_seconds'] is None
    assert result['generation_tokens_per_second'] is None
    assert result['failed_attempts']==1


def test_performance_throughput_uses_total_time_and_tokens():
    result=g.perf_summary([{'input_tokens':10,'output_tokens':5,'end_to_end_seconds':1.,'ttft_seconds':.2,
        'inference_error':None,'runtime_timings':{'prompt_n':10,'prompt_ms':100,'predicted_n':5,'predicted_ms':500}}])
    assert result['prompt_tokens_per_second']==100.
    assert result['generation_tokens_per_second']==10.


def test_protocol_mutation_stops_before_conversion(tmp_path):
    g.q.write(tmp_path/'protocol.json',{})
    (tmp_path/'protocol.sha256').write_text('bad')
    with pytest.raises(ValueError):g.load_protocol(tmp_path)


def test_profiles_have_no_grammar_or_sampling_hidden_constraints():
    assert g.REQUEST_SETTINGS['top_k']==1
    assert g.REQUEST_SETTINGS['n_predict']==128
    assert g.REQUEST_SETTINGS['stream'] is True
    assert '--fit' in g.SERVER_FLAGS and '--no-warmup' in g.SERVER_FLAGS
