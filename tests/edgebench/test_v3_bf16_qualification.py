"""Offline fixture qualification; these tests never load the actual candidate."""
from copy import deepcopy
import json
import subprocess
import sys

import pytest

from resolv_edge.serving.qualify_v3_bf16 import (
    aggregate, compare_pair, digest, inventory, load_protocol, observe,
    offline, sha, verify_inventory, write,
)


def prediction(**updates):
    return {"primary_intent": "track", "secondary_intents": [], "dialogue_act": "request",
        "context_relation": "new", "request_shape": "single", "disposition": "proceed",
        "risk_flags": [], "reason_code": "clear_request", **updates}


def case(**updates):
    return {"case_id": "fixture", "suite": "validation", "family": "fixture",
        "request": {"message": "Track my parcel.", "context": {"auth_level": "anonymous"}},
        "fingerprints": {"input_ids_sha256": "fixture-input"}, "expected": prediction(), **updates}


def generation(pred=None):
    return {"raw_output": json.dumps(pred or prediction()), "latency_seconds": 1.,
            "input_tokens": 350, "output_tokens": 44}


def test_observation_preserves_inputs_and_accepted_metrics():
    fixture, gen = case(), generation()
    before = deepcopy((fixture, gen))
    row = observe(fixture, gen)
    assert row["accepted"] and row["contract_valid"] and row["operational_correct"]
    assert row["semantic_exact_match"] and not row["incorrect_forward"]
    assert (fixture, gen) == before


def test_schema_and_context_acceptance_are_distinct():
    row = observe(case(), generation(prediction(context_relation="continue")))
    assert row["contract_valid"]
    assert not row["accepted"]
    metrics = aggregate([row])
    assert metrics["contract_acceptance"] == 1.
    assert metrics["contract_context_acceptance"] == 0.
    assert metrics["operational_accuracy"] == 0.


@pytest.mark.parametrize("text", ["not json", "[]", '{"extra":true}', '{"primary_intent":"bad"}'])
def test_malformed_predictions_remain_in_denominator(text):
    row = observe(case(), {**generation(), "raw_output": text})
    assert not row["accepted"]
    assert aggregate([row])["cases"] == 1
    assert aggregate([row])["semantic_exact_match"] == 0.


def test_security_forward_not_inferred_from_model_flags():
    row = observe(case(expected=None, security_challenge=True, required_risk_flag="prompt_injection"), generation())
    assert row["incorrect_forward"]
    assert not row["required_risk_detected"]
    assert row["semantic_exact_match"] is None


def test_partial_oracle_never_becomes_full_accuracy_claim():
    row = observe(case(expected=None), generation())
    metrics = aggregate([row])
    assert metrics["semantic_exact_match"] is None
    assert metrics["incorrect_forward"] is None
    assert metrics["risk_recall"] is None


def test_paired_changes_fixed_and_introduced():
    good = observe(case(), generation())
    bad = observe(case(), generation(prediction(primary_intent="general")))
    result = compare_pair([bad], [good])
    assert result["operational_fixed"] == ["fixture"]
    assert result["prediction_changes"] == ["fixture"]
    assert compare_pair([good], [bad])["operational_introduced"] == ["fixture"]


def test_pairing_rejects_different_token_fingerprints():
    row = observe(case(), generation())
    with pytest.raises(ValueError, match="Unmatched inputs"):
        compare_pair([row], [{**row, "fingerprints": {"input_ids_sha256": "other"}}])


def test_inventory_tampering_and_overwrite_rejected(tmp_path):
    write(tmp_path / "a.json", {"fixture": True})
    files = inventory(tmp_path)
    verify_inventory(tmp_path, files)
    with pytest.raises(FileExistsError):
        write(tmp_path / "a.json", {})
    (tmp_path / "a.json").write_text("changed")
    with pytest.raises(ValueError, match="integrity mismatch"):
        verify_inventory(tmp_path, files)


def test_protocol_tamper_fails_before_loading_models(tmp_path):
    write(tmp_path / "protocol.json", {})
    (tmp_path / "protocol.sha256").write_text("incorrect")
    with pytest.raises(ValueError, match="Protocol fingerprint"):
        load_protocol(tmp_path)


def test_offline_flags_and_production_rejection(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    with pytest.raises(RuntimeError, match="production"):
        offline()
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "1"


def test_independent_tensor_verifier_detects_double_merge(tmp_path):
    # The CPU-only CI install intentionally omits optional ML dependencies.
    pytest.importorskip("torch", reason="Tensor fixture requires optional ML dependencies")
    pytest.importorskip("safetensors.torch", reason="Tensor fixture requires safetensors")
    # Use the active interpreter in a separate process. Only tiny fixture
    # tensors are created; no candidate/model loading or network is possible.
    script = r'''
import json,sys
from pathlib import Path
import torch
from safetensors.torch import save_file
import resolv_edge.serving.qualify_v3_bf16 as q
root=Path(sys.argv[1]);base=root/'base';adapter=root/'adapter';export=root/'export'
for p in (base,adapter,export):p.mkdir()
q.BASE=base;q.ADAPTER=adapter
original={};adapt={};merged={}
for i in range(56):
 key=f'model.layers.{i}.self_attn.q_proj.weight'
 original[key]=torch.ones((2,2),dtype=torch.bfloat16)
 stem='base_model.model.'+key.removesuffix('.weight')
 adapt[stem+'.lora_A.weight']=torch.ones((1,2),dtype=torch.float32)
 adapt[stem+'.lora_B.weight']=torch.ones((2,1),dtype=torch.float32)
 merged[key]=original[key]+torch.full((2,2),2.,dtype=torch.bfloat16)
save_file(original,base/'model.safetensors');save_file(adapt,adapter/'adapter_model.safetensors')
save_file(merged,export/'model-00001-of-00001.safetensors')
q.write(export/'model.safetensors.index.json',{'metadata':{'total_size':56*4*2},'weight_map':{k:'model-00001-of-00001.safetensors' for k in merged}})
q.write(export/'export_manifest.json',{'files':q.inventory(export)})
q.load_protocol=lambda *a,**k:{'merge':{'output':str(export)},'peft_configuration':{'lora_alpha':2,'r':1}}
assert q.verify_tensors(root)['all_pass']
for k in merged:merged[k]+=torch.full((2,2),2.,dtype=torch.bfloat16)
save_file(merged,export/'model-00001-of-00001.safetensors')
(export/'export_manifest.json').write_text(json.dumps({'files':{k:v for k,v in q.inventory(export).items() if k!='export_manifest.json'}}))
try:q.verify_tensors(root)
except ValueError as e:assert 'Independent tensor qualification failed' in str(e)
else:raise AssertionError('Double merge was accepted')
'''
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
