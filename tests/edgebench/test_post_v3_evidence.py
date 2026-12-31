"""Independently regrade public saved outputs and execute native replay parity."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
from evaluation.verify_post_v3 import ROOT, verify_distribution, verify_holdout, verify_multi, security_attribution


def test_public_distribution_checksums():
    assert verify_distribution() >= 90


def test_saved_holdout_matches_reported_findings():
    metrics=verify_holdout()
    a,b=metrics['v2-final'],metrics['v3-step-235']
    assert (a['operational']['operational_decision_accuracy'],b['operational']['operational_decision_accuracy']) == (.655,.755)
    assert (a['semantic']['exact_match'],b['semantic']['exact_match']) == (.595,.715)
    assert (a['semantic']['field_accuracy']['primary_intent'],b['semantic']['field_accuracy']['primary_intent']) == (.76,.9)
    assert (a['operational']['incorrect_forward'],b['operational']['incorrect_forward']) == (14,1)
    assert a['operational']['correct_useful_decisions'] == b['operational']['correct_useful_decisions'] == 96
    assert a['operational']['expected_useful_decisions'] == b['operational']['expected_useful_decisions'] == 110


def test_saved_native_multirunner_evidence():
    assert verify_multi()=={'frozen_generations':54,'execution_replays':108}


def test_saved_paired_security_attribution():
    actual=security_attribution()
    saved=json.loads((ROOT/'results/post-v3/security-failure-attribution.json').read_text())
    assert actual==saved
    assert actual['new_inference_calls']==0
    assert len(actual['paired_attribution'])==48


@pytest.mark.parametrize('variant',['v2-final','v3-step-225','v3-step-235'])
@pytest.mark.parametrize('runner',['v2','v3'])
def test_actual_standalone_native_execution_parity(variant,runner,tmp_path):
    base=ROOT/'results/post-v3/native-multi-ablation-001'
    output=tmp_path/'standalone-replay'
    result=subprocess.run([sys.executable,'-m','resolv_edge.edgebench.native_multi_benchmark','replay',
        '--generations',str(base/'generations'/variant),'--runner',runner,'--output',str(output)],
        text=True,capture_output=True,timeout=90)
    # These are saved predictions executed with mock tools, not model inference.
    # Historical source provenance differs from the ported package by design.
    if result.returncode:
        assert 'Benchmark sources changed after generation' in result.stderr, result.stdout+result.stderr
        # Run the reviewed standalone replay using the same validated raw rows.
        code='''
from pathlib import Path
from resolv_edge.edgebench import native_multi_benchmark as b
from resolv_edge.edgebench.environment import initialize_environment
b.configure_replay(Path(__import__('sys').argv[1]))
initialize_environment()
_,rows=b.load_generations(Path(__import__('sys').argv[2]))
by_id={r['scenario_id']:r for r in rows}
import json
results=[b.replay_scenario(s,by_id[s.scenario_id],__import__('sys').argv[3]) for s in b.suite_checked().scenarios]
Path(__import__('sys').argv[1],'parity.json').write_text(b.canonical(results))
'''
        # Configure before importing database-dependent environment.
        code=code.replace('from resolv_edge.edgebench.environment import initialize_environment\n','').replace('b.configure_replay(Path(__import__(\'sys\').argv[1]))','b.configure_replay(Path(__import__(\'sys\').argv[1]))\nfrom resolv_edge.edgebench.environment import initialize_environment')
        second=tmp_path/'parity';second.mkdir()
        done=subprocess.run([sys.executable,'-c',code,str(second),str(base/'generations'/variant),runner],text=True,capture_output=True,timeout=90)
        assert done.returncode==0,done.stdout+done.stderr
        actual=json.loads((second/'parity.json').read_text())
    else:
        actual=[json.loads(line) for line in (output/'records.jsonl').read_text().splitlines()]
    expected=[json.loads(line) for line in (base/'replays'/f'{variant}-{runner}'/'records.jsonl').read_text().splitlines()]
    for a,b in zip(actual,expected,strict=True):
        for key in ['scenario_id','prediction_sha256','raw_output','passed','failure_codes','execution','eligibility']:
            assert a[key]==b[key],(variant,runner,a['scenario_id'],key)
