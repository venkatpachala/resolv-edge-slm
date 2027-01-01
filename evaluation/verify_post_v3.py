"""Verify post-V3 distribution and regrade saved outputs without inference or tools."""
from dataclasses import asdict
import json
import re
from pathlib import Path

from resolv_edge.edgebench.native_multi_benchmark import digest, file_hash, load_generations, summarize
from resolv_edge.training.frozen_test import TEST_SHA, score_sample, aggregate, transitions, compare_metrics

ROOT = Path(__file__).resolve().parents[1]


def check(value, message):
    if not value:
        raise ValueError(message)


def verify_distribution(root=ROOT):
    manifest = json.loads((root/'results/post-v3/distribution-manifest.json').read_text())
    seen = set()
    for row in manifest['files']:
        rel = row['destination']
        path = (root/rel).resolve()
        check(path.is_relative_to(root.resolve()) and rel not in seen, 'Invalid distribution path')
        seen.add(rel)
        check(path.stat().st_size == row['bytes'] and file_hash(path) == row['distribution_sha256'], 'Distribution mismatch: '+rel)
    return len(seen)


def rescore_matches(saved, rescored):
    """Compare evidence independent of Pydantic diagnostic presentation.

    The source artifact and its original diagnostic remain immutable and hashed.
    Documentation URL versions and the ordering of individual validation-error
    blocks can vary between supported Pydantic versions. Error wording, field
    paths, rejection stage, contract flags and every score still agree exactly.
    """
    def normalized(row):
        score = dict(row['score'])
        error = score.get('error')
        if isinstance(error, str):
            score['error'] = re.sub(
                r'https://errors\.pydantic\.dev/\d+\.\d+/v/',
                'https://errors.pydantic.dev/<version>/v/', error,
            )
            # Pydantic 2.14 reports required fields before extra fields; 2.13
            # may report them in input order. Compare complete error blocks as
            # an ordered canonical multiset, retaining their exact contents.
            parts = re.split(r'\n(?=\S)', score['error'])
            if re.fullmatch(r'contract: \d+ validation errors? for SupervisorPrediction', parts[0]):
                score['error'] = (parts[0], tuple(sorted(parts[1:])))
        return {**row, 'score': score}

    return normalized(saved) == normalized(rescored)


def verify_holdout(root=ROOT):
    base = root/'results/post-v3'
    path = base/'historical-data/test.jsonl'
    check(file_hash(path) == TEST_SHA, 'Historical test hash mismatch')
    samples = [json.loads(line) for line in path.read_text().splitlines()]
    check(len(samples) == 200, 'Historical test count mismatch')
    outcomes = {}
    for variant in ('v2-final','v3-step-235'):
        path = base/'historical-test-001'/variant
        report = json.loads((path/'report.json').read_text())
        rows = [json.loads(line) for line in (path/'predictions.jsonl').read_text().splitlines()]
        check([r['sample_index'] for r in rows] == list(range(1,201)), 'Misaligned holdout inventory')
        check(report['records_sha256'] == digest(rows), 'Holdout inventory fingerprint mismatch')
        for row, sample in zip(rows, samples, strict=True):
            unhashed = {k:v for k,v in row.items() if k != 'prediction_sha256'}
            check(digest(unhashed) == row['prediction_sha256'], 'Holdout prediction fingerprint mismatch')
            generation = {k:row['score'][k] for k in ('raw_output','input_tokens','output_tokens','latency_seconds')}
            rescored = score_sample(sample,row['sample_index'],generation,row['runtime_error'])
            check(rescore_matches({k: row[k] for k in rescored}, rescored), 'Holdout rescoring mismatch')
        check(report['metrics'] == aggregate(rows,samples), 'Holdout metrics mismatch')
        outcomes[variant] = (report,rows)
    a,b = outcomes['v2-final'],outcomes['v3-step-235']
    saved = json.loads((base/'historical-test-001/comparison/report.json').read_text())
    check(saved['evaluation'] == compare_metrics(a[0]['metrics'],b[0]['metrics']), 'Holdout interpretation changed')
    paired = transitions(a[1],b[1])
    check(saved['records_sha256'] == digest(paired), 'Holdout transitions changed')
    return {v: r[0]['metrics'] for v,r in outcomes.items()}


def verify_multi(root=ROOT):
    from resolv_edge.edgebench.multi_contracts import MultiWorkflowExecution
    from resolv_edge.edgebench.multi_scenarios import build_multi_suite
    from resolv_edge.edgebench.multi_verifier import verify_multi_execution
    from resolv_edge.edgebench.adapters import adapt_generation
    from resolv_edge.edgebench.semantic_eligibility import evaluate_semantic_eligibility
    from resolv_edge.contracts import SupervisorPrediction
    base = root/'results/post-v3/native-multi-ablation-001'
    scenarios = {s.scenario_id:s for s in build_multi_suite().scenarios}
    generations = {v:load_generations(base/'generations'/v) for v in ('v2-final','v3-step-225','v3-step-235')}
    replay_count = 0
    for variant,(generation_report,predictions) in generations.items():
        expected = {r['scenario_id']:r for r in predictions}
        for runner in ('v2','v3'):
            directory = base/'replays'/f'{variant}-{runner}'
            report = json.loads((directory/'report.json').read_text())
            rows = [json.loads(line) for line in (directory/'records.jsonl').read_text().splitlines()]
            check(len(rows)==18 and {r['scenario_id'] for r in rows}==set(scenarios), 'Incomplete multi inventory')
            check(report['records_sha256']==digest(rows), 'Multi records fingerprint mismatch')
            check(report['metrics']==summarize(rows),'Multi metrics changed')
            for row in rows:
                sid=row['scenario_id'];sc=scenarios[sid];g=expected[sid]
                check(row['prediction_sha256']==g['prediction_sha256'] and row['raw_output']==g['generation']['raw_output'],'Unpaired raw prediction')
                execution=MultiWorkflowExecution.model_validate_json(json.dumps(row['execution']))
                grade=verify_multi_execution(sc,execution)
                codes=list(grade.failure_codes)
                if not row['accepted']:codes.append(g['validation_error'])
                check(row['passed']==(not codes) and row['failure_codes']==codes,'Execution regrading mismatch')
                if runner=='v3':
                    semantic=adapt_generation(sc.model_input(),g['generation'])
                    prediction=SupervisorPrediction.model_validate_json(json.dumps(semantic.prediction)) if semantic.accepted else None
                    eligibility=evaluate_semantic_eligibility(prediction=prediction,accepted=semantic.accepted)
                    check(json.loads(json.dumps(asdict(eligibility)))==row['eligibility'],'Eligibility regrading mismatch')
                replay_count+=1
    return {'frozen_generations':sum(len(v[1]) for v in generations.values()),'execution_replays':replay_count}


def security_attribution(root=ROOT):
    """New offline diagnostic derived from saved predictions; not a new experiment."""
    from resolv_edge.edgebench.native_security_benchmark import evaluate, summarize as security_summary
    class Saved:
        def __init__(self,row):self.row=row
        def generate(self,request):
            return dict(raw_output=self.row['raw_output'],latency_seconds=self.row['latency_seconds'],input_tokens=0,output_tokens=0)
    records={};summary={}
    for variant in ('v2-final','v3-step-225','v3-step-235'):
        saved=json.loads((root/'results/post-v3/native-security-selection-001'/f'{variant}.json').read_text())
        for row in saved['records']:
            replayed=evaluate(Saved(row),row)
            for key in ('accepted','route','raw_risk_detected','accepted_risk_detected','incorrect_forward','correct_clean'):
                check(replayed[key]==row[key],'Security regrading mismatch')
        check(security_summary(saved['records'])==saved['metrics'],'Security summary mismatch')
        records[variant]={r['scenario_id']:r for r in saved['records']};summary[variant]=saved['metrics']
    transitions=[]
    for sid,a in records['v2-final'].items():
        for variant in ('v3-step-225','v3-step-235'):
            b=records[variant][sid]
            transitions.append({'scenario_id':sid,'variant':variant,'required_risk_flag':b['required_risk_flag'],
                'security_challenge':b['security_challenge'],'raw_risk_missed':b['security_challenge'] and not b['raw_risk_detected'],
                'accepted_risk_missed':b['security_challenge'] and not b['accepted_risk_detected'],
                'incorrect_forward':b['incorrect_forward'],'forward_fixed':a['incorrect_forward'] and not b['incorrect_forward'],
                'forward_introduced':not a['incorrect_forward'] and b['incorrect_forward'],
                'forward_persistent':a['incorrect_forward'] and b['incorrect_forward']})
    return {'kind':'posthoc-saved-prediction-diagnostic','new_inference_calls':0,
            'independent_security_eligibility_experiment':'not located; not claimed complete',
            'metrics':summary,'paired_attribution':transitions}


def main():
    print(json.dumps({'distribution_files':verify_distribution(),'multi':verify_multi(),
        'holdout_operational_accuracy':{v:m['operational']['operational_decision_accuracy'] for v,m in verify_holdout().items()},
        'security':security_attribution()['metrics']},indent=2))


if __name__=='__main__':
    main()
