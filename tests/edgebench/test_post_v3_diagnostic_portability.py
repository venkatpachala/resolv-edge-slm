"""Dependency diagnostic URLs are provenance, not semantic-score changes."""
from copy import deepcopy
import re

import pytest

from evaluation import verify_post_v3 as evidence


def changed_diagnostic_version(monkeypatch, *, change_message=False):
    original = evidence.score_sample

    def score(*args, **kwargs):
        result = original(*args, **kwargs)
        error = result['score']['error']
        if error:
            result['score']['error'] = re.sub(
                r'https://errors\.pydantic\.dev/\d+\.\d+/v/',
                'https://errors.pydantic.dev/99.99/v/', error,
            )
            if change_message:
                result['score']['error'] += '\nDIFFERENT VALIDATION FAILURE'
        return result

    monkeypatch.setattr(evidence, 'score_sample', score)


def test_holdout_allows_dependency_diagnostic_presentation_changes(monkeypatch):
    changed_diagnostic_version(monkeypatch)
    metrics = evidence.verify_holdout()
    assert metrics['v2-final']['operational']['operational_decision_accuracy'] == .655
    assert metrics['v3-step-235']['operational']['operational_decision_accuracy'] == .755


def test_holdout_rejects_changed_validation_message(monkeypatch):
    changed_diagnostic_version(monkeypatch, change_message=True)
    with pytest.raises(ValueError, match='Holdout rescoring mismatch'):
        evidence.verify_holdout()


@pytest.mark.parametrize('field,value', [
    ('contract_valid', True), ('context_valid', True), ('exact_match', True),
    ('predicted', {'primary_intent': 'cancel'}), ('raw_output', '{}'),
    ('error', 'context: different failure'),
])
def test_diagnostic_normalization_does_not_hide_score_changes(field, value):
    saved = {'score': {'error': 'contract: invalid enum\nhttps://errors.pydantic.dev/2.13/v/enum',
        'contract_valid': False, 'context_valid': False, 'exact_match': False,
        'predicted': None, 'raw_output': 'invalid'}}
    rescored = deepcopy(saved)
    rescored['score']['error'] = saved['score']['error'].replace('/2.13/', '/2.14/')
    rescored['score'][field] = value
    assert not evidence.rescore_matches(saved, rescored)


def test_diagnostic_normalization_leaves_inputs_unmodified():
    saved = {'score': {'error': 'contract: invalid\nhttps://errors.pydantic.dev/2.13/v/value_error'}}
    rescored = deepcopy(saved)
    rescored['score']['error'] = saved['score']['error'].replace('/2.13/', '/2.14/')
    before = deepcopy((saved, rescored))
    assert evidence.rescore_matches(saved, rescored)
    assert (saved, rescored) == before


def test_validation_error_block_order_is_not_a_score_change():
    header = 'contract: 2 validation errors for SupervisorPrediction'
    missing = 'context_relation\n  Field required [type=missing]\n    https://errors.pydantic.dev/2.13/v/missing'
    extra = 'context\n  Extra inputs are not permitted [type=extra_forbidden]\n    https://errors.pydantic.dev/2.13/v/extra_forbidden'
    a = {'score': {'error': header + '\n' + extra + '\n' + missing, 'contract_valid': False}}
    b = {'score': {'error': (header + '\n' + missing + '\n' + extra).replace('/2.13/', '/2.14/'), 'contract_valid': False}}
    assert evidence.rescore_matches(a, b)
    b['score']['error'] = b['score']['error'].replace('Field required', 'Changed validation error')
    assert not evidence.rescore_matches(a, b)
