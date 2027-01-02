"""Tiny offline numeric fixtures; no candidate inference or training."""
from copy import deepcopy
import json
import subprocess
import sys

import pytest
from resolv_edge.serving.qualify_v3_dequantized import behavior_gates,load_protocol


def test_recovery_protocol_fails_closed(tmp_path):
    (tmp_path/'protocol.json').write_text('{}')
    (tmp_path/'protocol.sha256').write_text('wrong')
    with pytest.raises(ValueError,match='Protocol fingerprint'):
        load_protocol(tmp_path)


def test_undefined_risk_remains_undefined():
    a={'validation':{'operational_correct':10,'incorrect_forward':0,'correct_useful':5,'risk_precision':None,'risk_recall':None}}
    limits={'operational_correct_loss_max':2,'incorrect_forward_increase_max':0,'useful_decision_loss_max':2,'risk_precision_loss_max':.05,'risk_recall_loss_max':.05}
    result=behavior_gates(a,a,limits)
    assert result['risk_precision_preserved'] is None
    assert result['risk_recall_preserved'] is None
    changed=deepcopy(a);changed['validation']['incorrect_forward']=1
    assert not behavior_gates(a,changed,limits)['incorrect_forward_preserved']


def test_manual_nested_nf4_matches_installed_kernel(tmp_path):
    torch = pytest.importorskip("torch", reason="NF4 kernel fixture requires optional ML dependencies")
    pytest.importorskip("bitsandbytes.functional", reason="NF4 kernel fixture requires bitsandbytes")
    if not torch.cuda.is_available():
        pytest.skip("NF4 kernel fixture requires a CUDA device")
    code=r'''
import torch,bitsandbytes.functional as F
from resolv_edge.serving.qualify_v3_dequantized import manual_nf4
# Only tiny synthetic matrices: no model load, download or generation.
torch.manual_seed(42)
for shape in [(128,128),(64,256),(32,128)]:
 x=torch.randn(shape,device='cuda',dtype=torch.bfloat16)
 packed,state=F.quantize_4bit(x,compress_statistics=True,quant_type='nf4')
 assert state.nested
 ref=F.dequantize_4bit(packed,state).cpu()
 tensors={k:v.cpu() for k,v in dict(packed=packed,absmax=state.absmax,code=state.code,offset=state.offset,nested_absmax=state.state2.absmax,nested_code=state.state2.code).items()}
 manual=manual_nf4(tensors,list(state.shape),state.blocksize,state.state2.blocksize)
 assert torch.equal(manual,ref),(shape,(manual-ref).abs().max())
 damaged=dict(tensors);damaged['offset']=torch.zeros_like(tensors['offset'])
 assert not torch.equal(manual_nf4(damaged,list(state.shape),state.blocksize,state.state2.blocksize),ref)
print('Nested scales, NF4 nibble order, BF16 casting, offset: PASS')
'''
    result=subprocess.run([sys.executable,'-c',code],text=True,capture_output=True,timeout=60)
    assert result.returncode==0,result.stdout+result.stderr
