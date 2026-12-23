"""Verify the selected state seal before replaying the crypto experts."""

import hashlib
from pathlib import Path

from internal.scripts.msde_crypto_full_expert_runtime import read


ROOT = Path(__file__).resolve().parents[2]
ID = 'MSDE_CRYPTO_FULL_EXPERT_PATH_INTEGRATION_0'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_approval(out,*,root=ROOT):
    out=Path(out);p=read(out/'protocol.json');a=read(out/'approval.json')
    if p['experiment_id']!=ID or not a.get('approved') or not a.get('final_test'):
        raise PermissionError('explicit exact complete-run/TEST approval required')
    if a.get('protocol_sha256')!=sha(out/'protocol.json') or a.get('compute')!=p['compute'] or a.get('caps')!=p['caps']:
        raise PermissionError('approved budget differs from sealed protocol')
    for rel,digest in p['sources'].items():
        path=(Path(root)/rel).resolve()
        if not path.is_relative_to(Path(root).resolve()) or sha(path)!=digest:
            raise PermissionError('approved source changed: '+rel)
    return p


def verify_state_seal(out,p):
    seal=read(Path(out)/'pretest_seal.json')
    expected={k+'/state.json' for k in p['tasks']}
    if seal.get('protocol_sha256')!=sha(Path(out)/'protocol.json') or set(seal.get('states',{}))!=expected:
        raise PermissionError('all nine TRAIN states must be fixed before TEST')
    for rel,digest in seal['states'].items():
        if sha(Path(out)/rel)!=digest:raise PermissionError('frozen scalar state changed')
    expected_packets={k+'/TRAIN.npz' for k in p['tasks']}
    if set(seal.get('TRAIN_packets',{}))!=expected_packets:
        raise PermissionError('all nine original TRAIN fit packets must be sealed')
    for rel,digest in seal['TRAIN_packets'].items():
        if sha(Path(out)/rel)!=digest:raise PermissionError('frozen TRAIN fit packet changed')
