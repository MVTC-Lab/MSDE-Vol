"""Check local files, weight identities and asset coverage with no financial data."""
from pathlib import Path
import ast, hashlib, json, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
from tools.weights import weights_dir

def verify(path, expected, parent):
    if not path.resolve().is_relative_to(parent) or not path.is_file():
        raise FileNotFoundError(path)
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):
            h.update(block)
    if h.hexdigest()!=expected:
        raise ValueError('Checksum mismatch for '+str(path))

def main():
    lines=(ROOT/'configs/SHA256SUMS').read_text().splitlines()
    for line in lines:
        expected,rel=line.split('  ',1)
        p=ROOT/rel
        verify(p,expected,ROOT)
        if p.suffix=='.py':
            ast.parse(p.read_text(encoding='utf-8-sig'),filename=rel)
    cfg=json.loads((ROOT/'configs/baselines.json').read_text())
    from tools.support import read_support
    info=json.loads((ROOT/'configs/release.json').read_text())['support']
    plan=read_support(ROOT/info['path'],info)
    expected={f'{h}/{s}/{m}/{a["asset"]}' for h,hp in plan['horizons'].items()
              for m in cfg['models'] for s in ([2026] if m in cfg['deterministic'] else [2026,2027,2028])
              for a in hp['sources']}
    if set(cfg['bindings'])!=expected or len(expected)!=4290:
        raise ValueError('Incomplete asset coverage')
    folder=weights_dir(ROOT)
    states={(b['state']['path'],b['state']['sha256']) for b in cfg['bindings'].values()}
    for rel,digest in sorted(states):
        verify(folder/rel,digest,folder)
    print(f"Verified {len(lines)} package files, {len(states)} baseline states and {len(expected)} bindings.")

if __name__=='__main__':
    main()
