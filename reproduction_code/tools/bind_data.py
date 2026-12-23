"""Check the registered inputs; copying requires an explicit --copy request."""
from pathlib import Path
import argparse,hashlib,json,shutil
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def inspect_data(root=ROOT):
    manifest=json.loads((root/'configs/data_manifest.json').read_text())
    missing=[]
    for s in manifest['files']:
        p=root/s['path']
        if not p.is_file():missing.append(s)
        elif sha(p)!=s['sha256']:raise ValueError('Data SHA differs: '+s['path'])
    return missing
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--from-project',type=Path);p.add_argument('--copy',action='store_true');a=p.parse_args()
    missing=inspect_data()
    if a.copy:
        if not a.from_project:p.error('--copy requires --from-project')
        for s in missing:
            original=s.get('source')
            if not original:raise FileNotFoundError('No input source specified for: '+s['path'])
            rel=Path(original)
            if rel.is_absolute() or '..' in rel.parts:raise ValueError('Expected a project-relative input path')
            src=a.from_project/rel;assert sha(src)==s['sha256'],str(src)
            dest=ROOT/s['path'];dest.parent.mkdir(parents=True,exist_ok=True)
            with src.open('rb') as inp,dest.open('xb') as out:shutil.copyfileobj(inp,out,4<<20)
        missing=inspect_data()
    print(json.dumps({'data_files_missing':len(missing),'data_files_copied':a.copy,'ready_for_full_replay':not missing}))
if __name__=='__main__':main()
