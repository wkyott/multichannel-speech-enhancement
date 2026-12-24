import argparse,json,hashlib,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--source',type=Path,required=True)
source=p.parse_args().source.resolve()
files=json.loads((root/'configs/inputs.json').read_text())
for key,digest in files.items():
 if hashlib.sha256((source/key).read_bytes()).hexdigest()!=digest:raise ValueError(key)
local=root/'local'
local.mkdir()
for key in files:
 dst=local/key
 dst.parent.mkdir(exist_ok=True,parents=True)
 shutil.copyfile(source/key,dst)
print('PASS',len(files),'verified private inputs, one validation NPZ')
