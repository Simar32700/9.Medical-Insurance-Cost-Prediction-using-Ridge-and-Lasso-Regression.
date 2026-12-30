"""Explicitly refresh the public source snapshot. Training uses the local CSV."""
from pathlib import Path
import argparse, urllib.request, hashlib
ROOT=Path(__file__).resolve().parents[1]
URL='https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv'
p=argparse.ArgumentParser()
p.add_argument('--no-proxy',action='store_true',help='Use direct networking if environment proxy is unavailable')
p.add_argument('--overwrite',action='store_true')
a=p.parse_args()
target=ROOT/'data/raw/insurance.csv'
if target.exists() and not a.overwrite: raise SystemExit('Snapshot already exists. Pass --overwrite to refresh explicitly.')
opener=urllib.request.build_opener(urllib.request.ProxyHandler({})) if a.no_proxy else urllib.request.build_opener()
body=opener.open(URL,timeout=30).read()
if not body.startswith(b'age,sex,bmi,children,smoker,region,charges'): raise ValueError('Unexpected CSV schema')
target.parent.mkdir(parents=True,exist_ok=True)
target.write_bytes(body)
print('Saved',target,'SHA256:',hashlib.sha256(body).hexdigest())
