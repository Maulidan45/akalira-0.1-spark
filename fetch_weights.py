"""Fetch precisely the verified GGUF base (and optional draft) for Spark 8B."""
import argparse,hashlib,json,pathlib
import requests
here=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--quant',choices=['Q3_K_M','Q4_K_M'])
p.add_argument('--draft',action='store_true')
a=p.parse_args()
info=json.loads((here/'model-info.json').read_text())
quant=a.quant or info['recommended_runtime']['quantization']
def sha256(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  while chunk:=f.read(8*1024*1024):h.update(chunk)
 return h.hexdigest()
def fetch(meta):
 dst=here/'optimized'/meta['filename'];dst.parent.mkdir(exist_ok=True)
 if dst.is_file():
  if dst.stat().st_size==meta['bytes'] and sha256(dst)==meta['sha256']:print('Verified existing',dst);return
  raise RuntimeError(f'Existing {dst.name} failed verification; rename it before retrying.')
 tmp=dst.with_suffix(dst.suffix+'.part')
 offset=tmp.stat().st_size if tmp.exists() else 0
 if offset>meta['bytes']:raise RuntimeError('Partial file is larger than expected.')
 if offset==meta['bytes']:
  if sha256(tmp)!=meta['sha256']:raise RuntimeError('Partial file checksum incorrect.')
 else:
  headers={'Range':f'bytes={offset}-'} if offset else {}
  with requests.get(meta['url'],headers=headers,stream=True,timeout=(20,180)) as response:
   response.raise_for_status()
   mode='ab' if offset and response.status_code==206 else 'wb'
   with tmp.open(mode) as f:
    for chunk in response.iter_content(chunk_size=4*1024*1024):
     if chunk:f.write(chunk)
  if tmp.stat().st_size!=meta['bytes'] or sha256(tmp)!=meta['sha256']:raise RuntimeError('Incomplete or incorrect download; verify before using.')
 tmp.rename(dst);print('Verified',dst)
fetch(info['runtime_bases'][quant])
if a.draft:fetch(info['draft_base'])
