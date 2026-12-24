import hashlib, json, pathlib, subprocess, sys
from urllib.parse import quote
mode=sys.argv[1]
root=pathlib.Path('.')
if mode=='train':
 meta=json.load(open('Qwen3-8B-bnb-4bit-metadata.json'))
 targets=[(s,root/'base'/s['rfilename']) for s in meta['siblings'] if s['rfilename']!='.gitattributes']
else:
 meta=json.load(open('Qwen3-8B-GGUF-metadata.json'))
 targets=[(s,root/'optimized'/s['rfilename']) for s in meta['siblings'] if s['rfilename'] in {'Qwen3-8B-Q4_K_M.gguf','Qwen3-8B-Q3_K_M.gguf'}]
 for s in targets: print(s[1],s[0]['size'],flush=True)
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while chunk:=f.read(8*1024*1024):h.update(chunk)
 return h.hexdigest()
for s,p in sorted(targets,key=lambda x:x[0]['size']):
 size=s['size'];sha=s.get('lfs',{}).get('sha256')
 if p.exists() and p.stat().st_size==size and (sha is None or digest(p)==sha):
  print('VERIFIED existing',p,flush=True);continue
 temp=p.with_suffix(p.suffix+'.part');url=f"https://huggingface.co/{meta['id']}/resolve/{meta['sha']}/{quote(s['rfilename'])}?download=true"
 print('DOWNLOAD',p,size,flush=True)
 cmd=['curl','-fL','--retry','4','--retry-delay','3','--connect-timeout','30','--speed-time','90','--speed-limit','1024','-C','-','-o',str(temp),url]
 subprocess.run(cmd,check=True)
 assert temp.stat().st_size==size, (temp,temp.stat().st_size,size)
 if sha:assert digest(temp)==sha, 'checksum mismatch: '+str(temp)
 temp.rename(p);print('VERIFIED',p,size,flush=True)
print('COMPLETE',mode,flush=True)
