"""Akalira Spark 8B private local chat. Generation has no artificial cap unless requested."""
import argparse,json,os,pathlib,secrets,subprocess,time,sys
import requests
from runtime_profiles import PROFILES,profile_args
P=argparse.ArgumentParser()
here=pathlib.Path(__file__).resolve().parent
local_rt=here/'optimized/runtime/llama-b13683'/('llama-server.exe' if os.name=='nt' else 'llama-server')
if not local_rt.is_file():local_rt=here.parent/'spark4b/optimized/runtime/llama-b13683/llama-server'
P.add_argument('--server',default=str(local_rt))
P.add_argument('--base',default=str(here/'optimized/Qwen3-8B-Q4_K_M.gguf'))
P.add_argument('--adapter',default=str(here/'optimized/spark-adapter.gguf'))
P.add_argument('--profile',choices=PROFILES,default='cpu-long')
P.add_argument('--threads',type=int);P.add_argument('--context',type=int);P.add_argument('--gpu-layers',type=int)
P.add_argument('--cache-type',choices=['f16','q8_0','q4_0'])
P.add_argument('--max-tokens',type=int,default=None,help='Optional output cap; by default run until EOS or available context.')
P.add_argument('--port',type=int,default=8083);P.add_argument('--prompt')
P.add_argument('--repack',action='store_true');P.add_argument('--think',action='store_true')
P.add_argument('--json',action='store_true',help='Print result JSON rather than streaming token text')
P.add_argument('--spec',choices=['none','ngram-simple','ngram-map-k','ngram-mod'],default='none')
a=P.parse_args()
if a.max_tokens is not None and a.max_tokens<=0:P.error('--max-tokens must be positive')
profile=PROFILES[a.profile]
a.context=a.context if a.context is not None else profile.context
a.cache_type=a.cache_type or profile.cache
a.threads=a.threads if a.threads is not None else profile.threads
a.gpu_layers=a.gpu_layers if a.gpu_layers is not None else profile.gpu_layers
try: runtime=profile_args(a.context,a.cache_type,a.threads,a.gpu_layers)
except ValueError as e:P.error(str(e))
server,base,adapter=map(lambda p:pathlib.Path(p).resolve(),(a.server,a.base,a.adapter))
for f in (server,base,adapter):
 if not f.is_file():P.error(f'File not found: {f}')
key=secrets.token_urlsafe(32)
env=dict(os.environ)
if os.name!='nt':env['LD_LIBRARY_PATH']=str(server.parent)+':'+env.get('LD_LIBRARY_PATH','')
cmd=[str(server),'-m',str(base),'--lora',str(adapter),'--host','127.0.0.1','--port',str(a.port),'--alias','akalira-0.1-spark','--api-key',key,'--jinja','--chat-template-kwargs',json.dumps({'enable_thinking':a.think}),'--spec-type',a.spec]+runtime
if not a.repack:cmd.append('--no-repack')
if not a.think:cmd += ['--reasoning','off']
url=f'http://127.0.0.1:{a.port}';s=requests.Session();s.trust_env=False
h={'Authorization':'Bearer '+key}
messages=[{'role':'system','content':'Kamu adalah Akalira AI, model akalira-0.1-spark versi 8B, asisten umum dan coding. Jawab dalam bahasa yang diminta, jelas dan jujur. Kamu tidak memiliki akses langsung internet.'}]
(here/'logs').mkdir(exist_ok=True)
with open(here/'logs'/'spark-local-server.log','w') as log:
 proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
 try:
  start=time.monotonic()
  while time.monotonic()-start<180:
   if proc.poll() is not None:raise RuntimeError('Local server failed; see logs/spark-local-server.log')
   try:
    if s.get(url+'/health',timeout=2).status_code==200:break
   except requests.RequestException:pass
   time.sleep(.5)
  else:raise RuntimeError('Server startup timed out')
  startup=time.monotonic()-start
  r=s.get(url+'/lora-adapters',headers=h,timeout=5);r.raise_for_status()
  if not r.json():raise RuntimeError('LoRA was not loaded; refusing to label stock base Spark')
  def ask(text):
   messages.append({'role':'user','content':text})
   data={'model':'akalira-0.1-spark','messages':messages,'temperature':0,'stream':True,'stream_options':{'include_usage':True},'lora':[{'id':0,'scale':1}]}
   if a.max_tokens is not None:data['max_tokens']=a.max_tokens
   start=time.monotonic();first=None;parts=[];usage=timings=finish=None
   with s.post(url+'/v1/chat/completions',json=data,headers=h,timeout=(10,300),stream=True) as r:
    r.raise_for_status()
    for line in r.iter_lines(chunk_size=64):
     if not line.startswith(b'data: '):continue
     if line[6:]==b'[DONE]':break
     d=json.loads(line[6:]);usage=d.get('usage') or usage;timings=d.get('timings') or timings
     for c in d.get('choices',[]):
      finish=c.get('finish_reason') or finish
      token=c.get('delta',{}).get('content') or ''
      if token:
       if first is None:first=time.monotonic()-start
       parts.append(token)
       if not a.json:print(token,end='',flush=True)
   reply=''.join(parts);messages.append({'role':'assistant','content':reply})
   if not a.json:print()
   return {'model':'akalira-0.1-spark','text':reply,'startup_s':startup,'first_visible_token_s':first,'elapsed_s':time.monotonic()-start,'usage':usage,'timings':timings,'finish_reason':finish,'context':a.context,'max_tokens':a.max_tokens}
  if a.prompt:
   d=ask(a.prompt)
   if a.json:print(json.dumps(d,ensure_ascii=False,indent=2))
   elif d['finish_reason']=='length':print('[Konteks atau batas eksplisit habis.]',file=sys.stderr)
  else:
   print('Akalira Spark 8B lokal (/reset atau /exit)')
   while True:
    try:p=input('Kamu: ').strip()
    except (EOFError,KeyboardInterrupt):break
    if p=='/exit':break
    if p=='/reset':messages=messages[:1];continue
    if p:print('Akalira: ',end='',flush=True);d=ask(p);print('[Batas konteks/eksplisit tercapai]' if d['finish_reason']=='length' else '')
 finally:
  proc.terminate()
  try:proc.wait(timeout=20)
  except subprocess.TimeoutExpired:proc.kill();proc.wait()
