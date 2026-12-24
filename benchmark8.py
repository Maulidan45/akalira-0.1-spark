"""Controlled llama.cpp benchmarks, run one backend/variant at a time to bound peak RAM."""
import argparse,json,os,pathlib,secrets,subprocess,time,re,threading
import requests,psutil
p=argparse.ArgumentParser()
p.add_argument('--server',required=True);p.add_argument('--base',required=True);p.add_argument('--adapter',required=True)
p.add_argument('--name',required=True);p.add_argument('--threads',type=int,default=2)
p.add_argument('--context',type=int,default=4096);p.add_argument('--cache-type',default='q8_0')
p.add_argument('--repack',action='store_true');p.add_argument('--spec',default='none')
p.add_argument('--port',type=int,default=8085);p.add_argument('--4b',dest='is4b',action='store_true')
p.add_argument('--full',action='store_true');p.add_argument('--base-only',action='store_true')
p.add_argument('--include-base-comparison',action='store_true')
p.add_argument('--draft');p.add_argument('--draft-threads',type=int,default=1);p.add_argument('--draft-max',type=int,default=5)
p.add_argument('--validation',action='store_true');p.add_argument('--files',nargs='+');p.add_argument('--scales',nargs='+',type=float);p.add_argument('--skip-samples',action='store_true')
a=p.parse_args()
root=pathlib.Path(__file__).resolve().parent
rt=pathlib.Path(a.server).resolve();(root/'logs').mkdir(exist_ok=True)
env=dict(os.environ);env['LD_LIBRARY_PATH']=str(rt.parent)+':'+env.get('LD_LIBRARY_PATH','')
key=secrets.token_urlsafe(32)
cmd=[str(rt),'-m',a.base,'--host','127.0.0.1','--port',str(a.port),'-c',str(a.context),'-np','1','-t',str(a.threads),'-tb',str(a.threads),'--api-key',key,'--jinja','--alias','akalira-0.1-spark','-ctk',a.cache_type,'-ctv',a.cache_type,'-fa','on','--no-context-shift','-n','-1','--spec-type',a.spec]
if not a.base_only:cmd+=['--lora',a.adapter]
if a.draft:cmd+=['--spec-draft-model',a.draft,'--spec-draft-threads',str(a.draft_threads),'--spec-draft-threads-batch',str(a.draft_threads),'--spec-draft-n-max',str(a.draft_max), '--cache-type-k-draft','q8_0','--cache-type-v-draft','q8_0']
if not a.repack:cmd.append('--no-repack')
if not a.is4b:cmd+=['--chat-template-kwargs','{"enable_thinking":false}','--reasoning','off']
s=requests.Session();s.trust_env=False;url=f'http://127.0.0.1:{a.port}';headers={'Authorization':'Bearer '+key}
out=root/'logs'/f'bench-{a.name}.json'
result={'name':a.name,'base':a.base,'threads':a.threads,'context':a.context,'cache_type':a.cache_type,'repack':a.repack,'spec':a.spec,'draft':a.draft,'draft_threads':a.draft_threads,'draft_max':a.draft_max,'base_only':a.base_only,'tests':[],'mcq':{}}
peak=0
def save():
 result['peak_RSS_MiB']=peak
 t=out.with_suffix('.tmp');t.write_text(json.dumps(result,ensure_ascii=False,indent=2));t.replace(out)
log=(root/'logs'/f'bench-{a.name}.server.log').open('w')
proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
stop=threading.Event()
def monitor():
 global peak
 while not stop.wait(.1):
  try:peak=max(peak,psutil.Process(proc.pid).memory_info().rss/2**20)
  except psutil.NoSuchProcess:break
t=threading.Thread(target=monitor,daemon=True);t.start()
def ask(q,n=None,scale=1,system='Jawab dengan jelas, jujur, dan dalam bahasa Indonesia kecuali diminta sebaliknya.'):
 data={'model':'akalira-0.1-spark','messages':[{'role':'system','content':system},{'role':'user','content':q}],'temperature':0,'stream':True,'stream_options':{'include_usage':True},'cache_prompt':False}
 if not a.base_only:data['lora']=[{'id':0,'scale':scale}]
 if n is not None:data['max_tokens']=n
 start=time.monotonic();first=None;parts=[];usage=timings=finish=None
 with s.post(url+'/v1/chat/completions',json=data,headers=headers,timeout=(10,300),stream=True) as r:
  r.raise_for_status()
  for line in r.iter_lines(chunk_size=64):
   if not line.startswith(b'data: ') or line[6:]==b'[DONE]':continue
   d=json.loads(line[6:]);usage=d.get('usage') or usage;timings=d.get('timings') or timings
   for c in d.get('choices',[]):
    finish=c.get('finish_reason') or finish
    token=c.get('delta',{}).get('content') or ''
    if token:
     if first is None:first=time.monotonic()-start
     parts.append(token)
 return {'prompt':q,'max_tokens':n,'text':''.join(parts),'ttft_s':first,'elapsed_s':time.monotonic()-start,'finish_reason':finish,'usage':usage,'timings':timings}
try:
 start=time.monotonic()
 while time.monotonic()-start<180:
  if proc.poll() is not None:raise RuntimeError('server exited, see log')
  try:
   if s.get(url+'/health',timeout=2).status_code==200:break
  except requests.RequestException:pass
  time.sleep(.5)
 else:raise RuntimeError('startup timeout')
 result['startup_s']=time.monotonic()-start
 if not a.base_only:
  r=s.get(url+'/lora-adapters',headers=headers,timeout=5);r.raise_for_status();assert r.json();result['adapter_loaded']=True
 assert s.get(url+'/v1/models',timeout=5).status_code==401
 result['auth']='PASS'
 # Identical speed prompts and max output in both variants; report generation rate and TTFT.
 prompts=[('Apa itu API? Jelaskan dalam 3 kalimat.',64),('Tuliskan langkah pencarian biner dalam pseudocode singkat.',80)]
 if a.full:prompts += [
 ('Apa itu VLSM? Jelaskan kegunaan dan berikan contoh pembagian 192.168.1.0/24 untuk 50 dan 10 host. Jelaskan prefix, network, broadcast, rentang host, lalu simpulkan.',None),
 ('Buat fungsi Python bernama is_prime yang mengembalikan True untuk bilangan prima, False untuk selainnya. Berikan kode saja.',None),
 ('Sebuah toko menjual 7 produk seharga Rp42.500 satuan dengan potongan total Rp18.000. Berapa jumlah bayar? Berikan nominal dan perhitungan.',None)]
 for q,n in ([] if a.skip_samples else prompts):
  d=ask(q,n);result['tests'].append(d);save();print('SAMPLE',d['finish_reason'],d['ttft_s'],d['elapsed_s'],flush=True)
 if a.full or a.validation or a.files:
  for fname in (a.files or (['benchmark'] if a.validation else ['new-holdout','coding-benchmark','final-benchmark','spark8-holdout'])):
   rows=[json.loads(x) for x in (root/(fname+'.jsonl')).read_text().splitlines()]
   result['mcq'][fname]={}
   for scale in (a.scales or ([0,1] if a.include_base_comparison else [1])):
    answers=[]
    for row in rows:
     q=row['prompt']+'\n'+'\n'.join(chr(65+i)+'. '+op for i,op in enumerate(row['choices']))+'\nPilih jawaban yang benar. Balas hanya huruf A, B, C atau D.'
     d=ask(q,8,scale);m=re.match(r'^\s*([ABCD])(?:[.\s]|$)',d['text']);pred=m.group(1) if m else None
     answers.append({'prompt':row['prompt'],'predicted':pred,'expected':row['correct'],'pass':pred==row['correct'],'raw':d['text']})
     result['mcq'][fname][str(scale)]={'correct':sum(x['pass'] for x in answers),'total':len(rows),'processed':len(answers),'answers':answers};save()
    result['mcq'][fname][str(scale)]={'correct':sum(x['pass'] for x in answers),'total':len(answers),'answers':answers};save()
    print('MCQ',fname,scale,result['mcq'][fname][str(scale)]['correct'],flush=True)
 result['complete']=True;save()
finally:
 stop.set();t.join();proc.terminate()
 try:proc.wait(timeout=20)
 except subprocess.TimeoutExpired:proc.kill();proc.wait()
 log.close()
