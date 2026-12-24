import os, time, math, random, json, resource, shutil, argparse
from pathlib import Path
import torch, bitsandbytes as bnb
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig,get_peft_model,PeftModel
from peft.tuners.lora.layer import LoraLayer
p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--steps',type=int,default=64);a=p.parse_args()
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(42)
ROOT=Path('base').resolve(); MODEL='unsloth/Qwen3-8B-bnb-4bit'; REV='1deaf68f694c40dbce295da300851729d759b21a'
SYS='Jawab dengan jelas, jujur, dan dalam bahasa Indonesia kecuali diminta sebaliknya.'
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
def log(*args):print(*args,flush=True)
def load(n):return [json.loads(x) for x in Path(n+'.jsonl').read_text().splitlines()]
def save(p,d):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2));t.replace(p)
tok=AutoTokenizer.from_pretrained(ROOT,local_files_only=True);tok.pad_token=tok.pad_token or tok.eos_token
model=AutoModelForCausalLM.from_pretrained(ROOT,dtype=torch.bfloat16,device_map={'':'cpu'},local_files_only=True,low_cpu_mem_usage=True)
log('BASE LOADED',rss(),'MiB', '4bit',getattr(model,'is_loaded_in_4bit',False));assert getattr(model,'is_loaded_in_4bit',False)
model.config.use_cache=False
log('MODEL READY',rss(),'MiB')
ck=Path('checkpoint-latest')
if a.resume: model=PeftModel.from_pretrained(model,ck/'adapter',is_trainable=True,local_files_only=True)
else:model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.03,target_modules=['q_proj','v_proj','o_proj'],layers_to_transform=list(range(30,36)),layers_pattern='layers',bias='none',task_type='CAUSAL_LM'))
model.print_trainable_parameters()
pars=[p for p in model.parameters() if p.requires_grad];opt=torch.optim.AdamW(pars,lr=5e-5,weight_decay=.01)
train,ev,bench,oldtest,newtest,codingtest,extended=map(load,['train','eval','benchmark','final-benchmark','new-holdout','coding-benchmark','spark8-holdout'])
def prompt(q,sys=SYS):return tok.apply_chat_template([{'role':'system','content':sys},{'role':'user','content':q}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
def batch(rows):
 pairs=[]
 for r in rows:
  x=prompt(r['prompt']);y=tok.encode(r['answer'],add_special_tokens=False)+[tok.eos_token_id]
  if len(x)+len(y)>224: y=y[:224-len(x)]
  pairs.append((x+y,[-100]*len(x)+y))
 n=max(len(x) for x,y in pairs)
 return dict(input_ids=torch.tensor([x+[tok.pad_token_id]*(n-len(x)) for x,y in pairs]),labels=torch.tensor([y+[-100]*(n-len(y)) for x,y in pairs]),attention_mask=torch.tensor([[1]*len(x)+[0]*(n-len(x)) for x,y in pairs]))
@torch.no_grad()
def loss():
 model.eval();s=n=0
 for i in range(len(ev)):
  b=batch(ev[i:i+1]);c=(b['labels'][:,1:]!=-100).sum().item();s+=model(**b).loss.item()*c;n+=c
 return s/n
@torch.no_grad()
def mc(rows):
 model.eval();ans=[];ids=[tok.encode(c,add_special_tokens=False)[0] for c in 'ABCD']
 for i in range(len(rows)):
  bb=rows[i:i+1];seq=[prompt(r['prompt']+'\n'+'\n'.join(chr(65+j)+'. '+op for j,op in enumerate(r['choices']))+'\nPilih jawaban yang benar. Balas hanya huruf A, B, C atau D.') for r in bb];n=max(map(len,seq))
  x=torch.tensor([[tok.pad_token_id]*(n-len(s))+s for s in seq]);m=torch.tensor([[0]*(n-len(s))+[1]*len(s) for s in seq])
  out=model(input_ids=x,attention_mask=m,logits_to_keep=1).logits[:,-1,ids]
  for r,j in zip(bb,out.argmax(-1).tolist()):ans.append({'prompt':r['prompt'],'predicted':chr(65+j),'correct':r['correct'],'pass':chr(65+j)==r['correct']})
 return {'correct':sum(x['pass'] for x in ans),'total':len(ans),'answers':ans}
def scale(s):
 for m in model.modules():
  if isinstance(m,LoraLayer):m.set_scale('default',s)
def portable(folder,alpha=16):
 p=folder/'adapter_config.json';d=json.loads(p.read_text());d.update(base_model_name_or_path=MODEL,revision=REV,lora_alpha=alpha);save(p,d)
 if (folder/'README.md').exists(): (folder/'README.md').write_text((folder/'README.md').read_text().replace(str(ROOT),MODEL))
start=time.monotonic();step=0
metrics={'name':'akalira-0.1-spark','variant':'8B experimental','base':MODEL,'revision':REV,'quantization':'NF4 4-bit','training_examples_available':len(train),'batch_size':1,'steps_target':a.steps,'trainable_parameters':sum(p.numel() for p in pars),'total_parameters':model.get_nb_trainable_parameters()[1],'lr':5e-5,'layers':'30-35','steps':[]}
if a.resume:
 st=torch.load(ck/'state.pt',weights_only=True);opt.load_state_dict(st['opt']);torch.set_rng_state(st['rng']);step=st['step'];metrics=json.loads((ck/'metrics.json').read_text());log('RESUMED',step)
def checkpoint():
 temp=Path('checkpoint-tmp')
 if temp.exists():shutil.rmtree(temp)
 temp.mkdir();model.save_pretrained(temp/'adapter');portable(temp/'adapter');torch.save({'opt':opt.state_dict(),'rng':torch.get_rng_state(),'step':step},temp/'state.pt');save(temp/'metrics.json',metrics)
 if ck.exists():shutil.rmtree(ck)
 temp.rename(ck);log('CHECKPOINT',step)
rng=random.Random(42)
code=[r for r in train if r.get('source')=='synthetic-coding-spark4b']
special=[r for r in train if r.get('source','').startswith('synthetic-spark8b')]
general=[r for r in train if r not in code and r not in special]
for group in (code,special,general):rng.shuffle(group)
# Interleave categories; evenly spread identity, programming, networking, arithmetic and general.
n=a.steps
order=[]
for pool,k in ((special,n//3),(code,n//3),(general,n-2*(n//3))):order+=pool[:k]
rng.shuffle(order)
assert len(order)==n,(len(order),n)
save('sampled-training.json',order)
# First update also verifies backward/optimizer on actual CPU+quantization, then checkpoint ASAP.
for j in range(min(len(order),a.steps)):
 idx=j+1
 if idx<=step:continue
 model.train();opt.zero_grad(set_to_none=True);l=model(**batch(order[j:j+1])).loss
 if not math.isfinite(l.item()):raise RuntimeError('nonfinite loss')
 l.backward()
 g=torch.nn.utils.clip_grad_norm_(pars,1.0)
 if not torch.isfinite(g):raise RuntimeError('nonfinite gradient')
 opt.step();step=idx;metrics['steps'].append({'step':step,'loss':l.item(),'seconds':time.monotonic()-start,'peak_rss_mib':rss()});save('metrics.json',metrics)
 log(f'STEP {step}/{a.steps} loss {l.item():.5f} grad {g.item():.4f} elapsed {time.monotonic()-start:.1f}s RSS {rss():.0f} MiB')
 if step in (1,5) or step%10==0 or step==a.steps:checkpoint()
log('OPTIMIZER UPDATES COMPLETE',step)
# Base and tuned evaluation use identical conditions. First compare validation, then use new holdout once.
scale(0);metrics['base_loss']=loss();metrics['base_validation']=mc(bench);log('BASE EVAL',metrics['base_loss'],metrics['base_validation']['correct']);save('metrics.json',metrics)
candidates=[]
for s in [1,.5,.25]:
 scale(s);v=loss();b=mc(bench);candidates.append({'scale':s,'loss':v,'validation':b});metrics['candidates']=candidates;save('metrics.json',metrics);log('CANDIDATE',s,v,b['correct'])
 if b['correct']>=metrics['base_validation']['correct'] and v<metrics['base_loss']:break
ok=[c for c in candidates if c['validation']['correct']>=metrics['base_validation']['correct'] and c['loss']<metrics['base_loss']]
best=min(ok,key=lambda c:c['loss']) if ok else max(candidates,key=lambda c:(c['validation']['correct'],-c['loss']))
metrics['selected']=best
scale(0);metrics['base_oldtest']=mc(oldtest);metrics['base_newtest']=mc(newtest);metrics['base_coding']=mc(codingtest);metrics['base_extended']=mc(extended);save('metrics.json',metrics);log('BASE HOLDOUT DONE')
scale(best['scale']);metrics['final_oldtest']=mc(oldtest);metrics['final_newtest']=mc(newtest);metrics['final_coding']=mc(codingtest);metrics['final_extended']=mc(extended);save('metrics.json',metrics);log('FINAL HOLDOUT DONE')
out=Path('adapter');out.mkdir(exist_ok=True);model.save_pretrained(out);portable(out,int(16*best['scale']));tok.save_pretrained(out);save('metrics.json',metrics);save(out/'metrics.json',metrics)
log('TRAINING COMPLETE',best['scale'],best['validation']['correct'],metrics['final_oldtest']['correct'],metrics['final_newtest']['correct'])
