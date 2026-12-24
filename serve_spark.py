"""OpenAI-compatible loopback API for Akalira Spark 8B. Never exposes a public listener by default."""
import argparse,os,pathlib,subprocess,json,sys
from runtime_profiles import PROFILES,profile_args
here=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--server',required=True,help='Path to llama-server compiled for CPU or your GPU backend')
p.add_argument('--base',required=True,help='Pinned Qwen3-8B GGUF')
p.add_argument('--adapter',default=str(here/'optimized/spark-adapter.gguf'))
p.add_argument('--profile',choices=PROFILES,default='cpu-long')
p.add_argument('--context',type=int);p.add_argument('--cache-type',choices=['f16','q8_0','q4_0'])
p.add_argument('--threads',type=int);p.add_argument('--gpu-layers',type=int)
p.add_argument('--port',type=int,default=8083);p.add_argument('--think',action='store_true')
p.add_argument('--repack',action='store_true')
a=p.parse_args()
key=os.environ.get('AKALIRA_API_KEY')
if not key or len(key)<24:p.error('Set AKALIRA_API_KEY to a random secret of at least 24 characters in the server environment.')
for f in (a.server,a.base,a.adapter):
 if not pathlib.Path(f).is_file():p.error('Missing required file: '+f)
d=PROFILES[a.profile]
try:runtime=profile_args(a.context if a.context is not None else d.context,a.cache_type or d.cache,a.threads if a.threads is not None else d.threads,a.gpu_layers if a.gpu_layers is not None else d.gpu_layers)
except ValueError as e:p.error(str(e))
server=pathlib.Path(a.server).resolve();env=dict(os.environ);env['LLAMA_API_KEY']=key
env.pop('AKALIRA_API_KEY',None)
if os.name!='nt':env['LD_LIBRARY_PATH']=str(server.parent)+':'+env.get('LD_LIBRARY_PATH','')
cmd=[str(server),'-m',str(pathlib.Path(a.base).resolve()),'--lora',str(pathlib.Path(a.adapter).resolve()),'--alias','akalira-0.1-spark','--host','127.0.0.1','--port',str(a.port),'--jinja','--chat-template-kwargs',json.dumps({'enable_thinking':a.think})]+runtime
if not a.think:cmd+=['--reasoning','off']
if not a.repack:cmd+=['--no-repack']
# In production, put an HTTPS reverse proxy with auth, rate limits, queue and timeouts in front.
# API secret uses the environment variable, not the command line.
sys.exit(subprocess.call(cmd,env=env))
