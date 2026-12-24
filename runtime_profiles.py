"""Runtime settings for the Spark 8B adapter, separated from model weights."""
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class RuntimeProfile:
    context: int
    cache: str
    threads: int
    gpu_layers: int
    description: str

PROFILES={
    'cpu-compact': RuntimeProfile(4096,'q8_0',2,0,'Conservative single-slot CPU profile; validate on target hardware.'),
    'cpu-long': RuntimeProfile(8192,'q8_0',2,0,'Longer CPU context; requires sufficient free RAM.'),
    'gpu-standard': RuntimeProfile(32768,'q8_0',4,99,'GPU offload, native context; requires compatible GPU backend.'),
    'gpu-long': RuntimeProfile(131072,'q8_0',4,99,'YaRN extension; verified upstream, not yet tested with Spark adapter on GPU.'),
}
def profile_args(context,cache,threads,gpu_layers):
    if not 512 <= context <= 131072:
        raise ValueError('Context must be 512–131072; >131072 has not been validated upstream.')
    if threads < 1 or gpu_layers < 0: raise ValueError('Invalid thread/offload settings')
    # YaRN uses the model's documented native context, not max_position_embeddings.
    args=['-c',str(context),'-np','1','-t',str(threads),'-tb',str(threads),'-ngl',str(gpu_layers),'-ctk',cache,'-ctv',cache,'-fa','on','--no-context-shift','-n','-1']
    if context > 32768:
        factor=context/32768
        args+=['--rope-scaling','yarn','--rope-scale',str(factor),'--yarn-orig-ctx','32768']
    return args

def kv_estimate_gib(context,cache='f16'):
    # 36 layers, 8 KV heads, 128 dimensions, K & V. QQ block formats have scale overhead.
    per_value={'f16':2,'q8_0':34/32,'q4_0':18/32}[cache]
    return context*36*8*128*2*per_value/2**30
if __name__=='__main__':
    for k,v in PROFILES.items():
        print(k, 'context=',v.context, 'cache GiB≈',round(kv_estimate_gib(v.context,v.cache),2),v.description)
