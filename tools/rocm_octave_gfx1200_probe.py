import math, torch
from torch.utils.cpp_extension import load
from vllm.v1.attention.ops import rocm_octave as sq
import os
lib = os.environ.get('OCTAVE_PROBE_LIBRARY', '/tmp/vllm_octave_probe_build7/octave_probe6.so')
torch.ops.load_library(lib)
print('library', lib)
print('torch',torch.__version__,'hip',torch.version.hip,'avail',torch.cuda.is_available(),'count',torch.cuda.device_count())
dev=torch.device('cuda:0'); torch.cuda.set_device(dev)
HEAD,ROPE,BLOCK=256,64,16

def rel(a,b): return ((a.float()-b.float()).norm()/b.float().norm()).item()
def fill(cache, block_ids, k,v,ksg,vsg,fmt):
 n=k.shape[0]
 slots=block_ids.long().repeat_interleave(BLOCK)[:n]*BLOCK+torch.arange(n,device=dev)%BLOCK
 torch.ops.octave_probe6.octave_cache_store(k,v,cache,slots,ksg,vsg,fmt.kernel_code)
 return slots
for cache_dtype in ['octave_k3v4','octave_k3v3','octave_k3v3_compact']:
 torch.manual_seed(11)
 fmt=sq.OctaveFormat.from_cache_dtype(cache_dtype,HEAD,ROPE)
 ksg=vsg=sq.sign_bits(HEAD).to(dev)
 hkv,group=1,4
 lens=[1,16,37,700]
 max_blocks=max(math.ceil(n/BLOCK) for n in lens)
 cache=torch.zeros(128,hkv,BLOCK,fmt.slot_bytes,dtype=torch.uint8,device=dev)
 bt=torch.zeros(len(lens),max_blocks,dtype=torch.int32,device=dev)
 free=torch.randperm(128,device=dev); used=0
 qreq=[]; qlen=[]
 for i,n in enumerate(lens):
  nb=math.ceil(n/BLOCK); bt[i,:nb]=free[used:used+nb].int(); used+=nb
  k=torch.randn(n,hkv,HEAD,device=dev).bfloat16(); v=torch.randn_like(k)
  fill(cache,bt[i,:nb],k,v,ksg,vsg,fmt)
  nq=min(group,n)
  for j in range(nq): qreq.append(i); qlen.append(n-nq+1+j)
 qreq.append(len(lens)+3); qlen.append(0)
 qreq=torch.tensor(qreq,dtype=torch.int32,device=dev); qlen=torch.tensor(qlen,dtype=torch.int32,device=dev)
 for dtype in [torch.float16,torch.bfloat16]:
  for ns in [1,7]:
   q=(torch.randn(qreq.numel(),hkv*group,HEAD,device=dev)*2).to(dtype); out=torch.zeros_like(q)
   mid=torch.empty(q.shape[0],hkv*group,ns,HEAD+2,dtype=torch.float32,device=dev)
   torch.ops.octave_probe6.octave_decode(out,q,cache,bt,qreq,qlen,mid,ksg,vsg,1/16,ns,fmt.kernel_code,group,False)
   ref=sq.reference_attention(q.float(),cache,bt,qreq.clamp(max=len(lens)-1),qlen,fmt,1/16)
   print(cache_dtype,dtype,ns,'rel',rel(out[:-1],ref[:-1]),'pad',out[-1].abs().max().item())
