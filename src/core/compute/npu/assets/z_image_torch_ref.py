"""Z-Image-Turbo full-forward reference (diffusers, fp32, CPU) for the NPU DiT regression.

  # NPU side (one Euler step, sigma pair in a file; NPU_SI = patches, 64 = 8x8 gate, 4096 = 1024x1024):
  printf "1.0 0.875\n" > /tmp/sig.txt
  NPU_SIGMAS=/tmp/sig.txt NPU_SI=4096 NPU_DUMP_MID=/tmp/zd_mid NPU_DUMP_LATENT=/tmp/zd npu_zimage_dit_test
  # (NPU_DIT_HOST_ATTN=1 forces host attention to separate flash error from the rest)
  python3 z_image_torch_ref.py <side: 8 or 64> <sigma> /tmp/zd /tmp/zd_tap34.f32

Same inputs on both sides (z0 = 0.25 sin(0.041 (i+3)), the NPU run's own TE tap34 as the caption). Prints cosine, norms,
per-token cosine and where the error sits. The NPU velocity is dumped by NPU_DUMP_MID (<prefix>_mid_v.f32).
"""
import numpy as np, torch, warnings, sys, time
warnings.filterwarnings("ignore")
from diffusers import ZImageTransformer2DModel
torch.set_num_threads(16)
side=int(sys.argv[1]); sigma=float(sys.argv[2]); prefix=sys.argv[3]; tap=sys.argv[4]
D="/mnt/nvme-data/mbufo-models/z-image-turbo/transformer"
m=ZImageTransformer2DModel.from_pretrained(D, torch_dtype=torch.float32).eval()
Si=side*side
z0=(0.25*np.sin(0.041*(np.arange(Si*64)+3.0))).astype(np.float32).reshape(Si,64)
x=z0.reshape(side,side,1,2,2,16)
x=np.transpose(x,(5,2,0,3,1,4)).reshape(16,1,2*side,2*side)
cap=np.fromfile(tap,dtype=np.float32).reshape(-1,2560)
t=torch.tensor([1.0-sigma],dtype=torch.float32)
t0=time.time()
with torch.no_grad():
    out=m([torch.from_numpy(np.ascontiguousarray(x))], t, [torch.from_numpy(cap)])
out=out[0] if isinstance(out,(tuple,list)) else out.sample
o=(out[0] if isinstance(out,(tuple,list)) else out).numpy()
print("torch forward %.0fs"%(time.time()-t0), o.shape, flush=True)
o=o.reshape(16,1,side,2,side,2)
o=np.transpose(o,(2,4,1,3,5,0)).reshape(Si,64)
npu=np.fromfile(prefix+"_mid_v.f32",dtype=np.float32).reshape(Si,64)
def cos(a,b): return float((a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum()))
print("cos(npu v, torch v)=%.5f norms npu %.3f torch %.3f"%(cos(npu,o),np.linalg.norm(npu),np.linalg.norm(o)))
# per-row cosine spread (position-dependent errors show up here, e.g. wrong RoPE grid)
rc=[cos(npu[i],o[i]) for i in range(Si)]
print("per-token cos min %.4f p5 %.4f median %.4f"%(min(rc),np.percentile(rc,5),np.median(rc)))
np.save(prefix+"_torch_v.npy",o)
err=np.linalg.norm(npu-o,axis=1); nrm=np.linalg.norm(o,axis=1)
print("token |v| median %.3f; rel err median %.3f p95 %.3f max %.3f"%(np.median(nrm),np.median(err/nrm),np.percentile(err/nrm,95),(err/nrm).max()))
bad=np.argsort(rc)[:12]
print("worst tokens (h,w,cos,|v_torch|):",[(int(i)//side,int(i)%side,round(rc[i],3),round(float(nrm[i]),2)) for i in bad])
g=(err/nrm).reshape(side,side)
print("rel err by row-band (8 bands):",[round(float(g[i*side//8:(i+1)*side//8].mean()),3) for i in range(8)])
print("rel err by col-band (8 bands):",[round(float(g[:,i*side//8:(i+1)*side//8].mean()),3) for i in range(8)])
