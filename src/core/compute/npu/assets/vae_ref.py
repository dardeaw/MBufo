import sys, numpy as np, torch
from diffusers import AutoencoderKL
H = int(sys.argv[1]); W = int(sys.argv[2]); out = sys.argv[3]
vae = AutoencoderKL.from_pretrained('/mnt/nvme-data/mbufo-models/z-image-turbo/vae', torch_dtype=torch.float32)
g = torch.Generator().manual_seed(7)
z = torch.randn(1, 16, H, W, generator=g)
with torch.no_grad():
    img = vae.decode(z).sample
z[0].numpy().astype(np.float32).tofile(out + '_z.f32')
img[0].numpy().astype(np.float32).tofile(out + '_ref.f32')
print('ref', tuple(img.shape), float(img.abs().max()))
