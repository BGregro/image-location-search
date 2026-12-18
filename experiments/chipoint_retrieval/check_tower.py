import numpy as np, torch, pickle, sys
from transformers import AutoModel, AutoProcessor
import torch.nn.functional as F
name, mid = sys.argv[1], sys.argv[2]
imgs=pickle.load(open('imgs.pkl','rb')); rows=np.load('rows.npy')
G=np.load(f'/home/user/chipgal/proj_head_gallery_512_{name}.npy',mmap_mode='r')
g=torch.tensor(np.stack([G[r] for r in rows]).astype('f4'))
m=AutoModel.from_pretrained(mid).eval(); proc=AutoProcessor.from_pretrained(mid)
sd=torch.load(f'/tmp/chipdl/proj_head_{name}.pt',weights_only=True,map_location='cpu')
def head(f):
    f=F.normalize(f,dim=-1); h=F.gelu(F.linear(f,sd['net.0.weight'],sd['net.0.bias']))
    return F.normalize(F.linear(h,sd['net.3.weight'],sd['net.3.bias']),dim=-1)
def cc(im):
    w,h=im.size; s=min(w,h); return im.crop(((w-s)//2,(h-s)//2,(w-s)//2+s,(h-s)//2+s))
print('sizes',set(i.size for i in imgs))
with torch.no_grad():
    for lab,ims in [('squash',imgs),('centercrop',[cc(i) for i in imgs])]:
        x=proc(images=ims,return_tensors='pt')['pixel_values']
        print(lab,'%.4f'%(head(m.get_image_features(pixel_values=x) if not hasattr(m.get_image_features(pixel_values=x),'pooler_output') else m.get_image_features(pixel_values=x).pooler_output)*g).sum(-1).mean())
