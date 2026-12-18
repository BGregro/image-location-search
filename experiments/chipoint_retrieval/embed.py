import sys, time, numpy as np, pandas as pd, torch, torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor
name, mid = sys.argv[1], sys.argv[2]
data='/home/user/image-location-search/data/osv5m_sample'
lab=pd.read_csv(f'{data}/labels.csv',dtype={'id':str})
m=AutoModel.from_pretrained(mid).eval(); proc=AutoProcessor.from_pretrained(mid)
sd=torch.load(f'/tmp/chipdl/proj_head_{name}.pt',weights_only=True,map_location='cpu')
out=[]; t0=time.time()
with torch.no_grad():
    for s in range(0,len(lab),16):
        ims=[Image.open(f'{data}/images/{i}.jpg').convert('RGB') for i in lab.id[s:s+16]]
        f=m.get_image_features(pixel_values=proc(images=ims,return_tensors='pt')['pixel_values'])
        f=getattr(f,'pooler_output',f)
        h=F.gelu(F.linear(F.normalize(f,dim=-1),sd['net.0.weight'],sd['net.0.bias']))
        out.append(F.normalize(F.linear(h,sd['net.3.weight'],sd['net.3.bias']),dim=-1).numpy())
        print(s, flush=True)
np.save(f'q_{name}.npy',np.concatenate(out)); print('sec/img',(time.time()-t0)/len(lab))
