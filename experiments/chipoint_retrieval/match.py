import zipfile, io, numpy as np, pandas as pd, torch
from huggingface_hub import hf_hub_download, HfFileSystem
from PIL import Image
t=pd.read_csv(hf_hub_download('osv5m/osv5m','train.csv',repo_type='dataset'),dtype={'id':str},usecols=['id','latitude','longitude']).set_index('id')
C=np.load('/home/user/chipgal/gallery_all_C_so400m256.npy')
key={ (round(float(a),4),round(float(b),4)):i for i,(a,b) in enumerate(C)}
fs=HfFileSystem(); f=fs.open('datasets/osv5m/osv5m/images/train/00.zip','rb'); z=zipfile.ZipFile(f)
names=[n for n in z.namelist() if n.endswith('.jpg')][:2000:200]
imgs=[];rows=[]
for n in names:
    i=n.split('/')[-1][:-4]; r=t.loc[i]; k=(round(float(np.float32(r.latitude)),4),round(float(np.float32(r.longitude)),4))
    if k in key: imgs.append(Image.open(io.BytesIO(z.read(n))).convert('RGB')); rows.append(key[k])
print('matched',len(rows),'of',len(names))
np.save('rows.npy',np.array(rows)); 
import pickle; pickle.dump(imgs,open('imgs.pkl','wb'))
