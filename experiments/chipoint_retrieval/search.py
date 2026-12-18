import sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0,'/home/user/image-location-search/src')
from geolocate.geo import haversine_km, geoguessr_score, THRESHOLDS_KM
import reverse_geocoder as rg
names=sys.argv[1].split(','); K=64
lab=pd.read_csv('/home/user/image-location-search/data/osv5m_sample/labels.csv',dtype={'id':str})
C=np.load('/home/user/chipgal/gallery_all_C_so400m256.npy')
qs=[torch.tensor(np.load(f'q_{n}.npy')) for n in names]
Gs=[np.load(f'/home/user/chipgal/proj_head_gallery_512_{n}.npy',mmap_mode='r') for n in names]
bv=[];bi=[]
for s in range(0,len(C),250_000):
    S=sum(q@torch.tensor(np.asarray(G[s:s+250_000],dtype=np.float32)).T for q,G in zip(qs,Gs))/len(names)
    t=torch.topk(S,K,dim=1); bv.append(t.values); bi.append(t.indices+s)
V=torch.cat(bv,1); I=torch.cat(bi,1); t=torch.topk(V,K,dim=1)
sv=t.values.numpy(); idx=torch.gather(I,1,t.indices).numpy()
def hv(a,b):  # vectorized km between arrays of (lat,lon)
    a=np.radians(a)[:,None]; b=np.radians(b)[None]
    d=np.sin((b[...,0]-a[...,0])/2)**2+np.cos(a[...,0])*np.cos(b[...,0])*np.sin((b[...,1]-a[...,1])/2)**2
    return 2*6371.0088*np.arcsin(np.sqrt(d))
res={}
for mode in ['top1','vote']:
    rows=[]
    for qi,r in lab.iterrows():
        cand=C[idx[qi]]
        if mode=='top1':
            order=np.arange(K); conf=float(sv[qi,0])
        else:
            w=np.exp((sv[qi]-sv[qi].max())/0.02); D=hv(cand,cand)
            score=(w[None]*(D<25)).sum(1); order=np.argsort(-score); conf=float(score[order[0]]/w.sum())
        p=cand[order[0]]; d=[haversine_km(r.latitude,r.longitude,*cand[o]) for o in order[:5]]
        rows.append(dict(id=r.id,lat=r.latitude,lon=r.longitude,country=r.country,pred_lat=float(p[0]),pred_lon=float(p[1]),confidence=conf,error_km=d[0],top5_best_km=min(d),geoguessr=geoguessr_score(d[0])))
    df=pd.DataFrame(rows); df['pred_country']=[h['cc'] for h in rg.search(list(zip(df.pred_lat,df.pred_lon)),mode=1,verbose=False)]
    e=df.error_km; hi=df[df.confidence>=df.confidence.median()]; lo=df[df.confidence<df.confidence.median()]
    s=dict(median_km=round(e.median(),1),mean_km=round(e.mean(),1),geoguessr=round(df.geoguessr.mean()),country=round((df.pred_country==df.country).mean(),3),
           acc={k:round(float((e<=v).mean()),3) for k,v in THRESHOLDS_KM.items()},top5_best_median=round(df.top5_best_km.median(),1),
           conf_hi_median=round(hi.error_km.median(),1),conf_lo_median=round(lo.error_km.median(),1))
    tag='+'.join(names)+'_'+mode; res[tag]=s; df.to_csv(f'pred_{tag}.csv',index=False); print(tag,json.dumps(s))
json.dump(res,open(f"sum_{'+'.join(names)}.json",'w'),indent=1)
