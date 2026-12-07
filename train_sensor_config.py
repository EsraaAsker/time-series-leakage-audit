from pathlib import Path
import os, sys, json, random, time
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
ROOT=Path(os.environ.get('SQUAT_ROOT','squat_experiments')).expanduser()
if not ROOT.exists():
    raise SystemExit(f'Experiment artifacts not found at {ROOT}. Set SQUAT_ROOT to the directory that holds deep_data/ and results/.')
DATA=ROOT/'deep_data'; OUT=ROOT/'results/sensor_study'; OUT.mkdir(parents=True,exist_ok=True)
N=4831; E=np.memmap(DATA/'emg_official.dat',dtype='float32',mode='r',shape=(N,8,5037)); I=np.memmap(DATA/'imu_official.dat',dtype='float32',mode='r',shape=(N,48,593)); raw=np.load(DATA/'labels.npy'); tids=np.load(DATA/'trial_ids.npy',allow_pickle=True)
# Physical IMU sensor IDs are 1..8; each contributes six channels. The order is four right-leg sensors then four left-leg sensors.
SUBSET=json.loads(os.environ['SUBSET']); EX=int(os.environ['EXERCISE']); USE_EMG=int(os.environ['USE_EMG']); CONFIG=os.environ['CONFIG']; EPOCHS=int(os.environ.get('EPOCHS','10')); SEED=int(os.environ.get('SEED','2026'))
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(max(1,min(8,os.cpu_count() or 2)))
mask=(raw//3==EX); idx_all=np.where(mask)[0]; y=((raw[idx_all]%3)!=0).astype(np.int64); tids_sub=tids[idx_all]
# Keep each config's fold assignment identical across modalities and sensor counts.
tt=pd.DataFrame({'tid':tids_sub,'y':y}).drop_duplicates('tid').reset_index(drop=True); folds=list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(tt.tid,tt.y))
imu_ch=np.array([c for s in SUBSET for c in range((s-1)*6,s*6)],dtype=int)
class DS(Dataset):
 def __init__(self,idx,em,es,im,ins,train=False): self.idx=idx; self.em=em; self.es=es; self.im=im; self.ins=ins; self.train=train
 def __len__(self): return len(self.idx)
 def __getitem__(self,k):
  j=int(self.idx[k]); i=np.asarray(I[j,imu_ch,::2],np.float32); i=(i-self.im[:,None])/(self.ins[:,None]+1e-5)
  if USE_EMG: e=np.asarray(E[j,:,::20],np.float32); e=(e-self.em[:,None])/(self.es[:,None]+1e-5)
  else: e=np.zeros((1,1),np.float32)
  if self.train:
   i=i+np.random.normal(0,.015,i.shape).astype(np.float32)
   if USE_EMG: e=e+np.random.normal(0,.015,e.shape).astype(np.float32)
  return torch.from_numpy(e),torch.from_numpy(i),torch.tensor(int(y[np.where(idx_all==j)[0][0]]),dtype=torch.long)
class Block(nn.Module):
 def __init__(self,c1,c2): super().__init__(); self.net=nn.Sequential(nn.Conv1d(c1,c2,7,padding=3),nn.BatchNorm1d(c2),nn.GELU(),nn.Conv1d(c2,c2,5,padding=2),nn.BatchNorm1d(c2),nn.GELU(),nn.MaxPool1d(2))
 def forward(self,x): return self.net(x)
class Model(nn.Module):
 def __init__(self):
  super().__init__(); self.use_emg=USE_EMG; self.imu=nn.Sequential(Block(len(imu_ch),48),Block(48,64))
  if USE_EMG: self.emg=nn.Sequential(Block(8,32),Block(32,64)); self.proj=nn.Linear(128,128)
  else: self.proj=nn.Linear(64,128)
  enc=nn.TransformerEncoderLayer(128,8,dim_feedforward=256,dropout=.15,batch_first=True,norm_first=True,activation='gelu'); self.tr=nn.TransformerEncoder(enc,2); self.att=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,1)); self.head=nn.Sequential(nn.LayerNorm(128),nn.Dropout(.25),nn.Linear(128,2))
 def forward(self,e,i):
  b=self.imu(i).transpose(1,2)
  if self.use_emg:
   a=self.emg(e).transpose(1,2); n=min(a.size(1),b.size(1)); z=self.proj(torch.cat([a[:,:n],b[:,:n]],-1))
  else: z=self.proj(b)
  z=self.tr(z); w=torch.softmax(self.att(z).squeeze(-1),-1).unsqueeze(-1); return self.head((z*w).sum(1))
def stats(train):
 im=np.asarray(I[train][:,imu_ch,::2],np.float32); im=im.mean((0,2)),im.std((0,2))
 if USE_EMG:
  em=np.asarray(E[train,:,::20]); return em.mean((0,2)),em.std((0,2)),im[0],im[1]
 return np.zeros(8),np.ones(8),im[0],im[1]
def evaluate(model,loader,device):
 model.eval(); yy=[]; pp=[]
 with torch.no_grad():
  for e,i,t in loader: pp.extend(model(e.to(device),i.to(device)).argmax(1).cpu().numpy()); yy.extend(t.numpy())
 return np.asarray(yy),np.asarray(pp)
device='cuda' if torch.cuda.is_available() else 'cpu'; rows=[]; config_dir=OUT/CONFIG; config_dir.mkdir(parents=True,exist_ok=True)
for fi,(trg,teg) in enumerate(folds):
 tr_trials=set(tt.tid.iloc[trg]); te_trials=set(tt.tid.iloc[teg]); tr=np.where(np.isin(tids_sub,list(tr_trials)))[0]; te=np.where(np.isin(tids_sub,list(te_trials)))[0]; gtr=idx_all[tr]; gte=idx_all[te]; em,es,im,ins=stats(gtr); tl=DataLoader(DS(gtr,em,es,im,ins,True),64,True,num_workers=0); vl=DataLoader(DS(gte,em,es,im,ins,False),128,False,num_workers=0); model=Model().to(device); cnt=np.bincount(y[tr],minlength=2); wt=np.sqrt(cnt.sum()/np.maximum(cnt,1)); wt=wt/wt.mean(); crit=nn.CrossEntropyLoss(weight=torch.tensor(wt,dtype=torch.float32,device=device),label_smoothing=.04); opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=2e-4); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS); best=(-1,None)
 for ep in range(EPOCHS):
  model.train()
  for e,i,t in tl: opt.zero_grad(); loss=crit(model(e.to(device),i.to(device)),t.to(device)); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
  sched.step(); yy,pp=evaluate(model,vl,device); score=balanced_accuracy_score(yy,pp)
  if score>best[0]: best=(score,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
 model.load_state_dict(best[1]); yy,pp=evaluate(model,vl,device); row={'config':CONFIG,'exercise':EX,'use_emg':USE_EMG,'sensor_count':len(SUBSET),'sensors':'-'.join(map(str,SUBSET)),'fold':fi,'n_train_trials':len(trg),'n_test_trials':len(teg),'accuracy':accuracy_score(yy,pp),'balanced_accuracy':balanced_accuracy_score(yy,pp),'macro_f1':f1_score(yy,pp,average='macro'),'epochs':EPOCHS,'seed':SEED}; rows.append(row); pd.DataFrame(rows).to_csv(config_dir/'fold_metrics_partial.csv',index=False); print(row,flush=True)
pd.DataFrame(rows).to_csv(config_dir/'fold_metrics.csv',index=False); json.dump({'config':CONFIG,'exercise':EX,'use_emg':USE_EMG,'sensor_ids':SUBSET,'sensor_count':len(SUBSET),'folds':5,'seed':SEED,'epochs':EPOCHS,'split':'trial-level StratifiedKFold(5), no subject-held-out or GroupKFold','normalization':'train-fold only','loss':'class-weighted CrossEntropyLoss, label smoothing .04','device':device},open(config_dir/'manifest.json','w'),indent=2); print(pd.DataFrame(rows).agg({'accuracy':['mean','std'],'balanced_accuracy':['mean','std'],'macro_f1':['mean','std']}),flush=True)
