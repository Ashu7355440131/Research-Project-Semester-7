"""Research prototype: biomechanical + motion feature ST-GCN with REBA regression and low/medium classification.
Usage: python train_v2.py --archive /mnt/data/uw_iom_corrected.zip --scores /mnt/data/ergonomic_risk_stgcn/data/reba_scores
Requires actual publisher REBA files. Does not derive labels from actions. 
"""
import argparse,json,random,sys,time
from pathlib import Path
from collections import Counter,defaultdict
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import f1_score,balanced_accuracy_score,confusion_matrix,mean_absolute_error,mean_squared_error,r2_score
from ergorisk.data import load_subjects,continuous_spans,resample_spans,fit_train_normalizer,SPLITS,reba_band
from ergorisk.train import make_windows
from ergorisk.model import GraphTemporalBlock,kinect_adjacency

OUT=Path(__file__).resolve().parent/'outputs'
SEED=20261122
NAMES=['trunk_vertical','neck_trunk','knee_left','knee_right','elbow_left','elbow_right','hip_left','hip_right','shoulder_left','shoulder_right','hand_height_left','hand_height_right','hip_asymmetry','shoulder_asymmetry','wrist_span','trunk_speed']

def cosine_angle(a,b):
    return np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)+1e-6)

def features_xyz(x):
    """Shape (F,25,3) assumed standard Kinect joint order, no labels used."""
    f=len(x)
    if f==0: return np.empty((0,len(NAMES)),np.float32)
    d=lambda a,b: x[:,a]-x[:,b]
    yaxis=np.zeros((f,3),np.float32);yaxis[:,1]=1
    torso=d(20,0); shoulder_l=d(4,20); shoulder_r=d(8,20)
    torso_len=np.maximum(np.linalg.norm(torso,axis=-1),0.15)
    ft=[cosine_angle(torso,yaxis),cosine_angle(d(2,1),torso),
        cosine_angle(d(12,13),d(14,13)),cosine_angle(d(16,17),d(18,17)),
        cosine_angle(d(4,5),d(6,5)),cosine_angle(d(8,9),d(10,9)),
        cosine_angle(d(0,12),d(13,12)),cosine_angle(d(0,16),d(17,16)),
        cosine_angle(d(5,4),d(20,4)),cosine_angle(d(9,8),d(20,8)),
        np.tanh((x[:,6,1]-x[:,20,1])/torso_len),np.tanh((x[:,10,1]-x[:,20,1])/torso_len),
        np.tanh((x[:,12,1]-x[:,16,1])*3),np.tanh((x[:,4,1]-x[:,8,1])*3),
        np.tanh(np.linalg.norm(d(6,10),axis=-1)/torso_len),
        np.zeros(f,np.float32)]
    if f>1: ft[-1][1:]=np.tanh(np.linalg.norm(np.diff(torso,axis=0),axis=-1)/0.1/3.0)
    out=np.stack(ft,axis=-1).astype(np.float32)
    return np.nan_to_num(out, nan=0,posinf=0,neginf=0)

def make_aug_streams(streams):
    new=[]
    for s in streams:
        f=s.copy(); x=s['x']
        vel=np.zeros_like(x)
        if len(x)>1: vel[1:]=np.diff(x,axis=0)/.1;vel[0]=vel[1]
        f['vel']=np.tanh(vel/3.0).astype(np.float32)
        f['feat']=features_xyz(x)
        new.append(f)
    return new

def windows_aug(streams,part,seq_len=32,stride=16):
    ws=[]
    for s in streams:
        if s['pid'] not in SPLITS[part] or len(s['x'])<2:continue
        n=len(s['y']); last=max(0,n-seq_len)
        starts=list(range(0,last+1,stride))
        if not starts or starts[-1]!=last:starts.append(last)
        for st in starts:
            end=min(st+seq_len,n)
            ws.append({'pid':s['pid'],'id':s['span_id'],'begin':st,'xyz':s['x'][st:end],
                       'vel':s['vel'][st:end],'feat':s['feat'][st:end],'target':s['y'][st:end]})
    return ws

class AugDataset(Dataset):
    def __init__(self,ws,mean,std,seq_len=32):
        self.ws=ws;self.mean=mean.reshape(1,1,3);self.std=std.reshape(1,1,3);self.seq_len=seq_len
    def __len__(self):return len(self.ws)
    def __getitem__(self,ix):
        w=self.ws[ix];n=len(w['target']);x=np.zeros((self.seq_len,25,6),np.float32)
        f=np.zeros((self.seq_len,len(NAMES)),np.float32);y=np.zeros(self.seq_len,np.float32)
        x[:n,:,:3]=(w['xyz']-self.mean)/self.std
        x[:n,:,3:]=w['vel'];f[:n]=w['feat'];y[:n]=w['target']
        m=np.zeros(self.seq_len,bool);m[:n]=True
        return torch.from_numpy(x),torch.from_numpy(f),torch.from_numpy(y),torch.from_numpy(m),ix

class RiskV2(nn.Module):
    def __init__(self,width=48,dropout=.20):
        super().__init__();self.register_buffer('adj',kinect_adjacency())
        self.blocks=nn.ModuleList([GraphTemporalBlock(6,width,dropout),GraphTemporalBlock(width,width,dropout),GraphTemporalBlock(width,width*2,dropout)])
        self.fusion=nn.Sequential(nn.Linear(width*2+len(NAMES),64),nn.ReLU(),nn.Dropout(dropout))
        self.reg=nn.Linear(64,1)
        self.risk=nn.Linear(64,2) # Low (REBA 2-3) and Medium (REBA 4-7); no Negligible seen in train
    def forward(self,pose,feats,mask):
        h=pose.permute(0,3,1,2)
        for b in self.blocks:h=b(h,self.adj,mask)
        h=h.mean(-1).transpose(1,2)
        h=self.fusion(torch.cat([h,feats],dim=-1))
        return self.reg(h).squeeze(-1),self.risk(h)

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(min(torch.get_num_threads(),4))

def evaluate(model,loader,ws):
    model.eval();d=defaultdict(lambda:[[],[],None,None])
    with torch.no_grad():
        for x,f,y,m,idx in loader:
            pr,cl=model(x,f,m); p=pr.numpy();c=cl.softmax(-1).numpy();y=y.numpy();m=m.numpy()
            for i,wi in enumerate(idx.tolist()):
                w=ws[wi];length=int(m[i].sum())
                for t in range(length):
                    z=d[(w['id'],w['begin']+t)]
                    z[0].append(float(p[i,t]));z[1].append(c[i,t]);z[2]=float(y[i,t]);z[3]=w['pid']
    rows=[]
    for (sid,t),z in sorted(d.items()):
        rows.append({'id':sid,'idx':t,'pid':z[3],'true':z[2],
          'pred':float(np.mean(z[0])),'p_medium':float(np.mean(np.asarray(z[1])[:,1]))})
    return rows

def scores(rows):
    t=np.asarray([r['true'] for r in rows]);p=np.clip([r['pred'] for r in rows],1,15)
    truebands=[reba_band(z) for z in t]
    clbands=['Medium' if r['p_medium']>=.5 else 'Low' for r in rows]
    regbands=[reba_band(z) for z in p]
    labels=['Negligible','Low','Medium','High','Very high']
    observed=['Negligible','Low','Medium'] if 'Negligible' in truebands else ['Low','Medium']
    m={ 'n_unique_frames':len(rows),'mae':float(np.mean(np.abs(t-p))),
        'rmse':float(np.sqrt(np.mean((t-p)**2))),
        'within1':float(np.mean(abs(t-p)<=1)),
        'score_round_acc':float(np.mean(np.rint(t)==np.rint(p))),
        'r2':float(r2_score(t,p)),
        'risk_accuracy_head':float(np.mean(np.array(truebands)==np.array(clbands))),
        'risk_macro_f1_head_observed':float(f1_score(truebands,clbands,labels=observed,average='macro',zero_division=0)),
        'risk_accuracy_regression':float(np.mean(np.array(truebands)==np.array(regbands))),
        'risk_macro_f1_regression_observed':float(f1_score(truebands,regbands,labels=observed,average='macro',zero_division=0)),
        'confusion_head':confusion_matrix(truebands,clbands,labels=observed).tolist(),
        'confusion_regression':confusion_matrix(truebands,regbands,labels=observed).tolist(),
        'classes_observed':observed,
        'per_pid_mae':{pid:float(np.mean([abs(np.clip(r['pred'],1,15)-r['true']) for r in rows if r['pid']==pid])) for pid in sorted(set(r['pid'] for r in rows))},
        'true_bands':dict(Counter(truebands)), 'pred_bands_head':dict(Counter(clbands))}
    return m

def train(argv=None):
    ap=argparse.ArgumentParser();ap.add_argument('--archive',default=str(Path(__file__).resolve().parent/'data/uw_iom_corrected.zip'));ap.add_argument('--scores',default=str(Path(__file__).resolve().parent/'data/reba_scores'));ap.add_argument('--epochs',type=int,default=28);ap.add_argument('--patience',type=int,default=7);ap.add_argument('--lr',type=float,default=.0008);ap.add_argument('--batch',type=int,default=64)
    args=ap.parse_args(argv);OUT.mkdir(exist_ok=True,parents=True);seed_all(SEED)
    ss,audit=load_subjects(args.archive,args.scores,print_audit=False)
    spans=continuous_spans(ss);streams=make_aug_streams(resample_spans(spans));mean,std=fit_train_normalizer(streams)
    ws={k:windows_aug(streams,k) for k in SPLITS}
    ds={k:AugDataset(ws[k],mean,std) for k in SPLITS}
    dl={k:DataLoader(ds[k],batch_size=args.batch,shuffle=(k=='train'),num_workers=0) for k in SPLITS}
    trlabels=np.concatenate([s['y'] for s in streams if s['pid'] in SPLITS['train']]);counts=Counter(reba_band(v) for v in trlabels)
    assert 'Negligible' not in counts and set(counts)=={'Low','Medium'},counts
    weights=np.array([1/np.sqrt(counts[k]) for k in ['Low','Medium']],dtype=np.float32); weights=weights/weights.mean();w=torch.tensor(weights)
    print('frames per split:',{k:sum(len(s['y']) for s in streams if s['pid'] in v) for k,v in SPLITS.items()},flush=True)
    print('windows:',{k:len(v) for k,v in ws.items()},'class counts train:',counts,'loss weights',weights,flush=True)
    net=RiskV2();opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.00015)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.55,patience=3)
    best=np.inf;best_s=None;best_epoch=0;stale=0;hist=[];tic=time.time()
    for ep in range(1,args.epochs+1):
        net.train();losses=[]
        for x,f,y,m,_ in dl['train']:
            opt.zero_grad();pr,cls=net(x,f,m)
            target=(y>=4).long()
            lossreg=nn.functional.smooth_l1_loss(pr[m],y[m])
            lossclass=nn.functional.cross_entropy(cls[m],target[m],weight=w)
            loss=lossreg+.25*lossclass
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step();losses.append(loss.item())
        valrows=evaluate(net,dl['val'],ws['val']);vm=scores(valrows)
        scheduler.step(vm['mae'])
        hist.append({'epoch':ep,'train_total_loss':float(np.mean(losses)),'val_mae':vm['mae'], 'val_risk_acc_head':vm['risk_accuracy_head'],'val_risk_macro_f1_head':vm['risk_macro_f1_head_observed']})
        print('epoch=%02d loss=%.4f val_MAE=%.4f val_ACC=%.3f val_F1=%.3f sec=%d'%(ep,np.mean(losses),vm['mae'],vm['risk_accuracy_head'],vm['risk_macro_f1_head_observed'],time.time()-tic),flush=True)
        if vm['mae']<best-1e-4:
            best=vm['mae'];best_s=deepcopy(net.state_dict());best_epoch=ep;stale=0
        else:
            stale+=1
            if stale>=args.patience: print('EARLY STOP',flush=True);break
    net.load_state_dict(best_s)
    valrows=evaluate(net,dl['val'],ws['val'])
    testrows=evaluate(net,dl['test'],ws['test'])
    val=scores(valrows);test=scores(testrows)
    torch.save({'model_state':best_s,'mean':mean,'std':std,'feature_names':NAMES,'joint_order_assumption':'Kinect v2 provisional', 'epoch':best_epoch,'risk_task':'REBA regression plus two-class Low/Medium head; no Negligible in training','split':SPLITS,'seq_len':32},OUT/'risk_v2_stgcn.pt')
    d={'model':'V2 STGCN xyz+vel+angles, shared backbone dual-head','best_epoch':best_epoch,'trained_epochs':len(hist),'seed':SEED,'train_counts':dict(counts),'windows':{k:len(ws[k]) for k in ws},'history':hist,'validation':val,'test':test,'baseline_test_report':'outputs/baseline_detailed_metrics.json'}
    (OUT/'metrics_v2.json').write_text(json.dumps(d,indent=2));(OUT/'test_v2_predictions.json').write_text(json.dumps(testrows));(OUT/'val_v2_predictions.json').write_text(json.dumps(valrows))
    print('FINAL',json.dumps({'best_epoch':best_epoch,'val':val,'test':test},indent=2),flush=True)
    return d

if __name__=='__main__':train()
