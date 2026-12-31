"""Paper-guided ST-GCN: published REBA regression + auxiliary activity segmentation.
Consistent with Parsa & Banerjee (WACV 2021) multi-task intent, using Yan et al.'s
ST-GCN backbone rather than claiming exact architectural reproduction.

No test participant accessed for training, early stopping, or selection.
"""
from __future__ import annotations
import os,sys,json,time,random,argparse
from copy import deepcopy
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train_v2 import RiskV2, windows_aug, make_aug_streams, AugDataset, scores, evaluate, seed_all
from ergorisk.data import load_subjects,continuous_spans,resample_spans,fit_train_normalizer,SPLITS,reba_band

OUT=Path(__file__).resolve().parent/'outputs'
DATA=Path(__file__).resolve().parent/'data'
class PaperMultiTask(RiskV2):
    def __init__(self,width=48,dropout=.20):
        super().__init__(width,dropout)
        self.activity=nn.Linear(64,17)
    def forward(self,pose,feats,mask):
        h=pose.permute(0,3,1,2)
        for block in self.blocks: h=block(h,self.adj,mask)
        h=h.mean(dim=-1).transpose(1,2)
        h=self.fusion(torch.cat([h,feats],dim=-1))
        return self.reg(h).squeeze(-1),self.risk(h),self.activity(h)

class MultiData(AugDataset):
    def __getitem__(self,ix):
        x,f,y,m,_=super().__getitem__(ix)
        w=self.ws[ix]; z=np.full(self.seq_len,-100,dtype=np.int64)
        z[:len(w['activity'])]=w['activity'].astype(np.int64)
        return x,f,y,m,torch.from_numpy(z),ix

def eval_model(model,dl,ws):
    model.eval(); from collections import defaultdict
    rows=defaultdict(lambda:[[],[],None,None]);hits=0;count=0
    with torch.no_grad():
        for x,f,y,m,ac,indices in dl:
            device = next(model.parameters()).device
            x=x.to(device); f=f.to(device); m=m.to(device); ac=ac.to(device)
            pr,cl,aux=model(x,f,m)
            probs=cl.softmax(-1).detach().cpu().numpy()
            pre=pr.detach().cpu().numpy()
            t=y.detach().cpu().numpy(); mask=m.detach().cpu().numpy()
            hits+=((aux.argmax(-1)==ac)&m).sum().item();count+=m.sum().item()
            for i,wi in enumerate(indices.tolist()):
                w=ws[wi];length=int(mask[i].sum())
                for j in range(length):
                    z=rows[(w['id'],w['begin']+j)]
                    z[0].append(float(pre[i,j]));z[1].append(probs[i,j]);z[2]=float(t[i,j]);z[3]=w['pid']
    out=[]
    for (sid,t),z in sorted(rows.items()):
        out.append({'id':sid,'idx':t,'pid':z[3],'true':z[2],
                    'pred':float(np.mean(z[0])),'p_medium':float(np.mean(np.asarray(z[1])[:,1]))})
    return out,float(hits/max(count,1))

def seed(s): seed_all(s)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--epochs',type=int,default=18);ap.add_argument('--patience',type=int,default=6)
    ap.add_argument('--aux-weight',type=float,default=.10);ap.add_argument('--warm-start',action='store_true');ap.add_argument('--seed',type=int,default=20261123)
    args=ap.parse_args();OUT.mkdir(exist_ok=True,parents=True);seed(args.seed)
    ss,_=load_subjects(DATA/'uw_iom_corrected.zip',DATA/'reba_scores',print_audit=False)
    streams=make_aug_streams(resample_spans(continuous_spans(ss)));mean,std=fit_train_normalizer(streams)
    ws={k:windows_aug(streams,k) for k in SPLITS}
    source={s['span_id']:s for s in streams}
    for part in ws:
        for w in ws[part]:
            w['activity']=source[w['id']]['activity'][w['begin']:w['begin']+len(w['target'])]
            assert len(w['activity'])==len(w['target']) and np.all((w['activity']>=0)&(w['activity']<17))
    ds={k:MultiData(ws[k],mean,std) for k in SPLITS}
    dl={k:DataLoader(ds[k],batch_size=64,shuffle=(k=='train'),num_workers=0) for k in SPLITS}
    train_y=np.concatenate([s['y'] for s in streams if s['pid'] in SPLITS['train']]);count=Counter(reba_band(z) for z in train_y)
    assert set(count)=={'Low','Medium'},count
    weights=np.array([1/np.sqrt(count[k]) for k in ['Low','Medium']],np.float32);weights/=weights.mean()
    ac=np.concatenate([s['activity'] for s in streams if s['pid'] in SPLITS['train']]);ac_count=np.bincount(ac.astype(int),minlength=17)
    ac_w=(ac_count+1)**(-.3);ac_w=np.clip(ac_w/ac_w.mean(),.25,3.)
    w=torch.from_numpy(weights);aw=torch.tensor(ac_w,dtype=torch.float32)
    model=PaperMultiTask()
    if args.warm_start:
        ck=torch.load(Path(__file__).resolve().parent/'outputs/risk_v2_stgcn.pt',map_location='cpu',weights_only=False)
        assert np.allclose(mean,ck['mean']) and np.allclose(std,ck['std']),'normalizer mismatch'
        msg=model.load_state_dict(ck['model_state'],strict=False)
        assert set(msg.missing_keys)=={'activity.weight','activity.bias'} and not msg.unexpected_keys,msg
        print('warm-started from existing V2 validation-selected epoch',ck['epoch'],flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.00035 if args.warm_start else .00075,weight_decay=.00025)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.6,patience=3)
    best=np.inf;state=None;bestep=0;stale=0;hist=[];tic=time.time()
    print('counts',dict(count),'action',ac_count.tolist(), 'train_windows',len(ws['train']),flush=True)
    for ep in range(1,args.epochs+1):
        model.train();losses=[]
        for x,f,y,m,ac,idx in dl['train']:
            opt.zero_grad();pr,cl,aux=model(x,f,m)
            reg=nn.functional.smooth_l1_loss(pr[m],y[m]);risk=nn.functional.cross_entropy(cl[m],(y[m]>=4).long(),weight=w)
            action=nn.functional.cross_entropy(aux[m],ac[m],weight=aw)
            loss=reg+.25*risk+args.aux_weight*action
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();losses.append(float(loss))
        rows,actacc=eval_model(model,dl['val'],ws['val']);met=scores(rows)
        scheduler.step(met['mae'])
        hist.append({'epoch':ep,'train_loss':float(np.mean(losses)),'val_mae':met['mae'],'val_acc_reg':met['risk_accuracy_regression'],'val_acc_head':met['risk_accuracy_head'],'val_macro_f1_reg':met['risk_macro_f1_regression_observed'],'val_activity_acc_aux':actacc})
        print(f'EPOCH {ep:02d} val_MAE={met["mae"]:.4f} riskRegACC={met["risk_accuracy_regression"]:.4f} riskHeadACC={met["risk_accuracy_head"]:.4f} activityAux={actacc:.3f} train={np.mean(losses):.4f} sec={time.time()-tic:.0f}',flush=True)
        if met['mae']<best-1e-4:
            best=met['mae'];bestep=ep;state=deepcopy(model.state_dict());stale=0
        else:
            stale+=1
            if stale>=args.patience: print('EARLY STOP',flush=True);break
    model.load_state_dict(state)
    val_rows,val_act=eval_model(model,dl['val'],ws['val']);test_rows,test_act=eval_model(model,dl['test'],ws['test'])
    val=scores(val_rows);test=scores(test_rows)
    file=OUT/'paper_multitask_stgcn.pt'
    torch.save({'model_state':state,'mean':mean,'std':std,'split':SPLITS,'epoch':bestep,'seq_len':32,'action_head_for_auxiliary':True,'aux_weight':args.aux_weight,'warm_start':args.warm_start},file)
    (OUT/'paper_multitask_test_predictions.json').write_text(json.dumps(test_rows))
    (OUT/'paper_multitask_val_predictions.json').write_text(json.dumps(val_rows))
    result={'model':'ST-GCN multitask with REBA regression and auxiliary 17-class activity segmentation (not primary task)',
            'warm_start':args.warm_start,'best_epoch':bestep,'epochs_trained':len(hist),'history':hist,'validation':val,'test':test,
            'val_aux_activity_accuracy':val_act,'test_aux_activity_accuracy':test_act,'split':SPLITS,'elapsed_sec':round(time.time()-tic,2)}
    (OUT/'paper_multitask_results.json').write_text(json.dumps(result,indent=2))
    print('FINAL',json.dumps({'best_epoch':bestep,'validation':{'mae':val['mae'],'acc_reg':val['risk_accuracy_regression']},'test':{'mae':test['mae'],'acc_reg':test['risk_accuracy_regression'],'acc_head':test['risk_accuracy_head'],'macro_f1_reg':test['risk_macro_f1_regression_observed']}},indent=2),flush=True)
if __name__=='__main__':main()
