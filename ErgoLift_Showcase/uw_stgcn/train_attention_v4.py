"""Train participant-independent adaptive spatial-attention ST-GCN for UW-IOM REBA scores.
Original activity classes are used *only* for Parsa-style auxiliary supervision.
Paper-guided experimental adaptation, not exact reproduction. Validation selects checkpoint;
test evaluated only once after selection. Published REBA targets are never inferred from actions.
"""
from __future__ import annotations
import argparse, json, time, random
from pathlib import Path
from collections import Counter, defaultdict
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, balanced_accuracy_score
from train_paper_multitask import MultiData
from train_v2 import make_aug_streams, windows_aug, seed_all, NAMES
from ergorisk.data import (load_subjects, continuous_spans, resample_spans, fit_train_normalizer,
                            SPLITS,reba_band)
from train_paper_multitask import PaperMultiTask,eval_model

ROOT=Path(__file__).resolve().parent
LABELS=['Negligible','Low','Medium','High','Very high']
class AttentionPaperSTGCN(PaperMultiTask):
    """Adaptive edge gates and frame-local spatial attention, preserving 25-joint graph.

    Gating begins at zero delta; attention begins at uniform pooling, exactly matching
    the pretrained multitask ST-GCN on initialization.
    """
    def __init__(self,width=48,dropout=.20):
        super().__init__(width,dropout)
        self.edge_logits=nn.Parameter(torch.zeros(25,25))
        self.joint_attn=nn.Linear(width*2,1)
        nn.init.zeros_(self.joint_attn.weight)
        nn.init.zeros_(self.joint_attn.bias)
    def forward(self,pose,feats,mask):
        m=mask[:,None,:,None].to(pose.dtype)
        # Preserve original graph: no creation of unknown anatomical bone edges.
        symmetric=(self.edge_logits+self.edge_logits.T)*.5
        adj=self.adj*(1.0 + .5*torch.tanh(symmetric))
        h=pose.permute(0,3,1,2)*m
        for block in self.blocks:
            h=block(h,adj,mask)
        z=h.permute(0,2,3,1) # B,T,V,C
        logits=self.joint_attn(z).squeeze(-1) # B,T,V
        attention=torch.softmax(logits,dim=-1)
        pooled=(z*attention.unsqueeze(-1)).sum(dim=2)
        fused=self.fusion(torch.cat((pooled,feats),dim=-1))
        fused=fused*mask.unsqueeze(-1).to(fused.dtype)
        return self.reg(fused).squeeze(-1),self.risk(fused),self.activity(fused)

def metrics(rows,kind='head'):
    t=np.array([r['true'] for r in rows],dtype=np.float64)
    p=np.clip([r['pred'] for r in rows],1,15)
    actual=np.array([reba_band(z) for z in t])
    pred=np.array([('Medium' if r['p_medium']>=.5 else 'Low') for r in rows]) if kind=='head' else np.array([reba_band(z) for z in p])
    result={'n_frames':int(len(rows)),'mae':float(np.mean(np.abs(t-p))),
            'rmse':float(np.sqrt(np.mean((t-p)**2))),
            'risk_accuracy':float(accuracy_score(actual,pred)),
            'macro_f1_all_5_bands':float(f1_score(actual,pred,labels=LABELS,average='macro',zero_division=0)),
            'macro_f1_observed_3_bands':float(f1_score(actual,pred,labels=LABELS[:3],average='macro',zero_division=0)),
            'balanced_accuracy_observed':float(balanced_accuracy_score(actual,pred)),
            'confusion_5_bands':confusion_matrix(actual,pred,labels=LABELS).tolist(),
            'true_bands':dict(Counter(actual)),
            'pred_bands':dict(Counter(pred)),
            'by_pid':{pid:{'n':sum(r['pid']==pid for r in rows),
                'mae':float(np.mean([abs(r['pred']-r['true']) for r in rows if r['pid']==pid])),
                'accuracy':float(np.mean([(('Medium' if r['p_medium']>=.5 else 'Low') if kind=='head' else reba_band(r['pred']))==reba_band(r['true']) for r in rows if r['pid']==pid]))}
                for pid in sorted(set(r['pid'] for r in rows))}}
    return result

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',default='/mnt/data/uw_iom_corrected.zip')
    parser.add_argument('--scores',default='/mnt/data/ergonomic_risk_v3/data/reba_scores')
    parser.add_argument('--warm-start',default=str(ROOT/'inputs/paper_multitask_stgcn.pt'))
    parser.add_argument('--epochs',type=int,default=16)
    parser.add_argument('--patience',type=int,default=5)
    parser.add_argument('--seed',type=int,default=20261122)
    parser.add_argument('--batch',type=int,default=64)
    parser.add_argument('--lr',type=float,default=.00022)
    parser.add_argument('--seq-len',type=int,default=32)
    parser.add_argument('--out',default=str(ROOT/'outputs'))
    a=parser.parse_args()
    seed_all(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('TRAINING DEVICE:', device, flush=True)
    torch.set_num_threads(4)
    tic=time.time()
    ss,audit=load_subjects(a.archive,a.scores,print_audit=False)
    streams=make_aug_streams(resample_spans(continuous_spans(ss)))
    mean,std=fit_train_normalizer(streams)
    windows={k:windows_aug(streams,k,seq_len=a.seq_len,stride=a.seq_len//2) for k in SPLITS}
    sources={s['span_id']:s for s in streams}
    for part in windows:
        for w in windows[part]:
            w['activity']=sources[w['id']]['activity'][w['begin']:w['begin']+len(w['target'])]
            assert len(w['activity'])==len(w['target'])
    ds={k:MultiData(windows[k],mean,std,seq_len=a.seq_len) for k in SPLITS}
    loaders={k:DataLoader(ds[k],batch_size=a.batch,shuffle=(k=='train'),num_workers=0) for k in SPLITS}
    train_y=np.concatenate([s['y'] for s in streams if s['pid'] in SPLITS['train']]);counts=Counter(reba_band(v) for v in train_y)
    assert set(counts)=={'Low','Medium'},counts
    clw=np.array([1/np.sqrt(counts[k]) for k in ('Low','Medium')],np.float32);clw=clw/clw.mean()
    ac=np.concatenate([s['activity'] for s in streams if s['pid'] in SPLITS['train']]);ac_count=np.bincount(ac.astype(int),minlength=17)
    aux_w=(ac_count+1)**(-.3);aux_w=np.clip(aux_w/aux_w.mean(),.25,3.)
    class_weights=torch.tensor(clw,device=device)
    activity_weights=torch.tensor(aux_w,dtype=torch.float32,device=device)
    net=AttentionPaperSTGCN().to(device)
    ck=torch.load(a.warm_start,map_location='cpu',weights_only=False)
    assert np.allclose(mean,ck['mean']) and np.allclose(std,ck['std']),'pretrained normalizer mismatch'
    msg=net.load_state_dict(ck['model_state'],strict=False)
    assert set(msg.missing_keys)=={'edge_logits','joint_attn.weight','joint_attn.bias'} and not msg.unexpected_keys, str(msg)
    optimizer=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.0003)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.55,patience=2)
    best_mae=float('inf');best_state=None;best_epoch=None;stale=0;history=[]
    print('DATA', {k:len(windows[k]) for k in windows}, 'train bands',dict(counts),'initial epoch',ck['epoch'],flush=True)
    for ep in range(1,a.epochs+1):
        net.train();running=[]
        for x,f,y,mask,activity,_ in loaders['train']:
            x=x.to(device); f=f.to(device); y=y.to(device)
            mask=mask.to(device); activity=activity.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred,risks,actions=net(x,f,mask)
            reg=nn.functional.smooth_l1_loss(pred[mask],y[mask])
            band=nn.functional.cross_entropy(risks[mask],(y[mask]>=4).long(),weight=class_weights)
            act=nn.functional.cross_entropy(actions[mask],activity[mask],weight=activity_weights)
            loss=reg+.30*band+.08*act
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1)
            optimizer.step()
            running.append(loss.item())
        val_rows,_=eval_model(net,loaders['val'],windows['val'])
        val_head=metrics(val_rows,'head');val_reg=metrics(val_rows,'regression')
        sched.step(val_head['mae'])
        history.append({'epoch':ep,'loss':float(np.mean(running)),'val_mae':val_head['mae'],
                        'val_head_accuracy':val_head['risk_accuracy'],'val_head_macro_f1_3':val_head['macro_f1_observed_3_bands'],
                        'val_reg_accuracy':val_reg['risk_accuracy']})
        print(f"EPOCH {ep:02d} train={np.mean(running):.4f} val_MAE={val_head['mae']:.4f} head_acc={val_head['risk_accuracy']:.4f} macroF1={val_head['macro_f1_observed_3_bands']:.4f} reg_acc={val_reg['risk_accuracy']:.4f} elapsed={time.time()-tic:.0f}s",flush=True)
        # Predeclared checkpoint selector: lowest validation MAE, not test performance.
        if val_head['mae']<best_mae-0.0001:
            best_mae=val_head['mae'];best_epoch=ep;best_state=deepcopy(net.state_dict());stale=0
        else:
            stale+=1
            if stale>=a.patience:
                print('EARLY STOP',flush=True);break
    net.load_state_dict(best_state)
    val_rows,_=eval_model(net,loaders['val'],windows['val'])
    # Held out final test: run after fixed checkpoint selection.
    test_rows,_=eval_model(net,loaders['test'],windows['test'])
    vhead=metrics(val_rows,'head');vreg=metrics(val_rows,'regression')
    thead=metrics(test_rows,'head');treg=metrics(test_rows,'regression')
    OUT=Path(a.out);OUT.mkdir(parents=True,exist_ok=True)
    torch.save({'model_state':best_state,'mean':mean,'std':std,'epoch':best_epoch,'split':SPLITS,
                'seq_len':a.seq_len,'type':'adaptive-edge spatial-attention STGCN REBA + auxiliary activity',
                'seed':a.seed,'source_checkpoint':str(a.warm_start)},OUT/'attention_stgcn_v4.pt')
    result={'model':'attention-adaptive ST-GCN, published REBA primary + auxiliary activity',
            'selection':'lowest validation REBA MAE','best_epoch':best_epoch,'epochs_trained':len(history),'history':history,
            'validation':{'head':vhead,'regression':vreg},'test':{'head':thead,'regression':treg},
            'participant_split':SPLITS,'train_score_counts':dict(counts),'data_audit':{'participants':len(audit),'labeled_frames':int(sum(x['labeled_frames'] for x in audit))},
            'elapsed_s':float(time.time()-tic),'limitations':['no REBA 8-15','no REBA 1 training examples','previous test split reused in historical reports','Kinect-only evaluation']}
    (OUT/'v4_metrics.json').write_text(json.dumps(result,indent=2))
    (OUT/'v4_test_predictions.json').write_text(json.dumps(test_rows))
    (OUT/'v4_val_predictions.json').write_text(json.dumps(val_rows))
    print('FINAL',json.dumps({'best_epoch':best_epoch,'val_head':{k:vhead[k] for k in ['mae','risk_accuracy','macro_f1_observed_3_bands']},'test_head':{k:thead[k] for k in ['mae','risk_accuracy','macro_f1_observed_3_bands']},'test_reg':{k:treg[k] for k in ['mae','risk_accuracy','macro_f1_observed_3_bands']}},indent=2),flush=True)
if __name__=='__main__':main()
