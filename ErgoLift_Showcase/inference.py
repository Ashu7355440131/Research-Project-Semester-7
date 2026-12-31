"""Local research showcase. No labels or person IDs enter the network."""
from pathlib import Path
import sys, io, json, math, zipfile, tempfile, urllib.request
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
sys.path.insert(0,str(BASE/'uw_stgcn'))
import physics_engine as pe
from train_physics_stgcn import CausalPhysicsSTGCN, build_normalized_adjacency
from train_attention_v4 import AttentionPaperSTGCN
from train_v2 import features_xyz, NAMES
from ergorisk.data import EDGES

torch.set_num_threads(min(4,torch.get_num_threads()))
CK=torch.load(BASE/'model/attention_stgcn_v4.pt',map_location='cpu',weights_only=False) # bundled trusted checkpoint only
NET=AttentionPaperSTGCN(); NET.load_state_dict(CK['model_state'],strict=True); NET.eval()
T=int(CK['seq_len']); MEAN=np.asarray(CK['mean']); STD=np.asarray(CK['std'])
MP_EDGES=[(11,12),(11,13),(13,15),(15,17),(15,19),(15,21),(12,14),(14,16),(16,18),(16,20),(16,22),(11,23),(12,24),(23,24),(23,25),(25,27),(27,29),(29,31),(24,26),(26,28),(28,30),(30,32),(27,31),(28,32),(7,8),(0,7),(0,8)]

def angle(a,b):
    d=np.linalg.norm(a)*np.linalg.norm(b)
    return None if not np.isfinite(d) or d<1e-7 else round(float(np.degrees(np.arccos(np.clip(np.dot(a,b)/d,-1,1)))),1)

def clean(obj):
    if isinstance(obj,np.ndarray): return clean(obj.tolist())
    if isinstance(obj,(list,tuple)): return [clean(v) for v in obj]
    if isinstance(obj,dict): return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,np.generic): return clean(obj.item())
    if isinstance(obj,float) and not np.isfinite(obj): return None
    return obj

def infer_centered(x):
    """Exact V4 position normalization, velocities, features and overlap averaging."""
    x=np.asarray(x,np.float32); n=len(x)
    if n<2: return np.full(n,np.nan),np.full(n,np.nan)
    vel=np.zeros_like(x);vel[1:]=np.diff(x,axis=0)/.1;vel[0]=vel[1]
    vel=np.tanh(vel/3).astype(np.float32); f=features_xyz(x)
    last=max(0,n-T); starts=list(range(0,last+1,T//2));
    if starts[-1]!=last: starts.append(last)
    ps=np.zeros(n); cs=np.zeros(n); count=np.zeros(n)
    with torch.inference_mode():
        for k in range(0,len(starts),32):
            ss=starts[k:k+32]; a=np.zeros((len(ss),T,25,6),np.float32); b=np.zeros((len(ss),T,len(NAMES)),np.float32); m=np.zeros((len(ss),T),bool)
            for j,s in enumerate(ss):
                l=min(n-s,T); a[j,:l,:,:3]=(x[s:s+l]-MEAN)/STD; a[j,:l,:,3:]=vel[s:s+l]; b[j,:l]=f[s:s+l];m[j,:l]=True
            p,c,_=NET(torch.from_numpy(a),torch.from_numpy(b),torch.from_numpy(m)); p=p.numpy();c=c.softmax(-1).numpy()[...,1]
            for j,s in enumerate(ss):
                l=int(m[j].sum());ps[s:s+l]+=p[j,:l];cs[s:s+l]+=c[j,:l];count[s:s+l]+=1
    return ps/count,cs/count

def contiguous(t,valid,gap=.30):
    start=None
    for i in range(len(t)):
        if start is not None and (not valid[i] or t[i]-t[i-1]>gap):
            yield start,i;start=None
        if valid[i] and start is None:start=i
    if start is not None:yield start,len(t)

def resample(x,t):
    grid=t[0]+np.arange(1+int(np.floor((t[-1]-t[0])*10+1e-9)))/10
    grid=grid[grid<=t[-1]+1e-9]
    xyz=np.stack([np.interp(grid,t,x[:,j,c]) for j in range(25) for c in range(3)],axis=1).reshape(-1,25,3).astype(np.float32)
    return grid,xyz-xyz[:,0:1]

def bands(p):return ['Medium' if v>=.5 else 'Low' if np.isfinite(v) else None for v in p]

def kinect_geometry(x):
    return [{'trunk':angle(a[20]-a[0],np.array([0,1,0])), 'knee':None if (v:=angle(a[16]-a[17],a[18]-a[17])) is None else round(180-v,1),'elbow':angle(a[8]-a[9],a[10]-a[9]),'side':'right'} for a in x]

def analyze_kinect(source, label='Kinect upload', weight_kg=12.0):
    with np.load(source,allow_pickle=False) as a:
        if not {'skeleton_xyz_m','timestamps_s'}.issubset(a.files):raise ValueError('Expected skeleton_xyz_m (F,25,3) and timestamps_s (F,) in Kinect NPZ.')
        x=np.asarray(a['skeleton_xyz_m'],np.float32);t=np.asarray(a['timestamps_s'],float)
        if x.ndim!=3 or x.shape[1:]!=(25,3) or t.shape!=(len(x),) or len(x)<2 or len(x)>30000:raise ValueError('Invalid skeleton shape or size (2–30,000 frames).')
        if not (np.isfinite(x).all() and np.isfinite(t).all() and np.all(np.diff(t)>0)):raise ValueError('Coordinates/timestamps must be finite; timestamps must increase.')
        truth=np.asarray(a['reba'],float) if 'reba' in a.files else None
        if truth is not None and truth.shape!=t.shape: truth=None
    frames=[]; time=[]; score=[]; prob=[]; target=[]
    for s,e in contiguous(t,np.ones(len(t),bool)):
        g,z=resample(x[s:e],t[s:e]);p,c=infer_centered(z);frames.extend(z);time.extend(g-t[0]);score.extend(np.clip(p,1,15));prob.extend(c)
        if truth is not None:
            nearest=np.abs(t[s:e,None]-g[None,:]).argmin(axis=0) if len(g)<5000 else np.searchsorted(t[s:e],g).clip(0,e-s-1)
            target.extend(truth[s:e][nearest])
    if not frames:raise ValueError('No usable samples')
    z=np.asarray(frames); p=np.asarray(prob); scored=int(np.isfinite(p).sum())
    pts15=z[:,KINECT_TO_15_IDX,:]
    v5_li,v5_risk,v5_probs=infer_v5_sequence(pts15,float(weight_kg),dt=0.1)
    return clean(dict(kind='kinect',title=label,times=np.array(time),joints=z,edges=EDGES,visibility=np.ones(z.shape[:2]),scores=np.array(score),p_medium=p,bands=bands(p),v5_li=v5_li,v5_risk=v5_risk,v5_probs=v5_probs,truth=target if truth is not None else None,geometry=kinect_geometry(z),coverage=1.0,scored=scored,n_samples=len(z),notice='Kinect-domain V4 estimates REBA + Low/Medium; 15-joint Weight-Aware V5 estimates AI LI & Safe/Warning/High Risk for the configured load.'))

def map_mp(w):
    """Approximate, UNVALIDATED 33-to-25 representation bridge for demonstration only."""
    z=np.empty((len(w),25,3),np.float32); z[:,0]=(w[:,23]+w[:,24])/2; z[:,20]=(w[:,11]+w[:,12])/2; z[:,1]=(z[:,0]+z[:,20])/2
    z[:,3]=(w[:,7]+w[:,8])/2;z[:,2]=z[:,20]*.65+z[:,3]*.35
    for k,j in {4:11,5:13,6:15,7:19,8:12,9:14,10:16,11:20,12:23,13:25,14:27,15:31,16:24,17:26,18:28,19:32,21:19,22:21,23:20,24:22}.items(): z[:,k]=w[:,j]
    # approximate axis conversion; not a calibrated camera transform
    z*=np.array([-1,-1,1],np.float32)
    return z

def rgb_geometry(w,v):
    result=[]
    for a,b in zip(w,v):
        valid=lambda inds: all(b[i]>=.5 and np.isfinite(a[i]).all() for i in inds)
        # Choose best visible side independently of the score.
        sides=[('left',[11,13,15,23,25,27]),('right',[12,14,16,24,26,28])]; name,j=max(sides,key=lambda q:float(np.mean(b[q[1]])))
        sh,el,wr,h,k,an=j
        trunk=angle(a[sh]-a[h],np.array([0,-1,0])) if valid([sh,h]) else None
        knee=angle(a[h]-a[k],a[an]-a[k]) if valid([h,k,an]) else None
        elbow=angle(a[sh]-a[el],a[wr]-a[el]) if valid([sh,el,wr]) else None
        result.append(dict(trunk=trunk,knee=None if knee is None else round(180-knee,1),elbow=elbow,side=name))
    return result

def analyze_rgb_npz(source, title='RGB pose', experimental=False, weight_kg=10.0):
    with np.load(source,allow_pickle=False) as a:
        t=np.asarray(a['timestamps_s'],float); x=np.asarray(a['pose_normalized'],np.float32);w=np.asarray(a['pose_world_estimated'],np.float32);v=np.asarray(a['visibility'],np.float32)
    if len(t)<1 or len(t)>30000 or x.shape!=(len(t),33,3) or w.shape!=x.shape or v.shape!=(len(t),33) or not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('Invalid MediaPipe pose archive')
    found=np.isfinite(x).all(axis=(1,2)); essential=[7,8,11,12,13,14,15,16,19,20,21,22,23,24,25,26,27,28,31,32]
    ok=found & np.isfinite(w).all(axis=(1,2)) & (v[:,essential]>=.5).all(axis=1)
    p=np.full(len(t),np.nan);c=p.copy()
    v5_li=np.full(len(t),np.nan); v5_risk=['Occluded']*len(t); v5_probs=[None]*len(t)
    # Run V5 on contiguous valid RGB 15-joint segments
    pts15_all=w[:,MP_TO_15_IDX,:]*np.array([-1.0,-1.0,-1.0],dtype=np.float32)
    for s,e in contiguous(t,ok):
        if e-s<2:continue
        seg=pts15_all[s:e]
        hip=0.5*(seg[:,7:8,:]+seg[:,8:9,:])
        seg=seg-hip
        dt_est=float(np.median(np.diff(t[s:e]))) if (e-s)>1 else 0.1
        li_s,rk_s,pr_s=infer_v5_sequence(seg,float(weight_kg),dt=max(dt_est,0.03))
        v5_li[s:e]=li_s
        for idx_k in range(s,e):
            v5_risk[idx_k]=rk_s[idx_k-s]
            v5_probs[idx_k]=[round(float(val),4) for val in pr_s[idx_k-s]]
    if experimental:
        mapped=map_mp(w)
        for s,e in contiguous(t,ok):
            if e-s<2:continue
            g,z=resample(mapped[s:e],t[s:e]); pred,prob=infer_centered(z)
            if len(g)<2:continue
            # Display only at input samples within the predicted time range, no extrapolation.
            sel=np.arange(s,e)[t[s:e]<=g[-1]+1e-9]
            p[sel]=np.interp(t[sel],g,np.clip(pred,1,15));c[sel]=np.interp(t[sel],g,prob)
    return clean(dict(kind='rgb',title=title,times=t-t[0],joints=x,world_joints=w,edges=MP_EDGES,visibility=v,scores=p,p_medium=c,bands=bands(c),v5_li=v5_li,v5_risk=v5_risk,v5_probs=v5_probs,truth=None,geometry=rgb_geometry(w,v),coverage=float(found.mean()),scored=int(ok.sum()),eligible=int(ok.sum()),n_samples=len(t),experimental=experimental,notice='RGB geometry is estimated, not independently validated. Weight-Aware V5 runs on 15-joint world pose; toggle Experimental RGB ST-GCN v4 for Kinect-mapped REBA preview. Occluded frames are suppressed.'))

def extract_video(path, dest):
    try:import cv2,mediapipe as mp
    except ImportError as e:raise ValueError('For new video uploads install requirements-video.txt, then restart the app. Bundled samples work without MediaPipe.') from e
    task=BASE/'model/pose_landmarker_lite.task'
    if not task.exists():
        url='https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'
        with urllib.request.urlopen(url,timeout=60) as response: task.write_bytes(response.read())
    opt=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(task)),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=1)
    cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not np.isfinite(fps) or fps<1:cap.release();raise ValueError('Video could not be decoded.')
    ts=[];norm=[];world=[];vis=[];i=0;next_t=0.;last_ms=-1
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(opt) as lm:
            while True:
                ok,im=cap.read()
                if not ok:break
                t=i/fps;i+=1
                if t>180:raise ValueError('Use a clip no longer than 3 minutes.')
                if t+.5/fps<next_t:continue
                next_t+=.1;ms=max(last_ms+1,round(t*1000));last_ms=ms
                im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);r=lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(im)),ms)
                a=np.full((33,3),np.nan,np.float32);b=a.copy();v=np.zeros(33,np.float32)
                if r.pose_landmarks:a=np.array([[q.x,q.y,q.z] for q in r.pose_landmarks[0]],np.float32);v=np.array([q.visibility for q in r.pose_landmarks[0]],np.float32)
                if r.pose_world_landmarks:b=np.array([[q.x,q.y,q.z] for q in r.pose_world_landmarks[0]],np.float32)
                ts.append(t);norm.append(a);world.append(b);vis.append(v)
    finally:cap.release()
    if not ts:raise ValueError('No video frames decoded')
    np.savez_compressed(dest,timestamps_s=ts,pose_normalized=norm,pose_world_estimated=world,visibility=vis)
    return dest


def infer_live_sequence(
    timestamps_s,
    world_landmarks,
    visibility,
    weight_kg=12.0,
    strict_full_body=True,
):
    """Run ST-GCN V4 + Weight-Aware ST-GCN V5 inference on a live MediaPipe 3D world-landmark window."""
    t = np.asarray(timestamps_s, dtype=float)
    w = np.asarray(world_landmarks, dtype=np.float32)
    v = np.asarray(visibility, dtype=np.float32)
    if len(t) < 2 or len(t) > 128 or w.shape != (len(t), 33, 3) or v.shape != (len(t), 33):
        raise ValueError('Invalid live pose sequence shape (expected 2-128 frames of 33 landmarks).')
    if not (np.isfinite(t).all() and np.all(np.diff(t) > 0)):
        raise ValueError('Timestamps must be finite and strictly increasing.')
    essential = (
        [7, 8, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32]
        if strict_full_body
        else [11, 12, 15, 16, 23, 24]
    )
    ok = np.isfinite(w).all(axis=(1, 2)) & (v[:, essential] >= 0.5).all(axis=1)
    if int(ok.sum()) < 2 or not ok[-1]:
        return clean({
            'eligible': False, 'score': None, 'p_medium': None, 'band': None, 'n_valid': int(ok.sum()),
            'v5': {'eligible': False, 'risk': 'Occluded', 'li': None, 'probs': None},
        })
    # Use the latest contiguous valid segment ending at the current frame
    start = len(ok) - 1
    while start > 0 and ok[start - 1] and (t[start] - t[start - 1]) <= 0.35:
        start -= 1
    if len(t) - start < 2:
        return clean({
            'eligible': False, 'score': None, 'p_medium': None, 'band': None, 'n_valid': int(ok.sum()),
            'v5': {'eligible': False, 'risk': 'Occluded', 'li': None, 'probs': None},
        })
    # V4 Kinect-bridge inference
    mapped = map_mp(w[start:])
    g, z = resample(mapped, t[start:])
    if len(g) < 2:
        return clean({
            'eligible': False, 'score': None, 'p_medium': None, 'band': None, 'n_valid': int(ok.sum()),
            'v5': {'eligible': False, 'risk': 'Occluded', 'li': None, 'probs': None},
        })
    pred, prob = infer_centered(z)
    latest_score = float(np.clip(pred[-1], 1, 15))
    latest_prob = float(prob[-1])

    # V5 15-joint weight-aware ST-GCN inference (resample onto 10 Hz Y-up hip-centered coordinates)
    pts15_raw = w[start:][:, MP_TO_15_IDX, :] * np.array([-1.0, -1.0, -1.0], dtype=np.float32)
    t_seg = t[start:]
    grid_v5 = t_seg[0] + np.arange(1 + int(np.floor((t_seg[-1] - t_seg[0]) * 10.0 + 1e-9))) / 10.0
    grid_v5 = grid_v5[grid_v5 <= t_seg[-1] + 1e-9]
    if len(grid_v5) < 2:
        grid_v5 = t_seg
        pts15 = pts15_raw
    else:
        pts15 = np.stack(
            [np.interp(grid_v5, t_seg, pts15_raw[:, j, c]) for j in range(15) for c in range(3)],
            axis=1,
        ).reshape(-1, 15, 3).astype(np.float32)
    # Center around hip midpoint at frame 0/each frame so camera height offset doesn't skew pos_mu
    hip_mid = 0.5 * (pts15[:, 7:8, :] + pts15[:, 8:9, :])
    pts15 = pts15 - hip_mid
    v5_li, v5_risk, v5_probs = infer_v5_sequence(pts15, float(weight_kg), dt=0.1)
    phys_out = infer_physics_sequence(pts15, float(weight_kg), times_s=grid_v5, dt=0.1)

    return clean({
        'eligible': True,
        'score': latest_score,
        'p_medium': latest_prob,
        'band': 'Medium' if latest_prob >= 0.5 else 'Low',
        'n_valid': int(len(g)),
        'v5': {
            'eligible': True,
            'risk': v5_risk[-1],
            'li': float(v5_li[-1]),
            'probs': {
                'Safe': float(v5_probs[-1, 0]),
                'Warning': float(v5_probs[-1, 1]),
                'High Risk': float(v5_probs[-1, 2]),
            },
        },
        'physics': {
            'eligible': True,
            'm_kg': float(phys_out['m_kg'][-1]),
            'w_static_N': float(phys_out['w_static_N'][-1]),
            'vy_m_s': float(phys_out['vy_m_s'][-1]),
            'ay_m_s2': float(phys_out['ay_m_s2'][-1]),
            'f_dyn_N': float(phys_out['f_dyn_N'][-1]),
            'm_eff_kg': float(phys_out['m_eff_kg'][-1]),
            'r_m': float(phys_out['r_m'][-1]),
            'tau_static_Nm': float(phys_out['tau_static_Nm'][-1]),
            'tau_dyn_Nm': float(phys_out['tau_dyn_Nm'][-1]),
            'f_muscle_N': float(phys_out['f_muscle_N'][-1]),
            'h_m': float(phys_out['h_m'][-1]),
            'e_pot_J': float(phys_out['e_pot_J'][-1]),
            'e_kin_J': float(phys_out['e_kin_J'][-1]),
            'p_mech_W': float(phys_out['p_mech_W'][-1]),
            'p_palm_kPa': float(phys_out['p_palm_kPa'][-1]),
            'trunk_deg': float(phys_out['trunk_deg'][-1]),
            'score': float(phys_out['score'][-1]),
            'band': phys_out['band'][-1],
            'contribs': {
                'torque': float(phys_out['contrib_torque'][-1]),
                'dynamic_force': float(phys_out['contrib_dyn'][-1]),
                'trunk': float(phys_out['contrib_trunk'][-1]),
                'static_mass': float(phys_out['contrib_mass'][-1]),
                'power': float(phys_out['contrib_power'][-1]),
                'palm_pressure': float(phys_out['contrib_palm'][-1]),
            },
            'ai_score': float(phys_out['phys_ai_score'][-1]),
            'ai_band': phys_out['phys_ai_band'][-1],
            'ai_probs': {
                'Safe': float(phys_out['phys_ai_probs'][-1, 0]),
                'Warning': float(phys_out['phys_ai_probs'][-1, 1]),
                'High Risk': float(phys_out['phys_ai_probs'][-1, 2]),
            },
        },
    })


# ---------------- V5 15-Joint Weight-Aware ST-GCN ----------------
MP_TO_15_IDX = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 31, 32]
KINECT_TO_15_IDX = [3, 4, 8, 5, 9, 6, 10, 12, 16, 13, 17, 14, 18, 15, 19]
V5_BONES = [
    [0, 1], [0, 2], [1, 2], [1, 3], [3, 5], [2, 4], [4, 6],
    [1, 7], [2, 8], [7, 8], [7, 9], [9, 11], [11, 13], [8, 10], [10, 12], [12, 14],
]

V5_STATS = json.loads((BASE / 'model/ergolift_weight_v5_stats.json').read_text(encoding='utf-8'))
V5_JOINTS = V5_STATS['joints']
V5_POS_MU = np.asarray(V5_STATS['pos_mu'], dtype=np.float32)
V5_POS_STD = np.asarray(V5_STATS['pos_std'], dtype=np.float32)
V5_BIO_MU = np.asarray(V5_STATS['bio_mu'], dtype=np.float32)
V5_BIO_STD = np.asarray(V5_STATS['bio_std'], dtype=np.float32)
V5_RISK_LABELS = {int(k): v for k, v in V5_STATS['risk_labels'].items()}


class STGCNBlockV5(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.register_buffer('A', torch.zeros(15, 15))
        self.edge_logits = nn.Parameter(torch.zeros(15, 15))
        self.proj = nn.Conv2d(c_in, c_out, kernel_size=1)
        self.tconv = nn.Conv2d(c_out, c_out, kernel_size=(5, 1), padding=(2, 0))
        self.norm = nn.LayerNorm(c_out)
        self.res = nn.Conv2d(c_in, c_out, kernel_size=1) if c_in != c_out else None

    def forward(self, x):
        A_eff = self.A + 0.5 * (self.edge_logits + self.edge_logits.T)
        g = torch.einsum('vw,bctw->bctv', A_eff, x)
        h = self.proj(g)
        h = self.tconv(h)
        h = self.norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        r = self.res(x) if self.res is not None else x
        return F.relu(h + r)


class WeightAwareSTGCNV5(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = STGCNBlockV5(6, 32)
        self.block2 = STGCNBlockV5(32, 64)
        self.block3 = STGCNBlockV5(64, 64)
        self.attn_fc = nn.Linear(64, 1)
        self.fusion = nn.Sequential(nn.Linear(72, 64), nn.ReLU(), nn.Dropout(0.0))
        self.risk_head = nn.Linear(64, 3)
        self.li_head = nn.Linear(64, 1)

    def forward(self, x, bio):
        h = self.block1(x)
        h = self.block2(h)
        h = self.block3(h)
        hv = h.mean(dim=2).permute(0, 2, 1)  # (B, V, 64)
        w = torch.softmax(self.attn_fc(hv), dim=1)
        z = (hv * w).sum(dim=1)
        f = self.fusion(torch.cat([z, bio], dim=-1))
        return self.risk_head(f), self.li_head(f).squeeze(-1)


NET_V5 = WeightAwareSTGCNV5()
NET_V5.load_state_dict(
    torch.load(BASE / 'model/ergolift_weight_v5.pt', map_location='cpu', weights_only=True),
    strict=True,
)
NET_V5.eval()

# ---------------- Causal Physics-Informed ST-GCN (Part II) ----------------
PHYS_STATS_PATH = BASE / 'model/ergolift_physics_stats.json'
PHYS_CKPT_PATH = BASE / 'model/ergolift_physics_stgcn.pt'
if PHYS_STATS_PATH.is_file() and PHYS_CKPT_PATH.is_file():
    PHYS_STATS = json.loads(PHYS_STATS_PATH.read_text(encoding='utf-8'))
    PHYS_POS_MU = np.asarray(PHYS_STATS['pos_mu'], dtype=np.float32)
    PHYS_POS_STD = np.asarray(PHYS_STATS['pos_std'], dtype=np.float32)
    PHYS_MU = np.asarray(PHYS_STATS['phys_mu'], dtype=np.float32)
    PHYS_STD = np.asarray(PHYS_STATS['phys_std'], dtype=np.float32)
    PHYS_LABELS = {int(k): v for k, v in PHYS_STATS['risk_labels'].items()}
    NET_PHYS = CausalPhysicsSTGCN(build_normalized_adjacency(), phys_dim=len(pe.PHYSICS_FEATURE_NAMES), num_classes=3)
    NET_PHYS.load_state_dict(torch.load(PHYS_CKPT_PATH, map_location='cpu', weights_only=True), strict=True)
    NET_PHYS.eval()
else:
    PHYS_STATS = None
    NET_PHYS = None


def infer_physics_sequence(pts15, weights, times_s=None, dt=0.1, valid_mask=None):
    """Run causal physics engine (Factors 1-5) + CausalPhysicsSTGCN on (F, 15, 3) Y-up joints."""
    pts = np.asarray(pts15, dtype=np.float32)
    phys = pe.compute_physics_sequence(
        pts,
        weights,
        times_s=times_s,
        dt_default=dt,
        valid_mask=valid_mask,
    )
    n = len(pts)
    if NET_PHYS is not None and n >= 1:
        pos_n = (pts - PHYS_POS_MU) / PHYS_POS_STD
        vel = np.zeros_like(pts)
        if n > 1:
            vel[1:] = np.tanh((pts[1:] - pts[:-1]) / (3.0 * max(dt, 1e-3)))
            vel[0] = vel[1]
        x6 = np.concatenate([pos_n, vel], axis=-1).astype(np.float32)
        p8 = ((phys['features_8'] - PHYS_MU) / PHYS_STD).astype(np.float32)
        with torch.inference_mode():
            logits, spred = NET_PHYS(torch.from_numpy(x6).unsqueeze(0), torch.from_numpy(p8).unsqueeze(0))
            probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
            scores = np.clip(spred.squeeze(0).numpy(), 0.0, 100.0)
        cls_idx = probs.argmax(axis=-1)
        phys['phys_ai_score'] = np.round(scores, 2)
        phys['phys_ai_band'] = [PHYS_LABELS[int(c)] for c in cls_idx]
        phys['phys_ai_probs'] = probs
    else:
        phys['phys_ai_score'] = phys['score']
        phys['phys_ai_band'] = phys['band']
        phys['phys_ai_probs'] = np.zeros((n, 3), dtype=np.float32)
    return phys


def _ang3_deg(a, b, c):
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-7:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))))


def compute_v5_bio_sequence(pts15, weights, dt=0.1):
    """Extract the 8 biomechanical + weight features expected by V5 from (F, 15, 3) Y-up joints."""
    F_len = len(pts15)
    w_arr = np.full(F_len, float(weights), dtype=np.float32) if np.ndim(weights) == 0 else np.asarray(weights, dtype=np.float32)
    bios = np.zeros((F_len, 8), dtype=np.float32)
    prev_wr = None
    for i in range(F_len):
        p = pts15[i]
        sh_mid = 0.5 * (p[1] + p[2])
        hip_mid = 0.5 * (p[7] + p[8])
        ank_mid = 0.5 * (p[11] + p[12])
        wr_mid = 0.5 * (p[5] + p[6])
        spine = sh_mid - hip_mid
        trunk = float(np.degrees(np.arccos(np.clip(spine[1] / (np.linalg.norm(spine) + 1e-6), -1.0, 1.0))))
        knee = 0.5 * ((180.0 - _ang3_deg(p[7], p[9], p[11])) + (180.0 - _ang3_deg(p[8], p[10], p[12])))
        elbow = 0.5 * (_ang3_deg(p[1], p[3], p[5]) + _ang3_deg(p[2], p[4], p[6]))
        sh_v = p[2] - p[1]
        hip_v = p[8] - p[7]
        twist = abs(math.degrees(math.atan2(float(sh_v[2]), float(sh_v[0])) - math.atan2(float(hip_v[2]), float(hip_v[0]))))
        if twist > 180.0:
            twist = 360.0 - twist
        H_cm = float(np.hypot(wr_mid[0] - ank_mid[0], wr_mid[2] - ank_mid[2]) * 100.0)
        V_cm = float((wr_mid[1] - ank_mid[1]) * 100.0)
        spd = float(np.linalg.norm(wr_mid - prev_wr) / dt) if prev_wr is not None else 0.0
        prev_wr = wr_mid
        bios[i] = [trunk, knee, elbow, twist, H_cm, V_cm, spd, float(w_arr[i])]
    return bios


def infer_v5_sequence(pts15, weights, dt=0.1, win_len=8):
    """Run causal sliding-window Weight-Aware ST-GCN V5 inference on (F, 15, 3) Y-up joints."""
    pts = np.asarray(pts15, dtype=np.float32)
    F_len = len(pts)
    bios = compute_v5_bio_sequence(pts, weights, dt=dt)
    bio_n = (bios - V5_BIO_MU) / V5_BIO_STD
    pts_n = (pts - V5_POS_MU) / V5_POS_STD
    vel = np.zeros_like(pts_n)
    if F_len > 1:
        vel[1:] = (pts[1:] - pts[:-1]) / max(dt, 1e-3)
    feat = np.concatenate([pts_n, vel], axis=-1)

    xs = np.empty((F_len, 6, win_len, 15), dtype=np.float32)
    for i in range(F_len):
        s = max(0, i - win_len + 1)
        w = feat[s:i + 1]
        if len(w) < win_len:
            w = np.concatenate([np.repeat(w[:1], win_len - len(w), axis=0), w], axis=0)
        xs[i] = np.transpose(w, (2, 0, 1))

    li_all = np.zeros(F_len, dtype=np.float32)
    probs_all = np.zeros((F_len, 3), dtype=np.float32)
    with torch.inference_mode():
        for k in range(0, F_len, 64):
            xb = torch.from_numpy(xs[k:k + 64])
            bb = torch.from_numpy(bio_n[k:k + 64])
            logits, li = NET_V5(xb, bb)
            li_all[k:k + 64] = np.maximum(0.0, li.numpy())
            probs_all[k:k + 64] = torch.softmax(logits, dim=-1).numpy()
    cls_idx = probs_all.argmax(axis=-1)
    risks = [V5_RISK_LABELS[int(c)] for c in cls_idx]
    return np.round(li_all, 2), risks, probs_all


def _niosh_benchmark(trunk_deg, twist_deg, H_cm, V_cm, weight_kg, lifts_per_min=2.0, grip_quality=0.95):
    H = max(25.0, min(63.0, H_cm))
    V = max(0.0, min(175.0, V_cm))
    HM = min(1.0, 25.0 / H)
    VM = max(0.0, 1.0 - 0.003 * abs(V - 75.0))
    AM = max(0.0, 1.0 - 0.0032 * min(135.0, abs(twist_deg)))
    FM = 1.0 if lifts_per_min <= 0.2 else (0.94 if lifts_per_min <= 1 else (0.91 if lifts_per_min <= 2 else (0.84 if lifts_per_min <= 5 else 0.75)))
    DM = 0.85 if trunk_deg > 35 else 1.0
    rwl = 23.0 * HM * VM * DM * AM * FM * float(grip_quality)
    li = (float(weight_kg) / rwl) if rwl > 0 else 0.0
    risk = 'Safe' if li <= 1.0 else ('Warning' if li <= 2.0 else 'High Risk')
    return round(rwl, 2), round(li, 2), risk


def analyze_v5_replay(vid_id, weight_kg=None, lifts_per_min=2.0, grip_quality=0.95, rho=None, length_m=None, width_m=None, height_m=None):
    """Load processed_demo_replay.json clip and compute real PyTorch ST-GCN V5 + Causal Physics ST-GCN + NIOSH outputs."""
    replay_path = BASE / 'samples/processed_demo_replay.json'
    replay = json.loads(replay_path.read_text(encoding='utf-8'))
    videos = replay.get('videos', {})
    if vid_id not in videos:
        raise KeyError(f'Unknown V5 replay video id: {vid_id}')
    v = videos[vid_id]
    frames = v['frames']
    dt = float(replay.get('meta', {}).get('dt_s', 0.1))
    F_len = len(frames)

    pts = np.array([[fr['joints'][k][:3] for k in V5_JOINTS] for fr in frames], dtype=np.float32)
    vis = np.array([[fr['joints'][k][3] for k in V5_JOINTS] for fr in frames], dtype=np.float32)
    times = np.array([float(fr['t']) for fr in frames], dtype=np.float32)
    base_weight = float(v.get('weight_kg', 12.0))
    if rho is not None and length_m is not None and width_m is not None and height_m is not None:
        dv = pe.compute_density_volume_mass(rho, length_m, width_m, height_m)
        eff_weight = float(dv['mass_kg'])
    else:
        dv = pe.VIDEO_DENSITY_PRESETS.get(vid_id)
        eff_weight = float(weight_kg) if weight_kg is not None else base_weight
    use_stored_exact = (weight_kg is None or abs(eff_weight - base_weight) < 1e-4) and abs(float(lifts_per_min) - 2.0) < 1e-4 and abs(float(grip_quality) - 0.95) < 1e-4

    valid_arr = np.array([bool(fr.get('valid', True)) for fr in frames], dtype=bool)
    v5_li, v5_risk, v5_probs = infer_v5_sequence(pts, eff_weight, dt=dt)
    phys_seq = infer_physics_sequence(pts, eff_weight, times_s=times, dt=dt, valid_mask=valid_arr)
    bios = compute_v5_bio_sequence(pts, eff_weight, dt=dt)

    # Mask occluded frames consistently with the recording visibility
    li_out = []
    risk_out = []
    probs_out = []
    bench_li_out = []
    bench_rwl_out = []
    bench_risk_out = []
    geom_out = []
    phases_out = []
    valid_out = []
    alerts_out = []

    for i, fr in enumerate(frames):
        is_valid = bool(fr.get('valid', True))
        valid_out.append(is_valid)
        phases_out.append(fr.get('phase', 'Idle'))
        trunk = float(fr.get('trunk_deg', bios[i, 0]))
        knee = float(fr.get('knee_deg', bios[i, 1]))
        elbow = float(bios[i, 2])
        twist = float(fr.get('twist_deg', bios[i, 3]))
        geom_out.append({'trunk': round(trunk, 1), 'knee': round(knee, 1), 'elbow': round(elbow, 1), 'twist': round(twist, 1)})

        if not is_valid:
            li_out.append(None)
            risk_out.append('Occluded')
            probs_out.append(None)
            bench_li_out.append(None)
            bench_rwl_out.append(None)
            bench_risk_out.append('Occluded')
            alerts_out.append(fr.get('alert', 'Suppressed: Joint Occluded (vis < 0.5)'))
        else:
            probs_out.append([round(float(x), 4) for x in v5_probs[i]])
            if use_stored_exact:
                li_out.append(float(v5_li[i]))
                risk_out.append(v5_risk[i])
                bench_li_out.append(float(fr.get('li_bench', 0.0)))
                bench_rwl_out.append(float(fr.get('rwl_kg', 0.0)))
                bench_risk_out.append(fr.get('risk_bench', 'Safe'))
                alerts_out.append(fr.get('alert', ''))
            else:
                li_out.append(float(v5_li[i]))
                risk_out.append(v5_risk[i])
                rwl, bli, brisk = _niosh_benchmark(trunk, twist, bios[i, 4], bios[i, 5], eff_weight, lifts_per_min, grip_quality)
                bench_rwl_out.append(rwl)
                bench_li_out.append(bli)
                bench_risk_out.append(brisk)
                alerts_out.append(fr.get('alert', ''))

    return clean({
        'kind': 'replay15',
        'id': vid_id,
        'title': f"{vid_id} · Worker {v.get('worker_id', '')} ({v.get('camera_id', '')}) · {eff_weight:.1f} kg",
        'worker_id': v.get('worker_id'),
        'camera_id': v.get('camera_id'),
        'weight_kg': eff_weight,
        'coupling': v.get('coupling', 'Fair'),
        'times': times,
        'joints': pts,
        'world_joints': pts,
        'edges': V5_BONES,
        'visibility': vis,
        'valid': valid_out,
        'phases': phases_out,
        'alerts': alerts_out,
        'geometry': geom_out,
        'v5_li': li_out,
        'v5_risk': risk_out,
        'v5_probs': probs_out,
        'density_spec': dv,
        'physics_series': {
            'w_static_N': [None if not valid_out[i] else float(phys_seq['w_static_N'][i]) for i in range(F_len)],
            'vy_m_s': [None if not valid_out[i] else float(phys_seq['vy_m_s'][i]) for i in range(F_len)],
            'ay_m_s2': [None if not valid_out[i] else float(phys_seq['ay_m_s2'][i]) for i in range(F_len)],
            'f_dyn_N': [None if not valid_out[i] else float(phys_seq['f_dyn_N'][i]) for i in range(F_len)],
            'm_eff_kg': [None if not valid_out[i] else float(phys_seq['m_eff_kg'][i]) for i in range(F_len)],
            'r_m': [None if not valid_out[i] else float(phys_seq['r_m'][i]) for i in range(F_len)],
            'tau_static_Nm': [None if not valid_out[i] else float(phys_seq['tau_static_Nm'][i]) for i in range(F_len)],
            'tau_dyn_Nm': [None if not valid_out[i] else float(phys_seq['tau_dyn_Nm'][i]) for i in range(F_len)],
            'f_muscle_N': [None if not valid_out[i] else float(phys_seq['f_muscle_N'][i]) for i in range(F_len)],
            'h_m': [None if not valid_out[i] else float(phys_seq['h_m'][i]) for i in range(F_len)],
            'e_pot_J': [None if not valid_out[i] else float(phys_seq['e_pot_J'][i]) for i in range(F_len)],
            'e_kin_J': [None if not valid_out[i] else float(phys_seq['e_kin_J'][i]) for i in range(F_len)],
            'p_mech_W': [None if not valid_out[i] else float(phys_seq['p_mech_W'][i]) for i in range(F_len)],
            'p_palm_kPa': [None if not valid_out[i] else float(phys_seq['p_palm_kPa'][i]) for i in range(F_len)],
            'score': [None if not valid_out[i] else float(phys_seq['score'][i]) for i in range(F_len)],
            'band': [phys_seq['band'][i] for i in range(F_len)],
            'ai_score': [None if not valid_out[i] else float(phys_seq['phys_ai_score'][i]) for i in range(F_len)],
            'ai_band': ['Occluded' if not valid_out[i] else phys_seq['phys_ai_band'][i] for i in range(F_len)],
            'ai_probs': [None if not valid_out[i] else [round(float(x), 4) for x in phys_seq['phys_ai_probs'][i]] for i in range(F_len)],
        },
        'stored_li_ai': [None if not fr.get('valid', True) else float(fr.get('li_ai', 0.0)) for fr in frames],
        'stored_risk_ai': [fr.get('risk_ai', 'Safe') for fr in frames],
        'bench_li': bench_li_out,
        'bench_rwl': bench_rwl_out,
        'bench_risk': bench_risk_out,
        'scores': [None] * F_len,
        'p_medium': [None] * F_len,
        'bands': [None] * F_len,
        'truth': None,
        'coverage': float(sum(valid_out) / max(1, F_len)),
        'scored': int(sum(valid_out)),
        'n_samples': F_len,
        'notice': f'15-joint Weight-Aware ST-GCN V5 inference ({eff_weight:.1f} kg, 10 Hz). Occluded frames (vis < 0.5) suppressed cleanly.',
    })
