"""Run locally: python app.py. Only loopback is exposed. No files leave the machine."""
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from pathlib import Path
import json, mimetypes, tempfile, io, sys, threading, webbrowser, uuid, shutil, re, csv
from inference import BASE, analyze_kinect, analyze_rgb_npz, analyze_v5_replay, extract_video, infer_live_sequence
from cctv_pipeline import DEFAULT_CSV_PATH, build_full_pipeline_audit

SAMPLES={
    **{f'VID_0{i}':('replay15',f'CCTV Weight-Aware Replay VID_0{i}',f'VID_0{i}') for i in range(1,7)},
    **{p:('kinect',f'UW-IOM {p} • held-out recording',p+'.npz') for p in ('P06','P09','P17','P18')},
    'ap_0016':('rgb','SAFELIFT • regular view','ap_0016.npz'),
    'gd_0023':('rgb','SAFELIFT • oblique view','gd_0023.npz'),
}
TMP=tempfile.TemporaryDirectory(prefix='ergolift_'); UP=Path(TMP.name); LOCK=threading.Lock()
STATIC_ROOT=(BASE/'static').resolve()
class Handler(BaseHTTPRequestHandler):
    def send_cors(self):
        self.send_header('Access-Control-Allow-Origin','*')
        self.send_header('Access-Control-Allow-Methods','GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers','Content-Type')
    def do_OPTIONS(self):
        self.send_response(204);self.send_cors();self.end_headers()
    def send_data(self,data,content_type,status=200):
        self.send_response(status);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_cors();self.end_headers();self.wfile.write(data)
    def js(self,obj,status=200):self.send_data(json.dumps(obj,allow_nan=False).encode(),'application/json',status)
    def file(self,p):
        if not p.is_file():return self.js({'error':'File not found'},404)
        mime=mimetypes.guess_type(p.name)[0] or 'application/octet-stream'
        if mime.startswith('video/'):
            size=p.stat().st_size;start=0;end=size-1;status=200
            request=self.headers.get('Range')
            if request:
                m=re.fullmatch(r'bytes=(\d*)-(\d*)',request)
                if not m or not (m[1] or m[2]):self.send_error(416);return
                if m[1]:start=int(m[1]);end=min(end,int(m[2])) if m[2] else end
                else:start=max(0,size-int(m[2]))
                if start>end or start>=size:self.send_error(416);return
                status=206
            self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1));self.send_cors()
            if status==206:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            self.end_headers()
            with p.open('rb') as f:
                f.seek(start);remaining=end-start+1
                while remaining:
                    chunk=f.read(min(remaining,65536))
                    if not chunk:break
                    self.wfile.write(chunk);remaining-=len(chunk)
            return
        self.send_data(p.read_bytes(),mime)
    def do_GET(self):
        p=urlparse(self.path);q=parse_qs(p.query)
        try:
            if p.path=='/':return self.file(STATIC_ROOT/'index.html')
            if p.path=='/api/metrics':return self.file(BASE/'model/metrics.json')
            if p.path=='/api/v5-stats':return self.file(BASE/'model/ergolift_weight_v5_stats.json')
            if p.path=='/api/physics-stats':return self.file(BASE/'model/ergolift_physics_stats.json')
            if p.path=='/api/raw-audit':
                audit_cache=BASE/'model/raw_cctv_audit.json'
                if audit_cache.is_file():return self.file(audit_cache)
                if DEFAULT_CSV_PATH.is_file():
                    with LOCK:
                        data=build_full_pipeline_audit(DEFAULT_CSV_PATH,evaluate_v5=True)
                    audit_cache.write_text(json.dumps(data,indent=2),encoding='utf-8')
                    return self.js(data)
                return self.js({'error':'Raw CSV dataset not found'},404)
            if p.path=='/api/results-csv':
                with (BASE/'model/risk_results.csv').open(newline='',encoding='utf-8') as f:
                    return self.js({'rows':list(csv.DictReader(f))})
            if p.path=='/api/samples':
                return self.js({'samples':[{'id':k,'kind':v[0],'title':v[1]} for k,v in SAMPLES.items()]})
            if p.path in ['/model/stgcn_training.png','/model/stgcn_confusion.png','/model/metrics.json','/model/ergolift_weight_v5_stats.json']:return self.file(BASE/p.path[1:])
            if p.path=='/api/sample':
                name=q.get('id',['P09'])[0];kind,title,fn=SAMPLES[name]
                weight_arg=float(q['weight_kg'][0]) if 'weight_kg' in q and q['weight_kg'][0] != '' else None
                lpm_arg=float(q.get('lpm',['2'])[0])
                grip_arg=float(q.get('grip',['0.95'])[0])
                rho_arg=float(q['rho'][0]) if 'rho' in q and q['rho'][0] != '' else None
                len_arg=float(q['L'][0]) if 'L' in q and q['L'][0] != '' else None
                wid_arg=float(q['W'][0]) if 'W' in q and q['W'][0] != '' else None
                hei_arg=float(q['H'][0]) if 'H' in q and q['H'][0] != '' else None
                with LOCK:
                    if kind=='replay15':
                        d=analyze_v5_replay(fn,weight_kg=weight_arg,lifts_per_min=lpm_arg,grip_quality=grip_arg,rho=rho_arg,length_m=len_arg,width_m=wid_arg,height_m=hei_arg)
                    elif kind=='kinect':
                        d=analyze_kinect(BASE/'samples'/fn,title,weight_kg=weight_arg if weight_arg is not None else 12.0)
                    else:
                        d=analyze_rgb_npz(BASE/'samples'/fn,title,q.get('experimental',['0'])[0]=='1',weight_kg=weight_arg if weight_arg is not None else 10.0)
                if kind=='rgb':d['video_url']=f'/sample-video/{name}.mp4'
                return self.js(d)
            if p.path.startswith('/sample-video/') and p.path.rsplit('/',1)[-1] in ['ap_0016.mp4','gd_0023.mp4']:return self.file(BASE/'samples'/p.path.rsplit('/',1)[-1])
            if p.path.startswith('/upload-video/'):
                name=p.path.rsplit('/',1)[-1]
                if name and all(c in '0123456789abcdef.mp4movaviwebm' for c in name):return self.file(UP/name)
            rel=p.path.lstrip('/')
            if rel:
                cand=(STATIC_ROOT/rel).resolve()
                if cand.is_relative_to(STATIC_ROOT) and cand.is_file():return self.file(cand)
            self.js({'error':'Not found'},404)
        except (ValueError,KeyError,FileNotFoundError) as e:self.js({'error':str(e)},400)
        except Exception as e:self.js({'error':str(e)},500)
    def do_POST(self):
        p=urlparse(self.path);q=parse_qs(p.query)
        if p.path=='/api/live-infer':
            try:
                n=int(self.headers.get('Content-Length','0'))
                if n<=0 or n>5*1024*1024:raise ValueError('Invalid live-infer payload size.')
                body=json.loads(self.rfile.read(n).decode('utf-8'))
                with LOCK:
                    out=infer_live_sequence(
                        body['timestamps_s'],
                        body['world_landmarks'],
                        body['visibility'],
                        weight_kg=float(body.get('weight_kg',12.0)),
                        strict_full_body=bool(body.get('strict_full_body',True)),
                    )
                return self.js(out)
            except Exception as e:
                return self.js({'error':str(e)},400)
        if p.path!='/api/upload':return self.js({'error':'Not found'},404)
        try:
            n=int(self.headers.get('Content-Length','0')); ext=Path(q.get('name',[''])[0]).suffix.lower(); exp=q.get('experimental',['0'])[0]=='1'
            if n<=0 or n>100*1024*1024 or ext not in ('.npz','.mp4','.mov','.avi','.webm'):raise ValueError('Upload an NPZ or MP4/MOV/AVI/WEBM under 100 MB.')
            uid=uuid.uuid4().hex;path=UP/(uid+ext)
            with path.open('wb') as f:
                remaining=n
                while remaining:
                    chunk=self.rfile.read(min(1024*1024,remaining))
                    if not chunk:raise ValueError('Upload interrupted')
                    f.write(chunk);remaining-=len(chunk)
            with LOCK:
                if ext=='.npz':
                    import numpy as np, zipfile
                    with zipfile.ZipFile(path) as z:
                        if sum(i.file_size for i in z.infolist())>100*1024*1024:raise ValueError('Uncompressed NPZ exceeds 100 MB')
                    with np.load(path,allow_pickle=False) as a:is_mp='pose_normalized' in a.files
                    d=analyze_rgb_npz(path,'Uploaded pose sequence',exp) if is_mp else analyze_kinect(path,'Uploaded Kinect sequence');path.unlink()
                else:
                    pose=extract_video(path,UP/(uid+'.npz'));d=analyze_rgb_npz(pose,'Uploaded RGB video',exp);d['video_url']='/upload-video/'+path.name
            self.js(d)
        except Exception as e:self.js({'error':str(e)},400)

if __name__=='__main__':
    port=int(sys.argv[1]) if len(sys.argv)>1 else 8000
    print(f'ErgoLift research showcase: http://127.0.0.1:{port}',flush=True)
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close();TMP.cleanup()
