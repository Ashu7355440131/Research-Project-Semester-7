"""MediaPipe Pose Landmarker VIDEO-mode RGB extraction for uploaded SAFELIFT MP4s.

Run in Colab with `pip install mediapipe opencv-python-headless` and provide
an official MediaPipe Pose Landmarker .task model. DO NOT convert these
landmarks directly to REBA or assume MediaPipe world landmarks equal Kinect XYZ.

Example:
python src/extract_safelift_mediapipe.py --video-zip path/video_env_1_anonymized.zip \
  --model pose_landmarker_lite.task --output-dir outputs/safelift_pose --limit 3
"""
import argparse,csv,io,json,tempfile,zipfile
from pathlib import Path
import numpy as np
import cv2

def run(zip_file,model,out,limit=0,hz=10):
    try:
        import mediapipe as mp
    except ImportError as ex:
        raise SystemExit('MediaPipe not installed. In Colab: !pip install mediapipe opencv-python-headless') from ex
    if not Path(model).is_file(): raise FileNotFoundError('Download official MediaPipe Pose Landmarker .task model first: '+model)
    opts=mp.tasks.vision.PoseLandmarkerOptions(
      base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
      running_mode=mp.tasks.vision.RunningMode.VIDEO,
      num_poses=1,min_pose_detection_confidence=.5,min_pose_presence_confidence=.5,min_tracking_confidence=.5)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(zip_file) as z:
      entries=[s for s in z.namelist() if s.lower().endswith('.mp4')]
      if limit>0:entries=entries[:limit]
      report=[]
      for entry in entries:
        with tempfile.TemporaryDirectory() as td:
          file=Path(td)/Path(entry).name
          with z.open(entry) as src,file.open('wb') as dst:
            import shutil;shutil.copyfileobj(src,dst)
          cap=cv2.VideoCapture(str(file))
          if not cap.isOpened():raise RuntimeError(f'Failed to decode {entry}')
          fps=cap.get(cv2.CAP_PROP_FPS)
          if fps<=0:raise RuntimeError(f'Invalid FPS for {entry}')
          times=[];norm=[];world=[];confidence=[];nread=0;next_t=0.0
          # Fresh tracker for each independent video prevents cross-video state contamination.
          with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as landmarker:
            while True:
              ok,img=cap.read()
              if not ok:break
              t=nread/fps;nread+=1
              if t+(.5/fps)<next_t:continue
              next_t+=1.0/hz
              rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
              image=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb))
              result=landmarker.detect_for_video(image,int(round(t*1000)))
              xyz=np.full((33,3),np.nan,np.float32); wxyz=np.full((33,3),np.nan,np.float32);vis=np.zeros(33,np.float32)
              if result.pose_landmarks:
                a=result.pose_landmarks[0]
                xyz=np.asarray([[l.x,l.y,l.z] for l in a],dtype=np.float32)
                vis=np.asarray([l.visibility for l in a],dtype=np.float32)
              if result.pose_world_landmarks:
                wxyz=np.asarray([[l.x,l.y,l.z] for l in result.pose_world_landmarks[0]],dtype=np.float32)
              times.append(t);norm.append(xyz);world.append(wxyz);confidence.append(vis)
          cap.release()
          if not times:raise RuntimeError('No decoded samples')
          p=out/(Path(entry).stem+'_pose33.npz')
          np.savez_compressed(p,timestamps_s=np.asarray(times),pose_normalized=np.asarray(norm),
             pose_world_estimated=np.asarray(world),visibility=np.asarray(confidence),
             pose_found=np.asarray([np.isfinite(a).all() for a in norm]),
             source=entry,description='MediaPipe estimated pose; no REBA/safety labels')
          total=len(times);found=sum(np.isfinite(a).all() for a in norm)
          report.append(dict(video=Path(entry).name,n_samples=total,detected=found,detection_rate=found/total,
                             approximate_fps=fps,output=p.name))
          print(Path(entry).name,'pose coverage',round(found/total,3),flush=True)
    (out/'pose_extraction_report.json').write_text(json.dumps(report,indent=2))
    return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--video-zip',required=True);p.add_argument('--model',required=True);p.add_argument('--output-dir',required=True);p.add_argument('--limit',type=int,default=3);p.add_argument('--hz',type=float,default=10);a=p.parse_args()
 run(a.video_zip,a.model,a.output_dir,a.limit,a.hz)
