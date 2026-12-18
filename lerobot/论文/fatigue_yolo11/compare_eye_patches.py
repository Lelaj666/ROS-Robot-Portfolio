from pathlib import Path
import json,cv2
import numpy as np
from collections import Counter
from ultralytics import YOLO
from face_guidance import filter_candidates
p=Path('runs/video_processing/WIN_20261218_09_32_25_Pro_20261218T021358Z_1fa7bdd9')
m=json.loads((p/'manifest.json').read_text(encoding='utf8'));tr=[json.loads(x) for x in (p/'detections.jsonl').open(encoding='utf8')]
base=json.loads(Path('runs/eye_improvement/sample_candidates.json').read_text())
model=YOLO('runs/yolo11n_fatigue/weights/best.pt');model.fuse();cap=cv2.VideoCapture(m['source']);records=[]
for j,i in enumerate(range(0,1834,30)):
 cap.set(1,i);ok,f=cap.read();g=tr[i]['face_guidance'];face=g['selected_face'];eyes=sorted([face['landmarks']['left_eye'],face['landmarks']['right_eye']]);D=float(np.linalg.norm(np.array(eyes[0])-eyes[1]))
 for mode in ['individual320','band320','band416']:
  raw=[]
  centers=eyes if mode=='individual320' else [np.mean(eyes,axis=0)]
  for cx,cy in centers:
   hw,hh=(D*.9,D*.9) if mode=='individual320' else (D*1.15,D*.55)
   x1,y1,x2,y2=max(0,int(cx-hw)),max(0,int(cy-hh)),min(f.shape[1],int(cx+hw)),min(f.shape[0],int(cy+hh))
   r=model.predict(f[y1:y2,x1:x2],imgsz=416 if mode=='band416' else 320,conf=.15,iou=.7,device='cpu',verbose=False)[0]
   raw += [{'class_id':int(b[5]),'class_name':model.names[int(b[5])],'confidence':float(b[4]),'xyxy':[float(b[0])+x1,float(b[1])+y1,float(b[2])+x1,float(b[3])+y1]} for b in r.boxes.data.cpu().numpy() if int(b[5]) in [0,2]]
  records.append({'frame':i,'mode':mode,'raw':raw,'face':face,'combined':next(x['raw'] for x in base if x['frame']==i and x['mode']=='face800')+raw})
 if j%20==0:print(j,flush=True)
Path('runs/eye_improvement/patch_candidates.json').write_text(json.dumps(records),encoding='utf8')
for mode in ['individual320','band320','band416']:
 for t in [.3,.5]:
  counts=Counter()
  for r in records:
   if r['mode']!=mode:continue
   _,_,s=filter_candidates([d for d in r['combined'] if d['confidence']>=t],r['face'],m['effective_config']['face_guidance']);l,h=s['image_left_eye'],s['image_right_eye'];counts[l if l==h else 'UNKNOWN']+=1
  print(mode,t,counts,flush=True)

