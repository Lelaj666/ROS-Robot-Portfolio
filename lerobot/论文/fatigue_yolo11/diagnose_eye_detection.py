"""Compare eye inputs on fixed frames before changing temporal rules."""
from pathlib import Path
import json, csv, time
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO
from face_guidance import filter_candidates

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'runs/video_processing/WIN_20261218_09_32_25_Pro_20261218T021358Z_1fa7bdd9'
OUT = ROOT / 'runs/eye_improvement'
OUT.mkdir(exist_ok=True)
manifest = json.loads((BASE/'manifest.json').read_text(encoding='utf8'))
trace = [json.loads(x) for x in (BASE/'detections.jsonl').open(encoding='utf8')]
metrics = list(csv.DictReader((BASE/'metrics.csv').open(encoding='utf8')))
print('UNKNOWN pairs',Counter((x['image_left_eye'],x['image_right_eye']) for x in metrics if x['eyes']=='UNKNOWN'), flush=True)
print('rejections',Counter(d['reason'] for x in trace for d in x['face_guidance']['candidate_decisions'] if d['decision']=='rejected'),flush=True)
cap = cv2.VideoCapture(manifest['source'])
model = YOLO(str(ROOT/'runs/yolo11n_fatigue/weights/best.pt'))
model.fuse()
indices = sorted(set(range(0,len(trace),15)))
records=[]
sheet=Image.new('RGB',(6*320,5*200),'white');draw=ImageDraw.Draw(sheet)
for count,index in enumerate(indices):
 cap.set(1,index);ok,frame=cap.read()
 if not ok:raise RuntimeError(index)
 guide=trace[index]['face_guidance'];face=guide['selected_face'];opts=manifest['effective_config']['face_guidance']
 if count%4==0 and count//4<30:
  x1,y1,x2,y2=guide['roi_xyxy'];a=Image.fromarray(cv2.cvtColor(frame[y1:y2,x1:x2],cv2.COLOR_BGR2RGB));a.thumbnail((320,176));i=count//4;sheet.paste(a,((i%6)*320,(i//6)*200));draw.text(((i%6)*320,(i//6)*200+178),str(index)+' / '+str(round(trace[index]['source_timestamp_s'],2)),fill='black')
 eyes=sorted([face['landmarks']['left_eye'],face['landmarks']['right_eye']]);dist=np.linalg.norm(np.array(eyes[0])-eyes[1]);cx,cy=np.mean(eyes,axis=0)
 eye_roi=[max(0,int(cx-1.15*dist)),max(0,int(cy-.55*dist)),min(frame.shape[1],int(cx+1.15*dist)),min(frame.shape[0],int(cy+.55*dist))]
 for name,roi,size in [('face800',guide['roi_xyxy'],800),('face1280',guide['roi_xyxy'],1280),('eyes800',eye_roi,800)]:
  x1,y1,x2,y2=roi
  r=model.predict(frame[y1:y2,x1:x2],imgsz=size,conf=.15,iou=.7,device='cpu',verbose=False)[0]
  raw=[{'class_id':int(b[5]),'class_name':model.names[int(b[5])],'confidence':float(b[4]),'xyxy':[float(b[0])+x1,float(b[1])+y1,float(b[2])+x1,float(b[3])+y1]} for b in r.boxes.data.cpu().numpy()]
  records.append({'frame':index,'time':trace[index]['source_timestamp_s'],'mode':name,'roi':roi,'raw':raw,'face':face})
 if count%20==0:print(count,len(indices),flush=True)
sheet.save(OUT/'timeline.jpg')
(OUT/'sample_candidates.json').write_text(json.dumps(records),encoding='utf8')
for mode in ['face800','face1280','eyes800']:
 for threshold in [.3,.4,.5]:
  states=Counter()
  for r in records:
   if r['mode']!=mode:continue
   raw=[d for d in r['raw'] if d['confidence']>=threshold and 'eye' in d['class_name']]
   a,b,slots=filter_candidates(raw,r['face'],opts)
   l,h=[slots[k] for k in ['image_left_eye','image_right_eye']]
   states[l if l==h else 'UNKNOWN']+=1
  print(mode,threshold,states,flush=True)
cap.release()
