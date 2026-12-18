from pathlib import Path
import json,cv2
from collections import Counter
from ultralytics import YOLO
from face_guidance import filter_candidates
p=Path('runs/video_processing/WIN_20261218_09_32_25_Pro_20261218T021358Z_1fa7bdd9')
m=json.loads((p/'manifest.json').read_text(encoding='utf8'));tr=[json.loads(x) for x in (p/'detections.jsonl').open(encoding='utf8')]
model=YOLO('runs/yolo11n_fatigue/weights/best.pt');model.fuse();cap=cv2.VideoCapture(m['source'])
original=json.loads(Path('runs/eye_improvement/sample_candidates.json').read_text());records=[]
for j,i in enumerate(range(0,1834,15)):
 cap.set(1,i);ok,frame=cap.read();g=tr[i]['face_guidance'];x1,y1,x2,y2=g['roi_xyxy']
 r=model.predict(cv2.flip(frame[y1:y2,x1:x2],1),imgsz=800,conf=.15,iou=.7,device='cpu',verbose=False)[0]
 raw=[{'class_id':int(b[5]),'class_name':model.names[int(b[5])],'confidence':float(b[4]),'xyxy':[x2-float(b[2]),float(b[1])+y1,x2-float(b[0]),float(b[3])+y1]} for b in r.boxes.data.cpu().numpy() if int(b[5]) in [0,2]]
 orig=next(x['raw'] for x in original if x['frame']==i and x['mode']=='face800')
 records.append({'frame':i,'raw':raw,'face':g['selected_face'],'combined':orig+raw})
 if j%30==0:print(j,flush=True)
Path('runs/eye_improvement/flip_candidates.json').write_text(json.dumps(records),encoding='utf8')
for mode in ['raw','combined']:
 for t in [.3,.4,.5]:
  counts=Counter()
  for r in records:
   _,_,s=filter_candidates([d for d in r[mode] if d['confidence']>=t],r['face'],m['effective_config']['face_guidance']);l,h=s['image_left_eye'],s['image_right_eye'];counts[l if l==h else 'UNKNOWN']+=1
  print(mode,t,counts,flush=True)
cap.release()

