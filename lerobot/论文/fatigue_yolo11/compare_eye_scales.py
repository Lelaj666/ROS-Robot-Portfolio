from pathlib import Path
import json,cv2
from collections import Counter
from ultralytics import YOLO
from face_guidance import filter_candidates
p=Path('runs/video_processing/WIN_20261218_09_32_25_Pro_20261218T021358Z_1fa7bdd9')
m=json.loads((p/'manifest.json').read_text(encoding='utf8'))
tr=[json.loads(x) for x in (p/'detections.jsonl').open(encoding='utf8')]
model=YOLO('runs/yolo11n_fatigue/weights/best.pt');model.fuse()
cap=cv2.VideoCapture(m['source']);records=[]
indices=list(range(0,1834,45))
for j,i in enumerate(indices):
 cap.set(1,i);ok,frame=cap.read()
 g=tr[i]['face_guidance'];x1,y1,x2,y2=g['roi_xyxy']
 for size in [320,416,512,640]:
  r=model.predict(frame[y1:y2,x1:x2],imgsz=size,conf=.15,iou=.7,device='cpu',verbose=False)[0]
  raw=[{'class_id':int(b[5]),'class_name':model.names[int(b[5])],'confidence':float(b[4]),'xyxy':[float(b[0])+x1,float(b[1])+y1,float(b[2])+x1,float(b[3])+y1]} for b in r.boxes.data.cpu().numpy()]
  records.append({'frame':i,'size':size,'raw':raw,'face':g['selected_face']})
 if j%10==0:print(j,flush=True)
Path('runs/eye_improvement/scale_candidates.json').write_text(json.dumps(records),encoding='utf8')
for size in [320,416,512,640]:
 for threshold in [.3,.4,.5]:
  states=Counter()
  for r in records:
   if r['size']!=size:continue
   a,b,s=filter_candidates([d for d in r['raw'] if d['confidence']>=threshold],r['face'],m['effective_config']['face_guidance'])
   l,h=s['image_left_eye'],s['image_right_eye'];states[l if l==h else 'UNKNOWN']+=1
  print(size,threshold,states,flush=True)
cap.release()

