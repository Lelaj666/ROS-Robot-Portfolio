from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
import yaml
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from face_guidance import eye_recovery_regions, translated_detections
from predict_media import Detector
from ultralytics.engine.results import Results

FACE = {'xyxy': [246.7, 131.2, 381.5, 323.6],
        'landmarks': {'right_eye': [279.5, 210.1], 'left_eye': [343.7, 204.0],
                      'right_mouth_corner': [291.5, 277.5], 'left_mouth_corner': [346.8, 276.5]}}
NAMES = {0:'closed_eye',1:'closed_mouth',2:'open_eye',3:'open_mouth'}
OPTIONS = yaml.safe_load((ROOT/'configs/inference.face_guided.yaml').read_text(encoding='utf8'))


class EyeRecoveryTests(unittest.TestCase):
    def test_source_coordinates_and_crop_bounds(self):
        regions = eye_recovery_regions(FACE, 640, 480)
        self.assertLess(regions['image_left_eye'][0], regions['image_right_eye'][0])
        for x1,y1,x2,y2 in regions.values():
            self.assertTrue(0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480)
        x1,y1,_,_ = regions['image_left_eye']
        row = translated_detections([[2,3,22,13,.7,0]],NAMES,x1,y1)[0]
        self.assertEqual(row['xyxy'],[x1+2,y1+3,x1+22,y1+13])

    def run_detector(self, patch_rows):
        detector = Detector.__new__(Detector)
        detector.options = OPTIONS['inference']
        detector.config_recovery = {'enabled':True,'image_size':320,'half_span':.9}
        detector.device = 'cpu'
        detector.names = list(NAMES.values())
        evidence = {'status':'FOUND','roi_xyxy':[0,0,640,480], 'selected_face':deepcopy(FACE)}
        detector.guidance = SimpleNamespace(options=OPTIONS['face_guidance'], locate=lambda f:evidence)
        calls=[]
        def predict(**kw):
            calls.append(kw)
            rows = [[319,188,379,222,.85,2],[280,260,345,300,.9,1]] if len(calls)==1 else patch_rows
            result = Results(kw['source'],path='',names=NAMES,
                             boxes=torch.tensor(rows,dtype=torch.float32).reshape(-1,6),
                             speed={'preprocess':1.,'inference':2.,'postprocess':1.})
            return [result]
        detector.model = SimpleNamespace(predict=predict,names=NAMES)
        result, detections, _ = detector.predict(np.zeros((480,640,3),np.uint8))
        return detector,result,detections,calls

    def test_only_missing_eye_is_recovered_mouth_unchanged_and_speed_counted(self):
        # Left-eye patch begins at (221,152). Second box belongs to its neighbour.
        d,r,boxes,calls = self.run_detector([[30,36,83,70,.8,2],[100,36,150,70,.98,0]])
        self.assertEqual(len(calls),2)
        self.assertEqual(calls[1]['classes'],[0,2])
        self.assertEqual(calls[1]['conf'],OPTIONS['inference']['confidence'])
        self.assertEqual(d.last_evidence['slots']['image_left_eye'],'open_eye')
        self.assertEqual(d.last_evidence['slots']['image_right_eye'],'open_eye')
        self.assertEqual(d.last_evidence['slots']['mouth'],'closed_mouth')
        self.assertEqual(len(boxes),3)
        self.assertEqual(r.speed['inference'],4.)

    def test_empty_patch_keeps_missing_eye_unknown(self):
        d,_,_,_ = self.run_detector([])
        self.assertEqual(d.last_evidence['slots']['image_left_eye'],'UNKNOWN')

    def test_conflicting_patch_does_not_create_closed_eye_evidence(self):
        d,_,_,_ = self.run_detector([[30,36,83,70,.8,0],[30,36,83,70,.79,2]])
        self.assertEqual(d.last_evidence['slots']['image_left_eye'],'UNKNOWN')


if __name__=='__main__':unittest.main()
