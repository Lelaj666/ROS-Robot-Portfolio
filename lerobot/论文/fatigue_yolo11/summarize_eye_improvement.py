"""Produce a reproducible comparison from completed video runs."""
import argparse,csv,json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'runs/video_processing/WIN_20261218_09_32_25_Pro_20261218T021358Z_1fa7bdd9'

def load(p):
    return (json.loads((p/'summary.json').read_text(encoding='utf8')),
            list(csv.DictReader((p/'metrics.csv').open(encoding='utf8'))),
            [json.loads(x) for x in (p/'events.jsonl').open(encoding='utf8')])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,required=True)
    args=parser.parse_args();p=args.run_dir.resolve()
    old,rows0,ev0=load(BASE);new,rows1,events=load(p)
    assert old['frames']==new['frames']==len(rows0)==len(rows1)
    m0=json.loads((BASE/'manifest.json').read_text(encoding='utf8'))
    m1=json.loads((p/'manifest.json').read_text(encoding='utf8'))
    assert m0['source_sha256']==m1['source_sha256']
    assert m0['weights_sha256_before']==m1['weights_sha256_before']
    assert m0['fatigue_config']==m1['fatigue_config']
    assert m0['effective_config']['inference']==m1['effective_config']['inference']
    mouths_equal=all(a['mouth']==b['mouth'] for a,b in zip(rows0,rows1))
    assert mouths_equal
    result={'baseline':str(BASE),'improved':str(p),'same_video_weights_alarm_thresholds':True,
            'mouth_states_unchanged':mouths_equal,'comparison':[],
            'alarm_events':[e for e in events if e['type'].startswith('ALARM')],
            'limitations':['One development video, no independent behavior ground truth',
                           'Increased coverage does not establish accuracy',
                           'Eye patch inference adds processing cost']}
    for name,s,rows in [('baseline',old,rows0),('improved',new,rows1)]:
        result['comparison'].append({'name':name,'frames':s['frames'],
          'eye_unknown_frames':sum(r['eyes']=='UNKNOWN' for r in rows),
          'valid_eye_coverage':s['observed_valid_eye_s']/s['duration_s'],
          'max_continuous_closed_s':s['maximum_continuous_closed_s'],
          'warning_frames':s['state_frames'].get('WARNING',0),
          'alarm_count':s['alarm_count'],'alarm_times_s':s['alarm_times_s'],
          'processing_fps':s['processing_fps']})
    dst=ROOT/'runs/eye_improvement/comparison.json'
    dst.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
