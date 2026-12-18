"""Recursively retarget all supported robot NPZ motions to a K1 CSV training library."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from supermimic.dataset_config import EXCLUDED_SOURCE_DIRECTORIES, excluded_source


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets',type=Path,default=Path('/workspace/datasets'))
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'data/k1_datasets_all')
    parser.add_argument('--g1-model',type=Path,default=Path('/workspace/video2robot/third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml'))
    parser.add_argument('--t1-model',type=Path,default=Path('/workspace/IFI_BOOSTER_MIMIC/booster_assets-main/robots/T1/T1_23dof.xml'))
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--iterations',type=int,default=30)
    parser.add_argument('--batch-size',type=int,default=512)
    parser.add_argument('--compile',action='store_true')
    parser.add_argument('--limit',type=int,default=None,help='Explicit subset for validation only; omit for all motions')
    parser.add_argument('--force',action='store_true')
    args=parser.parse_args()
    os.environ['SUPERMIMIC_ROBOT']='k1'
    import numpy as np
    import torch
    from supermimic.retarget import RobotSource,K1Retargeter
    from supermimic.basic_motions import load_native_k1,prepare_reference
    from supermimic.robot_spec import K1

    torch.set_num_threads(4)
    root=args.datasets.resolve()
    discovered=sorted(root.rglob('*.npz'))
    files=[path for path in discovered if not excluded_source(path,root)]
    if not files:
        parser.error(f'No NPZ motions found under {root}')
    all_count=len(files)
    if args.limit is not None:
        files=files[:args.limit]
    args.output.mkdir(parents=True,exist_ok=True)
    sources={kind:RobotSource(kind,path) for kind,path in [('g1',args.g1_model),('t1',args.t1_model)]}
    converter=K1Retargeter(args.device,args.compile)
    config={
        'version':1,'iterations':args.iterations,'batch_size':args.batch_size,'fps':50.0,
        'target_model_sha256':hashlib.sha256(K1.mjcf_path.read_bytes()).hexdigest(),
        'source_model_sha256':{kind:hashlib.sha256(Path(s.model_path).read_bytes()).hexdigest() for kind,s in sources.items()},
        'retarget_code_sha256':hashlib.sha256((Path(__file__).resolve().parents[1]/'supermimic/retarget.py').read_bytes()).hexdigest(),
        'importer_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'native_k1_importer_sha256':hashlib.sha256((Path(__file__).resolve().parents[1]/'supermimic/basic_motions.py').read_bytes()).hexdigest(),
    }
    config_id=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    manifest={
        'robot':'k1','quaternion_order':'xyzw','joint_names':list(K1.joint_names),'clips':{},
        'dataset_root':str(root),'source_motion_count':all_count,'requested_motion_count':len(files),
        'excluded_source_directories':list(EXCLUDED_SOURCE_DIRECTORIES),
        'excluded_motion_count':len(discovered)-all_count,
        'excluded_non_motion_csv':[str(p.relative_to(root)) for p in sorted(root.rglob('*.csv')) if not excluded_source(p,root)],
        'retarget_config':config,'status':'running',
    }
    manifest_path=args.output/'manifest.json'
    start=time.time()
    print(f'Retargeting {len(files)}/{all_count} motions -> {args.output}; device={args.device}',flush=True)
    for number,path in enumerate(files,1):
        relative=str(path.relative_to(root))
        if 'booster_t1' in relative.lower():
            kind='t1'
        elif '/booster_k1/' in relative.lower():
            kind='k1'
        elif 'unitree g1' in relative.lower():
            kind='g1'
        else:
            raise ValueError(f'Cannot identify source robot from dataset path: {relative}')
        digest=hashlib.sha256(relative.encode()).hexdigest()[:12]
        slug=re.sub(r'[^a-zA-Z0-9_.-]+','_',path.stem)[:140]
        output=args.output/f'{kind}__{slug}__{digest}.csv'
        sidecar=output.with_suffix('.json')
        source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
        previous=json.loads(sidecar.read_text()) if sidecar.exists() else {}
        if (not args.force and output.exists() and previous.get('config_id')==config_id
                and previous.get('source_sha256')==source_hash):
            record=previous
            action='reused'
        else:
            if kind=='k1':
                native,fps,info=load_native_k1(path)
                converted,metrics=prepare_reference(native,fps)
                info.update(source_robot='k1',target_fps=50.0,output_frames=len(converted))
            else:
                p,R,q,info=sources[kind].load(path)
                converted,metrics=converter.convert(sources[kind],p,R,q,args.iterations,args.batch_size)
            if len(converted)<33:
                raise ValueError(f'{path}: only {len(converted)} control frames; shorter than the default imagination horizon')
            temporary=output.with_suffix('.csv.tmp')
            np.savetxt(temporary,converted,delimiter=',',fmt='%.8g')
            temporary.replace(output)
            record={**info,'fps':50.0,'source_file':relative,'source_sha256':source_hash,
                    'config_id':config_id,'retarget_metrics':metrics}
            sidecar.write_text(json.dumps(record,indent=2)+'\n')
            action='converted'
        manifest['clips'][output.name]=record
        manifest['completed_motion_count']=len(manifest['clips'])
        manifest['total_control_frames']=sum(r['output_frames'] for r in manifest['clips'].values())
        manifest['elapsed_seconds']=round(time.time()-start,2)
        temp_manifest=manifest_path.with_suffix('.json.tmp')
        temp_manifest.write_text(json.dumps(manifest,indent=2)+'\n')
        temp_manifest.replace(manifest_path)
        metrics=record['retarget_metrics']
        detail=(f'feet RMSE={metrics["foot_position_rmse_m"]:.3f}m, hands RMSE={metrics["hand_position_rmse_m"]:.3f}m'
                if kind!='k1' else f'native K1, time scale={metrics["time_scale_factor"]:.3f}')
        print(f'[{number:3d}/{len(files)}] {action} {kind} {path.name}: '
              f'{record["output_frames"]} frames, {detail}, elapsed={time.time()-start:.1f}s',flush=True)
    manifest['status']='complete'
    manifest['duration_hours']=sum((r['output_frames']-1)*0.02 for r in manifest['clips'].values())/3600
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'COMPLETE: {len(files)} motions, {manifest["total_control_frames"]} control frames, '
          f'{manifest["duration_hours"]:.3f} h; manifest={manifest_path}',flush=True)


if __name__=='__main__':
    main()
