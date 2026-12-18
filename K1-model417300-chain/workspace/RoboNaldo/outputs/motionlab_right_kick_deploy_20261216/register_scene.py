import hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,'/workspace/supermimic_vibed')
from supermimic.robot_spec import K1
base=Path(__file__).resolve().parent
root=Path('/workspace/supermimic_vibed')
run='robonaldo_k1_right_kick_417300_20261216'
clip='k1_right_kick'
checkpoint=Path('/workspace/RoboNaldo/logs/rsl_rl/k1_flat/2026-12-11_01-23-20_k1_stage3a_arm_action_penalty_10000/model_417300.pt')
folder=root/'logs'/run
folder.mkdir(exist_ok=True)
dataset=base/'reference'; dataset.mkdir(exist_ok=True)
def write(p,data): p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
with np.load(base/'policy.npz',allow_pickle=False) as data:
    assert list(data['joint_names'])==list(K1.joint_names)
    assert len(data['q'])>100 and 'ball_pose' in data
    reference=np.column_stack((data['ref_root_p'],Rotation.from_matrix(data['ref_root_R']).as_quat(),data['ref_q']))
    np.savetxt(dataset/(clip+'.csv'),reference,delimiter=',')
    frames=len(reference)
manifest={'robot':'k1','status':'complete','quaternion_order':'xyzw','joint_names':list(K1.joint_names),'clips':{clip+'.csv':{'display_name':'右脚踢球 · 已选模型 417300','source_robot':'k1','source_file':clip+'.csv','fps':50,'output_frames':frames,'csv_sha256':hashlib.sha256((dataset/(clip+'.csv')).read_bytes()).hexdigest()}}}
write(dataset/'manifest.json',manifest)
ckpt=folder/'ckpt_417300.pt'
if not ckpt.exists(): ckpt.symlink_to(checkpoint)
identity=f'{run}/{clip}/{ckpt.name}/{ckpt.stat().st_mtime_ns}/{ckpt.stat().st_size}'
fingerprint=hashlib.sha256(identity.encode()).hexdigest()[:24]
replay=root/'data/dashboard_recordings'/run; replay.mkdir(exist_ok=True)
shutil.copy2(base/'policy.npz',replay/(fingerprint+'.npz'))
report=json.loads((base/'policy.report.json').read_text())
report.update(model_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),deployment_mode='External policy inference in Isaac Lab / PhysX; recorded states rendered in MotionLab')
write(replay/(fingerprint+'.report.json'),report)
write(replay/(fingerprint+'.json'),{'id':fingerprint,'run':run,'clip':clip,'checkpoint':ckpt.name,'source_checkpoint':str(checkpoint)})
write(folder/'coverage.json',{'iteration':417300,'seen_motions':1,'total_motions':1,'transition_counts':{clip:1},'count_note':'Imported trained policy; transition count indicates inclusion, not training samples'})
write(folder/'args.json',{'robot':'k1','algorithm':'rsl_rl_ppo','backend':'ifi_physx','training_framework':'robonaldo','simulation_backend':'Isaac Lab / PhysX','training_stage':'right_kick_deployment','training_stage_label':'右脚踢球 · 足球场部署验证','display_name':'K1 · 右脚踢球 · 已选模型 417300 · 部署验证','task':'football_kick','soccer_skill':'kick','soccer_rl_enabled':True,'source_run':str(checkpoint.parent),'motion_dir':str(dataset),'iterations':417300,'motion_count':1,'motion_total_frames':frames,'num_envs':64,'score_units':'未导出累计奖励','recording_mode':'external_physx_precomputed','compatibility_note':'ifi_physx selects MotionLab PhysX body rendering adapter; model trained by RoboNaldo'})
route=f'/?run={run}&clip={clip}&checkpoint={ckpt.name}&recording={fingerprint}&scene=football&view=iso&autoplay=1'
write(base/'deployment.json',{'run':run,'route':route,'url':'http://127.0.0.1:8765'+route,'checkpoint':str(checkpoint),'recording':fingerprint,'mode':report['deployment_mode']})
print(route)
