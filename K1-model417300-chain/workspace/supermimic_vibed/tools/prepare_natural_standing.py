"""Create versioned K1 references with relaxed arms and an inspector inventory."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dashboard.server import Repository
from supermimic.robot_spec import K1
from supermimic.standing_arms import StandingArmCorrector


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dataset_group(meta):
    source = str(meta.get('source_file', ''))
    source_root = str(meta.get('source_root', ''))
    if source.startswith('IFI_BOOSTER_MIMIC/'):
        return 'ifi_kick', 'IFI 视频踢球', 't1'
    if 'LAFAN1' in source_root or source.startswith('g1/'):
        return 'lafan1_football', 'LAFAN1 足球扩展', 'g1'
    if 'K1_Recovery_BHuman' in source:
        return 'k1_recovery', 'K1 原生起身关键帧', 'k1'
    if 'Booster_K1_Basic' in source_root or source.startswith('soccer/booster_k1'):
        return 'booster_k1_basic', 'Booster K1 原生动作', 'k1'
    robot = meta.get('source_robot', 'k1')
    return 'motion_dataset_' + robot, 'Motion Dataset · ' + robot.upper(), robot


def main():
    folder = ROOT / 'data/k1_natural_standing_v1'
    folder.mkdir(parents=True, exist_ok=True)
    repository = Repository(record_gpu=None)
    unique = {}
    for item in repository.catalog_items():
        key = (item['id'], item['csv_sha256'])
        # Prefer the first historic library rather than rewriting any run's data.
        unique.setdefault(key, item)
    corrector = StandingArmCorrector()
    manifest = {'robot': 'k1', 'status': 'preparing', 'joint_names': list(K1.joint_names),
                'quaternion_order': 'xyzw', 'version': 'natural_standing_arms_v1',
                'training_status': 'untrained', 'clips': {}, 'motions': []}
    inventory = []
    for (identifier, sha), item in sorted(unique.items()):
        run, source_csv, meta = repository.clip(item['run'], identifier)
        if digest(source_csv) != sha:
            raise ValueError(f'Source changed: {source_csv}')
        states = np.loadtxt(source_csv, delimiter=',', ndmin=2)
        corrected, weights, report = corrector.correct(states, float(meta.get('fps', 50)))
        name = identifier + (('_' + sha[:8]) if identifier + '.csv' in manifest['clips'] else '')
        output = folder / (name + '.csv')
        temporary = output.with_suffix('.partial.csv')
        np.savetxt(temporary, corrected, delimiter=',', fmt='%.17g')
        temporary.replace(output)
        np.save(folder / (name + '.standing.npy'), weights)
        group, label, source_robot = dataset_group(meta)
        metadata = {**meta, 'fps': 50., 'output_frames': len(corrected), 'csv_sha256': digest(output),
                    'before_csv_sha256': sha, 'before_csv': str(source_csv),
                    'standing_correction': report, 'dataset_id': group, 'dataset_label': label,
                    'motion_file': name + '.npz'}
        manifest['clips'][output.name] = metadata
        manifest['motions'].append(name + '.npz')
        inventory.append({'id': name, 'name': item['name'], 'dataset_id': group, 'dataset_label': label,
            'source_robot': source_robot, 'source_file': meta.get('source_file'), 'source_metadata': meta,
            'origin_run': item['run'], 'before_csv': str(source_csv), 'corrected_csv': str(output),
            'weights_file': str(folder / (name + '.standing.npy')), 'frames': len(corrected), 'fps': 50.,
            'category': item['category'], 'augmentation': meta.get('augmentation', 'none'),
            'before_csv_sha256': sha, 'csv_sha256': digest(output), 'correction': report})
        print(f"[{len(inventory)}/{len(unique)}] {name}: {report['corrected_frames']} relaxed-arm frames", flush=True)
    manifest.update(motion_count=len(inventory), total_frames=sum(x['frames'] for x in inventory))
    # IFI NPZs include recomputed body state and velocities, not just changed joints.
    sys.path.insert(0, str(ROOT.parent / 'IFI_BOOSTER_MIMIC/scripts'))
    import mujoco
    from prepare_motionlab_k1 import convert
    model = mujoco.MjModel.from_xml_path(str(ROOT.parent / 'IFI_BOOSTER_MIMIC/booster_assets-main/robots/K1/K1_22dof.xml'))
    for name, meta in manifest['clips'].items():
        temporary = (folder / meta['motion_file']).with_suffix('.partial.npz')
        meta['validation'] = convert(folder / name, meta, list(K1.joint_names), model, temporary)
        temporary.replace(folder / meta['motion_file'])
    manifest['ifi_npz_model'] = str(ROOT.parent / 'IFI_BOOSTER_MIMIC/booster_assets-main/robots/K1/K1_22dof.xml')
    manifest['status'] = 'complete'
    temporary = folder / 'manifest.partial.json'
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    temporary.replace(folder / 'manifest.json')
    temporary = folder / 'inventory.partial.json'
    temporary.write_text(json.dumps({'version': manifest['version'], 'motions': inventory}, ensure_ascii=False, indent=2))
    temporary.replace(folder / 'inventory.json')
    summary = {'motions': len(inventory), 'datasets': dict(Counter(x['dataset_label'] for x in inventory)),
               'corrected_motions': sum(x['correction']['corrected_frames'] > 0 for x in inventory),
               'corrected_frames': sum(x['correction']['corrected_frames'] for x in inventory),
               'old_reference_hashes_preserved': all(digest(x['before_csv']) == x['before_csv_sha256'] for x in inventory),
               'training_started': False, 'output': str(folder)}
    (folder / 'validation.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
