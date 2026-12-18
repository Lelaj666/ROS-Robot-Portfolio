"""Publish a separately versioned, validated smooth K1 reference library."""

import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from supermimic.motion_smoothing import MotionSmoother
from supermimic.robot_spec import K1


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    source = ROOT / 'data/k1_natural_standing_v1'
    folder = ROOT / 'data/k1_natural_standing_smoothed_v2'
    folder.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((source / 'inventory.json').read_text())
    source_manifest = json.loads((source / 'manifest.json').read_text())
    ifi_model = ROOT.parent / 'IFI_BOOSTER_MIMIC/booster_assets-main/robots/K1/K1_22dof.xml'
    smoother = MotionSmoother([('motionlab_k1', K1.mjcf_path), ('ifi_k1', ifi_model)])
    model = mujoco.MjModel.from_xml_path(str(ifi_model))
    sys.path.insert(0, str(ROOT.parent / 'IFI_BOOSTER_MIMIC/scripts'))
    from prepare_motionlab_k1 import convert
    manifest = {**source_manifest, 'version': 'natural_standing_smoothed_v2', 'status': 'preparing', 'clips': {}, 'motions': []}
    motions = []
    for index, item in enumerate(inventory['motions']):
        if digest(item['corrected_csv']) != item['csv_sha256']:
            raise ValueError('Standing-corrected source hash changed: ' + item['id'])
        states = np.loadtxt(item['corrected_csv'], delimiter=',', ndmin=2)
        smooth, report = smoother.smooth(states, np.load(item['weights_file'], allow_pickle=False), item['fps'])
        output = folder / (item['id'] + '.csv')
        temporary = output.with_suffix('.partial.csv')
        np.savetxt(temporary, smooth, delimiter=',', fmt='%.17g')
        temporary.replace(output)
        meta = {**source_manifest['clips'][Path(item['corrected_csv']).name],
                'smoothing': report, 'csv_sha256': digest(output),
                'smoothing_input_csv': item['corrected_csv'], 'smoothing_input_sha256': item['csv_sha256']}
        npz = output.with_suffix('.partial.npz')
        meta['validation'] = convert(output, meta, list(K1.joint_names), model, npz)
        npz.replace(output.with_suffix('.npz'))
        manifest['clips'][output.name] = meta
        manifest['motions'].append(output.with_suffix('.npz').name)
        motions.append({**item, 'smoothed_csv': str(output), 'smoothing_input_sha256': item['csv_sha256'],
                        'csv_sha256': meta['csv_sha256'], 'smoothing': report})
        reduction = 1 - report['joint_roughness_after']['jerk_rms'] / max(report['joint_roughness_before']['jerk_rms'], 1e-30)
        print(f"[{index + 1}/{len(inventory['motions'])}] {item['id']}: strength={report['strength']:.4f}, jerk {-100*reduction:+.1f}%", flush=True)
    # Check all inputs again before publishing a complete inventory.
    preserved = all(digest(item['before_csv']) == item['before_csv_sha256']
                    and digest(item['corrected_csv']) == item['smoothing_input_sha256'] for item in motions)
    if not preserved:
        raise ValueError('An original reference changed during smoothing')
    manifest['status'] = 'complete'
    inventory = {'version': manifest['version'], 'motions': motions}
    reductions = [1 - item['smoothing']['joint_roughness_after']['jerk_rms'] /
                  max(item['smoothing']['joint_roughness_before']['jerk_rms'], 1e-30) for item in motions]
    summary = {'version': manifest['version'], 'motions': len(motions), 'frames': sum(x['frames'] for x in motions),
               'median_joint_jerk_reduction_percent': float(np.median(reductions) * 100),
               'min_joint_jerk_reduction_percent': float(min(reductions) * 100),
               'max_joint_jerk_reduction_percent': float(max(reductions) * 100),
               'original_references_preserved': preserved, 'training_started': False,
               'all_geometry_checks_passed': all(r['passed'] for x in motions for r in x['smoothing']['geometry'])}
    for name, value in [('manifest', manifest), ('validation', summary), ('inventory', inventory)]:
        temporary = folder / (name + '.partial.json')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        temporary.replace(folder / (name + '.json'))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
