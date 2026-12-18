"""Build natural arm references from intact source arms and the smooth K1 body."""

import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from supermimic.natural_arm_swing import NaturalArmSwing
from supermimic.robot_spec import K1


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    source = ROOT / 'data/k1_natural_standing_smoothed_v2'
    folder = ROOT / 'data/k1_natural_arm_swing_v3'
    folder.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((source / 'inventory.json').read_text())
    previous = json.loads((source / 'manifest.json').read_text())
    ifi_model = ROOT.parent / 'IFI_BOOSTER_MIMIC/booster_assets-main/robots/K1/K1_22dof.xml'
    processor = NaturalArmSwing([('motionlab_k1', K1.mjcf_path), ('ifi_k1', ifi_model)])
    model = mujoco.MjModel.from_xml_path(str(ifi_model))
    sys.path.insert(0, str(ROOT.parent / 'IFI_BOOSTER_MIMIC/scripts'))
    from prepare_motionlab_k1 import convert
    manifest = {**previous, 'version': 'natural_arm_swing_v3', 'status': 'preparing', 'clips': {}, 'motions': []}
    motions = []
    for index, item in enumerate(inventory['motions']):
        if digest(item['smoothed_csv']) != item['csv_sha256'] or digest(item['before_csv']) != item['before_csv_sha256']:
            raise ValueError('Source reference changed: ' + item['id'])
        before = np.loadtxt(item['smoothed_csv'], delimiter=',', ndmin=2)
        raw = np.loadtxt(item['before_csv'], delimiter=',', ndmin=2)
        states, weights, report = processor.process(before, raw, item['category'], np.load(item['weights_file']), item['fps'])
        output = folder / (item['id'] + '.csv')
        temporary = output.with_suffix('.partial.csv')
        np.savetxt(temporary, states, delimiter=',', fmt='%.17g')
        temporary.replace(output)
        weights_file = output.with_suffix('.standing.npy')
        np.save(weights_file, weights)
        meta = {**previous['clips'][output.name], 'arm_swing': report, 'csv_sha256': digest(output),
                'arm_swing_input_csv': item['smoothed_csv'], 'arm_swing_input_sha256': item['csv_sha256']}
        npz = output.with_suffix('.partial.npz')
        meta['validation'] = convert(output, meta, list(K1.joint_names), model, npz)
        npz.replace(output.with_suffix('.npz'))
        manifest['clips'][output.name] = meta
        manifest['motions'].append(output.with_suffix('.npz').name)
        motions.append({**item, 'arm_swing_csv': str(output), 'arm_swing_weights_file': str(weights_file),
                        'arm_swing_sha256': meta['csv_sha256'], 'arm_swing': report})
        print(f"[{index + 1}/{len(inventory['motions'])}] {item['id']}: {report['changed_frames']} adjusted frames, "
              f"shoulder ranges={np.round(report['shoulder_pitch_range_rad'], 3).tolist()}", flush=True)
    preserved = all(digest(item['before_csv']) == item['before_csv_sha256']
                    and digest(item['smoothed_csv']) == item['csv_sha256'] for item in motions)
    if not preserved:
        raise ValueError('An input reference changed while preparing natural arms')
    manifest['status'] = 'complete'
    summary = {'version': manifest['version'], 'motions': len(motions), 'frames': sum(x['frames'] for x in motions),
               'adjusted_motions': sum(x['arm_swing']['changed_frames'] > 0 for x in motions),
               'adjusted_frames': sum(x['arm_swing']['changed_frames'] for x in motions),
               'protected_support_motions': sum(x['arm_swing']['support_motion_preserved'] for x in motions),
               'old_locked_frames_with_leg_motion': sum(x['arm_swing'].get('old_standing_frames_with_leg_motion', 0) for x in motions),
               'original_references_preserved': preserved, 'training_started': False,
               'all_geometry_checks_passed': all(r['passed'] for x in motions for r in x['arm_swing']['geometry'])}
    for name, value in [('manifest', manifest), ('validation', summary), ('inventory', {'version': manifest['version'], 'motions': motions})]:
        temporary = folder / (name + '.partial.json')
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
        temporary.replace(folder / (name + '.json'))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
