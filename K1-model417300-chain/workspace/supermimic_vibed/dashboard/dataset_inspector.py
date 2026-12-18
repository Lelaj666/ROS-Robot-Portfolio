"""Read-only dataset inspection with explicit source/K1 joint conventions."""

from functools import lru_cache
from pathlib import Path
from collections import deque
import json

from flask import abort, jsonify, request, send_file, send_from_directory
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import yaml

from supermimic.robot_spec import G1_JOINT_NAMES, K1

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/k1_natural_arm_swing_v3'
SMOOTHED_DATA = ROOT / 'data/k1_natural_standing_smoothed_v2'
STANDING_DATA = ROOT / 'data/k1_natural_standing_v1'
MODEL_PATHS = {
    'k1': K1.mjcf_path,
    'k1_native': ROOT.parent / 'IFI_BOOSTER_MIMIC/booster_assets-main/robots/K1/K1_22dof.xml',
    'g1': ROOT.parent / 'video2robot/third_party/GMR/assets/unitree_g1/g1_mocap_29dof.xml',
    't1': ROOT.parent / 'IFI_BOOSTER_MIMIC/booster_assets-main/robots/T1/T1_23dof.xml',
}
MODEL_LABELS = {'k1': 'Booster K1', 'k1_native': 'Booster K1 · 原生模型', 'g1': 'Unitree G1', 't1': 'Booster T1'}


def read_inventory():
    path = DATA / 'inventory.json'
    if not path.is_file():
        path = SMOOTHED_DATA / 'inventory.json'
    if not path.is_file():
        path = STANDING_DATA / 'inventory.json'
    if not path.is_file():
        abort(503, '数据集修正版尚未准备完成')
    return json.loads(path.read_text())


def find_clip(identifier):
    for item in read_inventory()['motions']:
        if item['id'] == identifier:
            return item
    abort(404, '没有这个数据集动作')


@lru_cache(maxsize=4)
def robot_model(robot):
    if robot not in MODEL_PATHS:
        abort(404, '未知机器人模型')
    return mujoco.MjModel.from_xml_path(str(MODEL_PATHS[robot]))


def joint_names(robot):
    if robot in {'k1', 'k1_native'}:
        return list(K1.joint_names)
    if robot == 'g1':
        return list(G1_JOINT_NAMES)
    model = robot_model(robot)
    return [model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]


def group_name(name):
    lower = name.lower()
    if 'head' in lower:
        return '头部'
    if any(part in lower for part in ('shoulder', 'elbow', 'wrist')):
        return '左臂' if 'left' in lower else '右臂'
    if any(part in lower for part in ('hip', 'knee', 'ankle')):
        return '左腿' if 'left' in lower else '右腿'
    return '躯干'


def describe_model(robot):
    model = robot_model(robot)
    names = joint_names(robot)
    joints = []
    for index, name in enumerate(names):
        jid = model.joint(name).id
        joints.append({'index': index, 'name': name, 'group': group_name(name),
                       'limits': model.jnt_range[jid].tolist()})
    bodies = []
    for bid in range(1, model.nbody):
        body = {'name': model.body(bid).name, 'parent': int(model.body_parentid[bid]) - 1,
                'pos': model.body_pos[bid].tolist(), 'quat': model.body_quat[bid][[1, 2, 3, 0]].tolist(), 'visuals': []}
        for jid in range(model.body_jntadr[bid], model.body_jntadr[bid] + model.body_jntnum[bid]):
            name = model.joint(jid).name
            if name in names:
                body['joint'] = {'index': names.index(name), 'axis': model.jnt_axis[jid].tolist(),
                                 'pos': model.jnt_pos[jid].tolist()}
        geoms = [i for i in range(model.ngeom) if model.geom_bodyid[i] == bid and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH]
        visuals = [i for i in geoms if model.geom_group[i] == 1]
        for gid in visuals or geoms[:1]:
            body['visuals'].append({'mesh': int(model.geom_dataid[gid]), 'pos': model.geom_pos[gid].tolist(),
                                   'quat': model.geom_quat[gid][[1, 2, 3, 0]].tolist()})
        bodies.append(body)
    return {'robot': robot, 'label': MODEL_LABELS[robot], 'dof': len(names), 'joints': joints, 'bodies': bodies}


def resample(states, fps, target=50):
    if np.isclose(fps, target):
        return states
    times = np.arange(len(states)) / fps
    output_times = np.arange(int(np.floor(times[-1] * target + 1e-7)) + 1) / target
    output = np.empty((len(output_times), states.shape[1]))
    for i in [0, 1, 2, *range(7, states.shape[1])]:
        output[:, i] = np.interp(output_times, times, states[:, i])
    output[:, 3:7] = Slerp(times, Rotation.from_quat(states[:, 3:7]))(output_times).as_quat()
    return output


def breadth_first_joints(model):
    queue, names = deque([0]), []
    while queue:
        body = queue.popleft()
        queue.extend(i for i in range(1, model.nbody) if model.body_parentid[i] == body)
        for jid in range(model.body_jntadr[body], model.body_jntadr[body] + model.body_jntnum[body]):
            if model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE:
                names.append(model.joint(jid).name)
    return names


def source_path(item):
    meta = item['source_metadata']
    source = Path(meta.get('source_file', ''))
    if item['dataset_id'] == 'ifi_kick':
        return ROOT.parent / 'IFI_BOOSTER_MIMIC/booster_assets-main/motions/T1/video_012.npz'
    if source.is_absolute():
        return source
    if meta.get('source_root'):
        return Path(meta['source_root']) / source
    return ROOT.parent / 'datasets' / source


def keyframe_source(item, path):
    block = yaml.safe_load(path.read_text())['commands'][item['source_metadata']['source_motion']]
    q = np.asarray(block['poses'], dtype=float)
    angles = np.asarray(block['torso'], dtype=float)
    durations = np.asarray(block['time'], dtype=float)
    keys = np.r_[q[:1], q]
    angles = np.r_[angles[:1], angles]
    boundaries = np.r_[0., durations.cumsum()]
    times = np.arange(int(np.ceil(boundaries[-1] * 50)) + 1) / 50
    segment = np.minimum(np.searchsorted(boundaries, times, side='right') - 1, len(keys) - 2)
    u = np.clip((times - boundaries[segment]) / (boundaries[segment + 1] - boundaries[segment]), 0, 1)
    u = u**3 * (10 - 15 * u + 6 * u**2)
    states = np.zeros((len(times), 29))
    states[:, 7:] = keys[segment] + u[:, None] * (keys[segment + 1] - keys[segment])
    torso = angles[segment] + u[:, None] * (angles[segment + 1] - angles[segment])
    states[:, 3:7] = Rotation.from_euler('xyz', np.c_[torso, np.zeros(len(times))]).as_quat()
    model = robot_model('k1_native')
    data = mujoco.MjData(model)
    addresses = [model.jnt_qposadr[model.joint(n).id] for n in joint_names('k1_native')]
    vertices = []
    for gid in range(model.ngeom):
        if not (model.geom_contype[gid] or model.geom_conaffinity[gid]):
            continue
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = model.geom_dataid[gid]
            start, count = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
            points = model.mesh_vert[start:start + count]
        else:
            points = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * model.geom_size[gid]
        vertices.append((gid, points))
    for frame in states:
        data.qpos[:3] = 0
        data.qpos[3:7] = frame[[6, 3, 4, 5]]
        data.qpos[addresses] = frame[7:]
        mujoco.mj_forward(model, data)
        minimum = min((points @ data.geom_xmat[gid].reshape(3, 3)[2] + data.geom_xpos[gid, 2]).min()
                      for gid, points in vertices)
        frame[2] = .002 - minimum
    return states, 'k1_native', 50., '原始关键帧插值（根高度按碰撞几何估算）'


def load_source(item):
    meta = item['source_metadata']
    path = source_path(item)
    robot = 'k1_native' if item['source_robot'] == 'k1' else item['source_robot']
    names = joint_names(robot)
    if path.suffix in {'.yaml', '.yml'}:
        return keyframe_source(item, path)
    if not path.is_file():
        abort(404, '原始数据文件暂不可用')
    if path.suffix == '.csv':
        states = np.loadtxt(path, delimiter=',', ndmin=2)
        source_names = meta.get('source_joint_names', names)
        if states.shape[1] != 7 + len(source_names):
            abort(409, '原始 CSV 的关节数与记录不一致')
        states = np.c_[states[:, :7], states[:, 7:][:, [source_names.index(name) for name in names]]]
        fps = float(meta['source_fps'])
        if meta.get('source_quaternion_order') == 'wxyz':
            states[:, 3:7] = states[:, [4, 5, 6, 3]]
    else:
        with np.load(path, allow_pickle=False) as archive:
            if 'qpos' in archive:
                raw = np.array(archive['qpos'], dtype=float)
                source_names = [robot_model(robot).joint(i).name for i in range(robot_model(robot).njnt)
                                if robot_model(robot).jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
                if 'joint_names' in archive:
                    given = archive['joint_names'].tolist()
                    if set(names).issubset(given):
                        source_names = [n for n in given if n in names]
                states = np.c_[raw[:, :3], raw[:, [4, 5, 6, 3]], raw[:, 7:][:, [source_names.index(n) for n in names]]]
            else:
                source_names = archive['joint_names'].tolist() if 'joint_names' in archive else breadth_first_joints(robot_model(robot))
                root = archive['body_names'].tolist().index('Trunk') if 'body_names' in archive and 'Trunk' in archive['body_names'] else 0
                states = np.c_[archive['body_pos_w'][:, root], archive['body_quat_w'][:, root][:, [1, 2, 3, 0]],
                               archive['joint_pos'][:, [source_names.index(n) for n in names]]]
            fps = float(meta.get('source_fps', 50.))
            for field in ('fps', 'frequency'):
                if field in archive:
                    fps = float(np.asarray(archive[field]).reshape(-1)[0])
                    break
    states = resample(states, fps)
    window = meta.get('source_target_50hz_frame_range')
    if window:
        start, end = map(int, window)
        if not 0 <= start < end <= len(states):
            abort(409, '来源片段索引超出原始时间轴')
        states = states[start:end].copy()
    return states, robot, 50., '原始来源（镜像前）' if item.get('augmentation') == 'sagittal_mirror' else '原始机器人动作'


def playback(item, version):
    if version == 'source':
        states, robot, fps, label = load_source(item)
    elif version in {'before', 'corrected', 'smoothed', 'swing'}:
        key = {'before': 'before_csv', 'corrected': 'corrected_csv', 'smoothed': 'smoothed_csv', 'swing': 'arm_swing_csv'}[version]
        if key not in item:
            abort(503, '该数据版本尚未准备完成')
        states = np.loadtxt(item[key], delimiter=',', ndmin=2)
        robot, fps = 'k1', float(item['fps'])
        label = {'before': '转换后 K1 · 修正前', 'corrected': 'K1 · 自然垂臂（平滑前）',
                 'smoothed': 'K1 · 自然垂臂 + 全动作平滑', 'swing': 'K1 · 运动自然摆臂'}[version]
    else:
        abort(400, '未知数据版本')
    if states.shape[1] != len(joint_names(robot)) + 7 or len(states) < 3 or not np.isfinite(states).all():
        abort(409, '动作数值或自由度不正确')
    norms = np.linalg.norm(states[:, 3:7], axis=1, keepdims=True)
    if np.any(norms < 1e-8):
        abort(409, '根部四元数无效')
    states[:, 3:7] /= norms
    result = {'id': item['id'], 'robot': robot, 'robot_label': MODEL_LABELS[robot], 'version': version,
              'version_label': label, 'fps': fps, 'frames': len(states), 'dof': len(joint_names(robot)),
              'joint_names': joint_names(robot), 'duration': (len(states) - 1) / fps,
              'root_p': states[:, :3].tolist(), 'root_quat': states[:, 3:7].tolist(),
              'q': states[:, 7:].tolist(), 'qd': np.gradient(states[:, 7:], 1 / fps, axis=0).tolist(),
              'correction': item['correction']}
    if version != 'source':
        comparison_key = 'smoothed_csv' if version == 'swing' else 'corrected_csv' if version == 'smoothed' else 'before_csv'
        before = np.loadtxt(item[comparison_key], delimiter=',', ndmin=2)
        result['before_q'] = before[:, 7:].tolist()
        result['before_qd'] = np.gradient(before[:, 7:], 1 / fps, axis=0).tolist()
        result['before_root_p'] = before[:, :3].tolist()
        result['before_root_quat'] = (before[:, 3:7] / np.linalg.norm(before[:, 3:7], axis=1, keepdims=True)).tolist()
        result['comparison_label'] = '摆臂调整前' if version == 'swing' else '平滑前 · 自然垂臂' if version == 'smoothed' else '修正前 K1'
        result['standing_weight'] = np.load(item['arm_swing_weights_file'] if version == 'swing' else item['weights_file'], allow_pickle=False).tolist()
    if version == 'smoothed':
        result['smoothing'] = item['smoothing']
    if version == 'swing':
        result['arm_swing'] = item['arm_swing']
    return result


def register_dataset_routes(app, repo):
    @app.get('/datasets')
    def dataset_page():
        return send_from_directory(Path(__file__).parent / 'static', 'datasets.html')

    @app.get('/api/datasets')
    def datasets():
        inventory = read_inventory()
        groups = {}
        for item in inventory['motions']:
            group = groups.setdefault(item['dataset_id'], {'id': item['dataset_id'], 'label': item['dataset_label'],
                'source_robot': item['source_robot'], 'motion_count': 0, 'corrected_motion_count': 0})
            group['motion_count'] += 1
            group['corrected_motion_count'] += item['correction']['corrected_frames'] > 0
        return jsonify(version=inventory['version'], datasets=list(groups.values()),
            motions=[{k: v for k, v in item.items() if k not in {'source_metadata', 'before_csv', 'corrected_csv', 'smoothed_csv', 'arm_swing_csv', 'arm_swing_weights_file', 'weights_file'}}
                     for item in inventory['motions']])

    @app.get('/api/datasets/motion/<identifier>')
    def dataset_motion(identifier):
        item = find_clip(identifier)
        version = request.args.get('version', 'swing' if 'arm_swing_csv' in item else 'smoothed' if 'smoothed_csv' in item else 'corrected')
        fingerprint = item.get('arm_swing_sha256') if version == 'swing' else item['csv_sha256']
        return jsonify(repo.cached(('dataset', identifier, version, fingerprint), lambda: playback(item, version)))

    @app.get('/api/datasets/model/<robot>')
    def dataset_model(robot):
        return jsonify(repo.cached(('dataset_model', robot), lambda: describe_model(robot)))

    @app.get('/api/datasets/mesh/<robot>/<int:mesh>')
    def dataset_mesh(robot, mesh):
        model = robot_model(robot)
        if not 0 <= mesh < model.nmesh:
            abort(404)
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        face, face_count = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        return jsonify(vertices=model.mesh_vert[start:start + count].reshape(-1).tolist(),
                       faces=model.mesh_face[face:face + face_count].reshape(-1).tolist())

    @app.get('/api/datasets/download/<identifier>')
    def dataset_download(identifier):
        item = find_clip(identifier)
        kind = request.args.get('format', 'csv')
        if kind not in {'csv', 'npz'}:
            abort(400, '只支持 CSV 或 NPZ')
        version = request.args.get('version', 'swing' if 'arm_swing_csv' in item else 'smoothed' if 'smoothed_csv' in item else 'corrected')
        if version not in {'swing', 'smoothed', 'corrected'}:
            abort(400, '训练参考只支持自然摆臂、平滑版或垂臂修正版')
        key = {'swing': 'arm_swing_csv', 'smoothed': 'smoothed_csv', 'corrected': 'corrected_csv'}[version]
        if key not in item:
            abort(503, '该版本尚未准备完成')
        path = Path(item[key]).with_suffix('.' + kind)
        return send_file(path, as_attachment=True, download_name=f"{item['id']}_{version}.{kind}")
