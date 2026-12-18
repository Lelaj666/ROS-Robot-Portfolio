"""Simulator-independent labels for trained and prepared motion libraries.

The catalogue is an index: it does not rename or mutate training trajectories,
manifests or checkpoints. Unknown names remain explicitly unclassified.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

TAXONOMY_PATH = Path(__file__).resolve().parents[1]/'configs/motion_categories.json'
TAXONOMY = json.loads(TAXONOMY_PATH.read_text())
ANNOTATIONS = json.loads((TAXONOMY_PATH.parent/'motion_annotations.json').read_text())['clips']
TYPES = {t['id']: (group['id'], group['label'], t['label'])
         for group in TAXONOMY['groups'] for t in group['types']}


def classify_motion(filename, metadata):
    source = Path(metadata.get('source_file', filename)).stem.lower()
    clip = Path(filename).stem.lower()
    direction = None
    basis = 'source_name'
    if clip.startswith('lafan__directional__'):
        kind = clip.removeprefix('lafan__directional__').split('__')[0]
        subtype, direction = {
            'backward':('backward','后退'), 'left_side':('sidestep','向左'),
            'right_side':('sidestep','向右'), 'left_turn':('turn','向左'),
            'right_turn':('turn','向右')}.get(kind, ('unclassified', None))
        basis = 'heading_relative_root_velocity'
    elif source.startswith('fallandgetup'):
        subtype, basis = 'get_up', 'fallen_to_upright_reference'
    elif source.startswith('soccer-standard-'):
        subtype = 'standard_kick'
    elif source.startswith(('football_stylized-', 'soccer-stylized-')):
        subtype = 'styled_kick'
    elif re.fullmatch(r'(right_kick|left_kick|kick_ball\d+)', source):
        subtype = 'kick'
    elif source == 'goal_kick' or source.startswith('soccer_goal_kick_'):
        subtype = 'goal_kick'
    elif source == 'powerful_kick':
        subtype = 'power_kick'
    elif re.fullmatch(r'pass_ball\d+', source):
        subtype = 'pass'
    elif source.startswith('soccer_kick_'):
        subtype = 'kick'
    elif source == 'soccer_drill_run' or source.startswith('soccer_drill_run_'):
        subtype = 'football_run'
    elif source == 'jogging':
        subtype = 'jog'
    elif source.startswith('sprint'):
        subtype = 'sprint'
    elif source == 'running' or re.fullmatch(r'run\d+_subject\d+', source):
        subtype = 'run'
    elif source == 'soccer_walk' or re.fullmatch(r'walking\d+|walk\d+_subject\d+', source):
        subtype = 'walk'
    else:
        subtype, basis = 'unclassified', 'unknown'
    annotation = {**ANNOTATIONS.get(Path(filename).name,{}), **metadata.get('classification',{})}
    if annotation.get('type_id') in TYPES:
        subtype = annotation['type_id']
        basis = annotation.get('basis','reviewed_annotation')
    group, group_label, type_label = TYPES[subtype]
    side = None
    if group == 'ball':
        if source.endswith('_left') or source.startswith('left_kick'):
            side = '左脚'
        elif source.endswith('_right') or source.startswith('right_kick'):
            side = '右脚'
        if 'side' in annotation:
            side = annotation['side'] if annotation['side'] in {'左脚','右脚'} else None
            basis = annotation.get('basis','reviewed_annotation')
    tags = [v for v in (side, direction) if v]
    return {'group_id':group, 'group_label':group_label, 'type_id':subtype,
            'type_label':type_label, 'side':side, 'direction':direction,
            'tags':tags, 'basis':basis, 'path':f'{group_label} / {type_label}'}


def summarize(items):
    groups = []
    for group in TAXONOMY['groups']:
        types = []
        for kind in group['types']:
            members = [m for m in items if m['type_id'] == kind['id']]
            if members:
                trained = sum(m['training_state'] == 'trained' for m in members)
                types.append({**kind, 'count':len(members), 'trained':trained,
                              'reference':len(members)-trained})
        if types:
            groups.append({'id':group['id'], 'label':group['label'], 'types':types,
                           'count':sum(t['count'] for t in types),
                           'trained':sum(t['trained'] for t in types),
                           'reference':sum(t['reference'] for t in types)})
    trained = sum(m['training_state'] == 'trained' for m in items)
    return {'total':len(items), 'trained':trained, 'reference':len(items)-trained,
            'type_count':sum(len(g['types']) for g in groups), 'groups':groups}
