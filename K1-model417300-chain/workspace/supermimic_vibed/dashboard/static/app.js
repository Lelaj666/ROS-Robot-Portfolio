import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { STLLoader } from './vendor/STLLoader.js';
import { FootballField } from './field.js';

const $ = id => document.getElementById(id);
const $$ = selector => [...document.querySelectorAll(selector)];
const format = (n, digits = 0) => Number.isFinite(Number(n)) && n !== null ? Number(n).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits }) : '—';
const escapeHTML = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const colors = { mint: '#80e4bd', purple: '#b4a0ed', orange: '#e9b279', blue: '#79b6ed', muted: '#87939f' };
const daggerMotionLabels = [['walk', '行走'], ['turn_left', '左转'], ['turn_right', '右转'], ['kick_right', '右脚踢腿'], ['kick_left', '左脚踢腿']];
const daggerMotions = () => {
  const evaluation = state.curves?.evaluation?.[0] || {};
  return daggerMotionLabels.filter(([key]) => Number.isFinite(evaluation[`${key}_completed`]));
};
const isSkillDagger = () => state.status?.task === 'skill_dagger';
const state = { run: '', scene: 'football', field: null, motions: [], source: 'all', group: 'all', type: 'all', catalog: null, catalogScope: 'all', catalogGroup: 'all', catalogType: 'all', catalogStatus: 'all', selected: null, data: null, reference: null, frame: 0, playing: false, loop: true, speed: 1, unit: 'deg', joint: 10, metric: 'q', tab: 'simulation', axis: 'iteration', status: null, curves: null, busy: false, generation: 0 };
Object.assign(state, { runs: [], frameworks: [], frameworkFilter: 'all', catalogFramework: 'all' });
window.motionLab = state;
let sceneView, jointChart, charts = [], toastTimer, lastClock = 0, lastTelemetry = 0, carry = 0;

function toast(message) {
  $('toast').textContent = message;
  $('toast').classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('show'), 4500);
}
async function api(path, options = {}) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `请求失败 (${response.status})`);
  return data;
}
const query = values => new URLSearchParams({ run: state.run, ...values }).toString();
const factor = () => state.unit === 'deg' ? 180 / Math.PI : 1;
const unitLabel = () => state.unit === 'deg' ? '°' : 'rad';
const sceneOptions = () => ({ layout: state.field.layout, ball_x: state.field.ball_x, ball_y: state.field.ball_y });
const approachSetup = () => state.status?.approach_scene || {ball_position:[3.5, 0, .103], target_position:[3.18, .075], ball_goal_distance_m:2.5};
const approachDistance = () => format(approachSetup().ball_goal_distance_m, 1);
const recordingQuery = () => query({ clip: state.selected, checkpoint: $('checkpoint-select').value, scene: state.scene, scene_options: JSON.stringify(sceneOptions()) });

function renderRunSelector() {
  const runs = state.runs.filter(run => state.frameworkFilter === 'all' || run.training_framework === state.frameworkFilter);
  $('run-select').innerHTML = state.frameworks.map(framework => {
    const members = runs.filter(run => run.training_framework === framework.id);
    return members.length ? `<optgroup label="${escapeHTML(framework.label)}">${members.map(run => `<option value="${escapeHTML(run.id)}" title="${escapeHTML(run.display_label)}（北京时间）&#10;任务编号：${escapeHTML(run.id)}">${escapeHTML(run.display_label || run.display_name)}</option>`).join('')}</optgroup>` : '';
  }).join('');
  $('run-select').value = state.run;
}
function renderFrameworkControls() {
  const frameworks = [{ id: 'all', label: '全部框架', run_count: state.runs.length }, ...state.frameworks];
  $('framework-filter').innerHTML = frameworks.map(framework => `<button data-framework="${escapeHTML(framework.id)}" class="${state.frameworkFilter === framework.id ? 'active' : ''}" aria-pressed="${state.frameworkFilter === framework.id}" ${framework.run_count ? '' : 'disabled'} title="${framework.run_count ? `筛选 ${escapeHTML(framework.label)} 的训练任务` : '暂无已接入的独立训练记录'}"><span>${escapeHTML(framework.label)}</span><small>${framework.run_count ? `${framework.run_count} 个任务` : '暂无已接入记录'}</small></button>`).join('');
  $('catalog-framework').innerHTML = '<option value="all">全部训练框架</option>' + state.frameworks.map(framework => `<option value="${escapeHTML(framework.id)}" ${framework.run_count ? '' : 'disabled'}>${escapeHTML(framework.label)}${framework.run_count ? '' : '（暂无记录）'}</option>`).join('');
  $('catalog-framework').value = state.catalogFramework;
  renderRunSelector();
}
async function changeRun(name, clip = null) {
  const selected = state.runs.find(run => run.id === name);
  if (!selected) return;
  if (state.frameworkFilter !== 'all' && selected.training_framework !== state.frameworkFilter) {
    state.frameworkFilter = selected.training_framework;
    renderFrameworkControls();
  }
  state.generation++; state.run = name; state.selected = null; state.data = null; state.reference = null; state.playing = false; state.busy = false;
  const generation = state.generation;
  state.status = null; state.motions = []; state.curves = null;
  state.group = 'all'; state.type = 'all';
  clearPlayback(); renderLibrary();
  syncNavigationAccess();
  $('run-select').value = name;
  const url = new URL(location.href);
  url.searchParams.set('run', name);
  if (state.frameworkFilter === 'all') url.searchParams.delete('framework'); else url.searchParams.set('framework', state.frameworkFilter);
  ['checkpoint', 'recording', 'clip'].forEach(key => url.searchParams.delete(key));
  history.replaceState(null, '', url);
  await refresh(true);
  if (generation !== state.generation) return;
  if (state.motions.length) await selectMotion(clip || state.motions[0].id);
}

class SceneView {
  constructor(description, options = {}) {
    this.description = description;
    this.element = $('viewport');
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#182028');
    this.scene.fog = new THREE.Fog('#182028', 9, 28);
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.02, 400);
    this.camera.up.set(0, 0, 1);
    this.renderer = new THREE.WebGLRenderer({ antialias: !options.lightweight, powerPreference: 'low-power' });
    this.renderer.setPixelRatio(options.lightweight ? 1 : Math.min(window.devicePixelRatio, 1.7));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.3;
    this.renderer.shadowMap.enabled = !options.lightweight;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.element.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.09;
    this.controls.minDistance = 0.65;
    this.controls.maxDistance = 320;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.target.set(0, 0, .48);
    this.defaultView = new URLSearchParams(window.location.search).get('view') || (state.scene === 'football' ? 'field' : 'iso');
    if (!['iso', 'front', 'side', 'field'].includes(this.defaultView)) this.defaultView = 'iso';
    this.view(this.defaultView);
    this.scene.add(new THREE.HemisphereLight('#e8f4ff', '#394d49', 2.4));
    const key = new THREE.DirectionalLight('#fff1d5', 3.0);
    key.position.set(-5, -7, 11); key.castShadow = true;
    key.shadow.mapSize.set(1536, 1536); key.shadow.camera.near = .5; key.shadow.camera.far = 50;
    key.shadow.camera.left = -20; key.shadow.camera.right = 20; key.shadow.camera.top = 20; key.shadow.camera.bottom = -20;
    key.shadow.bias = -.00025; key.shadow.normalBias = .025; this.scene.add(key);
    const rim = new THREE.DirectionalLight('#9db4ef', 1.8);
    rim.position.set(-3, 4, 3); this.scene.add(rim);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(100, 100), new THREE.MeshStandardMaterial({ color: '#26332f', roughness: 1 }));
    floor.position.z = -.008; floor.receiveShadow = true; this.scene.add(floor);
    const grid = new THREE.GridHelper(80, 160, '#3f5656', '#293a41');
    grid.rotation.x = Math.PI / 2; grid.position.z = -.004;
    grid.material.transparent = true; grid.material.opacity = .6; this.scene.add(grid);
    this.grid = grid;
    this.field = new FootballField(this.scene, state.field);
    this.setScene(state.scene, state.field);
    const origin = new THREE.AxesHelper(.18); origin.position.set(0, 0, .006); this.scene.add(origin);
    this.lastRoot = null; this.anchor = new THREE.Vector3();
    this.raycaster = new THREE.Raycaster();
    let down;
    this.renderer.domElement.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
    this.renderer.domElement.addEventListener('pointerup', e => {
      if (options.lightweight) return;
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5 || !this.solid) return;
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.raycaster.setFromCamera(new THREE.Vector2((e.clientX - rect.left) / rect.width * 2 - 1, -(e.clientY - rect.top) / rect.height * 2 + 1), this.camera);
      const hits = this.raycaster.intersectObjects(this.solid.meshes);
      if (hits.length && hits[0].object.userData.joint !== null) selectJoint(hits[0].object.userData.joint);
    });
    new ResizeObserver(() => this.resize()).observe(this.element);
    this.resize();
  }
  resize() {
    const width = this.element.clientWidth, height = this.element.clientHeight;
    if (!width || !height) return;
    this.camera.aspect = width / height; this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    if (this.activeView === 'field') this.view('field');
  }
  view(preset) {
    this.activeView = preset;
    if (preset === 'field') {
      const config = this.field?.config || state.field;
      const vertical = THREE.MathUtils.degToRad(this.camera.fov / 2);
      const horizontal = Math.atan(Math.tan(vertical) * this.camera.aspect);
      const direction = new THREE.Vector3(.75, -1.1, 1.1).normalize();
      const right = new THREE.Vector3(0, 0, 1).cross(direction).normalize();
      const up = direction.clone().cross(right).normalize();
      const margin = config.half_field ? .4 : 6;
      let distance = 0;
      for (const x of [-config.length / 2 - margin, config.length / 2 + config.goal_depth + margin]) {
        for (const y of [-config.width / 2 - margin, config.width / 2 + margin]) {
          for (const z of [0, config.half_field ? config.goal_height + .3 : 5.3]) {
            const point = new THREE.Vector3(x, y, z - .2);
            distance = Math.max(distance, point.dot(direction) + Math.abs(point.dot(right)) / (Math.tan(horizontal) * .9),
              point.dot(direction) + Math.abs(point.dot(up)) / (Math.tan(vertical) * .9));
          }
        }
      }
      this.controls.target.set(0, 0, .2);
      this.camera.position.copy(this.controls.target).addScaledVector(direction, distance);
      this.controls.update(); $('follow-root').checked = false;
      $$('.view-buttons [data-view]').forEach(b => b.classList.toggle('active', b.dataset.view === 'field'));
      return;
    }
    const positions = { iso: [1.45, -1.6, .85], front: [2.2, 0, .55], side: [0, -2.2, .55] };
    this.camera.position.copy(this.controls.target).add(new THREE.Vector3(...positions[preset]));
    this.controls.update();
    $$('.view-buttons [data-view]').forEach(b => b.classList.toggle('active', b.dataset.view === preset));
  }
  setScene(kind, config) {
    const football = kind === 'football';
    const sceneChanged = this.field.root.visible !== football;
    this.field.root.visible = football; this.grid.visible = !football;
    this.scene.background.set(football ? '#9eb8c3' : '#182028');
    this.scene.fog.color.copy(this.scene.background);
    this.scene.fog.near = football ? 150 : 9;
    this.scene.fog.far = football ? 450 : 28;
    if (JSON.stringify(this.field.config) !== JSON.stringify(config)) this.field.updateConfig(config);
    document.querySelector('.scene-hint').textContent = football
      ? `${config.half_field ? '单球门训练半场' : '足球场'} ${config.length} × ${config.width} m · 拖动旋转 · 滚轮缩放 · 右键平移 · 点击关节查看`
      : '动作实验室 · 拖动旋转 · 滚轮缩放 · 右键平移 · 点击关节查看';
    if (sceneChanged) {
      this.defaultView = new URLSearchParams(window.location.search).get('view') || (football ? 'field' : 'iso');
      this.view(this.defaultView);
    } else if (this.activeView === 'field') {
      this.view('field');
    }
  }
  async load() {
    const loader = new STLLoader();
    const urls = [...new Set(this.description.bodies.flatMap(b => b.visuals.map(v => v.url)))];
    const geometries = new Map(await Promise.all(urls.map(async url => [url, await loader.loadAsync(url)])));
    this.geometries = geometries;
    this.solid = this.buildRobot(geometries, false);
    this.ghost = this.buildRobot(geometries, true);
    this.solid.root.visible = Boolean(state.data);
    this.ghost.root.visible = false;
    this.scene.add(this.solid.root, this.ghost.root);
    $('scene-loading').hidden = true;
    this.highlight(state.joint);
  }
  buildRobot(geometries, ghost) {
    const bodies = [], joints = [], meshes = [];
    let root;
    for (const body of this.description.bodies) {
      const base = new THREE.Group();
      base.position.fromArray(body.pos); base.quaternion.fromArray(body.quat);
      if (body.parent >= 0) bodies[body.parent].content.add(base); else root = base;
      let content = base;
      if (body.joint) {
        const pivot = new THREE.Group(), rotating = new THREE.Group(), offset = new THREE.Group();
        pivot.position.fromArray(body.joint.pos);
        offset.position.fromArray(body.joint.pos).negate();
        base.add(pivot); pivot.add(rotating); rotating.add(offset); content = offset;
        joints[body.joint.index] = { node: rotating, axis: new THREE.Vector3(...body.joint.axis) };
      }
      const joint = body.joint ? body.joint.index : body.parent >= 0 ? bodies[body.parent].joint : null;
      for (const visual of body.visuals) {
        const accent = /Arm_1|Hip_Roll|Ankle_Cross/.test(body.name);
        const material = new THREE.MeshStandardMaterial({ color: ghost ? '#b9a0f2' : accent ? '#7bb69f' : '#c5d4d4', metalness: .35, roughness: .43, transparent: ghost, opacity: ghost ? .27 : 1, depthWrite: !ghost });
        const mesh = new THREE.Mesh(geometries.get(visual.url), material);
        mesh.position.fromArray(visual.pos); mesh.quaternion.fromArray(visual.quat); mesh.scale.fromArray(visual.scale);
        mesh.castShadow = !ghost; mesh.receiveShadow = !ghost;
        mesh.userData.joint = joint; content.add(mesh); meshes.push(mesh);
      }
      bodies.push({ base, content, joint });
    }
    return { root, bodies, joints, meshes };
  }
  highlight(index) {
    if (!this.solid) return;
    this.solid.meshes.forEach(mesh => {
      mesh.material.emissive.set(mesh.userData.joint === index ? '#2c7453' : '#000000');
      mesh.material.emissiveIntensity = .5;
    });
  }
  reset(data) {
    this.solid.root.visible = true;
    this.anchor.fromArray(data.reference.root_p[0]); this.anchor.z = 0;
    this.lastRoot = null;
    this.setScene(state.scene, data.scene || state.field);
    this.field.setBallPose([state.field.ball_x, state.field.ball_y, state.field.ball_radius + .005, 0, 0, 0, 1]);
    if (!this.soccerTarget) {
      const geometry = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, -.4, .02), new THREE.Vector3(0, -.4, .3),
        new THREE.Vector3(0, .4, .3), new THREE.Vector3(0, .4, .02)]);
      this.soccerTarget = new THREE.Line(geometry, new THREE.LineBasicMaterial({color: '#70f6bd'}));
      this.scene.add(this.soccerTarget);
    }
    this.soccerTarget.visible = Boolean(data.report?.soccer && data.ball);
    if (this.soccerTarget.visible) this.soccerTarget.position.set(data.ball.pose[0][0] + .5 - this.anchor.x, data.ball.pose[0][1] - this.anchor.y, 0);
    this.controls.target.set(0, 0, .46); this.view(this.defaultView);
    if (data.report?.soccer && data.ball) {
      const xs = data.ball.pose.map(p => p[0] - this.anchor.x);
      const centerX = (Math.min(0, ...xs) + Math.max(0, ...xs)) / 2;
      this.controls.target.set(centerX, 0, .35);
      this.camera.position.copy(this.controls.target).add(new THREE.Vector3(2.5, -3, 1.6));
      this.controls.update();
    }
    if (this.path) { this.scene.remove(this.path); this.path.geometry.dispose(); this.path.material.dispose(); }
    const points = [], source = data.reference.root_p;
    const stride = Math.max(1, Math.floor(source.length / 2500));
    for (let i = 0; i < source.length; i += stride) points.push(new THREE.Vector3(source[i][0] - this.anchor.x, source[i][1] - this.anchor.y, .005));
    this.path = new THREE.Line(new THREE.BufferGeometry().setFromPoints(points), new THREE.LineBasicMaterial({ color: '#82c7ac', transparent: true, opacity: .45 }));
    this.scene.add(this.path);
  }
  clear() {
    if (this.solid) this.solid.root.visible = false;
    if (this.ghost) this.ghost.root.visible = false;
    if (this.soccerTarget) this.soccerTarget.visible = false;
    if (this.path) {
      this.scene.remove(this.path); this.path.geometry.dispose(); this.path.material.dispose(); this.path = null;
    }
    this.lastRoot = null;
  }
  setPose(robot, values, frame, offsetY = 0, anchorXY = null, origin = this.anchor) {
    // Restore the browser skeleton when switching away from recorded body poses.
    this.description.bodies.forEach((body, i) => {
      if (body.parent >= 0) {
        robot.bodies[i].base.position.fromArray(body.pos);
        robot.bodies[i].base.quaternion.fromArray(body.quat);
      }
    });
    const p = values.root_p[frame];
    robot.root.position.set(p[0] - origin.x, p[1] - origin.y + offsetY, p[2]);
    if (anchorXY) { robot.root.position.x = anchorXY.x; robot.root.position.y = anchorXY.y + offsetY; }
    robot.root.quaternion.fromArray(values.root_quat[frame]);
    values.q[frame].forEach((q, index) => robot.joints[index].node.quaternion.setFromAxisAngle(robot.joints[index].axis, q));
    if (values.body_p) {
      // Use the measured PhysX body frames, including IFI's exact link offsets.
      const indices = new Map(values.body_names.map((name, i) => [name, i]));
      const shift = new THREE.Vector3(robot.root.position.x - p[0], robot.root.position.y - p[1], 0);
      robot.root.updateMatrixWorld(true);
      this.description.bodies.forEach((body, i) => {
        const recorded = indices.get(body.name);
        if (recorded === undefined || body.parent < 0) return;
        const { base, content } = robot.bodies[i];
        const inner = base.matrixWorld.clone().invert().multiply(content.matrixWorld);
        const desired = new THREE.Matrix4().compose(
          new THREE.Vector3(...values.body_p[frame][recorded]).add(shift),
          new THREE.Quaternion(...values.body_quat[frame][recorded]), new THREE.Vector3(1, 1, 1));
        const local = robot.bodies[body.parent].content.matrixWorld.clone().invert().multiply(desired).multiply(inner.invert());
        local.decompose(base.position, base.quaternion, base.scale);
        base.updateMatrixWorld(true);
      });
    }
  }
  pose(data, frame) {
    if (!this.solid) return;
    const policy = data.policy;
    const apart = policy && $('side-by-side').checked;
    this.setPose(this.solid, policy || data.reference, frame, apart ? -.34 : 0);
    this.ghost.root.visible = Boolean(policy && $('show-ghost').checked);
    if (policy) this.setPose(this.ghost, data.reference, frame, apart ? .75 : 0, this.solid.root.position);
    if (this.path) this.path.visible = $('show-path').checked;
    if (state.scene === 'football' && data.ball) {
      const ballPose = [...data.ball.pose[frame]];
      if (data.report?.soccer) { ballPose[0] -= this.anchor.x; ballPose[1] -= this.anchor.y; }
      this.field.setBallPose(ballPose);
    }
    const root = this.solid.root.position.clone();
    if (this.lastRoot && $('follow-root').checked) {
      const delta = root.clone().sub(this.lastRoot); delta.z = 0;
      this.controls.target.add(delta); this.camera.position.add(delta);
    }
    this.lastRoot = root;
  }
  render() { this.controls.update(); this.renderer.render(this.scene, this.camera); }
}

function searchMotions(items, search) {
  const words = search.toLowerCase().trim().split(/\s+/).filter(Boolean);
  return items.filter(m => words.every(w => `${m.name} ${m.id} ${m.category} ${m.tags.join(' ')} ${m.training_label} ${m.source_file} ${m.training_framework_label || ''} ${m.task_reference || ''}`.toLowerCase().includes(w)));
}
function categoryOptions(items, groupSelect, typeSelect, group, type) {
  const groups = new Map(), types = new Map();
  for (const m of items) {
    if (!groups.has(m.group_id)) groups.set(m.group_id, { label: m.group_label, count: 0 });
    groups.get(m.group_id).count++;
  }
  if (!groups.has(group)) group = 'all';
  for (const m of items.filter(m => group === 'all' || m.group_id === group)) {
    if (!types.has(m.type_id)) types.set(m.type_id, { label: m.type_label, count: 0 });
    types.get(m.type_id).count++;
  }
  if (!types.has(type)) type = 'all';
  const options = (label, values) => `<option value="all">${label}</option>` + [...values].map(([id, v]) => `<option value="${escapeHTML(id)}">${escapeHTML(v.label)} (${v.count})</option>`).join('');
  groupSelect.innerHTML = options('全部大类', groups); groupSelect.value = group;
  typeSelect.innerHTML = options('全部类型', types); typeSelect.value = type;
  return [group, type];
}
function sortMotions(items) {
  const order = (state.catalog?.taxonomy.groups || []).flatMap(g => g.types.map(t => t.id));
  return items.slice().sort((a, b) => order.indexOf(a.type_id) - order.indexOf(b.type_id) || a.name.localeCompare(b.name) || a.run.localeCompare(b.run));
}
function displayName(motion) { return motion.name.replace(/_with_contact$/, '').replace(/_[0-9]{10}$/, ''); }
function sourceLabel(motion) { return motion.source_robot === 'k1' ? motion.augmentation === 'sagittal_mirror' ? 'K1 镜像' : 'K1 原生' : `${motion.source_robot.toUpperCase()} → K1`; }
function renderLibrary() {
  const available = state.motions.filter(m => state.source === 'all' || m.source_robot === state.source);
  [state.group, state.type] = categoryOptions(available, $('motion-group'), $('motion-type'), state.group, state.type);
  const motions = sortMotions(searchMotions(available, $('motion-search').value).filter(m => (state.group === 'all' || m.group_id === state.group) && (state.type === 'all' || m.type_id === state.type)));
  $('motion-count').textContent = motions.length;
  let previous;
  $('motion-list').innerHTML = motions.map(m => {
    const heading = previous !== m.type_id ? `<div class="motion-group-heading" role="presentation">${escapeHTML(m.category)}<span>${motions.filter(x => x.type_id === m.type_id).length}</span></div>` : '';
    previous = m.type_id;
    return `${heading}<button role="option" aria-selected="${m.id === state.selected}" class="motion-item${m.id === state.selected ? ' selected' : ''}" data-clip="${escapeHTML(m.id)}" title="${escapeHTML(m.source_file)}"><span class="motion-name">${escapeHTML(displayName(m))}</span><span class="motion-classification">${escapeHTML(m.type_label)}${m.tags.length ? ' · ' + escapeHTML(m.tags.join(' · ')) : ''}</span><span class="motion-meta"><span class="motion-tag">${escapeHTML(sourceLabel(m))}</span><span>${format(m.duration, 2)} s · ${format(m.frames)} f</span></span></button>`;
  }).join('') || (state.status?.training_stage === 'locomotion_control'
    ? '<div class="empty">本任务不使用参考动作库<br><br>实时采样四种速度指令：<br>直行 · 原地转向 · 弧线行走 · 停稳<br><br>训练进度请查看“训练分析”</div>'
    : state.status?.training_stage === 'approach_ball'
    ? `<div class="empty">接近球并停稳训练<br><br>球固定在门线前 ${approachDistance()} m<br>到达球后起脚站位并稳定 2 秒<br><br>训练曲线见“训练分析”<br>这里不播放参考动作</div>`
    : '<div class="empty">没有匹配的动作</div>');
}
function renderCatalog() {
  if (!state.catalog) return;
  const allItems = state.catalogScope === 'all' ? state.catalog.motions : state.motions;
  const items = allItems.filter(m => state.catalogFramework === 'all' || m.training_framework === state.catalogFramework);
  [state.catalogGroup, state.catalogType] = categoryOptions(items, $('catalog-group'), $('catalog-type'), state.catalogGroup, state.catalogType);
  const motions = sortMotions(searchMotions(items, $('catalog-search').value).filter(m => (state.catalogGroup === 'all' || m.group_id === state.catalogGroup) && (state.catalogType === 'all' || m.type_id === state.catalogType) && (state.catalogStatus === 'all' || m.training_state === state.catalogStatus)));
  const trained = items.filter(m => m.training_state === 'trained').length;
  const uniqueMotions = new Set(items.map(m => `${m.id}/${m.csv_sha256}`)).size;
  $('catalog-summary').textContent = `${uniqueMotions} 条动作轨迹 · ${items.length} 条框架记录 · ${new Set(items.map(m => m.type_id)).size} 种类型 · ${trained} 条已参与训练`;
  $('catalog-filtered-count').textContent = `显示 ${motions.length} / ${items.length}`;
  $('category-summary').innerHTML = state.catalog.taxonomy.groups.map(g => {
    const members = items.filter(m => m.group_id === g.id);
    if (!members.length) return '';
    const n = members.filter(m => m.training_state === 'trained').length;
    return `<article class="panel category-card${state.catalogGroup === g.id ? ' selected' : ''}"><button class="category-title" data-group="${escapeHTML(g.id)}"><span>${escapeHTML(g.label)}</span><b>${members.length}</b></button><small>已参与训练 ${n} · 参考待训练 ${members.length - n}</small><div class="category-types">${g.types.map(t => { const count = members.filter(m => m.type_id === t.id).length; return count ? `<button data-group="${escapeHTML(g.id)}" data-type="${escapeHTML(t.id)}" class="${state.catalogType === t.id ? 'active' : ''}">${escapeHTML(t.label)} <span>${count}</span></button>` : ''; }).join('')}</div></article>`;
  }).join('');
  $('catalog-body').innerHTML = motions.map(m => `<tr><td title="${escapeHTML(m.source_file)}"><b>${escapeHTML(displayName(m))}</b><small>${escapeHTML(m.source_file)}</small></td><td><b>${escapeHTML(m.type_label)}${m.tags.length ? ' · ' + escapeHTML(m.tags.join(' · ')) : ''}</b><small>${escapeHTML(m.group_label)}${m.augmentation === 'sagittal_mirror' ? ' · 镜像增强' : ''}</small></td><td><span class="framework-tag" data-framework="${escapeHTML(m.training_framework)}">${escapeHTML(m.training_framework_label)}</span><small>${escapeHTML(m.run_display_name || m.run)}</small>${m.task_reference ? `<small>任务参考：${escapeHTML(m.task_reference)}</small>` : ''}</td><td><span class="training-tag ${m.training_state}">${escapeHTML(m.training_label)}</span></td><td><span class="motion-tag">${escapeHTML(sourceLabel(m))}</span></td><td class="mono">${format(m.duration, 2)} s</td><td class="mono">${format(m.frames)}</td><td class="mono">${format(m.transitions)}</td><td class="mono ${m.failed ? 'score-failed' : ''}" title="${escapeHTML(m.score_units)} · ${m.score === null ? '等待评估' : m.failed ? '评估提前终止' : '完整完成动作'}">${m.score === null ? '—' : format(m.score, 4)}${m.score === null ? '' : `<small>${escapeHTML(m.score_units)}</small>`}</td><td><button class="text-button" data-run="${escapeHTML(m.run)}" data-clip="${escapeHTML(m.id)}">回放 ↗</button></td></tr>`).join('') || '<tr><td colspan="10" class="empty">没有匹配的动作，请调整框架、分类或搜索条件。</td></tr>';
}
function renderJoints(description) {
  const groups = { head: 'HEAD / 头部', left_arm: 'LEFT ARM / 左臂', right_arm: 'RIGHT ARM / 右臂', left_leg: 'LEFT LEG / 左腿', right_leg: 'RIGHT LEG / 右腿' };
  let previous;
  $('joint-list').innerHTML = description.joints.map(joint => {
    const heading = previous !== joint.group ? `<div class="joint-group">${groups[joint.group]}</div>` : '';
    previous = joint.group;
    return `${heading}<button class="joint-row${joint.index === state.joint ? ' selected' : ''}" data-joint="${joint.index}" title="${joint.name}\n运动范围：${joint.limits.map(x => format(x * 180 / Math.PI, 1) + '°').join(' ~ ')}\n电机速度上限：${joint.max_velocity} rad/s；配置力矩上限：${joint.effort_limit} N·m"><span class="joint-name">${escapeHTML(joint.label)}</span><span class="joint-value" id="jq-${joint.index}">—</span><span class="joint-value velocity" id="jqd-${joint.index}">—</span></button>`;
  }).join('');
}
function selectJoint(index) {
  state.joint = index;
  $$('.joint-row').forEach(row => row.classList.toggle('selected', Number(row.dataset.joint) === index));
  sceneView.highlight(index); updateJointChart(); updateTelemetry();
}
async function selectMotion(id, autoPlay = false) {
  state.generation++;
  const generation = state.generation;
  state.selected = id; state.busy = false; state.playing = false; state.frame = 0;
  $('dataset-inspector-link').href = `/datasets?clip=${encodeURIComponent(id)}`;
  renderLibrary();
  const motion = state.motions.find(m => m.id === id);
  $('clip-title').textContent = displayName(motion);
  $('clip-subtitle').textContent = `${motion.category}${motion.tags.length ? ' · ' + motion.tags.join(' · ') : ''} · ${format(motion.duration, 2)} s · ${format(motion.frames)} 帧`;
  $('record-policy').disabled = true;
  try {
    const data = await api(`/api/motion/${encodeURIComponent(id)}?${query()}`);
    if (generation !== state.generation) return;
    state.reference = data; loadPlayback(data, autoPlay); setRecordControls();
    await checkRecording(generation);
  } catch (error) { if (generation === state.generation) toast(error.message); }
}
function clearPlayback() {
  state.data = null; state.reference = null; state.selected = null; state.frame = 0; state.playing = false; carry = 0;
  sceneView?.clear?.();
  const velocity = state.status?.training_stage === 'locomotion_control';
  const approach = state.status?.training_stage === 'approach_ball';
  $('clip-title').textContent = approach ? '走到球后方并停稳' : velocity ? '可控行走、转向与停稳' : '选择一个动作';
  $('clip-subtitle').textContent = approach ? `固定球位 · 门线前 ${approachDistance()} m · 稳定保持 2 秒` : velocity ? '速度指令强化学习 · 不使用参考动作数据集' : '当前任务尚未载入回放';
  $('mode-badge').textContent = approach ? '训练场景预览' : velocity ? '速度指令训练' : '尚未载入回放';
  $('scene-mode').textContent = approach ? 'TRAINING SCENE PREVIEW' : 'NO PLAYBACK';
  $('solid-label').textContent = approach ? '金色圆环为目标停稳区域' : '当前无策略回放';
  $('ghost-legend').hidden = true; $('reference-mode').hidden = true;
  $('joint-source-label').textContent = '暂无回放 · 关节数值未采样';
  $('pose-readout').innerHTML = 'ROOT HEIGHT <b>—</b>';
  $('play').textContent = '▶'; $('play').setAttribute('aria-label', '播放');
  $('play-time').innerHTML = '— <span>/ — s</span>';
  $('frame-label').textContent = 'FRAME — / —';
  $('timeline').max = 1; $('timeline').value = 0;
  $('result-label').textContent = approach ? '场景与目标站位预览 · 策略执行效果等待独立评估' : velocity ? '当前仅提供训练曲线，速度策略三维回放尚未接入' : '等待载入当前任务的动作';
  $('result-label').style.color = colors.muted;
  $('joint-error-label').textContent = '暂无回放数据';
  $('joint-chart-note').textContent = '载入当前任务的回放后显示曲线';
  $('football-status').textContent = approach ? `训练场景预览 · 球距门线 ${approachDistance()} m` : '当前无足球物理回放';
  $('dataset-inspector-link').href = '/datasets';
  ['ball-x', 'ball-y', 'obstacle-layout'].forEach(id => { $(id).disabled = false; });
  $$('.joint-value').forEach(element => { element.textContent = '—'; });
  $$('.joint-row').forEach(element => element.classList.remove('outside'));
  jointChart?.clear(); renderJointErrors();
  if ($('ball-grid-panel')) { $('ball-grid-panel').hidden = true; $('ball-grid-panel').innerHTML = ''; }
  let empty = $('playback-empty');
  if (!empty) {
    empty = document.createElement('div'); empty.id = 'playback-empty'; empty.className = 'scene-loading playback-empty';
    $('viewport').appendChild(empty);
  }
  empty.hidden = approach;
  empty.innerHTML = velocity
    ? '<b>正在训练速度指令策略</b><span>行走、转向、停稳 · 无参考动作库</span><span>当前尚未接入本策略的三维回放</span><button class="text-button">查看训练分析 ↗</button>'
    : '<span>请选择当前任务的动作查看回放</span>';
  empty.querySelector('button')?.addEventListener('click', () => showTab('training'));
  setRecordControls();
}
function loadPlayback(data, autoPlay = false) {
  if (!data) return;
  if ($('playback-empty')) $('playback-empty').hidden = true;
  state.data = data; state.frame = 0; state.playing = autoPlay; carry = 0;
  sceneView.reset(data); sceneView.pose(data, 0);
  const policy = Boolean(data.policy);
  renderBallGrid(data.report?.evaluation_suite);
  const fixedBallReplay = Boolean(data.report?.soccer || (data.training_framework === 'robonaldo' && data.ball));
  ['ball-x', 'ball-y', 'obstacle-layout'].forEach(id => { $(id).disabled = fixedBallReplay; });
  if (fixedBallReplay && data.ball) {
    $('ball-x').value = data.ball.pose[0][0].toFixed(3);
    $('ball-y').value = data.ball.pose[0][1].toFixed(3);
  }
  if (policy && data.backend === 'Isaac Lab / PhysX') {
    state.loop = false; $('loop').classList.remove('active');
    $('loop').title = '循环会从末帧跳回首帧；检查稳定性时建议关闭';
  }
  $('mode-badge').textContent = policy ? '模型执行 / 参考对比' : data.metadata?.augmentation === 'sagittal_mirror' ? '镜像参考 · 未训练' : '参考动作';
  $('scene-mode').textContent = policy ? 'POLICY ROLLOUT / REFERENCE' : 'REFERENCE MOTION';
  $('solid-label').textContent = policy ? 'K1 模型执行' : 'K1 参考动作';
  $('ghost-legend').hidden = !policy;
  $('reference-mode').hidden = !policy;
  $('joint-source-label').textContent = policy ? '模型执行 · 22 个关节' : '参考动作 · 22 个关节';
  let resultText = data.recovery_task
    ? data.recovery_success === true ? '起身成功并站稳'
      : data.recovery_success === false && data.failed ? '起身未成功 · 物理终止'
        : data.failed ? '起身未成功 · 旧版终止标记'
        : '未站稳 · 到达动作时限'
    : data.failed ? '提前终止' : data.report?.end_reason === 'time_limit' ? '达到回合时限' : data.report?.quality ? (data.report.quality.passed ? '动作质量通过 · 标称测试' : '动作质量未通过') : '到达末帧 · 质量未验收';
  if (policy && data.backend === 'Isaac Lab / PhysX' && (data.failed || data.report?.end_reason === 'time_limit')) {
    const names = { missed_forward_kick: '前摆或伸膝偏差过大', missed_swing: '抬脚高度不足',
      anchor_pos: '身体位置偏差过大', anchor_ori: '身体姿态偏差过大', ee_body_pos: '足部位置偏差过大',
      trunk_tilt: '躯干倾斜过大', time_out: '达到回合时限', motion_finished: '到达参考末帧' };
    const reasons = (data.report?.termination_terms || []).map(name => names[name] || '其他终止条件');
    if (reasons.length) resultText += `（${reasons.join('、')}）`;
    const elapsed = data.report?.stop_time_s ?? data.duration;
    const expected = data.report?.reference_duration_s ?? state.reference?.duration;
    if (expected != null) resultText += ` · 执行 ${format(elapsed, 2)} / 参考 ${format(expected, 2)} 秒`;
  }
  let errorText = data.report?.mean_body_error_m != null ? ` · 平均身体误差 ${format(data.report.mean_body_error_m * 100, 2)} cm` : '';
  if (data.report?.soccer) resultText = data.report.soccer.passed ? '当前球位试验通过' : data.failed ? '当前球位试验提前终止' : '当前球位试验未通过';
  const quality = data.report?.quality;
  if (quality) {
    const side = quality.skill === 'left_kick' ? 'left' : quality.skill === 'right_kick' ? 'right' : null;
    const foot = side && quality.feet?.[side];
    if (foot) errorText += ` · 脚底离地 ${format(foot.policy_clearance_peak_in_reference_swing_m * 100, 1)} / 参考 ${format(foot.reference_peak_clearance_m * 100, 1)} cm`;
    if (side && quality.kick_direction) {
      const direction = quality.kick_direction;
      const forwardOK = ['kick_forward_reach', 'kick_forward_tracking', 'kick_lateral_tracking', 'kick_knee_extension'].every(k => quality.criteria?.[k]);
      const reach = direction.policy_forward_peak_in_reference_window_m;
      errorText += ` · 前摆/伸膝 ${forwardOK ? '通过' : '未通过'} · 向前伸脚 ${format(reach == null ? null : reach * 100, 1)} / 参考 ${format(direction.reference_forward_peak_m * 100, 1)} cm`;
    }
    if (side) {
      const holdOK = quality.criteria?.two_second_hold_recorded && ['hold_root_stable', 'hold_trunk_stable', 'hold_both_feet_contact', 'hold_both_feet_grounded'].every(k => quality.criteria?.[k]);
      errorText += ` · 踢后站稳2秒 ${holdOK ? '通过' : '未通过'}`;
    }
  }
  $('result-label').textContent = policy ? `${resultText} · ${data.return_label || '归一化回报'} ${format(data.norm_return, 4)}${errorText}` : '参考轨迹 · 尚未执行模型仿真';
  if (data.backend) {
    $('mode-badge').textContent = `${data.backend} · 策略执行`;
    $('football-status').textContent = data.report?.soccer ? 'IFI 踢球 · PhysX 真实球碰撞' : 'Isaac Lab 平地物理回放 · 足球场为展示背景';
  }
  if (policy && data.training_framework_label) $('mode-badge').textContent = `${data.training_framework_label} · 策略执行`;
  $('result-label').style.color = policy && (data.failed || data.report?.soccer?.passed === false || data.report?.quality?.passed === false || (data.recovery_task && data.recovery_success !== true)) ? colors.orange : colors.muted;
  $('timeline').max = data.frames - 1; $('timeline').value = 0;
  updateJointChart(); updateTelemetry(); setRecordControls();
}
function renderBallGrid(suite) {
  let panel = $('ball-grid-panel');
  if (!panel) {
    panel = document.createElement('section');
    panel.id = 'ball-grid-panel'; panel.className = 'panel ball-grid-panel';
    document.querySelector('.joint-chart-panel').before(panel);
  }
  panel.hidden = !suite;
  if (!suite) { panel.innerHTML = ''; return; }
  const names = {center:'中心', near:'较近', far:'较远', left:'偏左', right:'偏右', near_left:'近左', near_right:'近右', far_left:'远左', far_right:'远右'};
  panel.innerHTML = `<div class="panel-heading"><div><h2>九球位独立评估 · ${format(suite.passed_count)} / ${format(suite.case_count)} 通过</h2><p>每个球位检查真实触球、球前移、完整动作与踢后站稳。固定测试网格，不代表随机场景成功率。</p></div></div><div class="ball-grid-scroll"><table><thead><tr><th>球位</th><th>前后偏移</th><th>左右偏移</th><th>球前移</th><th>侧偏</th><th>动作质量</th><th>结果</th><th>回放</th></tr></thead><tbody>${suite.cases.map(c => {
    const url = new URL(location.href);
    url.search = new URLSearchParams({run:state.run,clip:state.selected,checkpoint:suite.checkpoint,recording:c.recording,scene:'football',view:'iso'});
    return `<tr><td>${escapeHTML(names[c.name] || c.name)}</td><td>${format(c.offset_m[0]*100,1)} cm</td><td>${format(c.offset_m[1]*100,1)} cm</td><td>${format(c.soccer.ball_forward_m,3)} m</td><td>${format(c.soccer.ball_lateral_m*100,2)} cm</td><td>${c.motion_quality_passed ? '通过' : '未通过'}</td><td>${c.passed ? '通过' : '未通过'}</td><td><a class="text-button" href="${escapeHTML(url.toString())}">播放 ↗</a></td></tr>`;
  }).join('')}</tbody></table></div>`;
}
function updateTelemetry() {
  if (!state.data) return;
  const data = state.data, frame = state.frame, values = data.policy || data.reference, scale = factor();
  for (const joint of sceneView.description.joints) {
    const i = joint.index, q = values.q[frame][i], qd = values.qd[frame][i];
    $(`jq-${i}`).textContent = format(q * scale, 1);
    $(`jqd-${i}`).textContent = format(qd * scale, 1);
    $(`jq-${i}`).parentElement.classList.toggle('outside', q < joint.limits[0] - .025 || q > joint.limits[1] + .025);
  }
  $('play').textContent = state.playing ? 'Ⅱ' : '▶';
  $('play').setAttribute('aria-label', state.playing ? '暂停' : '播放');
  $('timeline').value = frame;
  $('play-time').innerHTML = `${format(frame / data.fps, 2)} <span>/ ${format(data.duration, 2)} s</span>`;
  $('frame-label').textContent = `FRAME ${String(frame).padStart(4, '0')} / ${data.frames - 1}`;
  $('pose-readout').innerHTML = `ROOT HEIGHT <b>${format(values.root_p[frame][2], 3)} m</b>`;
  $('joint-error-label').textContent = data.policy ? `误差 ${format((data.policy.q[frame][state.joint] - data.reference.q[frame][state.joint]) * scale, 2)} ${unitLabel()}` : '参考轨迹';
  $('football-status').textContent = data.ball ? `物理回放 · 球速 ${format(Math.hypot(...data.ball.velocity[frame].slice(0, 3)), 2)} m/s` : '场景预览 · 足球静置';
  if (data.report?.soccer) {
    const s = data.report.soccer;
    $('football-status').textContent += ` · 右脚触球 ${s.foot_contact ? '是' : '否'} · 球前移 ${format(s.ball_forward_m, 2)} m · 侧偏 ${format(s.ball_lateral_m, 2)} m · 踢后站稳2秒 ${s.stable_after_kick_2s ? '是' : '否'} · 绿色目标线：前移0.5 m`;
  }
  if (data.kick_test) {
    const kick = data.kick_test;
    const feet = (kick.contact_feet || []).map(side => side === 'left' ? '左脚' : '右脚').join('、') || '部位未区分';
    const fell = kick.fell_later === undefined ? null : kick.fell_later;
    $('football-status').textContent += ` · 触球判据 ${kick.foot_contact ? '满足' : '未满足'}（${feet}） · 球前向 ${format(kick.ball_forward_m, 2)} m · 踢后站稳2秒 ${kick.stable_after_kick_2s ? '是' : '否'}${fell === null ? '' : ` · 后续${fell ? '跌倒' : '未跌倒'}`} · 整体${kick.passed ? '通过' : '未通过'}`;
  }
  updateJointErrorsFrame();
  $('football-status').hidden = state.scene !== 'football';
  if (jointChart && state.tab === 'simulation' && (state.metric !== 'error' || data.policy)) jointChart.setOption({ series: [{ id: 'reference', markLine: { data: [{ xAxis: frame / data.fps }] } }] });
}
// All comparisons use the server-aligned reference frames and canonical joint order.
let armErrorCharts = [], errorPanelData = null, errorPanelUnit = null;
function renderJointErrors() {
  const data = state.data;
  let panel = $('joint-error-panel');
  if (!panel) {
    panel = document.createElement('section'); panel.id = 'joint-error-panel'; panel.className = 'panel joint-error-panel';
    panel.innerHTML = `<div class="panel-heading"><div><h2>关节误差 · 双臂对比</h2><p id="joint-errors-note"></p></div><a href="#joint-chart" class="text-button">单关节细查 ↓</a></div><div id="arm-error-charts" class="arm-error-grid"></div><div class="joint-error-table-wrap"><table class="joint-error-table"><thead><tr><th>关节（点击查看）</th><th>当前模型</th><th>当前参考</th><th>当前误差</th><th>全段 RMSE</th><th>最大绝对误差</th><th>平均偏差</th></tr></thead><tbody id="joint-errors-body"></tbody></table></div>`;
    document.querySelector('.joint-chart-panel').before(panel);
    panel.addEventListener('click', e => { const b = e.target.closest('[data-error-joint]'); if (b) { selectJoint(Number(b.dataset.errorJoint)); $('joint-chart').scrollIntoView({behavior:'smooth', block:'center'}); } });
  }
  if (errorPanelData === data && errorPanelUnit === state.unit) return;
  errorPanelData = data; errorPanelUnit = state.unit;
  armErrorCharts.forEach(c => c.dispose()); armErrorCharts = [];
  $('arm-error-charts').innerHTML = ''; $('joint-errors-body').innerHTML = '';
  if (!data?.policy) { $('joint-errors-note').textContent = '当前仅为参考动作，没有模型执行数据；请选择已评估检查点或运行模型仿真后查看误差。'; return; }
  const scale = factor(), unit = unitLabel(), n = data.policy.q.length;
  const joints = sceneView.description.joints;
  const stats = joints.map(j => {
    const errors = data.policy.q.map((q, f) => (q[j.index] - data.reference.q[f][j.index]) * scale);
    return {j, errors, rms: Math.sqrt(errors.reduce((a,e)=>a+e*e,0)/n), peak: errors.reduce((a,e)=>Math.max(a,Math.abs(e)),0), bias: errors.reduce((a,e)=>a+e,0)/n};
  });
  $('joint-errors-note').textContent = `${data.checkpoint || '当前模型回放'} · ${n} 帧 · 单位 ${unit} · 误差 = 模型 − 参考。RMSE 为全段均方根误差；颜色不代表验收通过。肩侧摆的非零角度可能来自关节坐标定义，请结合参考曲线判断。`;
  $('joint-errors-body').innerHTML = [...stats].sort((a,b)=>b.rms-a.rms).map(({j,rms,peak,bias})=>`<tr><td><button class="text-button" data-error-joint="${j.index}" title="${escapeHTML(j.name)}">${escapeHTML(j.label)}</button></td><td id="err-model-${j.index}"></td><td id="err-ref-${j.index}"></td><td id="err-now-${j.index}"></td><td>${format(rms,2)}</td><td>${format(peak,2)}</td><td>${format(bias,2)}</td></tr>`).join('');
  for (const {j,rms,peak} of stats.filter(x=>/Shoulder|Elbow/.test(x.j.name))) {
    const card = document.createElement('div'); card.className = 'arm-error-card';
    card.innerHTML = `<button class="text-button" data-error-joint="${j.index}">${escapeHTML(j.label)}</button><small>RMSE ${format(rms,2)}${unit} · 最大 ${format(peak,2)}${unit}</small><div class="arm-error-chart"></div>`;
    $('arm-error-charts').append(card);
    const chart = echarts.init(card.lastElementChild), option = chartBase();
    option.grid = {left:48,right:25,top:32,bottom:50}; option.yAxis.name = unit; option.xAxis.name = 's';
    option.series = [
      {name:'模型',color:colors.mint,values:data.policy.q.map(q=>q[j.index]*scale)},
      {name:'参考',color:colors.purple,values:data.reference.q.map(q=>q[j.index]*scale)},
      {name:'误差',color:colors.orange,values:stats[j.index].errors}
    ].map((v,i)=>({id:`arm-${i}`,name:v.name,type:'line',symbol:'none',lineStyle:{width:1.5,color:v.color},itemStyle:{color:v.color},data:v.values.map((x,f)=>[f/data.fps,x]),markLine:i===0?{silent:true,symbol:'none',label:{show:false},data:[{xAxis:state.frame/data.fps}]}:undefined}));
    chart.setOption(option); armErrorCharts.push(chart);
    chart.on('click', params=>{if(Array.isArray(params.value)) {state.playing=false;setFrame(Math.round(params.value[0]*data.fps));}});
  }
}
function updateJointErrorsFrame() {
  if (!state.data?.policy || !$('err-now-0')) return;
  const {policy,reference,fps} = state.data, f = state.frame, scale = factor();
  sceneView.description.joints.forEach(({index:i})=>{
    $(`err-model-${i}`).textContent = format(policy.q[f][i]*scale,2);
    $(`err-ref-${i}`).textContent = format(reference.q[f][i]*scale,2);
    $(`err-now-${i}`).textContent = format((policy.q[f][i]-reference.q[f][i])*scale,2);
  });
  if(state.tab === 'simulation') armErrorCharts.forEach(c=>c.setOption({series:[{id:'arm-0',markLine:{data:[{xAxis:f/fps}]}}]}));
}
function chartBase() {
  return { animation: false, backgroundColor: 'transparent', color: [colors.mint, colors.purple, colors.orange, colors.blue], textStyle: { fontFamily: '-apple-system, Microsoft YaHei, sans-serif', color: colors.muted, fontSize: 10 }, grid: { left: 55, right: 32, top: 37, bottom: 50 }, tooltip: { trigger: 'axis', backgroundColor: '#202b33', borderColor: '#44564e', textStyle: { color: '#dce9e4', fontSize: 11 }, axisPointer: { type: 'line', lineStyle: { color: '#60776b', type: 'dashed' } }, valueFormatter: value => format(value, 4) }, legend: { right: 23, top: 5, textStyle: { color: '#a4b3bc', fontSize: 10 }, itemWidth: 14, itemHeight: 3 }, xAxis: { type: 'value', axisLabel: { fontSize: 9 }, axisLine: { lineStyle: { color: '#3a4751' } }, splitLine: { show: false }, axisTick: { show: false }, nameTextStyle: { fontSize: 9 } }, yAxis: { type: 'value', scale: true, axisLabel: { fontSize: 9 }, splitLine: { lineStyle: { color: '#28343e', type: 'dashed' } }, axisLine: { show: false }, nameTextStyle: { fontSize: 9 } }, dataZoom: [{ type: 'inside', filterMode: 'none' }, { type: 'slider', height: 12, bottom: 12, borderColor: 'transparent', backgroundColor: '#1d2931', fillerColor: '#34534755', handleStyle: { color: '#659580' }, textStyle: { color: '#8b9f97', fontSize: 8 }, showDetail: false }] };
}
function updateJointChart() {
  renderJointErrors();
  if (!state.data) return;
  if (!jointChart) jointChart = echarts.init($('joint-chart'), null, { renderer: 'canvas' });
  const data = state.data, index = state.joint, metric = state.metric, scale = factor();
  const joint = sceneView.description.joints[index];
  $('selected-joint-name').textContent = joint.label;
  const unit = metric === 'qd' ? `${unitLabel()}/s` : unitLabel();
  const points = values => values.map((q, i) => [i / data.fps, q[index] * scale]);
  let series;
  if (metric === 'error') {
    series = data.policy ? [{ id: 'reference', name: '模型 − 参考', type: 'line', symbol: 'none', lineStyle: { width: 1.7 }, data: data.policy.q.map((q, i) => [i / data.fps, (q[index] - data.reference.q[i][index]) * scale]) }] : [];
    $('joint-chart-note').textContent = data.policy ? `角度差 · ${unit} · ${data.checkpoint || '检查点回放'}` : '运行模型仿真后显示实际跟踪误差';
  } else {
    series = [{ id: 'reference', name: '参考动作', type: 'line', symbol: 'none', lineStyle: { width: 1.6, color: data.policy ? colors.purple : colors.mint }, itemStyle: { color: data.policy ? colors.purple : colors.mint }, data: points(data.reference[metric]) }];
    if (data.policy) series.push({ id: 'policy', name: '模型执行', type: 'line', symbol: 'none', lineStyle: { width: 1.8, color: colors.mint }, itemStyle: { color: colors.mint }, data: points(data.policy[metric]) });
    $('joint-chart-note').textContent = `${joint.name} · ${metric === 'q' ? '角度' : '角速度'} / ${unit}${data.policy ? ' · 模型与参考逐帧对齐' : ' · 参考动作'}`;
  }
  if (series.length) series[0].markLine = { symbol: 'none', silent: true, animation: false, label: { show: false }, lineStyle: { color: '#8ba69b', type: 'dashed', width: 1 }, data: [{ xAxis: state.frame / data.fps }] };
  const option = chartBase(); option.xAxis.name = 's'; option.yAxis.name = unit;
  if (metric === 'q' && series.length) series[0].markArea = { silent: true, itemStyle: { color: '#8eae9d05' }, data: [[{ yAxis: joint.limits[0] * scale }, { yAxis: joint.limits[1] * scale }]] };
  option.series = series;
  if (!series.length) option.graphic = { type: 'text', left: 'center', top: '43%', style: { text: '运行模型仿真后查看跟踪误差', fill: colors.muted, fontSize: 12 } };
  jointChart.setOption(option, true); jointChart.resize();
}
function showTab(tab) {
  if (tab === 'navigation' && !navigationReports.has(state.run)) return;
  state.tab = tab;
  document.querySelector('main').classList.toggle('navigation-active', tab === 'navigation');
  $$('.tab').forEach(button => button.classList.toggle('active', button.dataset.tab === tab));
  $$('.tab-panel').forEach(panel => panel.classList.toggle('active', panel.id === tab));
  if (tab === 'navigation') return loadNavigation();
  pauseNavigation();
  if (tab === 'training') renderTrainingCharts();
  if (tab === 'catalog') renderCatalog();
  if (tab === 'simulation') { sceneView.resize(); jointChart?.resize(); armErrorCharts.forEach(c => c.resize()); updateTelemetry(); }
}

const navigationReports = new Map([
  ['ifi_k1_locomotion_base_dagger_20261130', '/static/k1-navigation-base-seed345.json'],
]);
const navigationCohorts = {aligned_near: '近距离正对', offset_near: '近距离偏位', angled_far: '较远斜向'};
const navigationOutcomes = {settled: '停稳通过', fall: '跌倒判定', ball_displaced: '球提前移位', timeout: '超时', out_of_field: '出界'};
const navigationModes = ['行走', '左转', '右转', '静止姿态'];
const navigation = {run: '', data: null, loading: null, trial: null, cursor: 0, playing: false};

class NavigationRobotView {
  constructor(source) {
    this.source = source;
    this.mount = $('navigation-robot-view');
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#9eb8c3');
    this.renderer = new THREE.WebGLRenderer({antialias: true, powerPreference: 'low-power'});
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.7));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.3;
    const canvas = this.renderer.domElement;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'Isaac Lab 导航试验中 K1 和足球的三维姿态');
    this.mount.appendChild(canvas);

    this.camera = new THREE.PerspectiveCamera(35, 1, .02, 80);
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.minDistance = .55;
    this.controls.maxDistance = 24;
    this.controls.maxPolarAngle = Math.PI * .48;
    this.scene.add(new THREE.HemisphereLight('#edf6ff', '#40574b', 2.5));
    const light = new THREE.DirectionalLight('#fff3d9', 3);
    light.position.set(-4, -6, 9);
    this.scene.add(light);
    this.field = new FootballField(this.scene, {...state.field, layout: 'empty', obstacles: []});
    this.robot = source.buildRobot(source.geometries, false);
    this.scene.add(this.robot.root);
    this.origin = new THREE.Vector3();
    this.focus = new THREE.Vector3();
    this.target = new THREE.Mesh(new THREE.RingGeometry(.06, .074, 32), new THREE.MeshBasicMaterial({color: colors.orange}));
    this.scene.add(this.target);
    this.path = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({color: colors.mint, transparent: true, opacity: .8}));
    this.scene.add(this.path);
  }

  select(poses) {
    this.poses = poses;
    this.path.geometry.dispose();
    const points = poses.root_p.map(([x, y]) => new THREE.Vector3(x, y, .015));
    this.path.geometry = new THREE.BufferGeometry().setFromPoints(points);
    this.lastFocus = null;
  }

  resetCamera() {
    this.controls.target.copy(this.focus);
    this.camera.position.copy(this.focus).add(new THREE.Vector3(1.45, -2.05, 1.18));
    this.controls.update();
  }

  pose(frame, tx, ty) {
    const poses = this.poses;
    this.source.setPose(this.robot, poses, frame, 0, null, this.origin);
    const ball = poses.ball_pose[frame];
    this.field.setBallPose(ball);
    this.target.position.set(tx, ty, .017);
    const [x, y] = poses.root_p[frame];
    this.focus.set(x + THREE.MathUtils.clamp((ball[0] - x) * .25, -.30, .30),
                   y + THREE.MathUtils.clamp((ball[1] - y) * .25, -.30, .30), .41);
    if (this.lastFocus) {
      this.lastFocus.negate().add(this.focus);
      this.camera.position.add(this.lastFocus);
      this.controls.target.add(this.lastFocus);
      this.lastFocus.copy(this.focus);
    } else {
      this.lastFocus = this.focus.clone();
      this.resetCamera();
    }
  }

  render() {
    const width = this.mount.clientWidth, height = this.mount.clientHeight;
    if (!width || !height) return;
    if (width !== this.width || height !== this.height) {
      this.width = width; this.height = height;
      this.camera.aspect = width / height;
      this.camera.updateProjectionMatrix();
      this.renderer.setSize(width, height, false);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

async function showNavigationView() {
  const {data, trial} = navigation;
  if (!trial) return;
  const view = $('navigation-view');
  const wantsRobot = view.value === 'robot';
  $('navigation-robot-view').hidden = !wantsRobot;
  $('navigation-canvas').hidden = wantsRobot;
  $('navigation-orbit-hint').hidden = !wantsRobot;
  $('navigation-reset-camera').hidden = !wantsRobot;
  $('navigation-view-title').textContent = wantsRobot ? '机器人三维回放' : '场地俯视图';
  $('navigation-play').disabled = false;
  if (!wantsRobot) { renderNavigationFrame(); return; }

  const message = $('navigation-pose-message');
  message.hidden = false;
  message.textContent = '正在载入机器人姿态…';
  $('navigation-play').disabled = true;
  const isCurrent = () => navigation.trial === trial && navigation.data === data && view.value === 'robot';
  try {
    if (!sceneView.geometries) throw new Error('浏览器需要 WebGL 2 才能显示机器人模型。');
    if (!trial.pose_url) throw new Error('当前试验缺少三维姿态文件。');
    navigation.robot ||= new NavigationRobotView(sceneView);
    if (navigation.pose?.trial !== trial) {
      const request = api(trial.pose_url);
      navigation.pose = {trial, request};
    }
    const request = navigation.pose.request;
    const poses = await request;
    if (!isCurrent()) return;
    if (poses.root_p.length !== trial.frames.length || poses.q.length !== trial.frames.length) {
      throw new Error('机器人姿态与时间轴帧数不一致。');
    }
    if (navigation.robot.poses !== poses) navigation.robot.select(poses);
    message.hidden = true;
    $('navigation-play').disabled = false;
    renderNavigationFrame();
  } catch (error) {
    if (!isCurrent()) return;
    if (navigation.pose?.trial === trial) navigation.pose = null;
    message.textContent = `${error.message} 可切换到俯视轨迹。`;
    $('navigation-play').disabled = false;
  }
}

function syncNavigationAccess() {
  const available = navigationReports.has(state.run);
  $('navigation-tab').hidden = !available;
  if (!available && state.tab === 'navigation') showTab('simulation');
}

async function loadNavigation() {
  const run = state.run;
  if (navigation.run === run && navigation.data) {
    return showNavigationView();
  }
  if (navigation.run === run && navigation.loading) return navigation.loading;
  navigation.run = run;
  navigation.data = null;
  $('navigation-trial').disabled = true;
  $('navigation-error').hidden = true;
  $('navigation-content').hidden = true;
  $('navigation-source').textContent = '正在读取 Isaac Lab 试验数据…';
  const request = api(navigationReports.get(run)).then(data => {
    if (navigation.run !== run || state.run !== run) return;
    if (!(data.fps > 0) || !data.trials?.length || data.trials.some(trial => !trial.frames?.length)) {
      throw new Error('试验回放数据不完整');
    }
    navigation.data = data;
    const stats = data.summary;
    const totals = [['到位并对准', `${stats.reached_aligned} / ${stats.trials}`], ['停稳 2 秒', `${stats.settled} / ${stats.trials}`],
      ['跌倒判定', stats.fall], ['球提前移位 ≥ 4 cm', stats.ball_displaced]];
    $('navigation-totals').replaceChildren(...totals.map(([label, value]) => {
      const card = document.createElement('article');
      card.className = 'panel';
      const name = document.createElement('span');
      name.textContent = label;
      const number = document.createElement('strong');
      number.className = 'mono';
      number.textContent = String(value);
      card.append(name, number);
      return card;
    }));
    $('navigation-source').textContent = `第 ${data.checkpoint_iteration} 轮 · ${data.backend} · ${data.fps} Hz · ${stats.trials} 次实测试验`;
    const input = $('navigation-trial');
    input.replaceChildren(...data.trials.map(trial => {
      const label = `试验 ${trial.trial + 1} · ${navigationCohorts[trial.cohort]} · ${navigationOutcomes[trial.outcome]}`;
      return new Option(label, String(trial.trial + 1));
    }));
    $('navigation-content').hidden = false;
    input.disabled = false;
    const success = data.trials.find(trial => trial.outcome === 'settled') || data.trials[0];
    return selectNavigationTrial(success.trial + 1);
  }).catch(error => {
    if (navigation.run !== run || state.run !== run) return;
    $('navigation-error').textContent = `导航回放加载失败。${error.message}`;
    $('navigation-error').hidden = false;
  }).finally(() => {
    if (navigation.loading === request) navigation.loading = null;
  });
  navigation.loading = request;
  return request;
}

function selectNavigationTrial(number) {
  const trial = navigation.data?.trials.find(entry => entry.trial + 1 === number);
  if (!trial) return;
  navigation.trial = trial;
  navigation.cursor = 0;
  $('navigation-trial').value = String(number);
  $('navigation-trial-title').textContent = `试验 ${number}`;
  $('navigation-trial-cohort').textContent = navigationCohorts[trial.cohort];
  const outcome = $('navigation-outcome');
  outcome.dataset.outcome = trial.outcome;
  outcome.textContent = navigationOutcomes[trial.outcome];
  $('navigation-start').textContent = `${trial.starting_distance_m.toFixed(2)} m`;
  $('navigation-closest').textContent = `${(100 * trial.closest_distance_m).toFixed(1)} cm`;
  $('navigation-ball-move').textContent = `${(100 * trial.ball_displacement_m).toFixed(1)} cm`;
  $('navigation-time').max = String(trial.frames.length - 1);
  const extents = [Infinity, Infinity, -Infinity, -Infinity];
  for (const [x, y, , bx, by, tx, ty] of trial.frames) {
    extents[0] = Math.min(extents[0], x, bx, tx);
    extents[1] = Math.min(extents[1], y, by, ty);
    extents[2] = Math.max(extents[2], x, bx, tx);
    extents[3] = Math.max(extents[3], y, by, ty);
  }
  navigation.extents = extents;
  pauseNavigation();
  const view = showNavigationView();
  renderNavigationFrame();
  return view;
}

function pauseNavigation() {
  navigation.playing = false;
  const finished = navigation.trial && navigation.cursor >= navigation.trial.frames.length - 1;
  $('navigation-play').textContent = finished ? '重播' : '播放';
}

function renderNavigationFrame() {
  if (!navigation.trial || state.tab !== 'navigation') return;
  const frame = Math.floor(navigation.cursor);
  const sample = navigation.trial.frames[frame];
  const [x, y, , , , tx, ty, heading, hold, mode] = sample;
  const time = (frame / navigation.data.fps).toFixed(2);
  const slider = $('navigation-time');
  slider.value = String(frame);
  slider.setAttribute('aria-valuetext', `${time} 秒`);
  $('navigation-clock').textContent = `${time} / ${navigation.trial.elapsed_s.toFixed(2)} s`;
  $('navigation-distance').textContent = `${(Math.hypot(x - tx, y - ty) * 100).toFixed(1)} cm`;
  $('navigation-yaw').textContent = `${(Math.abs(heading) * 180 / Math.PI).toFixed(1)}°`;
  $('navigation-hold').textContent = `${hold.toFixed(2)} s`;
  $('navigation-mode').textContent = navigationModes[mode] || '—';
  if ($('navigation-view').value === 'robot') {
    if ($('navigation-pose-message').hidden && navigation.robot?.poses) navigation.robot.pose(frame, tx, ty);
  } else drawNavigationMap(frame, sample);
}

function drawNavigationMap(frame, [x, y, yaw, bx, by, tx, ty]) {
  const canvas = $('navigation-canvas');
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const density = Math.min(window.devicePixelRatio || 1, 2);
  const pixelWidth = Math.round(width * density), pixelHeight = Math.round(height * density);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.setTransform(density, 0, 0, density, 0, 0);
  const [minX, minY, maxX, maxY] = navigation.extents;
  const {field_length_m: length, field_width_m: pitchWidth, goal_width_m: goalWidth} = navigation.data;
  const full = $('navigation-view').value === 'field';
  const centerX = full ? 0 : (minX + maxX) / 2;
  const centerY = full ? 0 : (minY + maxY) / 2;
  const spanX = full ? length + .8 : Math.max(1.8, maxX - minX + .65);
  const spanY = full ? pitchWidth + .8 : Math.max(1.25, maxY - minY + .65);
  const scale = Math.min((width - 36) / spanX, (height - 36) / spanY, 290);
  const map = (px, py) => [width / 2 + (px - centerX) * scale, height / 2 - (py - centerY) * scale];
  const line = (x1, y1, x2, y2) => { ctx.moveTo(...map(x1, y1)); ctx.lineTo(...map(x2, y2)); };
  const pitchRect = (left, top, w, h) => ctx.rect(...map(left, top), w * scale, h * scale);
  const marker = (mx, my, radius, color, fill = true) => {
    ctx.beginPath();
    ctx.arc(...map(mx, my), radius, 0, Math.PI * 2);
    if (fill) { ctx.fillStyle = color; ctx.fill(); }
    else { ctx.strokeStyle = color; ctx.stroke(); }
  };

  ctx.fillStyle = '#101b19';
  ctx.fillRect(0, 0, width, height);
  const half = length / 2, edge = pitchWidth / 2;
  for (let ix = -half; ix < half; ix += 1) {
    const [left, top] = map(ix, edge);
    ctx.fillStyle = Math.round(ix + half) % 2 ? '#19372c' : '#1b3b30';
    ctx.fillRect(left, top, scale + .5, pitchWidth * scale);
  }
  const spacing = full ? 1 : .25;
  ctx.beginPath();
  for (let gx = -half; gx <= half; gx += spacing) line(gx, -edge, gx, edge);
  for (let gy = -edge; gy <= edge; gy += spacing) line(-half, gy, half, gy);
  ctx.lineWidth = 1;
  ctx.strokeStyle = '#b3d1be27';
  ctx.stroke();
  ctx.beginPath();
  pitchRect(-half, edge, length, pitchWidth);
  line(0, -edge, 0, edge);
  pitchRect(half - 1.9, 2.4, 1.9, 4.8);
  pitchRect(half, goalWidth / 2, .30, goalWidth);
  ctx.strokeStyle = '#adcbb5a0';
  ctx.stroke();

  function trail(end, color, width) {
    ctx.beginPath();
    navigation.trial.frames.slice(0, end).forEach(([px, py], i) => {
      const point = map(px, py);
      if (i === 0) ctx.moveTo(...point);
      else ctx.lineTo(...point);
    });
    ctx.lineWidth = width;
    ctx.strokeStyle = color;
    ctx.lineJoin = 'round';
    ctx.stroke();
  }
  trail(navigation.trial.frames.length, '#80e4bd49', 2);
  trail(frame + 1, colors.mint, 2.5);
  const [startX, startY] = navigation.trial.frames[0];
  ctx.lineWidth = 1.3;
  marker(startX, startY, 4, colors.mint, false);
  ctx.setLineDash([3, 3]);
  marker(tx, ty, .07 * scale, colors.orange, false);
  ctx.setLineDash([]);
  marker(tx, ty, 3, colors.orange);
  marker(bx, by, Math.max(4, .10 * scale), '#e5ebef');
  marker(bx, by, Math.max(4, .10 * scale), '#233a31', false);

  ctx.save();
  ctx.translate(...map(x, y));
  ctx.rotate(-yaw);
  ctx.beginPath();
  ctx.moveTo(12, 0);
  ctx.lineTo(-7, 7);
  ctx.lineTo(-3, 0);
  ctx.lineTo(-7, -7);
  ctx.closePath();
  ctx.fillStyle = colors.mint;
  ctx.fill();
  ctx.strokeStyle = '#173e31';
  ctx.lineWidth = 1.2;
  ctx.stroke();
  ctx.restore();

  const scaleLength = full ? 2 : .5;
  const scaleEnd = 16 + scale * scaleLength;
  ctx.strokeStyle = '#d0e2d8';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(16, height - 18);
  ctx.lineTo(scaleEnd, height - 18);
  ctx.stroke();
  ctx.fillStyle = '#d0e2d8';
  ctx.font = '11px system-ui';
  ctx.fillText(`${scaleLength} m`, 16, height - 23);
}

function advanceNavigation(elapsed) {
  if (!navigation.playing || !navigation.trial) return;
  const last = navigation.trial.frames.length - 1;
  const speed = Number($('navigation-speed').value);
  navigation.cursor = Math.min(last, navigation.cursor + elapsed * navigation.data.fps * speed);
  if (navigation.cursor >= last) pauseNavigation();
  renderNavigationFrame();
}

function startNavigation() {
  if (!navigation.trial || $('navigation-play').disabled) return;
  if (navigation.cursor >= navigation.trial.frames.length - 1) navigation.cursor = 0;
  navigation.playing = true;
  $('navigation-play').textContent = '暂停';
  renderNavigationFrame();
}
const curveDefinitions = [
  { title: '回报与任务表现', note: '训练回合回报 / 独立评估回报', series: [['ep_ret_norm', '训练回报'], ['norm_return', '评估回报', 'evaluation']], min: 0 },
  { title: '世界模型误差', note: '世界模型损失与 8 步预测误差', series: [['wm_loss', '模型损失'], ['wm_err8', '8 步误差']] },
  { title: '策略与价值优化', note: '两种损失使用独立纵轴', series: [['pi_loss', '策略损失'], ['v_loss', '价值损失', 'train', 1]], dual: true },
  { title: '生存与终止', note: '想象轨迹存活率 / 仿真终止比例', series: [['imag_survival', '想象存活率'], ['term_frac', '终止比例']], min: 0, max: 1 },
  { title: '回合长度与仿真奖励', note: '训练回合平均步数 / 仿真步奖励', series: [['ep_len', '回合步数'], ['sim_rew', '仿真奖励', 'train', 1]], dual: true },
  { title: '独立评估提前终止数', note: '逐检查点评估 · 越低越好', series: [['n_failed', '提前终止动作', 'evaluation']], min: 0 },
];
function renderTrainingCharts() {
  if (!state.curves || state.tab !== 'training') return;
  renderLocomotionEvaluations();
  renderSkillDaggerEvaluation();
  const teacherTraining = state.status?.training_stage === 'command_teacher';
  const ampTraining = state.curves.train.some(r => r.amp_disc_loss != null);
  const ampStudentTraining = state.status?.training_stage === 'gated_ppo' && ampTraining;
  const gaitRecoveryTraining = state.curves.train.some(r => r.gait_recovery_loss != null);
  const commandEvaluation = teacherTraining || state.status?.training_stage === 'gated_ppo';
  let ppoEvaluationPanel = $('gated-ppo-evaluations');
  if (commandEvaluation && !ppoEvaluationPanel) {
    ppoEvaluationPanel = document.createElement('section'); ppoEvaluationPanel.id = 'gated-ppo-evaluations'; ppoEvaluationPanel.className = 'panel'; $('training-charts').before(ppoEvaluationPanel);
  }
  if (ppoEvaluationPanel) {
    ppoEvaluationPanel.hidden = !commandEvaluation;
    if (!ppoEvaluationPanel.hidden) ppoEvaluationPanel.innerHTML = `<div class="panel-heading"><div><h2>MoE 学生独立验收</h2><p>源动作完整执行与动作质量分别统计；20 秒指令从站立开始，60 秒切换不在指令之间重置。</p></div></div><div class="table-scroll"><table><thead><tr><th>本轮更新</th><th>源动作完整</th><th>源动作质量</th><th>20 秒指令达标</th><th>60 秒切换达标</th></tr></thead><tbody>${state.curves.evaluation.map(r => `<tr><td>${format(r.iteration)}</td><td>${format(r.source_completed)} / ${format(r.source_trials)}</td><td>${format(r.source_quality_passed)} / ${format(r.source_trials)}</td><td>${format(r.command_passed)} / ${format(r.command_trials)}</td><td>${r.continuous_trials == null ? '本检查点未测试' : `${format(r.continuous_passed)} / ${format(r.continuous_trials)}`}</td></tr>`).join('')}</tbody></table></div>`;
    if (teacherTraining) ppoEvaluationPanel.querySelector('h2').textContent = '速度指令教师独立验收';
  }
  const algorithm = state.status?.algorithm;
  const definitions = curveDefinitions.map((d, i) => {
    if (isSkillDagger()) {
      const evaluation = state.curves.evaluation[0] || {};
      const motions = daggerMotions();
      const errors = [['rmse_rad_walk','行走'],['rmse_rad_turn','转向'],['rmse_rad_right_kick','右脚踢腿'],['rmse_rad_left_kick','左脚踢腿']]
        .filter(([key]) => Number.isFinite(state.status.latest[key]));
      return [
        {title:'动作跟踪误差',note:'学生关节目标与教师标签的 RMSE（rad）',series:errors,min:0},
        {title:'教师介入比例',note:'教师逐步退出仿真控制，并继续提供动作标签',series:[['teacher_beta','计划教师概率'],['teacher_fraction','实际教师比例']],min:0,max:1},
        {title:'聚合训练样本',note:'累计加入训练集的状态与教师动作标签',series:[['aggregated_pairs','状态动作对']],min:0},
        {title:'学生独立执行',note:'每条轨迹从参考初态开始',series:[['completed','完整执行','evaluation'],['quality_passed','质量通过','evaluation']],min:0,max:evaluation.n_trials},
        {title:'逐动作完整执行',note:'成功执行至参考轨迹末帧',series:motions.map(([key,label]) => [`${key}_completed`,label,'evaluation']),min:0,max:evaluation.repeats},
        {title:'逐动作质量通过',note:'按每条参考轨迹的动作质量指标验收',series:motions.map(([key,label]) => [`${key}_quality`,label,'evaluation']),min:0,max:evaluation.repeats},
      ][i];
    }
    if (gaitRecoveryTraining) return [
      {title:'学生动作监督误差',note:'原教师动作标签与原学生输出；本分支不做 PPO 奖励优化',series:[['gait_recovery_loss','训练损失'],['recovery_mse','关节目标 MSE']],min:0},
      {title:'训练时教师介入',note:'教师介入逐步降至 0；所有独立验收始终只由学生控制',series:[['teacher_beta','计划介入概率'],['teacher_fraction','实际介入比例']],min:0,max:1},
      {title:'判别器与困难样本',note:'风格分数用于有界样本权重，不直接替代物理验收',series:[['amp_disc_loss','判别器损失'],['amp_style_reward','风格分数','train',1]],dual:true,min:0},
      {title:'源动作与正式指令验收',note:'自然步态恢复不等于起停或转向已经达标',series:[['source_quality_rate','源动作质量','evaluation'],['command_pass_rate','正式指令','evaluation']],min:0,max:1},
      {title:'恒定指令下的自然迈步',note:'运动初态下每项 8 次；存活不等于走路，迈步与综合达标单独统计',series:[['continuous_walk_completed','存活 20 秒','evaluation'],['continuous_gait_passed','迈步检查通过','evaluation'],['continuous_gait_completed','迈步并走满 20 秒','evaluation'],['continuous_walk_passed','综合达标','evaluation']],min:0,max:8},
      {title:'起停与站立独立验收',note:'从中立站立开始；仍保留原来的正式阈值',series:[['walk_stop_passed','正式起停','evaluation'],['native_joint_passed','自然速度起停','evaluation'],['stand_passed','站立','evaluation']],min:0,max:8}
    ][i];
    if (teacherTraining || ampStudentTraining) return [
      {title:ampStudentTraining ? '原学生训练回报' : '教师训练回报',note:'训练采样回报；行为效果以独立验收为准',series:[['mean_reward','回合奖励']]},
      {title:'训练期间速度误差',note:'训练窗口指标，含源动作和自由指令',series:[['velocity_error_xy','平移误差（m/s）'],['velocity_error_yaw','角速度误差（rad/s）','train',1]],dual:true,min:0},
      {title:'PPO 策略与价值优化',note:'控制结构与学习阶段见当前任务配置；损失下降不等于起停达标',series:[['pi_loss','策略损失'],['v_loss','价值损失','train',1]],dual:true},
      ampTraining ? {title:'动作判别器学习',note:'判别器损失与 0～1 风格奖励；行为效果仍以独立起停验收为准',series:[['amp_disc_loss','判别器损失'],['amp_style_reward','动作风格奖励','train',1]],dual:true,min:0}
        : {title:'步态跟踪与更新幅度',note:'腿部姿态误差与更新 KL；不代表步态已通过验收',series:[['gait_pose_rmse_rad','腿部姿态 RMSE（rad）'],['max_cohort_kl','更新 KL','train',1]],dual:true,min:0},
      {title:'源动作与正式指令通过率',note:'48 次正式指令包含站立；未执行的 60 秒测试留空',series:[['source_quality_rate','源动作质量','evaluation'],['command_pass_rate','正式指令','evaluation']],min:0,max:1},
      {title:'直走与自然步态验收',note:'每项 8 次；持续行走从运动状态开始，起停验收从站立开始',series:[['walk_stop_passed','0.25 m/s 起停','evaluation'],['native_joint_passed','自然速度起停','evaluation'],['native_gait_passed','自然步态检查','evaluation'],['continuous_walk_passed','20 秒持续行走','evaluation']],min:0,max:8}
    ][i];
    if (state.status?.training_stage === 'gated_ppo') return [
      {title:'PPO 策略与价值优化',note:'第 6500 轮学生初始化；前 100 轮只训练新价值网络',series:[['pi_loss','策略损失'],['v_loss','价值损失','train',1]],dual:true},
      {title:'训练期间速度误差',note:'参考修复与自由速度指令混合采样；独立验收查看上表',series:[['velocity_error_xy','平移误差（m/s）'],['velocity_error_yaw','角速度误差（rad/s）','train',1]],dual:true,min:0},
      {title:'脚底离地高度',note:'当前训练窗口平均高度（m）；峰值、时序和原验收标准在逐次报告中另算',series:[['left_clearance_m','左脚'],['right_clearance_m','右脚']]},
      {title:'策略变化与模仿约束',note:'KL 控制更新幅度；冻结第 6500 轮学生提供参考任务的姿态约束',series:[['ppo_kl','策略 KL'],['anchor_loss','模仿约束 MSE','train',1]],dual:true,min:0},
      {title:'连续控制采样与门控',note:'自由指令环境比例随阶段增加；速度指令切换不触发参考动作重置',series:[['command_fraction','自由指令比例'],['gate_walk_weight','行走分支权重']],min:0,max:1},
      {title:'独立验收通过率',note:'每 500 轮测源动作及 20 秒指令；每 2000 轮及最终测 60 秒切换',series:[['source_quality_rate','源动作质量','evaluation'],['command_pass_rate','20 秒指令','evaluation'],['continuous_pass_rate','60 秒切换','evaluation']],min:0,max:1}
    ][i];
    if (state.status?.training_stage === 'gated_distillation') {
      return [
        {title:'学生关节目标误差', note:'单位 rad²；混合输出与对应教师分支分别统计', series:[['distill_loss','学生输出 MSE'],['head_loss','专家分支 MSE']], min:0},
        {title:'门控分配', note:'参考任务标签用于训练监督；学生输入不含任务编号或参考相位', series:[['gate_accuracy','门控分类正确率'],['gate_walk_weight','行走分支平均权重']], min:0, max:1},
        {title:'DAgger 教师介入与数据聚合', note:'第 6000 次更新起学生独立控制，教师仅提供训练标签', series:[['teacher_beta','计划教师概率'],['teacher_fraction','实际教师比例'],['replay_size','聚合样本数','train',1]], dual:true, min:0},
        {title:'训练期间跟踪终止与身体误差', note:'混合控制采样指标；不代表学生独立成功率', series:[['term_frac','跟踪提前终止比例'],['body_error_m','身体位置误差（m）','train',1]], dual:true, min:0},
        {title:'训练期间速度误差', note:'目标速度由原始参考轨迹计算；连续指令切换尚待后续训练', series:[['velocity_error_xy','平移速度误差（m/s）'],['velocity_error_yaw','角速度误差（rad/s）','train',1]], dual:true, min:0},
        {title:'学生独立执行评估', note:'仅学生控制；从参考初态执行完整源动作，不作为任意转弯切换验收', series:[['completed','完整执行次数','evaluation'],['n_trials','测试次数','evaluation']], min:0},
      ][i];
    }
    if (algorithm === 'rsl_rl_ppo') {
      if (state.status?.training_stage === 'approach_ball') {
        if (i === 0) return {title:'接近球与停稳训练回报', note:`球固定在门线前 ${approachDistance()} m；本阶段不执行踢球`, series:[['mean_reward','回合奖励']]};
        if (i === 1) return {title:'起脚站位与朝向误差', note:'到目标站位的距离（m）和朝向误差（rad）', series:[['target_distance_m','站位距离'],['heading_error_rad','朝向误差','train',1]], dual:true, min:0};
        if (i === 3) return {title:'速度与稳定保持时间', note:'目标：速度 < 0.05 m/s，连续稳定保持 2 秒；这里显示训练窗口指标', series:[['stop_speed_mps','身体速度（m/s）'],['hold_seconds','稳定时间（s）','train',1]], dual:true, min:0};
        if (i === 5) return {title:'训练终止统计', note:'成功停稳、球被推动和摔倒分别统计；独立成功率需另行评估', series:[['success_termination','成功停稳'],['ball_moved_termination','球被推动'],['tilt_termination','过度倾斜']], min:0};
      }
      if (state.status?.training_stage === 'locomotion_control') {
        if (i === 0) return { title: 'IFI 可控移动训练奖励', note: '新建速度策略；与踢球模型独立训练', series: [['mean_reward', '回合奖励']] };
        if (i === 1) return { title: '速度指令跟踪误差', note: 'Isaac Lab 指令窗口累计误差指标；不同回合长度会影响数值', series: [['velocity_error_xy', '平移速度误差'], ['velocity_error_yaw', '转向速度误差', 'train', 1]], dual: true, min: 0 };
        if (i === 3) return { title: '停稳与身体姿态', note: '加权惩罚项：越接近 0 越好；最终效果仍需完整回放评估', series: [['stop_motion_reward', '停稳惩罚'], ['orientation_reward', '身体倾斜惩罚']] };
        if (i === 5) return { title: '摔倒终止指标', note: '训练窗口中的倾斜与低高度终止统计', series: [['tilt_termination', '过度倾斜'], ['low_height_termination', '高度过低']], min: 0 };
      }
      if (state.status?.soccer_rl_enabled && i === 0) return { title: state.status.training_stage === 'soccer_rl_random_ball' ? 'IFI 随机球位训练奖励' : 'IFI 静态球微调奖励', note: '新任务独立计数；保持原动作奖励，逐步加入足球奖励，不与旧训练总奖励直接比较', series: [['mean_reward', '本轮回合奖励']] };
      if (state.status?.soccer_rl_enabled && i === 3) return { title: '真实触球与球前移', note: '训练回合接触统计与球前移；完整执行效果以独立回放为准', series: [['foot_ball_contact', '触球统计'], ['ball_forward_m', '球前移（米）', 'train', 1]], dual: true };
      if (i === 0) return { title: 'IFI PPO 训练奖励', note: '官方任务的原始回合奖励，未与 SuperMimic 回报归一化', series: [['mean_reward', '回合奖励']] };
      if (i === 1) return { title: '身体位置跟踪误差', note: 'Isaac Lab 实际身体与参考目标的平均距离（米）', series: [['body_error_m', '身体位置误差']], min: 0 };
      if (i === 2) return { ...d, note: 'RSL-RL 的策略与价值损失，使用独立纵轴' };
      if (i === 3) return { title: '关节位置跟踪误差', note: '官方任务记录的关节误差（rad）', series: [['joint_error_rad', '关节误差']], min: 0 };
      if (i === 4) return { title: '回合长度与采样速度', note: '实际物理步数 / 每秒采样步数', series: [['ep_len', '回合步数'], ['fps', '采样步/秒', 'train', 1]], dual: true };
      if (i === 5) return { title: '策略熵与学习率', note: '读取 IFI TensorBoard 标量日志', series: [['entropy', '策略熵'], ['lr', '学习率', 'train', 1]], dual: true };
    }
    if (algorithm === 'distill') {
      if (i === 1) return { title: '学生动作模仿误差', note: '学生与教师动作的均方误差 · 越低越好', series: [['distill_loss', '动作 MSE']], min: 0 };
      if (i === 2) return { title: '教师控制与数据聚合', note: '教师控制概率逐步降低；样本数使用右轴', series: [['teacher_beta', '教师控制概率'], ['replay_size', '聚合样本数', 'train', 1]], dual: true, min: 0 };
      if (i === 3) return { title: '仿真终止比例', note: '混合控制期间的训练指标；学生效果查看独立评估', series: [['term_frac', '终止比例']], min: 0, max: 1 };
      if (i === 0) return { ...d, note: '训练回报来自混合控制；独立评估仅执行学生网络' };
    }
    if (algorithm === 'ppo') {
      if (i === 1) return { title: 'PPO 策略变化', note: '近似 KL 散度与裁剪比例', series: [['ppo_kl', 'KL 散度'], ['clip_fraction', '裁剪比例']] };
      if (i === 3 && state.status?.task === 'recovery_humanup') return { title: '起身发现阶段', note: '从完整卧姿开始；站稳 2 秒才记为成功', series: [['recovery_discovery_success_rate', '完整起身成功率'], ['term_frac', '物理终止比例']], min: 0, max: 1 };
      if (i === 3 && state.status?.task === 'recovery_native') return { title: '起身课程与站稳', note: '训练为课程起点；独立评估从完整卧姿开始，要求站稳 2 秒', series: [['recovery_suffix_success_rate', '课程窗口站稳率'], ['recovery_success_rate', '完整卧姿起身率', 'evaluation'], ['recovery_start_fraction', '最早起始进度']], min: 0, max: 1 };
      if (i === 3 && state.status?.task === 'football_kick') return { title: '踢球位移与触球事件', note: 'rollout 中平均球前移距离 / 每环境向前踢动事件数', series: [['kick_forward_m', '球前移距离（米）'], ['kick_success_events', '向前踢动事件', 'train', 1]], dual: true, min: 0 };
      if (i === 3 && state.status?.task === 'football_skill' && state.status?.soccer_skill === 'shoot') return { title: '真实进球率与提前终止', note: '独立回合完成的真实进球比例 / PPO 中的摔倒终止比例', series: [['goal_episode_success_rate', '真实进球率'], ['term_frac', '提前终止率']], min: 0, max: 1 };
      if (i === 3) return { title: '仿真终止比例', note: 'PPO 实际仿真中的提前终止', series: [['term_frac', '终止比例']], min: 0, max: 1 };
    }
    return d;
  });
  if (!charts.length) {
    $('training-charts').innerHTML = definitions.map((d, i) => `<section class="panel training-chart-card"><div class="panel-heading"><div><h2>${d.title}</h2><small>${d.note}</small></div><span class="count">${String(i + 1).padStart(2, '0')}</span></div><div id="training-chart-${i}" class="training-chart"></div></section>`).join('');
    charts = curveDefinitions.map((_, i) => echarts.init($(`training-chart-${i}`)));
  }
  definitions.forEach((definition, i) => {
    const heading = $(`training-chart-${i}`).parentElement.querySelector('.panel-heading');
    heading.querySelector('h2').textContent = definition.title; heading.querySelector('small').textContent = definition.note;
    const option = chartBase();
    option.xAxis.name = state.axis === 'time' ? 'h' : 'it';
    if (definition.min !== undefined) option.yAxis.min = definition.min;
    if (definition.max !== undefined) option.yAxis.max = definition.max;
    if (definition.dual) option.yAxis = [option.yAxis, { ...structuredClone(option.yAxis), splitLine: { show: false }, position: 'right' }];
    option.series = definition.series.map(([key, label, kind = 'train', axis = 0]) => {
      const rows = kind === 'evaluation' ? state.curves.evaluation : state.curves.train;
      const xKey = state.axis === 'iteration' ? 'iteration' : kind === 'evaluation' ? 'train_wall_h' : 'wall_h';
      return { name: label, type: 'line', showSymbol: kind === 'evaluation', symbolSize: 6, yAxisIndex: axis, lineStyle: { width: 1.8 }, data: rows.filter(row => row[key] !== null && typeof row[key] === 'number').map(row => [row[xKey], row[key]]) };
    });
    if (option.series.every(series => !series.data.length)) option.graphic = { type: 'text', left: 'center', top: '43%', style: { text: '等待检查点评估结果', fill: colors.muted, fontSize: 12 } };
    // Keep the viewer's zoom while polling fresh CSV rows.
    const previous = charts[i].getOption();
    if (previous?.dataZoom?.length) option.dataZoom.forEach((z, n) => { z.start = previous.dataZoom[n]?.start; z.end = previous.dataZoom[n]?.end; });
    charts[i].setOption(option, true); charts[i].resize();
  });
}
function renderSkillDaggerEvaluation() {
  let panel = $('skill-dagger-evaluation');
  const selected = isSkillDagger() && state.curves.evaluation.find(row => row.selected === 1);
  if (!selected && !panel) return;
  if (!panel) {
    panel = document.createElement('section');
    panel.id = 'skill-dagger-evaluation';
    panel.className = 'panel';
    $('training-charts').before(panel);
    panel.addEventListener('click', event => {
      const label = event.target.closest('[data-dagger-motion]')?.dataset.daggerMotion;
      const motion = state.motions.find(item => item.name === label);
      if (motion) { showTab('simulation'); selectMotion(motion.id); }
    });
  }
  panel.hidden = !selected;
  if (!selected) return;
  const count = (key, total) => `${format(selected[key])} / ${format(selected[total])}`;
  panel.innerHTML = `<div class="panel-heading"><div><h2>第 ${format(selected.iteration)} 轮 · 学生独立评估</h2>
    <p>教师基线完整 ${count('teacher_completed', 'teacher_n_trials')}，质量通过 ${count('teacher_quality_passed', 'teacher_n_trials')}。点击动作名称查看学生回放。</p></div></div>
    <div class="table-scroll"><table><thead><tr><th rowspan="2">动作</th><th colspan="2">检查点评估 · 种子 ${format(selected.seed)}</th><th colspan="2">独立复测 · 种子 ${format(selected.independent_seed)}</th></tr>
    <tr><th>完整执行</th><th>质量通过</th><th>完整执行</th><th>质量通过</th></tr></thead><tbody>
    ${daggerMotions().map(([key,label]) => `<tr><td><button class="text-button" data-dagger-motion="${label}">${label} ↗</button></td>
    <td>${count(`${key}_completed`, 'repeats')}</td><td>${count(`${key}_quality`, 'repeats')}</td><td>${count(`independent_${key}_completed`, 'independent_repeats')}</td><td>${count(`independent_${key}_quality`, 'independent_repeats')}</td></tr>`).join('')}
    <tr><td><b>合计</b></td><td>${count('completed', 'n_trials')}</td><td>${count('quality_passed', 'n_trials')}</td><td>${count('independent_completed', 'independent_n_trials')}</td><td>${count('independent_quality_passed', 'independent_n_trials')}</td></tr></tbody></table></div>`;
}
function renderLocomotionEvaluations() {
  let panel = $('locomotion-evaluations');
  const rows = state.curves?.evaluation || [];
  const visible = state.status?.training_stage === 'locomotion_control' && rows.length > 0;
  if (!panel && !visible) return;
  if (!panel) {
    panel = document.createElement('section'); panel.id = 'locomotion-evaluations'; panel.className = 'panel';
    $('training-charts').before(panel);
  }
  panel.hidden = !visible;
  if (!visible) return;
  const cases = [['stand_passed', '站立'], ['walk_stop_passed', '直行停稳'], ['left_turn_stop_passed', '左转'],
    ['right_turn_stop_passed', '右转'], ['left_curve_stop_passed', '左弧线'], ['right_curve_stop_passed', '右弧线']];
  panel.innerHTML = `<div class="panel-heading"><div><h2>移动策略独立评估</h2><small>每次测试 20 秒；移动后停止。完整执行与指令达标分别统计，摔倒后重置不计作成功。</small></div></div>
    <div class="table-scroll"><table><thead><tr><th>检查点 / 已更新</th><th>完整执行</th>${cases.map(([, label]) => `<th>${label}达标</th>`).join('')}<th>总达标</th></tr></thead>
    <tbody>${rows.map(r => `<tr><td>model_${format(r.iteration).replaceAll(',', '')}.pt<small>${format(r.updates)} 次更新</small></td><td>${format(r.completed)} / ${format(r.n_trials)}</td>${cases.map(([key]) => `<td>${format(r[key])} / ${format(r.case_trials)}</td>`).join('')}<td>${format(r.passed)} / ${format(r.n_trials)}</td></tr>`).join('')}</tbody></table></div>
    <div class="data-note">本地测试：平移误差 &lt; 0.10 m/s，转向误差 &lt; 0.20 rad/s；停稳速度 &lt; 0.05 m/s、角速度 &lt; 0.10 rad/s，且完整执行 20 秒。小范围初始朝向和执行器延迟变化，无推搡；不代表实机成功率。</div>`;
}
function setRecordControls() {
  $$('.named-policy-card').forEach(link => {
    const selected = state.run === link.dataset.policyRun && $('checkpoint-select').value === link.dataset.policyCheckpoint;
    if (selected) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  const approach = state.status?.training_stage === 'approach_ball';
  if (approach) ['ball-x', 'ball-y', 'obstacle-layout'].forEach(id => { $(id).disabled = true; });
  else if (!state.data?.ball) ['ball-x', 'ball-y', 'obstacle-layout'].forEach(id => { $(id).disabled = false; });
  ['play', 'prev-frame', 'next-frame', 'timeline', 'speed', 'loop', 'export-joints'].forEach(id => { $(id).disabled = !state.data; });
  const disabled = state.busy || !state.selected || !state.status?.checkpoints.length;
  const cached = Boolean(state.data?.policy);
  $('record-policy').disabled = disabled;
  $('record-policy').hidden = cached || isSkillDagger() || state.run === 'k1_ppo_all75';
  $('checkpoint-select').disabled = state.busy || !state.status?.checkpoints.length;
  $('delete-replay').disabled = !state.selected || !state.data?.policy || state.busy;
  $('delete-replay').hidden = isSkillDagger();
  $('delete-replay').title = '只删除当前动作和所选检查点的策略回放';
  $('record-policy').innerHTML = state.busy ? '<span class="spinner"></span> 仿真录制中…' : '运行模型仿真 <span>↗</span>';
  if (state.run?.startsWith('ifi_k1_natural_')) {
    $('record-policy').hidden = false;
    $('record-policy').disabled = !state.status?.evaluation;
    $('record-policy').textContent = '查看指令与姿态回放 ↗';
  }
  if (['gated_distillation', 'gated_ppo', 'command_teacher'].includes(state.status?.training_stage)) {
    $('record-policy').hidden = true;
    $('record-policy').disabled = true;
  }
}
function renderStatus(status) {
  state.status = status;
  const runLabel = status.display_label || status.display_name || 'K1 训练任务';
  $('run-summary').textContent = `${runLabel} · 北京时间`;
  $('run-select').title = `${runLabel}（北京时间）\n任务编号：${status.run}`;
  document.title = `${status.training_framework_label} · ${status.display_name || 'K1 训练任务'} · K1 MotionLab`;
  const states = { running: ['训练进行中', ''], completed: ['本轮训练完成', ''], stopped: ['训练已停止', 'stopped'], prepared: ['参考动作库 · 尚未训练', 'stopped'], queued: ['已排队 · 等待训练', 'stopped'], failed: ['训练中断 · 请检查日志', 'stopped'] };
  const [label, className] = states[status.state];
  $('run-badge').textContent = label; $('run-badge').className = `badge ${className}`;
  const prepared = status.state === 'prepared';
  const queued = status.state === 'queued';
  $('progress-value').innerHTML = queued ? `排队中 <span>同类动作队列第 ${format(status.queue_order)} 组</span>` : prepared ? '待验证 <span>参考轨迹 · 未进行动力学训练</span>' : `${format(status.iteration)} <span>/ ${format(status.target_iterations)} iterations</span>`;
  $('progress-bar').style.width = `${status.target_iterations ? Math.min(100, status.iteration / status.target_iterations * 100) : 0}%`;
  const ifi = ['ifi_physx', 'robonaldo_physx'].includes(status.backend);
  $('run-detail').textContent = prepared ? '先检查起身过程、关节范围和地面接触，再进行训练' : ifi ? `Isaac Lab / PhysX · ${status.gpu ?? '—'} · ${format(status.num_envs)} 并行环境` : `GPU ${status.gpu ?? '—'} · ${format(status.num_envs)} 并行环境 · ${format(status.latest.it_per_s, 2)} it/s`;
  const savedFootballTask = status.backend === 'robonaldo_physx';
  ['ball-x', 'ball-y', 'obstacle-layout'].forEach(id => { $(id).disabled = savedFootballTask; });
  if (savedFootballTask) $('run-detail').textContent += ' · 网络在原训练球场配置中执行，页面播放实际物理轨迹';
  if (status.reference_version === 'natural_arm_swing_v3') $('run-detail').textContent += ' · 平滑与自然摆臂参考';
  if (status.queue_error) $('run-detail').textContent += ` · ${status.queue_error}`;
  document.querySelector('.project-tag').textContent = `${status.training_framework_label} / BOOSTER K1`;
  document.querySelector('footer > span:last-child').textContent = `Booster K1 · 22 DOF · ${status.training_framework_label}`;
  $('training-framework').textContent = status.training_framework_label;
  $('training-framework').dataset.framework = status.training_framework;
  $('training-method').textContent = `${status.training_method} · ${status.simulation_backend}`;
  if (status.training_stage_label) $('training-method').textContent = `${status.training_stage_label} · ${$('training-method').textContent}`;
  $('task-reference').hidden = !status.task_reference;
  $('task-reference').textContent = status.task_reference ? `任务参考：${status.task_reference}` : '';
  $('training-context').textContent = `${status.training_framework_label} · ${status.training_method} · 当前任务的训练与评估日志`;
  if (status.training_stage === 'motion_imitation') $('training-context').textContent = `${status.training_framework_label} · 第一阶段：${status.foundation_skill_label}动作模仿 · 跟踪参考轨迹`;
  $('stat-motions').innerHTML = `${format(status.motion_count)}<em> motions</em>`;
  $('stat-coverage').textContent = prepared ? '参考轨迹已导入，尚未进行训练采样' : `已采样 ${status.coverage.seen} / ${status.coverage.total} 个动作`;
  $('stat-frames').innerHTML = `${format(status.total_frames)}<em> frames</em>`;
  $('stat-duration').textContent = `${format(status.duration_hours, 2)} 小时动作数据 · 50 Hz`;
  if (status.training_stage === 'locomotion_control') {
    $('training-context').textContent = 'IFI · 本地 2c-1：速度指令强化学习 · 行走、原地转向、弧线行走、停稳';
    $('stat-motions').innerHTML = '4<em> command modes</em>';
    $('stat-coverage').textContent = '实时采样指令，无参考动作数据集';
    $('stat-frames').innerHTML = '50<em> Hz control</em>';
    $('stat-duration').textContent = 'Isaac Lab 在线物理采样 · 每次更新 24 步 / 环境';
    if (status.run?.startsWith('ifi_k1_natural_')) {
      $('training-context').textContent = 'IFI · 行走 / 转向模仿专家 + 姿态约束 · 学习行走、转向与停稳';
      $('stat-coverage').textContent = '2 个模仿专家 · 3 个优化参考动作';
      $('stat-duration').textContent = '参考动作与专家控制上的有限幅度调整 · 50 Hz';
    }
  }
  if (status.training_stage === 'approach_ball') {
    const setup = approachSetup();
    state.field = {...state.field, ball_x:setup.ball_position[0], ball_y:setup.ball_position[1], layout:'empty'};
    $('ball-x').value = state.field.ball_x; $('ball-y').value = state.field.ball_y;
    $('obstacle-layout').value = 'empty';
    sceneView?.setScene?.(state.scene, state.field);
    $('training-context').textContent = `IFI · 接近固定球位并停稳 · 门线前 ${approachDistance()} m · 起脚站位误差 ≤ 7 cm，朝向误差 ≤ 0.12 rad，连续稳定 2 秒`;
    $('stat-motions').innerHTML = '3<em> task phases</em>';
    $('stat-coverage').textContent = '接近站位 → 对齐球门 → 停稳';
    $('stat-frames').innerHTML = '50<em> Hz control</em>';
    $('stat-duration').textContent = '真实 PhysX 在线采样 · 随机近距离出生';
    $('record-note').textContent = '训练曲线已接入；真实策略效果等待独立评估。';
    sceneView?.field?.setTrainingTarget(setup.target_position);
    $('football-status').textContent = `训练场景预览 · 球距门线 ${approachDistance()} m · 金色圆环为停稳区域`;
  } else {
    sceneView?.field?.setTrainingTarget(null);
  }
  $('stat-return').textContent = format(ifi ? status.latest.mean_reward : status.latest.ep_ret_norm, 4);
  document.querySelector('.stats article:nth-child(3) > small').textContent = ifi ? 'IFI 原始回合奖励' : '每回合归一化回报';
  $('stat-eval').textContent = status.evaluation ? format(status.evaluation.norm_return, 4) : '—';
  $('stat-eval-note').textContent = status.evaluation ? `迭代 ${format(status.evaluation.iteration)} · ${format(status.evaluation.n_failed)} 个动作提前终止` : prepared ? '参考轨迹尚无策略评估结果' : '等待首个检查点评估';
  document.querySelector('.stats article:nth-child(3) > span').textContent = status.training_stage === 'gated_distillation' ? '学生动作误差' : '训练回报';
  document.querySelector('.stats article:nth-child(4) > span').textContent = status.training_stage === 'gated_distillation' ? '学生独立执行' : '评估回报';
  if (status.training_stage === 'gated_distillation') {
    $('stat-return').textContent = format(status.latest.distill_loss, 6);
    document.querySelector('.stats article:nth-child(3) > small').textContent = '关节目标均方误差 · rad²';
    $('stat-eval').textContent = status.evaluation ? `${format(status.evaluation.completed)} / ${format(status.evaluation.n_trials)}` : '—';
    $('stat-eval-note').textContent = status.evaluation ? `更新 ${format(status.evaluation.iteration)} · 完整源动作测试次数` : '等待首次学生独立评估';
    $('training-context').textContent = '共享编码器 + 行走/转向双分支 + 软门控 · 5 帧本体状态与速度指令 · 冻结教师监督 + DAgger；本轮先继承源动作';
  }
  if (isSkillDagger()) {
    document.querySelector('.stats article:nth-child(3) > span').textContent = '聚合训练样本';
    document.querySelector('.stats article:nth-child(3) > small').textContent = '状态与教师动作标签';
    $('stat-return').textContent = format(status.latest.aggregated_pairs);
    $('stat-eval-note').textContent = status.evaluation ? `质量通过 ${format(status.evaluation.quality_passed)} / ${format(status.evaluation.n_trials)}` : '等待学生独立评估';
    $('training-context').textContent = 'PPO 教师共同训练一个学生网络。左转、右转分别评估，学生从各自的参考轨迹初态开始执行。';
  }
  const timeAxis = document.querySelector('#curve-axis [data-axis="time"]');
  timeAxis.disabled = isSkillDagger();
  timeAxis.title = isSkillDagger() ? '本次日志按迭代次数记录' : '';
  if (isSkillDagger() && state.axis === 'time') {
    state.axis = 'iteration';
    $$('#curve-axis button').forEach(button => button.classList.toggle('active', button.dataset.axis === state.axis));
  }
  $('named-policies-title').closest('.named-policies').hidden = isSkillDagger();
  $('training-data-note').textContent = isSkillDagger()
    ? '仿真工作台播放学生在独立复测中的首个试验。踢腿动作在平地执行，场景未加入足球。'
    : '训练回报与独立评估使用不同采样方式，评估结果按检查点展示。曲线支持悬浮查看数值与拖动缩放。';
  if (status.training_stage === 'locomotion_control' && status.evaluation) {
    $('stat-eval').textContent = format(status.evaluation.mean_reward, 4);
    $('stat-eval-note').textContent = `完整 ${format(status.evaluation.completed)} / ${format(status.evaluation.n_trials)} · 达标 ${format(status.evaluation.passed)} / ${format(status.evaluation.n_trials)} · 检查点 ${format(status.evaluation.iteration)}`;
  }
  const previous = $('checkpoint-select').value;
  $('checkpoint-select').innerHTML = status.checkpoints.length ? status.checkpoints.slice().reverse().map(c => `<option value="${c.name}">迭代 ${format(c.iteration)}</option>`).join('') : '<option value="latest">等待首个检查点</option>';
  if (status.checkpoints.some(c => c.name === previous)) $('checkpoint-select').value = previous;
  else if (status.training_stage === 'soccer_rl_random_ball' && status.evaluation) {
    const evaluated = status.checkpoints.find(c => c.iteration === Number(status.evaluation.iteration));
    if (evaluated) $('checkpoint-select').value = evaluated.name;
  }
  $('updated').textContent = `${new Date(status.server_time * 1000).toLocaleTimeString('zh-CN', { timeZone: 'Asia/Shanghai', hour12: false })} 已同步 · 5 秒刷新`;
  $('export-train').href = `/api/download?${query({ kind: 'train' })}`;
  if (!state.busy) $('record-note').textContent = state.data?.policy ? `${state.data.checkpoint || '已保存检查点'} · 策略回放已载入，直接播放` : state.run === 'k1_ppo_all75' ? '已预录迭代 20,000；切换动作即自动播放策略结果' : status.checkpoints.length ? '选择动作后自动载入已有策略回放' : prepared ? '当前仅可预览参考动作，训练后才能执行模型仿真' : '等待训练保存首个检查点';
  const naturalRun = status.run?.startsWith('ifi_k1_natural_');
  const locomotionReplayReady = status.run === 'ifi_k1_stage2c1_locomotion_v1_20261110_014912_806952' || (naturalRun && Boolean(status.evaluation));
  $('locomotion-replay-link').hidden = !locomotionReplayReady;
  $('locomotion-replay-link').href = naturalRun ? `/static/locomotion.html?dataset=${status.run.includes('strategy_v2_30000') ? 'natural30000' : status.run.startsWith('ifi_k1_natural_retrain5000_') ? 'natural5000' : 'natural'}` : '/static/locomotion.html';
  $('locomotion-replay-link').textContent = '▶ 查看模型的三维执行与姿态验收 ↗';
  if (status.training_stage === 'locomotion_control') $('record-note').textContent = locomotionReplayReady ? '点击页面上方的三维执行回放，查看行走、转向、停稳和肢体姿态验收。' : '训练曲线已接入，等待独立评估生成真实策略回放。';
  if (status.training_stage === 'approach_ball') $('record-note').textContent = '训练曲线已接入；真实策略效果等待独立评估。';
  if (status.training_stage === 'gated_distillation' && !state.data?.policy) $('record-note').textContent = '每 500 次更新保存学生独立物理回放；首次评估在更新 100。学生使用独立模型格式，回放由训练器自动生成。';
  if (isSkillDagger() && !state.data?.policy) $('record-note').textContent = '选择动作后载入学生在 PhysX 中独立执行的回放。';
  if (status.training_stage === 'gated_ppo') {
    $('training-context').textContent = '第 6500 轮 MoE 学生 → 抬脚/左转修复 → 站立起步与弧线 → 连续速度指令；原动作质量标准保留，全部试验逐次验收。';
    document.querySelector('.stats article:nth-child(3) > small').textContent = 'PPO 混合任务回合奖励';
    document.querySelector('.stats article:nth-child(4) > span').textContent = '源动作质量达标';
    $('stat-eval').textContent = status.evaluation ? `${format(status.evaluation.source_quality_passed)} / ${format(status.evaluation.source_trials)}` : '—';
    $('stat-eval-note').textContent = status.evaluation ? `20 秒指令 ${format(status.evaluation.command_passed)} / ${format(status.evaluation.command_trials)} 达标` : '等待首个 PPO 检查点独立验收';
    $('locomotion-replay-link').hidden = !status.evaluation;
    $('locomotion-replay-link').href = `/static/locomotion.html?dataset=${encodeURIComponent(state.run)}`;
    $('locomotion-replay-link').textContent = '▶ 查看从站立起步的速度指令实际回放 ↗';
    if (!state.data?.policy) $('record-note').textContent = '源动作回放由训练器发布；自由指令实际轨迹通过页面上方链接查看。';
  }
  if (status.training_stage === 'command_teacher') {
    $('training-context').textContent = '速度指令教师：原动作初始化，训练速度条件控制与落脚相位反馈；持续行走和从站立起步分别验收，低速与转向通过后才推进学生蒸馏。';
    document.querySelector('.stats article:nth-child(4) > span').textContent = '源动作质量达标';
    $('stat-eval').textContent = status.evaluation ? `${format(status.evaluation.source_quality_passed)} / ${format(status.evaluation.source_trials)}` : '—';
    $('stat-eval-note').textContent = status.evaluation ? `正式指令 ${format(status.evaluation.command_passed)} / ${format(status.evaluation.command_trials)} · 直走 ${format(status.evaluation.walk_stop_passed)} / 8` : '等待教师独立验收';
    $('locomotion-replay-link').hidden = !status.evaluation;
    $('locomotion-replay-link').href = `/static/locomotion.html?dataset=${encodeURIComponent(state.run)}`;
    $('locomotion-replay-link').textContent = '▶ 查看教师速度指令实际回放与验收 ↗';
    if (!state.data?.policy) $('record-note').textContent = '教师使用独立模型格式；选择已发布的源动作回放，或查看速度指令实际轨迹。';
  }
  setRecordControls();
}
async function refresh(full = false) {
  const run = state.run;
  try {
    const [statusResult, curvesResult, motionsResult, catalogResult] = await Promise.allSettled([
      api(`/api/status?${query()}`), api(`/api/curves?${query()}`),
      full || state.tab === 'catalog' ? api(`/api/motions?${query()}`) : Promise.resolve(null),
      full || state.tab === 'catalog' ? api('/api/catalog') : Promise.resolve(null),
    ]);
    if (state.run !== run) return;
    if (statusResult.status === 'rejected') throw statusResult.reason;
    renderStatus(statusResult.value);
    state.curves = curvesResult.status === 'fulfilled' ? curvesResult.value : null;
    const catalog = catalogResult.status === 'fulfilled' ? catalogResult.value : null;
    const motions = motionsResult.status === 'fulfilled' ? motionsResult.value : null;
    if (catalog) state.catalog = catalog;
    if (motions) {
      state.motions = motions.sort((a, b) => Number(/^\d/.test(a.name)) - Number(/^\d/.test(b.name)) || a.name.localeCompare(b.name));
      renderLibrary(); if (state.tab === 'catalog') renderCatalog();
      if (!state.motions.length) clearPlayback();
    }
    $('connection').classList.remove('offline'); $('connection').innerHTML = '<i></i>本地服务已连接';
    renderTrainingCharts();
    if (full && curvesResult.status === 'rejected') toast('训练曲线暂不可用，状态连接正常');
  } catch (error) {
    if (state.run !== run) return;
    $('connection').classList.add('offline'); $('connection').innerHTML = '<i></i>连接中断';
    if (full) toast(error.message);
  }
}
async function loadRecording(result, generation) {
  const data = await api(`/api/recordings/${result.id}?${query()}`);
  if (generation !== state.generation) return;
  state.busy = false; loadPlayback(data, true); setRecordControls();
  $('record-note').textContent = `${result.checkpoint} · 已载入预录策略回放`;
}
async function loadLatestSavedRecording(generation = state.generation) {
  for (const checkpoint of [...(state.status?.checkpoints || [])].reverse()) {
    if (generation !== state.generation) return;
    const result = await api(`/api/recordings?${query({clip:state.selected, checkpoint:checkpoint.name, scene:state.scene})}`);
    if (generation !== state.generation) return;
    if (result.status !== 'ready') continue;
    $('checkpoint-select').value = checkpoint.name;
    await loadRecording(result, generation);
    $('record-note').textContent = `${checkpoint.name} · 最近可用的真实回放（不是正在更新的训练帧）`;
    return;
  }
  toast('当前动作尚无成功录制的模型回放。');
}
async function checkRecording(generation, poll = false) {
  if (state.run?.startsWith('ifi_k1_natural_')) return;
  if (generation !== state.generation || !state.selected || !state.status?.checkpoints.length) return;
  try {
    const result = await api(`/api/recordings?${recordingQuery()}`);
    if (generation !== state.generation) return;
    if (result.status === 'ready') { await loadRecording(result, generation); return; }
    if (result.status === 'running') {
      state.busy = true; setRecordControls();
      $('record-note').textContent = '正在运行真实物理仿真，可继续查看参考动作';
      setTimeout(() => checkRecording(generation, true), 2000);
    } else if (result.status === 'error') {
      state.busy = false; setRecordControls(); $('record-note').textContent = '仿真录制失败，可重试';
      toast('新检查点仿真失败，正在查找最近可用回放。');
      await loadLatestSavedRecording(generation);
    } else if (result.status === 'missing' && state.run === 'k1_ppo_all75') {
      state.busy = false; setRecordControls();
      $('record-note').textContent = '此任务仅提供预录检查点回放；请选择迭代 20,000 查看训练后的效果';
    } else if (poll) { state.busy = false; setRecordControls(); }
    else if (result.status === 'missing') { await loadLatestSavedRecording(generation); }
  } catch (error) { if (generation === state.generation && poll) { state.busy = false; setRecordControls(); toast(error.message); } }
}
async function startRecording() {
  if (state.run?.startsWith('ifi_k1_natural_')) {
    location.href = `/static/locomotion.html?dataset=${state.run.includes('strategy_v2_30000') ? 'natural30000' : state.run.startsWith('ifi_k1_natural_retrain5000_') ? 'natural5000' : 'natural'}`;
    return;
  }
  if (state.busy || !state.selected) return;
  const generation = state.generation;
  state.busy = true; setRecordControls();
  try {
    const result = await api('/api/recordings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ run: state.run, clip: state.selected, checkpoint: $('checkpoint-select').value, scene: state.scene, scene_options: sceneOptions() }) });
    if (generation !== state.generation) return;
    if (result.status === 'ready') await loadRecording(result, generation);
    else { toast('仿真已启动，完成后自动载入执行对比。'); checkRecording(generation, true); }
  } catch (error) { if (generation === state.generation) { state.busy = false; setRecordControls(); toast(error.message); } }
}
async function deleteSelectedReplay() {
  const clip = state.selected;
  const checkpoint = $('checkpoint-select').value;
  if (!clip || !state.data?.policy) return;
  const confirmed = window.confirm(`删除动作“${clip}”在 ${state.status?.display_label || '当前训练任务'} / ${checkpoint} 下的策略回放？\n\n只删除这一动作的仿真结果。动作库、训练检查点、训练日志、原始数据和其他动作的回放都会保留。若当前任务关闭了新录制，删除后无法从网页重新生成这条回放。`);
  if (!confirmed) return;
  try {
    const values = { clip, checkpoint };
    await api(`/api/recordings?${query(values)}`, { method: 'DELETE' });
    state.generation++; state.data = null; state.playing = false;
    if (state.reference) loadPlayback(state.reference);
    setRecordControls();
    $('record-note').textContent = '已删除此动作的策略回放；模型和原始动作仍保留';
    toast(`已删除 ${clip} 的 ${checkpoint} 策略回放；动作和训练内容均保留`);
  } catch (error) { toast(error.message); }
}
function exportJoints() {
  if (!state.data) return;
  const data = state.data, names = data.joint_names;
  const header = ['time_s', ...names.map(n => `ref_${n}_rad`), ...names.map(n => `ref_${n}_rad_s`)];
  if (data.policy) header.push(...names.map(n => `policy_${n}_rad`), ...names.map(n => `policy_${n}_rad_s`), ...names.map(n => `error_${n}_rad`));
  const rows = [header.join(',')];
  for (let i = 0; i < data.frames; i++) {
    const row = [i / data.fps, ...data.reference.q[i], ...data.reference.qd[i]];
    if (data.policy) row.push(...data.policy.q[i], ...data.policy.qd[i], ...data.policy.q[i].map((q,j) => q-data.reference.q[i][j]));
    rows.push(row.join(','));
  }
  const url = URL.createObjectURL(new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8' }));
  const a = document.createElement('a'); a.href = url; a.download = `${data.id}_${data.kind}_joints.csv`; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000); toast('已导出全部 22 个关节的角度与角速度（rad / rad·s⁻¹）。');
}
function animate(clock) {
  requestAnimationFrame(animate);
  const elapsed = lastClock ? Math.min((clock - lastClock) / 1000, .12) : 0; lastClock = clock;
  if (document.hidden) return;
  if (state.tab === 'navigation') {
    advanceNavigation(elapsed);
    if ($('navigation-view').value === 'robot' && $('navigation-pose-message').hidden) navigation.robot?.render();
    return;
  }
  if (state.tab !== 'simulation') return;
  if (state.data) {
    if (state.playing) {
      carry += elapsed * state.data.fps * state.speed;
      const increment = Math.floor(carry); carry -= increment;
      if (increment) {
        state.frame += increment;
        if (state.frame >= state.data.frames) {
          state.frame = state.loop ? 0 : state.data.frames - 1;
          if (!state.loop) state.playing = false;
          sceneView.lastRoot = null;
          if ($('follow-root').checked) { sceneView.controls.target.set(0, 0, .46); sceneView.view('iso'); }
        }
      }
    }
    sceneView.pose(state.data, state.frame);
    if (clock - lastTelemetry > 90) { updateTelemetry(); lastTelemetry = clock; }
  }
  sceneView.render();
}
function setFrame(frame) {
  if (!state.data) return;
  state.frame = Math.min(state.data.frames - 1, Math.max(0, frame));
  state.playing = false; carry = 0; updateTelemetry();
}
function bind() {
  $('navigation-trial').addEventListener('change', event => selectNavigationTrial(Number(event.target.value)));
  $('navigation-view').addEventListener('change', showNavigationView);
  $('navigation-reset-camera').addEventListener('click', () => navigation.robot?.resetCamera());
  $('navigation-play').addEventListener('click', () => {
    if (navigation.playing) pauseNavigation();
    else startNavigation();
  });
  $('navigation-time').addEventListener('input', event => {
    navigation.cursor = event.target.valueAsNumber;
    pauseNavigation();
    renderNavigationFrame();
  });
  window.addEventListener('resize', renderNavigationFrame);
  $('framework-filter').addEventListener('click', async e => {
    const button = e.target.closest('[data-framework]');
    if (!button || button.disabled) return;
    state.frameworkFilter = button.dataset.framework;
    state.catalogFramework = state.frameworkFilter;
    state.catalogGroup = 'all'; state.catalogType = 'all';
    renderFrameworkControls(); renderCatalog();
    const visible = state.runs.filter(run => state.frameworkFilter === 'all' || run.training_framework === state.frameworkFilter);
    if (!visible.some(run => run.id === state.run) && visible.length) await changeRun(visible[0].id);
  });
  const changeScene = async () => {
    if (!$('ball-x').reportValidity() || !$('ball-y').reportValidity()) return;
    try {
      const options = { ball_x: Number($('ball-x').value), ball_y: Number($('ball-y').value), layout: $('obstacle-layout').value };
      state.field = await api('/api/football?' + new URLSearchParams({ scene_options: JSON.stringify(options) }));
      state.scene = $('scene-select').value; state.generation++; state.busy = false;
      sceneView.setScene?.(state.scene, state.field);
      $('field-options').hidden = state.scene !== 'football';
      if (state.reference) loadPlayback(state.reference);
      setRecordControls(); checkRecording(state.generation);
    } catch (error) {
      $('scene-select').value = state.scene;
      $('field-options').hidden = state.scene !== 'football';
      toast(`场景切换失败：${error.message}`);
    }
  };
  ['scene-select', 'obstacle-layout', 'ball-x', 'ball-y'].forEach(id => $(id).addEventListener('change', changeScene));
  $$('.tab').forEach(b => b.addEventListener('click', () => showTab(b.dataset.tab)));
  $('motion-search').addEventListener('input', renderLibrary);
  $('catalog-search').addEventListener('input', renderCatalog);
  $('motion-list').addEventListener('click', e => { const b = e.target.closest('[data-clip]'); if (b) selectMotion(b.dataset.clip); });
  $('catalog-body').addEventListener('click', async e => {
    const b = e.target.closest('[data-clip]'); if (!b) return;
    state.source = 'all'; state.group = 'all'; state.type = 'all'; $('motion-search').value = '';
    $$('#source-filter button').forEach(c => c.classList.toggle('active', c.dataset.source === 'all'));
    if (b.dataset.run !== state.run) await changeRun(b.dataset.run, b.dataset.clip); else await selectMotion(b.dataset.clip);
    showTab('simulation'); window.scrollTo({ top: 200, behavior: 'smooth' });
  });
  $('motion-group').addEventListener('change', e => { state.group = e.target.value; state.type = 'all'; renderLibrary(); });
  $('motion-type').addEventListener('change', e => { state.type = e.target.value; renderLibrary(); });
  $('catalog-group').addEventListener('change', e => { state.catalogGroup = e.target.value; state.catalogType = 'all'; renderCatalog(); });
  $('catalog-type').addEventListener('change', e => { state.catalogType = e.target.value; renderCatalog(); });
  $('catalog-status').addEventListener('change', e => { state.catalogStatus = e.target.value; renderCatalog(); });
  $('catalog-framework').addEventListener('change', e => { state.catalogFramework = e.target.value; state.catalogGroup = 'all'; state.catalogType = 'all'; renderCatalog(); });
  $('category-summary').addEventListener('click', e => { const b = e.target.closest('[data-group]'); if (b) { state.catalogGroup = b.dataset.group; state.catalogType = b.dataset.type || 'all'; renderCatalog(); } });
  $$('#catalog-scope button').forEach(b => b.addEventListener('click', () => { state.catalogScope = b.dataset.scope; $$('#catalog-scope button').forEach(c => c.classList.toggle('active', c === b)); renderCatalog(); }));
  $('catalog-clear').addEventListener('click', () => { state.catalogFramework = 'all'; $('catalog-framework').value = 'all'; state.catalogGroup = 'all'; state.catalogType = 'all'; state.catalogStatus = 'all'; $('catalog-status').value = 'all'; $('catalog-search').value = ''; renderCatalog(); });
  $$('#source-filter button').forEach(b => b.addEventListener('click', () => { state.source = b.dataset.source; $$('#source-filter button').forEach(c => c.classList.toggle('active', c === b)); renderLibrary(); }));
  $('joint-list').addEventListener('click', e => { const b = e.target.closest('[data-joint]'); if (b) selectJoint(Number(b.dataset.joint)); });
  $('angle-unit').addEventListener('change', e => { state.unit = e.target.value; $('q-label').textContent = `角度 ${unitLabel()}`; $('qd-label').textContent = `速度 ${unitLabel()}/s`; updateTelemetry(); updateJointChart(); });
  $$('#joint-metric button').forEach(b => b.addEventListener('click', () => { state.metric = b.dataset.metric; $$('#joint-metric button').forEach(c => c.classList.toggle('active', c === b)); updateJointChart(); }));
  $('play').addEventListener('click', () => { if (!state.data) return; if (state.frame === state.data.frames - 1) state.frame = 0; state.playing = !state.playing; updateTelemetry(); });
  $('prev-frame').addEventListener('click', () => setFrame(state.frame - 1));
  $('next-frame').addEventListener('click', () => setFrame(state.frame + 1));
  $('timeline').addEventListener('input', e => setFrame(Number(e.target.value)));
  $('speed').addEventListener('change', e => { state.speed = Number(e.target.value); });
  $('loop').addEventListener('click', () => { state.loop = !state.loop; $('loop').classList.toggle('active', state.loop); });
  $$('.view-buttons [data-view]').forEach(b => b.addEventListener('click', () => sceneView.view(b.dataset.view)));
  $('reset-camera').addEventListener('click', () => { if (state.data && sceneView.solid) { sceneView.reset(state.data); sceneView.pose(state.data, state.frame); const p = sceneView.solid.root.position; sceneView.controls.target.set(p.x, p.y, .46); sceneView.view('iso'); } });
  $('refresh').addEventListener('click', () => refresh(true));
  $('record-policy').addEventListener('click', startRecording);
  $('delete-replay').addEventListener('click', deleteSelectedReplay);
  $('reference-mode').addEventListener('click', () => loadPlayback(state.reference));
  $('checkpoint-select').addEventListener('change', () => { state.generation++; if (state.reference) loadPlayback(state.reference); checkRecording(state.generation); });
  $('run-select').addEventListener('change', e => changeRun(e.target.value));
  $$('#curve-axis button').forEach(b => b.addEventListener('click', () => { state.axis = b.dataset.axis; $$('#curve-axis button').forEach(c => c.classList.toggle('active', c === b)); renderTrainingCharts(); }));
  $('export-joints').addEventListener('click', exportJoints);
  window.addEventListener('resize', () => { jointChart?.resize(); armErrorCharts.forEach(c => c.resize()); charts.forEach(chart => chart.resize()); });
  document.addEventListener('keydown', e => {
    if (/INPUT|SELECT|TEXTAREA|BUTTON/.test(e.target.tagName)) return;
    if (e.key === ' ' && state.tab === 'simulation') { e.preventDefault(); $('play').click(); }
    if (e.key === '/') { e.preventDefault(); $('motion-search').focus(); }
    if (e.key === 'ArrowRight') setFrame(state.frame + 1);
    if (e.key === 'ArrowLeft') setFrame(state.frame - 1);
  });
}
async function init() {
  try {
    const [config, runs, description, field] = await Promise.all([api('/api/config'), api('/api/runs'), api('/api/model'), api('/api/football')]);
    state.field = field;
    const requested = new URLSearchParams(location.search);
    if (requested.get('compare') === '1') $('side-by-side').checked = true;
    if (['lab', 'football'].includes(requested.get('scene'))) state.scene = requested.get('scene');
    if (state.scene === 'football' && ['ball_x', 'ball_y', 'layout'].some(key => requested.has(key))) {
      const options = { ball_x: requested.has('ball_x') ? Number(requested.get('ball_x')) : field.ball_x,
                        ball_y: requested.has('ball_y') ? Number(requested.get('ball_y')) : field.ball_y,
                        layout: requested.get('layout') || field.layout };
      state.field = await api('/api/football?' + new URLSearchParams({scene_options: JSON.stringify(options)}));
    }
    $('ball-x').min = -state.field.length / 2;
    $('ball-x').max = state.field.length / 2;
    $('ball-y').min = -state.field.width / 2;
    $('ball-y').max = state.field.width / 2;
    $('ball-x').value = state.field.ball_x;
    $('ball-y').value = state.field.ball_y;
    $('obstacle-layout').value = state.field.layout;
    $('scene-select').value = state.scene;
    $('field-options').hidden = state.scene !== 'football';
    state.run = runs.some(run => run.id === requested.get('run')) ? requested.get('run') : config.default_run;
    runs.sort((a, b) => (b.started_unix || 0) - (a.started_unix || 0) || a.id.localeCompare(b.id));
    state.runs = runs; state.frameworks = config.frameworks;
    if (state.frameworks.some(framework => framework.id === requested.get('framework') && framework.run_count)) {
      state.frameworkFilter = state.catalogFramework = requested.get('framework');
      if (!runs.some(run => run.id === state.run && run.training_framework === state.frameworkFilter)) state.run = runs.find(run => run.training_framework === state.frameworkFilter).id;
    }
    renderFrameworkControls();
    syncNavigationAccess();
    try {
      sceneView = new SceneView(description);
    } catch (error) {
      // Keep telemetry and training analysis usable on browsers without WebGL 2.
      sceneView = { description, load: async () => {}, reset() {}, clear() {}, pose() {}, highlight() {}, resize() {}, render() {}, view() {} };
      $('scene-loading').innerHTML = '<span>此浏览器尚未启用 WebGL 2，请开启硬件加速以显示三维模型。<br>动作数据、关节遥测与训练分析可正常使用。</span>';
      $$('.view-buttons button').forEach(b => { b.disabled = true; });
    }
    renderJoints(description); bind();
    await Promise.all([sceneView.load(), refresh(true)]);
    if (state.status?.checkpoints.some(c => c.name === requested.get('checkpoint'))) $('checkpoint-select').value = requested.get('checkpoint');
    const first = state.motions.find(m => m.id === requested.get('clip')) || state.motions.find(m => /soccer-standard-002_left/.test(m.id)) || state.motions.find(m => /kick_ball2/.test(m.id)) || state.motions[0];
    if (first) await selectMotion(first.id);
    const recording = requested.get('recording');
    if (recording && /^[0-9a-f]{24}$/.test(recording)) {
      const saved = await api(`/api/recordings/${recording}?run=${encodeURIComponent(state.run)}`);
      if (first && saved.id !== first.id) throw new Error('保存的回放与所选动作不匹配');
      loadPlayback(saved, requested.get('autoplay') === '1');
      $('record-note').textContent = `${saved.checkpoint || '已保存检查点'} · 历史策略回放`;
    }
    if (['catalog','training'].includes(requested.get('tab'))) showTab(requested.get('tab'));
    if (requested.get('tab') === 'navigation' && navigationReports.has(state.run)) {
      await showTab('navigation');
      if (requested.has('trial') && requested.get('trial') !== $('navigation-trial').value) {
        await selectNavigationTrial(Number(requested.get('trial')));
      }
      if (requested.get('autoplay') === '1') startNavigation();
    }
    requestAnimationFrame(animate);
    setInterval(() => { if (!document.hidden) refresh(); }, config.refresh_seconds * 1000);
  } catch (error) {
    $('scene-loading').innerHTML = `<span>加载失败：${escapeHTML(error.message)}。请确认浏览器支持 WebGL 2，并刷新重试。</span>`;
    toast(error.message); console.error(error);
  }
}
export async function createLiveScene(description, field) {
  state.field = field;
  state.scene = 'football';
  const display = {...description, bodies: description.bodies.map(body => ({...body,
    visuals: body.visuals.map(visual => ({...visual, url: visual.url.replace('/assets/', '/assets/live_display/')}))}))};
  const view = new SceneView(display, {lightweight: true});
  await view.load();
  return view;
}
if (!location.pathname.endsWith('/live-kick.html')) init();
