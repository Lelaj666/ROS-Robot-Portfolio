import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const escape = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const format = (value, digits = 2) => Number.isFinite(value) ? value.toLocaleString('en-US', {maximumFractionDigits:digits, minimumFractionDigits:digits}) : '—';
const state = { inventory:null, dataset:'all', selected:null, data:null, description:null, frame:0, playing:false, speed:1, joint:3, unit:'deg', generation:0 };
window.datasetInspector = state;
let viewer, angleChart, velocityChart, miniCharts = [], lastClock = 0, carry = 0, lastTelemetry = 0, toastTimer;
const modelCache = new Map();
const scale = () => state.unit === 'deg' ? 180 / Math.PI : 1;
const unit = () => state.unit === 'deg' ? '°' : 'rad';
const normalize = name => name.toLowerCase().replace(/^aa?(?=head|left|right)/, '').replace(/_joint$/, '').replaceAll('_','').replace('elbowpitch','elbow');
function label(name) {
  return name.replace(/^AA(?=Head)/,'').replace(/^A(?=Left|Right)/,'').replace(/_joint$/, '')
    .replace(/left|Left/g,'左').replace(/right|Right/g,'右').replace(/Head|head/g,'头')
    .replace(/Shoulder|shoulder/g,'肩').replace(/Elbow|elbow/g,'肘').replace(/Wrist|wrist/g,'腕')
    .replace(/Hip|hip/g,'髋').replace(/Knee|knee/g,'膝').replace(/Ankle|ankle/g,'踝')
    .replace(/Waist|waist/g,'腰').replace(/Pitch|pitch/g,'俯仰').replace(/Roll|roll/g,'侧摆').replace(/Yaw|yaw/g,'偏航').replaceAll('_',' · ');
}
async function api(path) {
  const response = await fetch(path);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `读取失败 (${response.status})`);
  return result;
}
function toast(message) {
  $('dataset-toast').textContent = message; $('dataset-toast').classList.add('visible');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => $('dataset-toast').classList.remove('visible'), 6000);
}

class RobotView {
  constructor() {
    this.element = $('dataset-viewport');
    this.scene = new THREE.Scene(); this.scene.background = new THREE.Color('#18242b');
    this.camera = new THREE.PerspectiveCamera(36, 1, .01, 100); this.camera.up.set(0,0,1);
    this.renderer = new THREE.WebGLRenderer({antialias:true, powerPreference:'low-power'});
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.6));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping; this.renderer.toneMappingExposure = 1.3;
    this.renderer.shadowMap.enabled = true;
    this.element.appendChild(this.renderer.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement); this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * .49; this.controls.minDistance = .5; this.controls.maxDistance = 12;
    this.scene.add(new THREE.HemisphereLight('#e8f5ff','#3c4d40',2.5));
    const key = new THREE.DirectionalLight('#fff1de',3); key.position.set(2,-3,5); key.castShadow = true;
    key.shadow.mapSize.set(1024,1024); this.scene.add(key);
    const rim = new THREE.DirectionalLight('#a2b8ed',1.7); rim.position.set(-2,3,3); this.scene.add(rim);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(100,100),new THREE.MeshStandardMaterial({color:'#263a34',roughness:1}));
    floor.receiveShadow = true; floor.position.z = -.006; this.scene.add(floor);
    const grid = new THREE.GridHelper(50,100,'#506b65','#324a45'); grid.rotation.x = Math.PI / 2; grid.position.z = -.004;
    grid.material.transparent = true; grid.material.opacity = .35; this.scene.add(grid);
    this.anchor = new THREE.Vector3(); this.previousRoot = null;
    this.raycaster = new THREE.Raycaster(); let down;
    this.renderer.domElement.addEventListener('pointerdown', e => {down=[e.clientX,e.clientY];});
    this.renderer.domElement.addEventListener('pointerup', e => {
      if (!down || Math.hypot(e.clientX-down[0],e.clientY-down[1])>5 || !this.solid) return;
      const rect = this.renderer.domElement.getBoundingClientRect();
      this.raycaster.setFromCamera(new THREE.Vector2((e.clientX-rect.left)/rect.width*2-1,-(e.clientY-rect.top)/rect.height*2+1),this.camera);
      const hit = this.raycaster.intersectObjects(this.solid.meshes).find(hit => hit.object.userData.joint != null);
      if (hit) chooseJoint(hit.object.userData.joint);
    });
    new ResizeObserver(() => this.resize()).observe(this.element); this.resize();
  }
  resize() {
    const w=this.element.clientWidth,h=this.element.clientHeight;
    this.camera.aspect=w/h; this.camera.updateProjectionMatrix(); this.renderer.setSize(w,h);
  }
  async load(description, generation) {
    if (!modelCache.has(description.robot)) {
      const meshes=[...new Set(description.bodies.flatMap(body => body.visuals.map(visual => visual.mesh)))];
      modelCache.set(description.robot, Promise.all(meshes.map(async id => {
        const mesh=await api(`/api/datasets/mesh/${description.robot}/${id}`);
        const geometry=new THREE.BufferGeometry(); geometry.setAttribute('position',new THREE.Float32BufferAttribute(mesh.vertices,3));
        geometry.setIndex(mesh.faces); geometry.computeVertexNormals(); return [id,geometry];
      })).then(entries => new Map(entries)));
    }
    const geometries=await modelCache.get(description.robot);
    if (generation!==state.generation) return false;
    for (const robot of [this.solid,this.ghost]) if (robot) {
      this.scene.remove(robot.root); robot.meshes.forEach(mesh => mesh.material.dispose());
    }
    this.description=description;
    this.solid=this.build(geometries,false); this.ghost=this.build(geometries,true);
    this.scene.add(this.solid.root,this.ghost.root); this.previousRoot=null;
    return true;
  }
  build(geometries, ghost) {
    const root=new THREE.Group(),bodies=[],joints=[],meshes=[];
    this.description.bodies.forEach(body => {
      const base=new THREE.Group();
      if (body.parent>=0) {base.position.fromArray(body.pos);base.quaternion.fromArray(body.quat);bodies[body.parent].content.add(base);} else root.add(base);
      let content=base, nearest=body.parent>=0?bodies[body.parent].nearest:null;
      if (body.joint) {
        const pivot=new THREE.Group(),turn=new THREE.Group(),offset=new THREE.Group();
        pivot.position.fromArray(body.joint.pos);offset.position.fromArray(body.joint.pos).negate();
        base.add(pivot);pivot.add(turn);turn.add(offset);content=offset;
        joints[body.joint.index]={node:turn,axis:new THREE.Vector3(...body.joint.axis)};nearest=body.joint.index;
      }
      body.visuals.forEach(visual => {
        const accent=/Arm_1|Hip_Roll|shoulder_pitch|Ankle_Cross/.test(body.name);
        const material=new THREE.MeshStandardMaterial({color:ghost?'#b49be8':accent?'#78ad99':'#c9d7d9',metalness:.3,roughness:.45,transparent:ghost,opacity:ghost ? .24 : 1,depthWrite:!ghost,polygonOffset:ghost,polygonOffsetFactor:-2,polygonOffsetUnits:-2});
        const mesh=new THREE.Mesh(geometries.get(visual.mesh),material);
        mesh.position.fromArray(visual.pos);mesh.quaternion.fromArray(visual.quat);mesh.castShadow=!ghost;mesh.receiveShadow=!ghost;
        mesh.userData.joint=nearest;content.add(mesh);meshes.push(mesh);
      });
      bodies.push({base,content,nearest});
    });
    return {root,bodies,joints,meshes};
  }
  poseRobot(robot, data, q, frame, comparison=false) {
    const p=(comparison?data.before_root_p:data.root_p)[frame];robot.root.position.set(p[0]-this.anchor.x,p[1]-this.anchor.y,p[2]);robot.root.quaternion.fromArray((comparison?data.before_root_quat:data.root_quat)[frame]);
    q[frame].forEach((value,i) => {const joint=robot.joints[i];joint.node.quaternion.setFromAxisAngle(joint.axis,value);});
    robot.root.updateMatrixWorld(true);
  }
  pose(data,frame) {
    if (!this.solid) return;
    this.poseRobot(this.solid,data,data.q,frame);
    this.ghost.root.visible=['corrected','smoothed','swing'].includes(data.version) && $('compare-before').checked;
    if (this.ghost.root.visible) {
      this.poseRobot(this.ghost,data,data.before_q,frame,true);
      // Identical standing/end poses need no duplicate surface in the overlay.
      this.ghost.meshes.forEach((mesh,index) => {
        const current=this.solid.meshes[index].matrixWorld.elements;
        mesh.visible=mesh.matrixWorld.elements.some((value,i) => Math.abs(value-current[i])>1e-4);
      });
    }
    $('before-legend').hidden=!this.ghost.root.visible;
    const p=this.solid.root.position.clone();
    if (this.previousRoot && $('dataset-follow').checked) {const delta=p.clone().sub(this.previousRoot);delta.z=0;this.camera.position.add(delta);this.controls.target.add(delta);}
    this.previousRoot=p;
  }
  reset(data) {
    this.anchor.fromArray(data.root_p[0]);this.anchor.z=0;this.previousRoot=null;this.pose(data,state.frame);
    const box=new THREE.Box3().setFromObject(this.solid.root),center=new THREE.Vector3(),size=new THREE.Vector3();
    box.getCenter(center);box.getSize(size);this.controls.target.copy(center);this.distance=Math.max(size.x,size.y,size.z,.6)*1.65;this.view('iso');
  }
  view(preset) {
    const distance=this.distance||2;
    const offsets={iso:[.8,-1,.5],front:[1.3,0,.22],side:[0,-1.3,.22]};
    this.camera.position.copy(this.controls.target).add(new THREE.Vector3(...offsets[preset]).multiplyScalar(distance));this.controls.update();
    all('[data-view]').forEach(button => button.classList.toggle('active',button.dataset.view===preset));
  }
  highlight(index) {if(this.solid)this.solid.meshes.forEach(mesh => {mesh.material.emissive.set(mesh.userData.joint===index?'#286c4b':'#000000');mesh.material.emissiveIntensity=.6;});}
  render() {this.controls.update();this.renderer.render(this.scene,this.camera);}
}

function renderLibrary() {
  const search=$('dataset-search').value.trim().toLowerCase();
  const clips=state.inventory.motions.filter(item => (state.dataset==='all'||item.dataset_id===state.dataset) && `${item.name} ${item.id} ${item.source_file} ${item.category}`.toLowerCase().includes(search));
  $('filtered-count').textContent=clips.length;
  $('dataset-motions').innerHTML=clips.map(item => `<button class="dataset-motion${state.selected===item.id?' active':''}" role="option" aria-selected="${state.selected===item.id}" data-motion="${escape(item.id)}" title="${escape(item.source_file)}"><b>${escape(item.name)}</b><small>${escape(item.dataset_label)}</small><span><span>${format((item.frames-1)/item.fps,2)} s · ${item.frames} 帧</span><span class="corrected-mark">${item.arm_swing?item.arm_swing.support_motion_preserved?'保留起身支撑':'自然摆臂':item.smoothing?'已平滑':item.correction.corrected_frames?'站立垂臂已修正':'保留活动轨迹'}</span></span></button>`).join('') || '<div class="empty">没有匹配的动作</div>';
}
function renderJoints() {
  const groups=[...new Set(state.description.joints.map(joint => joint.group))];
  $('dataset-joints').innerHTML=groups.map(group => `<div class="inspect-joint-group">${escape(group)}</div>`+state.description.joints.filter(joint => joint.group===group).map(joint => `<button class="inspect-joint-row${joint.index===state.joint?' active':''}" data-joint="${joint.index}" title="${escape(joint.name)}"><span>${escape(label(joint.name))}</span><span id="inspect-q-${joint.index}">—</span><span id="inspect-qd-${joint.index}">—</span></button>`).join('')).join('');
  const previous=$('all-curves-group').value;
  $('all-curves-group').innerHTML='<option value="all">全部关节</option>'+groups.map(group => `<option>${escape(group)}</option>`).join('');
  $('all-curves-group').value=groups.includes(previous)?previous:'all';
  $('all-curves-count').textContent=`${state.data.dof} DOF`;
}
async function loadMotion(identifier) {
  const generation=++state.generation;state.playing=false;state.selected=identifier;carry=0;
  const previous=state.data?.joint_names[state.joint];
  $('dataset-loading').hidden=false;$('dataset-loading').innerHTML='<span class="spinner"></span><span>正在加载机器人与数据</span>';
  renderLibrary();
  try {
    const data=await api(`/api/datasets/motion/${encodeURIComponent(identifier)}?version=${$('data-version').value}`);
    const description=await api(`/api/datasets/model/${data.robot}`);
    if (generation!==state.generation) return;
    if (!viewer) viewer=new RobotView();
    if (!await viewer.load(description,generation)) return;
    state.data=data;state.description=description;state.frame=0;
    const match=previous?data.joint_names.findIndex(name => normalize(name)===normalize(previous)):-1;
    state.joint=match>=0?match:Math.min(state.joint,data.dof-1);
    const item=state.inventory.motions.find(item => item.id===identifier);
    $('data-title').textContent=item.name;$('data-source').textContent=item.source_file;
    $('data-provenance').textContent=`${item.dataset_label} · ${data.version_label}${item.augmentation==='sagittal_mirror'?' · 包含镜像增强':''}`;
    $('version-badge').textContent=data.version==='source'?'原始来源':data.version==='before'?'修正前':data.version==='swing'?'自然摆臂':data.version==='smoothed'?'全动作平滑':'垂臂修正版';
    $('current-legend').textContent=data.version_label;
    $('viewer-mode').textContent=`${data.robot_label} · ${data.dof} DOF`;
    $('dof-total').textContent=`${data.dof} DOF`;$('robot-name').textContent=data.robot_label;
    $('data-duration').textContent=`${format(data.duration)} s`;$('data-frequency').textContent=`${data.fps} Hz · ${data.frames} 帧`;
    $('dataset-timeline').max=data.frames-1;$('dataset-timeline').value=0;
    $('compare-before').disabled=!['corrected','smoothed','swing'].includes(data.version);
    $('comparison-label').textContent=data.version==='swing'?'叠加摆臂调整前':data.version==='smoothed'?'叠加平滑前':'叠加修正前';
    $('before-legend').lastChild.textContent=data.comparison_label||'修正前 K1';
    const reduction=data.smoothing?100*(1-data.smoothing.joint_roughness_after.jerk_rms/Math.max(data.smoothing.joint_roughness_before.jerk_rms,1e-30)):0;
    $('correction-note').textContent=data.arm_swing?data.arm_swing.support_motion_preserved?'起身动作保留原有手臂支撑 · 全身平滑轨迹保留':'摆臂参考随步态、躯干运动和来源轨迹变化 · 根部及腿部保持平滑版':data.smoothing?`全动作已平滑 · 关节加加速度 RMS 降低 ${format(reduction,1)}% · 时长与起止姿态保留`:data.version==='source'?'原始来源时间轴':data.correction.corrected_frames?`已修正 ${data.correction.corrected_frames} 帧站立垂臂 · 活动帧保留原轨迹`:'未检测到持续静止站立 · 保留原动作';
    const exportVersion=['swing','smoothed','corrected'].includes(data.version)?data.version:state.inventory.motions.some(item=>item.arm_swing)?'swing':'smoothed';
    $('download-corrected-npz').href=`/api/datasets/download/${encodeURIComponent(identifier)}?format=npz&version=${exportVersion}`;
    $('download-corrected-npz').textContent=exportVersion==='swing'?'↓ K1 自然摆臂 NPZ':exportVersion==='smoothed'?'↓ K1 平滑版 NPZ':'↓ K1 垂臂版 NPZ';
    renderJoints();viewer.reset(data);chooseJoint(state.joint);updateTelemetry();renderAllCharts();
    $('dataset-loading').hidden=true;
    const url=new URL(location.href);url.searchParams.set('clip',identifier);url.searchParams.set('version',data.version);history.replaceState(null,'',url);
  } catch(error) {if(generation===state.generation){$('dataset-loading').innerHTML=`<span>${escape(error.message)}</span>`;toast(error.message);console.error(error);}}
}
function chooseJoint(index) {
  state.joint=index;all('.inspect-joint-row').forEach(row => row.classList.toggle('active',Number(row.dataset.joint)===index));
  viewer.highlight(index);updateCharts();
}
function chartOption(index,metric,compact=false) {
  const data=state.data,multiplier=scale(),joint=state.description.joints[index];
  const values=key => data[key].map((row,i) => [i/data.fps,row[index]*multiplier]);
  const series=[{name:data.version==='swing'?'自然摆臂':data.version==='smoothed'?'平滑后':data.version==='corrected'?'垂臂修正后':data.version==='before'?'修正前':'原始机器人',type:'line',symbol:'none',lineStyle:{width:1.7,color:'#80e4bd'},itemStyle:{color:'#80e4bd'},data:values(metric)}];
  if(['corrected','smoothed','swing'].includes(data.version)&&$('compare-before').checked)series.push({name:data.comparison_label,type:'line',symbol:'none',lineStyle:{width:1.3,color:'#b4a0ed'},itemStyle:{color:'#b4a0ed'},data:values(metric==='q'?'before_q':'before_qd')});
  if(!compact)series[0].markLine={symbol:'none',silent:true,label:{show:false},lineStyle:{color:'#a5bcb0',type:'dashed',width:1},data:[{xAxis:state.frame/data.fps}]};
  if(data.standing_weight && !compact) {
    const ranges=[];let start=null;
    data.standing_weight.forEach((weight,i)=>{if(weight>0&&start===null)start=i;if(start!==null&&(weight===0||i===data.frames-1)){ranges.push([{xAxis:start/data.fps},{xAxis:(weight===0?i-1:i)/data.fps}]);start=null;}});
    series[0].markArea={silent:true,itemStyle:{color:'#80e4bd09'},data:ranges};
  }
  return {animation:false,backgroundColor:'transparent',grid:{left:compact?44:56,right:20,top:compact?22:35,bottom:compact?30:50},tooltip:{trigger:'axis',backgroundColor:'#20302a',borderColor:'#54765e',textStyle:{color:'#dcece4',fontSize:11},valueFormatter:value=>format(value,3)},legend:compact?{show:false}:{top:2,right:15,textStyle:{color:'#a8bec3',fontSize:10}},xAxis:{type:'value',name:'s',axisLabel:{fontSize:9,color:'#8fa3ae'},splitLine:{show:false}},yAxis:{type:'value',scale:true,name:metric==='q'?unit():`${unit()}/s`,axisLabel:{fontSize:9,color:'#8fa3ae'},splitLine:{lineStyle:{color:'#2b3b43',type:'dashed'}}},dataZoom:compact?[]:[{type:'inside',filterMode:'none'},{type:'slider',height:10,bottom:12,borderColor:'transparent',textStyle:{fontSize:8,color:'#8fa3ae'}}],series};
}
function updateCharts() {
  if(!state.data)return;
  const joint=state.description.joints[state.joint];
  $('inspect-joint-name').textContent=label(joint.name);
  $('inspect-joint-range').textContent=`关节范围 ${joint.limits.map(value=>format(value*scale(),1)).join(' ~ ')} ${unit()}`;
  $('inspect-curve-note').textContent=`${joint.name} · ${state.data.version_label} · 角速度按当前时间轴数值微分${state.data.standing_weight?' · 浅绿区为站立修正区间':''}`;
  angleChart ||= echarts.init($('dataset-angle-chart'));velocityChart ||= echarts.init($('dataset-velocity-chart'));
  angleChart.setOption(chartOption(state.joint,'q'),true);velocityChart.setOption(chartOption(state.joint,'qd'),true);
  angleChart.resize();velocityChart.resize();
}
function renderAllCharts() {
  miniCharts.forEach(chart=>chart.dispose());miniCharts=[];$('all-curves-grid').innerHTML='';
  if(!$('all-joint-curves').open||!state.data)return;
  const group=$('all-curves-group').value,metric=$('all-curves-metric').value;
  state.description.joints.filter(joint=>group==='all'||joint.group===group).forEach(joint=>{
    const card=document.createElement('article');card.className='mini-curve';
    const heading=document.createElement('h3');heading.textContent=label(joint.name);card.appendChild(heading);
    const element=document.createElement('div');card.appendChild(element);$('all-curves-grid').appendChild(card);
    const chart=echarts.init(element);chart.setOption(chartOption(joint.index,metric,true));miniCharts.push(chart);
    card.addEventListener('click',()=>chooseJoint(joint.index));
  });
}
function updateTelemetry() {
  if(!state.data)return;
  const data=state.data,frame=state.frame,multiplier=scale();
  data.q[frame].forEach((value,index)=>{$(`inspect-q-${index}`).textContent=format(value*multiplier,1);$(`inspect-qd-${index}`).textContent=format(data.qd[frame][index]*multiplier,1);});
  $('inspect-q-unit').textContent=`角度 ${unit()}`;$('inspect-qd-unit').textContent=`速度 ${unit()}/s`;
  $('dataset-time').textContent=`${format(frame/data.fps)} / ${format(data.duration)} s`;
  $('dataset-frame').textContent=`FRAME ${frame} / ${data.frames-1}`;$('dataset-timeline').value=frame;
  $('dataset-play').textContent=state.playing?'Ⅱ':'▶';
  $('dataset-root-height').textContent=`${format(data.root_p[frame][2],3)} m`;
  $('frame-correction').textContent=data.arm_swing?.support_motion_preserved?'起身 · 保留手臂支撑':data.standing_weight?data.standing_weight[frame]>.999?'静止 · 自然垂臂':data.standing_weight[frame]>0?'站立 · 平滑过渡':data.arm_swing?'活动 · 自然摆臂':data.smoothing?'活动 · 已平滑':'活动 · 原轨迹':'原始机器人数据';
  if(angleChart){angleChart.setOption({series:[{markLine:{data:[{xAxis:frame/data.fps}]}}]});velocityChart.setOption({series:[{markLine:{data:[{xAxis:frame/data.fps}]}}]});}
}
function setFrame(frame) {if(!state.data)return;state.frame=Math.max(0,Math.min(state.data.frames-1,frame));state.playing=false;carry=0;viewer.pose(state.data,state.frame);updateTelemetry();}
function animate(clock) {
  requestAnimationFrame(animate);const elapsed=lastClock?Math.min((clock-lastClock)/1000,.12):0;lastClock=clock;
  if(state.data&&viewer&&!document.hidden){
    if(state.playing){carry+=elapsed*state.data.fps*state.speed;const frames=Math.floor(carry);carry-=frames;state.frame=(state.frame+frames)%state.data.frames;}
    viewer.pose(state.data,state.frame);if(clock-lastTelemetry>100){updateTelemetry();lastTelemetry=clock;}
  }
  viewer?.render();
}
function exportCSV() {
  if(!state.data)return;const data=state.data;
  const rows=[['time_s',...data.joint_names.map(name=>`${name}_rad`),...data.joint_names.map(name=>`${name}_rad_s`)].join(',')];
  data.q.forEach((q,i)=>rows.push([i/data.fps,...q,...data.qd[i]].join(',')));
  const url=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');a.href=url;a.download=`${data.id}_${data.version}_joints.csv`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
async function init() {
  try {
    state.inventory=await api('/api/datasets');
    $('dataset-total').textContent=state.inventory.datasets.length;$('motion-total').textContent=state.inventory.motions.length;
    $('correction-total').textContent=state.inventory.motions.some(item=>item.arm_swing)?`${state.inventory.motions.filter(item=>item.arm_swing?.changed_frames>0).length} 条自然摆臂 · 起身保留支撑`:`${state.inventory.motions.filter(item=>item.smoothing).length} 条已平滑 · ${state.inventory.motions.filter(item=>item.correction.corrected_frames>0).length} 条含垂臂修正`;
    const dofs={g1:29,t1:23,k1:22};
    $('dataset-select').innerHTML='<option value="all">全部数据集</option>'+state.inventory.datasets.map(dataset=>`<option value="${escape(dataset.id)}">${escape(dataset.label)} · ${dataset.motion_count} 段 · ${dofs[dataset.source_robot]} DOF → K1</option>`).join('');
    const requested=new URLSearchParams(location.search);
    if(['source','before','corrected','smoothed','swing'].includes(requested.get('version')))$('data-version').value=requested.get('version');
    if(!state.inventory.motions.some(item=>item.arm_swing)&&$('data-version').value==='swing')$('data-version').value='smoothed';
    if(!state.inventory.motions.some(item=>item.smoothing)&&$('data-version').value==='smoothed')$('data-version').value='corrected';
    if(state.inventory.datasets.some(dataset=>dataset.id===requested.get('dataset'))){state.dataset=requested.get('dataset');$('dataset-select').value=state.dataset;}
    $('dataset-select').addEventListener('change',()=>{state.dataset=$('dataset-select').value;renderLibrary();const first=state.inventory.motions.find(item=>state.dataset==='all'||item.dataset_id===state.dataset);if(first)loadMotion(first.id);});
    $('dataset-search').addEventListener('input',renderLibrary);
    $('dataset-motions').addEventListener('click',e=>{const button=e.target.closest('[data-motion]');if(button)loadMotion(button.dataset.motion);});
    $('data-version').addEventListener('change',()=>state.selected&&loadMotion(state.selected));
    $('dataset-joints').addEventListener('click',e=>{const button=e.target.closest('[data-joint]');if(button)chooseJoint(Number(button.dataset.joint));});
    $('dataset-unit').addEventListener('change',()=>{state.unit=$('dataset-unit').value;updateTelemetry();updateCharts();renderAllCharts();});
    $('compare-before').addEventListener('change',()=>{updateCharts();renderAllCharts();});
    $('dataset-play').addEventListener('click',()=>{if(state.data){state.playing=!state.playing;updateTelemetry();}});
    $('dataset-prev').addEventListener('click',()=>setFrame(state.frame-1));$('dataset-next').addEventListener('click',()=>setFrame(state.frame+1));
    $('dataset-timeline').addEventListener('input',e=>setFrame(Number(e.target.value)));
    $('dataset-speed').addEventListener('change',()=>{state.speed=Number($('dataset-speed').value);});
    $('reset-dataset-camera').addEventListener('click',()=>state.data&&viewer.reset(state.data));
    all('[data-view]').forEach(button=>button.addEventListener('click',()=>viewer?.view(button.dataset.view)));
    $('all-joint-curves').addEventListener('toggle',renderAllCharts);$('all-curves-metric').addEventListener('change',renderAllCharts);$('all-curves-group').addEventListener('change',renderAllCharts);
    $('export-dataset-joints').addEventListener('click',exportCSV);
    window.addEventListener('resize',()=>{angleChart?.resize();velocityChart?.resize();miniCharts.forEach(chart=>chart.resize());});
    document.addEventListener('keydown',e=>{if(/INPUT|SELECT|TEXTAREA|BUTTON/.test(e.target.tagName))return;if(e.key===' '){e.preventDefault();$('dataset-play').click();}if(e.key==='ArrowLeft')setFrame(state.frame-1);if(e.key==='ArrowRight')setFrame(state.frame+1);});
    renderLibrary();requestAnimationFrame(animate);
    const selected=state.inventory.motions.find(item=>item.id===requested.get('clip'))||state.inventory.motions.find(item=>(state.dataset==='all'||item.dataset_id===state.dataset)&&item.correction.corrected_frames>0)||state.inventory.motions[0];
    await loadMotion(selected.id);
  } catch(error){$('dataset-loading').innerHTML=`<span>${escape(error.message)}</span>`;toast(error.message);console.error(error);}
}
init();
