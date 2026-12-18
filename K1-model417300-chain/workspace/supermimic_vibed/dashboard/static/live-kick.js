import * as THREE from 'three';
import {createLiveScene} from './app.js';
const $ = id => document.getElementById(id);
const keys = ['x','y','z','vx','vy','vz'];
const presets = {
  static:[1.7,-.17,.12,0,0,0], incoming:[2.4,-.17,.12,-.8,0,0],
  left:[2.4,.2,.12,-.8,-.2,0], right:[2.4,-.55,.12,-.8,.2,0],
  far:[3.1,-.17,.12,-1.2,0,0], air:[2.4,-.17,.4,-.8,0,.4]
};
let view, description, polling=false, sequence=-1, latest, startWhenReady=false, bootstrap=true;
let frames=[], bodyGroups=[], bodyIndices=[], lastRoot=null, lastTelemetry=0, lastResults='';
let renderCount=0, metricSince=performance.now(), fps=0, simHz=0, previousMetric=null, apiMs=0;
let lastQualityChange=0;
const v1=new THREE.Vector3(),v2=new THREE.Vector3(),q1=new THREE.Quaternion(),q2=new THREE.Quaternion();
window.liveKick={state:null,presets,performance:{}};
async function api(path,data) {
  const started=performance.now();
  const r=await fetch('/api/live-kick/'+path,data===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const body=await r.json();
  apiMs=performance.now()-started;
  if(!r.ok) throw new Error(body.error||body.message||'仿真连接失败');
  return body;
}
function values(){
  if(!keys.every(k=>$(k).reportValidity())) throw new Error('请检查球状态数值');
  return keys.map(k=>Number($(k).value));
}
async function control(action){
  try{
    const ball=['reset','ball'].includes(action)?values():null;
    await api('control',{action,...(ball?{ball}:{})});
  }catch(e){$('status').textContent=e.message;}
}
$('preset').onchange=()=>keys.forEach((k,i)=>$(k).value=presets[$('preset').value][i]);
$('automatic').onchange=()=>api('control',{action:'auto',enabled:$('automatic').checked}).catch(e=>$('status').textContent=e.message);
$('start').onclick=async()=>{
  $('start').disabled=true;
  try{const r=await api('start',{});$('status').textContent=r.message||'正在连接';polling=true;startWhenReady=true;}
  catch(e){$('status').textContent=e.message;$('start').disabled=false;}
};
for(const action of ['reset','ball','pause','resume']) $(action).onclick=()=>control(action);
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>view?.view(b.dataset.view));

function prepareBodies(){
  // PhysX already supplies every body's world transform. Render its meshes
  // directly instead of repeatedly solving and inverting the joint hierarchy.
  view.solid.bodies.forEach((body,i)=>{
    const group=new THREE.Group();
    for(const mesh of [...body.content.children].filter(child=>child.isMesh)) group.add(mesh);
    view.scene.add(group);bodyGroups.push(group);
    bodyIndices.push(latest.body_names.indexOf(description.bodies[i].name));
  });
  view.solid.root.visible=false;
}
function receive(data){
  if(data.sequence===sequence) return;
  if(!latest||data.trial!==latest.trial||data.step<latest.step){
    frames=[];
    if(data.automatic&&!['INPUT','SELECT'].includes(document.activeElement?.tagName)){
      if(presets[data.scenario_id]) $('preset').value=data.scenario_id;
      if(data.initial_ball) keys.forEach((k,i)=>$(k).value=data.initial_ball[i]);
    }
  }
  sequence=data.sequence;latest=data;window.liveKick.state=data;
  frames.push({data,received:performance.now()});
  if(frames.length>8) frames.shift();
}
function telemetry(now){
  if(!latest||now-lastTelemetry<250) return;
  lastTelemetry=now;
  const data=latest;
  $('status').textContent=data.message;
  $('automatic').checked=Boolean(data.automatic);
  $('current-scenario').textContent=`第 ${data.trial} 球 · ${data.scenario||'手动球状态'}`;
  $('clock').textContent=`${data.simulation_time.toFixed(2)} s / ${data.step}`;
  $('speed-live').textContent=`${Math.hypot(...data.ball_velocity).toFixed(2)} m/s`;
  $('contact').textContent=data.contact?'是':'否';
  $('goal').textContent=data.goal?'是':'尚未命中';
  $('ball-live').textContent=`球位置 [${data.ball_pose.slice(0,3).map(v=>v.toFixed(2)).join(', ')}] m · 峰值接触力 ${data.peak_foot_force.toFixed(1)} N · ${data.paused?'暂停':'运行中'}`;
  $('joint-live').textContent=description.joints.map((j,i)=>`${j.name}: ${(data.q[i]*180/Math.PI).toFixed(1)}°`).join('  ');
  if(now-metricSince>=1000){
    fps=renderCount*1000/(now-metricSince);renderCount=0;metricSince=now;
    if(fps<27&&fps>0&&now-lastQualityChange>2000&&view.renderer.getPixelRatio()>.56){
      view.renderer.setPixelRatio(Math.max(.55,view.renderer.getPixelRatio()-.15));
      view.resize();lastQualityChange=now;
    }
    if(previousMetric&&data.trial===previousMetric.trial&&!data.paused)
      simHz=(data.step-previousMetric.step)*1000/(now-previousMetric.time);
    previousMetric={trial:data.trial,step:data.step,time:now};
    window.liveKick.performance={fps,simHz,apiMs};
    $('performance').textContent=`画面 ${fps.toFixed(0)} FPS · ${data.paused?'已暂停':`仿真 ${(simHz/50).toFixed(2)}×`} · 连接 ${apiMs.toFixed(0)} ms`;
  }
  const history=data.results||[];
  const stamp=JSON.stringify(history);
  if(stamp!==lastResults){
    lastResults=stamp;$('results').replaceChildren();
    for(const r of [...history].reverse()){
      const row=$('results').insertRow();
      [r.trial,`${r.scenario} · ${r.initial_ball.map(v=>v.toFixed(2)).join(', ')}`,r.contact?'是':'否',r.goal?'是':'否']
        .forEach(text=>row.insertCell().textContent=text);
    }
  }
}
async function update(){
  if(!polling||document.hidden) return;
  try{
    const data=await api('state');
    if(data.phase!=='ready'){$('status').textContent=data.message;return;}
    if(!view){
      latest=data;description=await(await fetch('/api/model')).json();
      view=await createLiveScene(description,data.scene);window.liveKick.view=view;
      view.anchor.set(0,0,0);view.ghost.root.visible=false;
      view.controls.target.set(.8,0,.5);view.camera.position.set(4,-5,3);view.controls.update();
      prepareBodies();
      for(const id of ['reset','ball','pause','resume']) $(id).disabled=false;
    }
    receive(data);
    if(bootstrap){bootstrap=false;if(data.trial===0&&data.step===0&&data.paused) startWhenReady=true;}
    if(startWhenReady){
      startWhenReady=false;
      await api('control',{action:'auto',enabled:$('automatic').checked});
      await control('reset');
    }
  }catch(e){$('status').textContent=e.message;}
}
async function loop(){const started=performance.now();await update();setTimeout(loop,Math.max(5,33-(performance.now()-started)));}
function draw(now){
  if(view&&frames.length&&!document.hidden){
    const target=now-65;
    let a=frames[0],b=a;
    for(const frame of frames){if(frame.received<=target)a=frame;else{b=frame;break;}b=frame;}
    const blend=b.received>a.received?THREE.MathUtils.clamp((target-a.received)/(b.received-a.received),0,1):1;
    a=a.data;b=b.data;
    bodyGroups.forEach((group,i)=>{
      const index=bodyIndices[i];if(index<0)return;
      group.position.copy(v1.fromArray(a.body_p[index]).lerp(v2.fromArray(b.body_p[index]),blend));
      group.quaternion.copy(q1.fromArray(a.body_quat[index]).slerp(q2.fromArray(b.body_quat[index]),blend));
    });
    const ballP=v1.fromArray(a.ball_pose).lerp(v2.fromArray(b.ball_pose),blend);
    const ballQ=q1.fromArray(a.ball_pose,3).slerp(q2.fromArray(b.ball_pose,3),blend);
    view.field.setBallPose([...ballP.toArray(),...ballQ.toArray()]);
    const root=new THREE.Vector3().fromArray(a.root_p).lerp(v2.fromArray(b.root_p),blend);root.z=0;
    if($('follow-root').checked&&lastRoot){const delta=root.clone().sub(lastRoot);view.camera.position.add(delta);view.controls.target.add(delta);}
    lastRoot=root;
    view.render();renderCount++;telemetry(now);
  }
  requestAnimationFrame(draw);
}
loop();requestAnimationFrame(draw);
api('state').then(()=>{polling=true;$('start').disabled=true;}).catch(()=>{});
