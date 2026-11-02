import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';

const host=document.querySelector('#canvas');
const scene=new THREE.Scene();scene.background=new THREE.Color('#e8eef3');
const camera=new THREE.PerspectiveCamera(42,1,.002,100);
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));
host.append(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;
scene.add(new THREE.HemisphereLight(0xf1f7fc,0x536b78,2.5));
const sun=new THREE.DirectionalLight(0xffffff,3);sun.position.set(2,4,3);scene.add(sun);
const grid=new THREE.GridHelper(3,30,0x8099aa,0xc3d1db);grid.position.y=-.1;scene.add(grid);
let model,metadata={},selected;let started=performance.now();let frames=0;let sampleTime=started;
window.ARISE_METRICS={loaded:false,fps:0,frames:0,load_ms:null};
const titles={stack:'木块堆叠',bottles:'瓶子入桶',coin:'硬币入箱'};

function resize(){const w=host.clientWidth,h=host.clientHeight;renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix()}
new ResizeObserver(resize).observe(host);resize();
function frameObject(object){const box=new THREE.Box3().setFromObject(object);const center=box.getCenter(new THREE.Vector3());const size=box.getSize(new THREE.Vector3()).length();controls.target.copy(center);camera.position.copy(center).add(new THREE.Vector3(-1.1,.8,1.1).multiplyScalar(Math.max(size,.07)));controls.update()}
function showInfo(name){selected=model?.getObjectByName(name);const data=metadata.entities?.[name];document.querySelector('#selection').textContent=name||'场景信息';const details=document.querySelector('#details');details.replaceChildren();const values=data?{尺寸:data.dimensions_m.map(x=>(x*1000).toFixed(1)).join(' × ')+' mm',质量:data.mass_kg==null?'静态结构':(data.mass_kg*1000).toFixed(2)+' g',证据:data.evidence==='measured'?'直接测量':'估计 / 待验证',来源:data.source}:{版本:metadata.version||'—',坐标:metadata.world_frame||'—',视角:(metadata.sensors||[]).join(' / '),范围:'视觉初态预览'};for(const [key,value] of Object.entries(values)){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=key;dd.textContent=value;details.append(dt,dd)}}
async function load(item,button){const begin=performance.now();document.querySelector('#message').textContent='正在载入 '+(titles[item.name]||item.name);document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('active',b===button));try{const gltf=await new GLTFLoader().loadAsync(item.url);if(model){scene.remove(model);model.traverse(x=>{x.geometry?.dispose();if(x.material)x.material.dispose()})}model=gltf.scene;metadata=gltf.parser.json.asset.extras.arise;scene.add(model);frameObject(model);const select=document.querySelector('#objects');select.replaceChildren(new Option('选择物体',''));Object.keys(metadata.entities||{}).forEach(name=>select.add(new Option(name,name)));showInfo('');window.ARISE_METRICS.load_ms=performance.now()-begin;window.ARISE_METRICS.loaded=true;document.querySelector('#message').textContent=(titles[item.name]||item.name)+' · 初态几何与原生场景共用来源';}catch(error){document.querySelector('#message').textContent='载入失败：'+error.message;window.ARISE_METRICS.error=error.message}}
const items=await fetch('/api/scenes').then(r=>r.json());const nav=document.querySelector('#scenes');for(const item of items){const button=document.createElement('button');button.textContent=titles[item.name]||item.name;button.onclick=()=>load(item,button);nav.append(button)}if(items.length)await load(items[0],nav.firstChild);else document.querySelector('#message').textContent='还没有导出的场景，请先生成 GLB';
document.querySelector('#objects').onchange=e=>showInfo(e.target.value);
document.querySelector('#focus').onclick=()=>{if(selected)frameObject(selected)};
document.querySelector('#reset').onclick=()=>{if(model)frameObject(model)};
const pointer=new THREE.Vector2(),raycaster=new THREE.Raycaster();renderer.domElement.addEventListener('click',e=>{const r=renderer.domElement.getBoundingClientRect();pointer.set((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1);raycaster.setFromCamera(pointer,camera);const hit=raycaster.intersectObject(model,true)[0];if(hit&&metadata.entities?.[hit.object.name]){document.querySelector('#objects').value=hit.object.name;showInfo(hit.object.name)}});
function animate(now){controls.update();renderer.render(scene,camera);frames++;window.ARISE_METRICS.frames++;if(now-sampleTime>=1000){window.ARISE_METRICS.fps=frames*1000/(now-sampleTime);document.querySelector('#performance').textContent=window.ARISE_METRICS.fps.toFixed(1)+' 帧/秒';frames=0;sampleTime=now}requestAnimationFrame(animate)}requestAnimationFrame(animate);
