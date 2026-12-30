import * as THREE from 'three';
import { OrbitControls } from './vendor/three/OrbitControls.js';

const INPUT = new THREE.Color('#71909f');
const ACCENTS = {a:'#60e4bd', b:'#ffc568'};
const DECISIONS = {e:new THREE.Color('#73e3ff'), b:new THREE.Color('#ff879e'),
  r:new THREE.Color('#546872'), s:INPUT};

export class SamplingScenes {
  constructor(canvases) {
    this.views = [];
    this.syncing = false;
    this.autoRotate = false;
    for (const [side, canvas] of Object.entries(canvases)) {
      const renderer = new THREE.WebGLRenderer({canvas, antialias:true, alpha:true, preserveDrawingBuffer:true});
      renderer.setPixelRatio(Math.min(devicePixelRatio,2));
      renderer.setClearColor(0x000000,0);
      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(40,1,.01,100);
      camera.up.set(0,0,1);
      camera.position.set(3.1,-3.5,2.6);
      const controls = new OrbitControls(camera,canvas);
      controls.minDistance=1.7; controls.maxDistance=12;
      controls.autoRotateSpeed=.65;
      controls.listenToKeyEvents(canvas);
      const cloud = new THREE.Points(new THREE.BufferGeometry(),this.pointMaterial({size:.044,vertexColors:true,transparent:true,opacity:.8}));
      const selected = new THREE.Points(new THREE.BufferGeometry(),this.pointMaterial({size:.175,color:ACCENTS[side]}));
      const path = new THREE.Line(new THREE.BufferGeometry(),new THREE.LineBasicMaterial({color:ACCENTS[side],transparent:true,opacity:.4}));
      const current = new THREE.Mesh(new THREE.RingGeometry(.071,.086,40),new THREE.MeshBasicMaterial({color:0xffffff,depthTest:false}));
      current.renderOrder=5;
      const regions = new THREE.Group();
      const unit = new THREE.BoxGeometry();
      const edges = new THREE.EdgesGeometry(unit);
      const lines = new THREE.LineBasicMaterial({color:'#70cfff',transparent:true,opacity:.55,depthWrite:false});
      const fill = new THREE.MeshBasicMaterial({color:'#47bcff',transparent:true,opacity:.048,depthWrite:false});
      const regionBox = () => {
        const box = new THREE.Mesh(unit,fill);
        box.add(new THREE.LineSegments(edges,lines));
        regions.add(box);
        return box;
      };
      current.visible=false;
      const bounds = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(2,2,2)),new THREE.LineBasicMaterial({color:'#34484e',transparent:true,opacity:.45}));
      const grid = new THREE.GridHelper(2.6,10,0x3b5156,0x213236);
      grid.rotation.x=Math.PI/2;grid.position.z=-1.03;
      const axes = new THREE.AxesHelper(.35);axes.position.set(-1.15,-1.15,-1.02);
      scene.add(grid,bounds,axes,cloud,path,selected,current,regions);
      const view={side,canvas,renderer,scene,camera,controls,cloud,selected,path,current,regions,regionBox};
      this.views.push(view);
      canvas.dataset.engine='three-webgl';
      controls.addEventListener('start',()=>{this.active=view;});
      controls.addEventListener('change',()=>this.sync(view));
      canvas.addEventListener('webglcontextlost',event=>{
        event.preventDefault();document.dispatchEvent(new CustomEvent('scene-error',{detail:'WebGL context lost. Reload the page to restore the 3D scene.'}));
      });
      new ResizeObserver(()=>this.resize(view)).observe(canvas.parentElement);
      this.resize(view);
    }
    this.active=this.views[0];
    this.lastTime=performance.now();
    this.frame=requestAnimationFrame(time=>this.animate(time));
  }

  pointMaterial(options) {
    const material=new THREE.PointsMaterial(options);
    material.onBeforeCompile=shader=>{
      if (options.vertexColors) {
        shader.vertexShader='attribute float weight;\n'+shader.vertexShader.replace('gl_PointSize = size;', 'gl_PointSize = size * weight;');
      }
      shader.fragmentShader=shader.fragmentShader.replace('#include <clipping_planes_fragment>',
        '#include <clipping_planes_fragment>\nif (distance(gl_PointCoord,vec2(0.5)) > 0.5) discard;');
    };
    return material;
  }

  resize(view) {
    const {width,height}=view.canvas.getBoundingClientRect();
    if(!width||!height)return;
    view.renderer.setSize(width,height,false);
    view.camera.aspect=width/height;view.camera.updateProjectionMatrix();
    this.paint(view);
  }

  paint(view) {
    view.current.quaternion.copy(view.camera.quaternion);
    view.renderer.render(view.scene,view.camera);
    view.canvas.dataset.camera=JSON.stringify([...view.camera.position.toArray(),...view.controls.target.toArray()].map(x=>Number(x.toFixed(5))));
  }

  sync(source) {
    if(this.syncing)return;
    this.syncing=true;
    for(const target of this.views) {
      if(target!==source) {
        target.camera.position.copy(source.camera.position);
        target.camera.quaternion.copy(source.camera.quaternion);
        target.controls.target.copy(source.controls.target);
        target.controls.autoRotate=false;
        target.controls.update();
      }
      this.paint(target);
    }
    this.syncing=false;
  }

  setView(mode='3d') {
    const view=this.views[0];
    view.controls.target.set(0,0,0);
    view.camera.position.set(...({xy:[0,0,5.3],xz:[0,-5.3,.001],yz:[5.3,0,.001],'3d':[3.1,-3.5,2.6]}[mode]));
    for(const item of this.views)item.controls.enableRotate=mode==='3d';
    view.controls.update();this.sync(view);
  }

  update(side, dataset, method, metrics, step, options) {
    const view=this.views.find(v=>v.side===side);
    const lo=[0,1,2].map(k=>Math.min(...dataset.points.map(p=>p[k])));
    const hi=[0,1,2].map(k=>Math.max(...dataset.points.map(p=>p[k])));
    const scale=2/Math.max(...hi.map((x,k)=>x-lo[k]),.001);
    const points=dataset.points.map(p=>p.map((x,k)=>(x-(lo[k]+hi[k])/2)*scale));
    const frame=options.frame;
    const active=options.boxes && frame ? frame.active : [];
    view.regions.children.forEach(box=>box.visible=false);
    active.forEach((indices,i)=>{
      const box=view.regions.children[i] || view.regionBox();
      const bounds=new THREE.Box3();
      for(const j of indices) bounds.expandByPoint(new THREE.Vector3(...points[j]));
      bounds.getCenter(box.position);
      bounds.getSize(box.scale);
      box.visible=true;
    });
    view.cloud.material.size=frame ? .132 : .083;
    view.cloud.material.opacity=frame ? 1 : .8;
    const colors=points.flatMap((_,i)=>{
      if(frame)return DECISIONS[frame.mask[i]].toArray();
      const color=options.heat&&step?new THREE.Color().setHSL(.5-.42*metrics.distances[i]/Math.max(metrics.radius,.001),.65,.6):INPUT;
      return color.toArray();
    });
    const cloudGeometry=new THREE.BufferGeometry();
    cloudGeometry.setAttribute('position',new THREE.Float32BufferAttribute(points.flat(),3));
    cloudGeometry.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
    cloudGeometry.setAttribute('weight',new THREE.Float32BufferAttribute(points.map((_,i)=>{
      const decision=frame?.mask[i];
      return decision==='r' ? .46 : decision==='b' ? .81 : 1;
    }),1));
    cloudGeometry.computeBoundingSphere();
    view.cloud.geometry.dispose();view.cloud.geometry=cloudGeometry;
    const chosen=method.indices.slice(0,step).flatMap(i=>points[i]);
    for(const object of [view.selected,view.path]) {
      const geometry=new THREE.BufferGeometry();
      geometry.setAttribute('position',new THREE.Float32BufferAttribute(chosen,3));
      geometry.computeBoundingSphere();
      object.geometry.dispose();object.geometry=geometry;
    }
    view.path.visible=options.path&&step>1;
    view.current.visible=step>0;
    if(step)view.current.position.set(...points[method.indices[step-1]]);
    this.paint(view);
  }

  halt() {
    this.autoRotate=false;
    cancelAnimationFrame(this.frame);
    for(const view of this.views)view.controls.enabled=false;
  }

  animate(time) {
    const delta=Math.min((time-this.lastTime)/1000,.1);
    this.lastTime=time;
    const active=this.active||this.views[0];
    for(const view of this.views)view.controls.autoRotate=false;
    active.controls.autoRotate=this.autoRotate&&active.controls.enableRotate&&!document.hidden;
    active.controls.update(delta);
    this.frame=requestAnimationFrame(time=>this.animate(time));
  }
}
