import { validateTraces, prefixMetrics, stepIndex, updateFrame } from './core.mjs';

const $ = id => document.getElementById(id);
const state = {data:null, dataset:null, step:0, plane:'3d', mode:'candidates', playing:false, timer:null, failed:false};
import { SamplingScenes } from './scene.mjs';
let scenes;

for (const side of ['a','b']) {
  const panel = document.querySelector('.panel-'+side);
  const info = document.createElement('div');
  info.className = 'decisions';
  info.hidden = true;
  info.innerHTML = `<div class="metrics">
    <div class="eval"><span>Full distance</span><strong id="eval-${side}"></strong></div>
    <div class="bit"><span>Bit exit</span><strong id="bit-${side}"></strong></div>
    <div class="skip"><span>Region exit</span><strong id="skip-${side}"></strong></div>
    </div><div class="coverage"><span id="area-${side}"></span><div class="strip" id="strip-${side}"></div></div>`;
  panel.querySelector('.canvas-wrap').before(info);
  panel.querySelector('.work-heading span').textContent = 'Cumulative full distances';
}

function showDecisions(side, method, frame, visible) {
  const panel = document.querySelector('.panel-'+side);
  panel.querySelector(':scope > .metrics').hidden = visible;
  panel.querySelector('.decisions').hidden = !visible;
  if (!visible) return;
  for (const [label,key] of [['eval','e'],['bit','b'],['skip','r']]) {
    $(label+'-'+side).textContent = frame?.[key] ?? '--';
  }
  const hasBuckets = frame?.buckets.length;
  const area = $('area-'+side);
  area.textContent = !frame ? 'Awaiting first update' : hasBuckets
    ? `${frame.active.length} / ${hasBuckets} buckets retained`
    : method.id === 'vanilla' ? 'Full cloud' : 'No region filter';
  if (frame?.s) area.textContent += ` · ${frame.s} already selected`;
  const strip = $('strip-'+side);
  strip.replaceChildren(...(hasBuckets ? frame.buckets : [!!frame]).map((active,i)=>{
    const segment = document.createElement('i');
    segment.classList.toggle('active',active);
    if (hasBuckets) segment.title = `Bucket ${i+1}: ${active?'retained':'skipped'}`;
    return segment;
  }));
}

function stop() {
  clearTimeout(state.timer); state.playing = false;
  $('play').setAttribute('aria-label','Play'); $('play').title = 'Play';
  $('play').firstElementChild.src = 'icons/play.svg';
}

function advance(delta) {
  state.step = stepIndex(state.step, delta, state.dataset.sample_count);
  if (state.step === state.dataset.sample_count) stop();
  render();
}

function tick() {
  if (!state.playing) return;
  advance(1);
  if (state.playing) state.timer = setTimeout(tick, Number($('speed').value));
}

function render() {
  if (!state.dataset || state.failed) return;
  const reference=state.dataset.methods.find(m=>m.id==='vanilla').indices;
  const candidates=state.mode==='candidates';
  const hasCurve=['a','b'].some(side=>$('method-'+side).value.endsWith('_cpp'));
  $('boxes').disabled=!candidates||!hasCurve;
  for (const key of ['e','b','r']) $('key-'+key).hidden=!candidates;
  $('key-input').hidden=candidates && state.step>0 && !['a','b'].some(side=>$('method-'+side).value==='random');
  for(const side of ['a','b']) {
    const method=state.dataset.methods.find(m=>m.id===$('method-'+side).value);
    const metric=prefixMetrics(state.dataset.points,method.indices,reference,state.step);
    $('radius-'+side).textContent=metric.radius===null?'--':metric.radius.toFixed(3);
    $('overlap-'+side).textContent=metric.overlap===null?'--':`${(100*metric.overlap).toFixed(1)}%`;
    $('selected-'+side).textContent=`${state.step} / ${state.dataset.sample_count}`;
    $('kind-'+side).textContent=method.id==='random'?'Baseline':method.id.includes('v2')?'20-bit grid':'Floating point';
    const stats=method.steps[state.step-1];
    if(stats) {
      const pct=100*stats.distance_evals/stats.full_distance_evals;
      $('work-'+side).textContent=`${stats.distance_evals.toLocaleString()} / ${stats.full_distance_evals.toLocaleString()}`;
      $('bar-'+side).style.width=`${pct}%`;
      const region=stats.bucket_pruned_points ?? (method.id==='hilbert_cpp'||method.id==='morton_cpp' ? stats.full_distance_evals-stats.distance_evals : 0);
      $('detail-'+side).textContent=`${pct.toFixed(1)}% full evaluation · ${region.toLocaleString()} region exits · ${(stats.bitexit_skips??0).toLocaleString()} bit exits`;
    } else {
      $('work-'+side).textContent=method.id==='random'?'Not applicable':'--';
      $('bar-'+side).style.width='0%';$('detail-'+side).textContent=method.id==='random'?'Random selection: no greedy distance updates':'--';
    }
    const frame=candidates ? updateFrame(method,state.step,state.dataset.points.length,state.data.provenance.bucket_size) : null;
    showDecisions(side,method,frame,candidates && method.id!=='random');
    scenes?.update(side,state.dataset,method,metric,state.step,{frame,boxes:$('boxes').checked,heat:state.mode==='distance',path:$('path').checked});
  }
  $('step').textContent=`${state.step} / ${state.dataset.sample_count}`;
  $('scrub').value=state.step;
  $('back').disabled=state.step===0;
  $('next').disabled=state.step===state.dataset.sample_count;
  $('status').textContent=state.step===state.dataset.sample_count?'Complete':state.playing?'Playing':state.step?'Paused':'Ready';
}

function loadDataset(id) {
  stop();state.dataset=state.data.datasets.find(d=>d.id===id);state.step=Math.min(10,state.dataset.sample_count);
  for(const side of ['a','b']) {
    const select=$('method-'+side), previous=select.value;
    select.replaceChildren(...state.dataset.methods.map(m=>new Option(m.label,m.id)));
    select.value=state.dataset.methods.some(m=>m.id===previous)?previous:side==='a'?'vanilla':'bitexit_v2_hilbert_cpp';
  }
  $('scrub').max=state.dataset.sample_count;$('m').textContent=state.dataset.sample_count;$('n').textContent=state.dataset.points.length;
  render();
}

try {
  const response=await fetch('traces.json');if(!response.ok)throw Error(`Trace request failed (${response.status})`);
  state.data=await response.json();validateTraces(state.data);
  scenes=new SamplingScenes({a:$('cloud-a'),b:$('cloud-b')});
  $('dataset').replaceChildren(...state.data.datasets.map(d=>new Option(d.label,d.id)));
  document.querySelectorAll('button, select, input').forEach(control=>control.disabled=false);
  document.querySelectorAll('.loading').forEach(el=>el.remove());
  document.querySelector('.workspace').setAttribute('aria-busy','false');
  loadDataset(state.data.datasets[0].id);
} catch(error) {
  state.failed=true;
  $('error').hidden=false;$('error').textContent=`3D lab unavailable. ${error.message}`;
  $('status').textContent='Trace load failed';
}

$('dataset').addEventListener('change',e=>loadDataset(e.target.value));
for(const side of ['a','b']) $('method-'+side).addEventListener('change',render);
$('play').addEventListener('click',()=>{
  if(state.playing){stop();render();return;}
  if(state.step===state.dataset.sample_count)state.step=0;
  state.playing=true;$('play').setAttribute('aria-label','Pause');$('play').title='Pause';$('play').firstElementChild.src='icons/pause.svg';render();
  state.timer=setTimeout(tick,Number($('speed').value));
});
$('next').addEventListener('click',()=>{stop();advance(1);});
$('back').addEventListener('click',()=>{stop();advance(-1);});
$('reset').addEventListener('click',()=>{stop();state.step=0;render();});
$('scrub').addEventListener('input',e=>{stop();state.step=Number(e.target.value);render();});
$('boxes').addEventListener('change',render);
document.querySelectorAll('[data-mode]').forEach(button=>button.addEventListener('click',()=>{
  state.mode=button.dataset.mode;
  document.querySelectorAll('[data-mode]').forEach(el=>el.setAttribute('aria-pressed',String(el===button)));
  render();
}));
$('path').addEventListener('change',render);
$('autorotate').addEventListener('change',()=>{
  if($('autorotate').checked)document.querySelector('[data-plane="3d"]').click();
  scenes.autoRotate=$('autorotate').checked;
});
$('camera-reset').addEventListener('click',()=>document.querySelector('[data-plane="3d"]').click());
document.addEventListener('scene-error',e=>{state.failed=true;stop();scenes?.halt();document.querySelectorAll('button,select,input').forEach(control=>control.disabled=true);$('error').hidden=false;$('error').textContent=e.detail;});
document.querySelectorAll('[data-plane]').forEach(button=>button.addEventListener('click',()=>{
  state.plane=button.dataset.plane;
  scenes.setView(state.plane);
  if(state.plane!=='3d'){$('autorotate').checked=false;scenes.autoRotate=false;}
  document.querySelectorAll('[data-plane]').forEach(el=>el.setAttribute('aria-pressed',String(el===button)));
  document.querySelectorAll('.axis-hint').forEach(el=>el.textContent=state.plane==='3d'?'X / Y / Z':state.plane.toUpperCase().split('').join(' / '));render();
}));
$('download').addEventListener('click',()=>{
  const data={schema_version:2,provenance:state.data.provenance,dataset:state.dataset.id,step:state.step,
    points:state.dataset.points,methods:['a','b'].map(side=>{
      const method=state.dataset.methods.find(m=>m.id===$('method-'+side).value);
      return {id:method.id,indices:method.indices.slice(0,state.step),order:method.order,
        mask:updateFrame(method,state.step,state.dataset.points.length,state.data.provenance.bucket_size)?.mask??null};
    })};
  const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  const link=document.createElement('a');link.href=url;link.download='fpsbench-comparison.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
new ResizeObserver(()=>render()).observe(document.querySelector('.comparison'));
document.addEventListener('visibilitychange',()=>{if(document.hidden){stop();render();}});
