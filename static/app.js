const cameraSelect = document.getElementById('cameraSelect');
const classSelect  = document.getElementById('classSelect');
const imgEl        = document.getElementById('img');
const overlay      = document.getElementById('overlay');
const objList      = document.getElementById('objList');
const counter      = document.getElementById('counter');

const btnPrev      = document.getElementById('btnPrev');
const btnNext      = document.getElementById('btnNext');
const btnSave      = document.getElementById('btnSave');
const btnSaveNext  = document.getElementById('btnSaveNext');
const toolBbox     = document.getElementById('toolBbox');

const btnZoomOut   = document.getElementById('btnZoomOut');
const btnZoomIn    = document.getElementById('btnZoomIn');
const btnZoomReset = document.getElementById('btnZoomReset');

const btnAddClass  = document.getElementById('btnAddClass');
const btnDeleteImg = document.getElementById('btnDeleteImg');

const jsonBox      = document.getElementById('jsonBox');
const btnCopyJson  = document.getElementById('btnCopyJson');
const statusEl     = document.getElementById('status');

const imgWrap      = document.getElementById('imgWrap');
const stage        = document.getElementById('stage');

let tool = 'bbox';
let camera = 'all';
let assets = [];
let idx = 0;
let shapes = []; // [{id,class,coords:[x,y,w,h]}] coords percent
let drawing = null; // {sx,sy,cx,cy} percent

let zoom = 1.0;

let YOLO_CLASSES = ['person','hand','sink','tap','soap_dispenser','brush'];

function clamp(n,a,b){ return Math.max(a, Math.min(b,n)); }

function setStatus(msg, ms=1200){
  statusEl.textContent = msg || '';
  if(ms>0){
    setTimeout(()=>{ if(statusEl.textContent===msg) statusEl.textContent=''; }, ms);
  }
}

function applyZoom(){
  stage.style.transform = `scale(${zoom})`;
  setStatus(`Zoom: ${Math.round(zoom*100)}%`, 600);
}

function buildClassSelect(){
  classSelect.innerHTML = '';
  YOLO_CLASSES.forEach(cls=>{
    const opt = document.createElement('option');
    opt.value = cls;
    opt.textContent = cls;
    classSelect.appendChild(opt);
  });
  // default to hand if exists
  classSelect.value = YOLO_CLASSES.includes('hand') ? 'hand' : YOLO_CLASSES[0];
}

async function loadCameras(){
  const r = await fetch('/api/cameras', { cache:'no-store' });
  const j = await r.json();
  if(!j.ok) throw new Error(j.error || 'cameras failed');
  cameraSelect.innerHTML = '';
  j.items.forEach(c=>{
    const opt = document.createElement('option');
    opt.value = c;
    opt.textContent = (c==='all') ? 'All Cameras' : c;
    cameraSelect.appendChild(opt);
  });
  cameraSelect.value = camera;
}

async function loadImages(){
  const r = await fetch(`/api/images?camera=${encodeURIComponent(camera)}&limit=500&offset=0`, { cache:'no-store' });
  const j = await r.json();
  if(!j.ok) throw new Error(j.error || 'images failed');
  assets = j.items || [];
  idx = 0;
  await loadCurrent();
}

async function loadAnn(image_id){
  const r = await fetch(`/api/ann/load?image_id=${encodeURIComponent(image_id)}`, { cache:'no-store' });
  const j = await r.json();
  if(!j.ok) return [];
  return j.shapes || [];
}

async function saveAnn(){
  const cur = assets[idx];
  if(!cur) return;

  await fetch('/api/ann/save', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ image_id: cur.id, shapes })
  });

  setStatus('Saved ✅');
}

async function deleteImage(){
  const cur = assets[idx];
  if(!cur) return;

  const ok1 = confirm(`DELETE THIS IMAGE?\n\n${cur.id}\n\nThis will remove the file + labels.`);
  if(!ok1) return;
  const ok2 = prompt('Type DELETE to confirm') === 'DELETE';
  if(!ok2){
    alert('Cancelled.');
    return;
  }

  const r = await fetch('/api/image/delete', {
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ image_id: cur.id })
  });
  const j = await r.json();
  if(!j.ok){
    alert('Delete failed: ' + (j.error || 'unknown'));
    return;
  }

  // remove from list and stay at same idx
  assets.splice(idx, 1);
  if(idx >= assets.length) idx = Math.max(0, assets.length-1);

  setStatus('Deleted 🗑️');
  await loadCurrent();
}

async function loadCurrent(){
  const cur = assets[idx];
  if(!cur){
    imgEl.removeAttribute('src');
    overlay.innerHTML = '';
    objList.innerHTML = '<div style="font-size:12px;color:#666">No assets</div>';
    counter.textContent = `0/0`;
    jsonBox.value = '';
    return;
  }

  imgEl.src = cur.url;
  shapes = await loadAnn(cur.id);
  render();
}

function render(){
  const cur = assets[idx];
  counter.textContent = `${assets.length ? (idx+1) : 0}/${assets.length} • ${cur ? cur.id : ''}`;

  // overlay boxes
  overlay.innerHTML = '';
  shapes.forEach(s=>{
    const div = document.createElement('div');
    div.className = 'bbox';
    div.style.left   = `${s.coords[0]}%`;
    div.style.top    = `${s.coords[1]}%`;
    div.style.width  = `${s.coords[2]}%`;
    div.style.height = `${s.coords[3]}%`;

    const tag = document.createElement('div');
    tag.className = 'tag';
    tag.textContent = s.class;
    div.appendChild(tag);

    overlay.appendChild(div);
  });

  // object list
  objList.innerHTML = '';
  if(shapes.length === 0){
    objList.innerHTML = '<div style="font-size:12px;color:#666">No shapes yet.</div>';
  } else {
    shapes.forEach(s=>{
      const row = document.createElement('div');
      row.className = 'item';
      row.innerHTML = `<span>${s.class}</span>`;
      const del = document.createElement('button');
      del.textContent = 'DEL';
      del.onclick = ()=>{
        shapes = shapes.filter(x=>x.id !== s.id);
        render();
      };
      row.appendChild(del);
      objList.appendChild(row);
    });
  }

  // json preview
  jsonBox.value = JSON.stringify(
    { image_id: cur ? cur.id : '', shapes },
    null, 2
  );
}

function percentXY(ev){
  // IMPORTANT:
  // getBoundingClientRect of stage AFTER transform gives scaled size
  // => still ok because we convert pointer to 0..100 of current view
  const rect = stage.getBoundingClientRect();
  const px = (ev.clientX - rect.left) / rect.width;
  const py = (ev.clientY - rect.top) / rect.height;
  return { x: clamp(px*100,0,100), y: clamp(py*100,0,100) };
}

// draw bbox
stage.addEventListener('mousedown', (ev)=>{
  if(tool !== 'bbox') return;
  const {x,y} = percentXY(ev);
  drawing = { sx:x, sy:y, cx:x, cy:y };
});

stage.addEventListener('mousemove', (ev)=>{
  if(!drawing) return;
  const {x,y} = percentXY(ev);
  drawing.cx = x; drawing.cy = y;

  // preview
  let pv = overlay.querySelector('.preview');
  if(!pv){
    pv = document.createElement('div');
    pv.className = 'bbox preview';
    overlay.appendChild(pv);
  }
  const x1 = Math.min(drawing.sx, drawing.cx);
  const y1 = Math.min(drawing.sy, drawing.cy);
  const x2 = Math.max(drawing.sx, drawing.cx);
  const y2 = Math.max(drawing.sy, drawing.cy);
  pv.style.left = `${x1}%`;
  pv.style.top  = `${y1}%`;
  pv.style.width = `${x2-x1}%`;
  pv.style.height= `${y2-y1}%`;
});

function finishDrawing(){
  if(!drawing) return;
  const x1 = Math.min(drawing.sx, drawing.cx);
  const y1 = Math.min(drawing.sy, drawing.cy);
  const x2 = Math.max(drawing.sx, drawing.cx);
  const y2 = Math.max(drawing.sy, drawing.cy);

  const w = x2-x1, h = y2-y1;
  drawing = null;

  const pv = overlay.querySelector('.preview');
  if(pv) pv.remove();

  if(w < 1 || h < 1) return;

  shapes.push({
    id: `s_${Date.now()}`,
    class: classSelect.value,
    coords: [x1,y1,w,h]
  });
  render();
}

stage.addEventListener('mouseup', finishDrawing);
stage.addEventListener('mouseleave', finishDrawing);

// nav
btnPrev.onclick = async ()=>{
  idx = Math.max(0, idx-1);
  await loadCurrent();
};
btnNext.onclick = async ()=>{
  idx = Math.min(assets.length-1, idx+1);
  await loadCurrent();
};

btnSave.onclick = async ()=>{
  await saveAnn();
};

btnSaveNext.onclick = async ()=>{
  await saveAnn();
  idx = Math.min(assets.length-1, idx+1);
  await loadCurrent();
};

toolBbox.onclick = ()=>{ tool='bbox'; setStatus('Tool: BBox', 600); };

// zoom buttons
btnZoomOut.onclick = ()=>{ zoom = Math.max(0.2, zoom - 0.1); applyZoom(); };
btnZoomIn.onclick  = ()=>{ zoom = Math.min(5.0, zoom + 0.1); applyZoom(); };
btnZoomReset.onclick = ()=>{ zoom = 1.0; applyZoom(); };

// add class
btnAddClass.onclick = ()=>{
  const name = prompt('New class name (a-z, 0-9, underscore):');
  if(!name) return;
  const cls = name.trim();
  if(!/^[a-z0-9_]+$/i.test(cls)){
    alert('Invalid name. Use letters/numbers/_ only.');
    return;
  }
  if(YOLO_CLASSES.includes(cls)){
    alert('Class already exists.');
    return;
  }
  YOLO_CLASSES.push(cls);
  buildClassSelect();
  classSelect.value = cls;
  setStatus(`Added class: ${cls}`);
};

// delete image
btnDeleteImg.onclick = async ()=>{
  await deleteImage();
};

// camera change
cameraSelect.onchange = async ()=>{
  camera = cameraSelect.value;
  await loadImages();
};

// copy json
btnCopyJson.onclick = async ()=>{
  try{
    await navigator.clipboard.writeText(jsonBox.value || '');
    setStatus('Copied ✅');
  }catch(e){
    alert('Copy failed (browser permission).');
  }
};

// hotkeys
window.addEventListener('keydown', async (e)=>{
  const k = e.key.toLowerCase();

  if((e.ctrlKey || e.metaKey) && k==='s'){
    e.preventDefault();
    await saveAnn();
    return;
  }
  if(k==='n'){
    e.preventDefault();
    idx = Math.min(assets.length-1, idx+1);
    await loadCurrent();
    return;
  }
  if(k==='p'){
    e.preventDefault();
    idx = Math.max(0, idx-1);
    await loadCurrent();
    return;
  }
  // zoom hotkeys: +, -, 0
  if(k==='+' || e.key === '='){
    zoom = Math.min(5.0, zoom + 0.1);
    applyZoom();
    return;
  }
  if(k==='-'){
    zoom = Math.max(0.2, zoom - 0.1);
    applyZoom();
    return;
  }
  if(k==='0'){
    zoom = 1.0;
    applyZoom();
    return;
  }
});

// init
(async function init(){
  try{
    buildClassSelect();
    applyZoom();

    await loadCameras();
    await loadImages();

    // ✅ polling cameras: tạo cam2 mới thì dropdown tự có
    setInterval(async ()=>{
      const old = Array.from(cameraSelect.options).map(o=>o.value).join(',');
      await loadCameras();
      const now = Array.from(cameraSelect.options).map(o=>o.value).join(',');
      if(old !== now){
        // nếu camera đang chọn không còn thì về all
        if(!Array.from(cameraSelect.options).some(o=>o.value===camera)){
          camera = 'all';
          cameraSelect.value = 'all';
          await loadImages();
        }
        setStatus('Cameras updated', 800);
      }
    }, 4000);

  }catch(err){
    console.error(err);
    objList.innerHTML = `<div style="color:#ef4444;font-size:12px">Init error: ${err.message}</div>`;
  }
})();

