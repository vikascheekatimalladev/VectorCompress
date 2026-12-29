import {readPicture,originalFrom,fingerprint} from './recovery.js';
import {icon} from './icons.js';
const $=s=>document.getElementById(s);
const fmt=()=>document.querySelector('[name=fmt]:checked').value;
const formatList=[...document.querySelectorAll('[name=fmt]')];
const scene=$('scene'),split=$('split'),viewer=$('viewer'),scale=$('scale'),quality=$('quality');
const sizes=n=>n>=1e6?(n/1e6).toFixed(2)+' MB':n>=1e3?+(n/1e3).toFixed(1)+' KB':n+' B';
const stem=name=>name.replace(/\.[^.]*$/,'')||'image';
const clamp=(v,max)=>Math.max(-max,Math.min(v,max));
let photo,serial=0,sourceId=0,request=0,renderTimer,toastTimer,loader,openToken=0;
let currentKey;
let outputURL,previewURL,openURL,labSource,worker,sequence=0;
const jobs=new Map();
function error(message){
  $('error').firstElementChild.textContent=message;
  $('error').hidden=false;clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>$('error').hidden=true,7000);
}
$('error').querySelector('button').onclick=()=>$('error').hidden=true;
function runWorker(payload){
  if(!worker){
    worker=new Worker('./worker.js',{type:'module'});
    worker.onmessage=({data})=>{
      const job=jobs.get(data.id);
      jobs.delete(data.id);
      if(data.error)job.reject(new Error(data.error));else job.resolve(data.output);
    };
    worker.onerror=()=>{
      for(const job of jobs.values())job.reject(new Error('File tools couldn’t start. Please reload and try again.'));
      jobs.clear();worker.terminate();worker=null;
    };
  }
  return new Promise((resolve,reject)=>{
    const id=++sequence;
    jobs.set(id,{resolve,reject});
    worker.postMessage({...payload,id},[payload.data]);
  });
}
function setTheme(){
  const dark=document.documentElement.dataset.theme==='dark';
  icon($('theme').firstElementChild,dark?'sun':'moon');
  $('theme').setAttribute('aria-label',dark?'Use light mode':'Use dark mode');
  $('theme').title=$('theme').getAttribute('aria-label');
}
setTheme();
$('theme').onclick=()=>{
  const root=document.documentElement;
  root.dataset.theme=root.dataset.theme==='dark'?'light':'dark';
  try{localStorage.vctheme=root.dataset.theme}catch{}
  setTheme();
};
$('guide').onclick=()=>$('help').showModal();
$('closeHelp').onclick=()=>$('help').close();
$('help').onclick=e=>{if(e.target===$('help')) {
  const b=e.target.getBoundingClientRect();if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)e.target.close();
}};
// Both layers share the same zoom and pan, even with a smaller output.
let zoom=1,x=0,y=0,pan;
function position(){
  const measure=scene.classList.contains("sampleView")&&!viewer.classList.contains("expanded")?Math.max:Math.min;
  const fit=photo?measure(scene.clientWidth/photo.w,scene.clientHeight/photo.h):1;
  x=clamp(x,Math.max(0,((photo?.w||0)*fit*zoom-scene.clientWidth)/2));
  y=clamp(y,Math.max(0,((photo?.h||0)*fit*zoom-scene.clientHeight)/2));
  scene.style.setProperty('--z',zoom);scene.style.setProperty('--x',x+'px');scene.style.setProperty('--y',y+'px');
  $('minus').disabled=zoom<=1;$('plus').disabled=zoom>=5;
  $('percent').textContent=Math.round(zoom*100)+'%';
  split.style.touchAction=scene.style.touchAction=zoom>1?'none':'pan-y';
  split.style.cursor=zoom>1?'grab':'ew-resize';
}
function compare(){
  const value=+split.value/10;
  scene.style.setProperty('--split',value+'%');
  split.setAttribute('aria-valuetext',Math.round(value)+'% original');
  scene.querySelector('.left').hidden=value<17;
  $('rightTag').hidden=value>78;
}
split.oninput=compare;
split.onpointerdown=e=>{
  if(zoom<=1)return;
  e.preventDefault();split.focus({preventScroll:true});
  const box=scene.getBoundingClientRect();
  pan={startX:e.clientX,startY:e.clientY,x,y,box,divider:Math.abs(e.clientX-box.left-box.width*split.value/1000)<26};
  split.setPointerCapture(e.pointerId);
};
split.onpointermove=e=>{
  if(!pan)return;
  if(pan.divider){split.value=(e.clientX-pan.box.left)/pan.box.width*1000;compare()}
  else{x=pan.x+e.clientX-pan.startX;y=pan.y+e.clientY-pan.startY;position()}
};
split.onlostpointercapture=split.onpointerup=split.onpointercancel=()=>pan=null;
$('minus').onclick=()=>{zoom=Math.max(1,zoom-.5);position()};
$('plus').onclick=()=>{zoom=Math.min(5,zoom+.5);position()};
$('percent').onclick=()=>{zoom=1;position()};
function expand(on){
  viewer.classList.toggle('expanded',on);
  icon($('expand').firstElementChild,on?'close':'expand');
  $('expand').setAttribute('aria-label',on?'Close expanded preview':'Expand preview');
  for(const el of document.querySelectorAll('header,.intro,.settings,.under'))el.inert=on;
  position();
}
$('expand').onclick=()=>expand(!viewer.classList.contains('expanded'));
window.addEventListener('keydown',e=>{if(e.key==='Escape'&&viewer.classList.contains('expanded'))expand(false)});
new ResizeObserver(position).observe(scene);
function image(url){
  const img=new Image();img.src=url;
  return img.decode().then(()=>img).catch(()=>{throw new Error('Couldn’t read this picture. Choose a still JPG, PNG or WebP.')});
}
function canvas(w,h,white=false){
  const c=document.createElement('canvas');c.width=w;c.height=h;
  const ctx=c.getContext('2d',{willReadFrequently:true});
  if(!ctx)throw new Error('This image is too large for this device.');
  if(white){ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h)}
  ctx.imageSmoothingQuality='high';ctx.drawImage(photo.img,0,0,w,h);
  return c;
}
function blobOf(c,type,q){
  return new Promise((res,rej)=>c.toBlob(b=>b&&b.type===type?res(b):rej(new Error('This browser can’t save that format. Try JPG or PNG.')),type,q));
}
function dimensions(r){return [Math.max(1,Math.round(photo.w*r)),Math.max(1,Math.round(photo.h*r))]}
function fillSizes(){
  const old=Number(scale.value)||1;
  const limit=fmt()==='vcomp'?Math.min(1,2048/Math.max(photo.w,photo.h),Math.sqrt(2990000/(photo.w*photo.h))):1;
  scale.replaceChildren();
  const seen=new Set();
  for(const r of new Set([limit,.75,.5,.25,.1])){
    if(r>limit)continue;
    const dims=dimensions(r).join(' × ');
    if(seen.has(dims)) continue;
    seen.add(dims);
    scale.add(new Option((r===1?'Original':r===limit?'Fit':Math.round(r*100)+'%')+'  ·  '+dims+' px',r));
  }
  if([...scale.options].some(o=>+o.value===old))scale.value=old;
}
function reset(keepLossless=false){
  if(!photo)return;
  formatList.find(r=>r.value===photo.preferred).checked=true;
  previousFormat=photo.preferred;
  $('lossless').checked=keepLossless;
  if(keepLossless)formatList.find(r=>r.value==='vcomp').checked=true;
  scale.replaceChildren();fillSizes();quality.value=80;zoom=1;split.value=500;compare();position();schedule();
}
function schedule(ms=0){
  if(!photo)return;
  const token=++request;
  clearTimeout(renderTimer);clearTimeout(loader);
  const f=fmt(),q=Number(quality.value);
  const exact=$('lossless').checked;
  currentKey=null;
  $('cost').textContent=exact?'Full resolution, including transparency. Restore as a PNG without the original metadata.':'Save every pixel in a .vcomp file. File size may increase.';
  $('qualityRow').hidden=exact||f==='png';
  $('resize').hidden=exact;
  $('verification').hidden=!exact;
  $('verification').className='';
  $('verified').textContent='Compressing and checking pixels…';
  $('verifyDetails').textContent=photo.w+' × '+photo.h+' px · Original size';
  $('qualityValue').textContent=q+'%';
  quality.style.setProperty('--progress',((q-1)/99*100)+'%');
  const hint=exact?'':f==='png'?'PNG keeps all detail at the selected size. Choose a smaller image size to reduce the file.':
    f==='vcomp'?'Use Restore to open the .vcomp preview. The file includes the original name.':
    f==='jpg'&&photo.alpha?'JPG gives transparent areas a white background. Choose PNG or WebP to keep them.':'';
  $('hint').hidden=!hint;$('hint').textContent=hint;
  $('download').removeAttribute('href');$('download').setAttribute('aria-disabled','true');
  $('download').lastElementChild.textContent=f==='vcomp'?'Download .vcomp':'Download image';
  $('newSize').textContent='…';$('saving').hidden=$('warning').hidden=$('processing').hidden=true;
  $('after').hidden=true;
  $('rightTag').textContent='Updating…';
  loader=setTimeout(()=>{
    $('processing').hidden=false;$('processing').textContent=f==='vcomp'?'Preparing your .vcomp file…':'Updating preview…';
  },350);
  renderTimer=setTimeout(()=>render(token,f,q,exact),ms);
}
async function render(token,f,q,exact){
  const [w,h]=dimensions(+scale.value),source=photo;
  let url;
  try{
    let file,view;
    if(exact){
      const jpeg=source.file.type==='image/jpeg';
      const data=jpeg?canvas(source.w,source.h).getContext('2d').getImageData(0,0,source.w,source.h).data.buffer:
        await source.file.arrayBuffer();
      if(token!==request)return;
      const [archive,png]=await runWorker({lossless:true,data,jpegWidth:jpeg?source.w:0});
      file=new Blob([archive],{type:'application/octet-stream'});
      view=new Blob([png],{type:'image/png'});
    }else if(f==='vcomp'){
      const resized=await blobOf(canvas(w,h),'image/png');
      if(token!==request)return;
      const [archive,png]=await runWorker({key:source.id+'-'+w+'-'+h,data:await resized.arrayBuffer(),name:source.name,q});
      file=new Blob([archive],{type:'application/octet-stream'});view=new Blob([png],{type:'image/png'});
    }else{
      file=view=await blobOf(canvas(w,h,f==='jpg'),'image/'+(f==='jpg'?'jpeg':f),q/100);
    }
    if(token!==request)return;
    const key=exact?null:await fingerprint(file);
    if(token!==request)return;
    url=URL.createObjectURL(view);
    await image(url);
    if(token!==request){URL.revokeObjectURL(url);return}
    URL.revokeObjectURL(previewURL);URL.revokeObjectURL(outputURL);
    previewURL=url;outputURL=URL.createObjectURL(file);
    $('after').src=url;$('after').hidden=false;$('rightTag').textContent='Compressed';
    if(exact){
      $('rightTag').textContent='Restored';
      $('verification').className='done';
      $('verified').textContent='All pixels verified';
      $('verifyDetails').textContent=source.w+' × '+source.h+' px · No resizing';
    }
    currentKey=key;
    $('download').href=outputURL;$('download').download=stem(source.name)+(exact?'-lossless.':'-compressed.')+f;
    $('download').removeAttribute('aria-disabled');
    $('newSize').textContent=sizes(file.size);
    const change=100*(1-file.size/source.bytes);
    $('saving').hidden=false;$('saving').classList.toggle('larger',change<0);
    const abs=Math.abs(change);
    const amount=abs<1?'<1':abs>99&&abs<100?'>99':Math.round(abs).toLocaleString();
    $('saving').textContent=change===0?'Same size':amount+'% '+(change<0?'larger':'smaller');
    $('warning').hidden=change>0;
    $('warning').textContent=exact?'This file won’t save space. Keep the original if storage is your priority.':'Your original is already compact. Try a smaller image size or another format.';
  }catch(e){
    if(url)URL.revokeObjectURL(url);
    if(token!==request)return;
    if(exact){
      $('verification').className='failed';
      $('verified').textContent='Lossless file unavailable';
      $('verifyDetails').textContent=e.message;
    }
    $('rightTag').textContent='No preview';$('newSize').textContent='—';error(e.message);
  }finally{
    if(token===request){clearTimeout(loader);$('processing').hidden=true}
  }
}
async function loadPhoto(file){
  const id=++serial;
  let url;
  try{
    const sample=!file;
    if(sample){
      const response=await fetch('amalfi.png');
      if(!response.ok)throw Error('Choose an image to start.');
      file=new File([await response.blob()],'Amalfi Coast.png',{type:'image/png'});
    }
    if(file.size>32*1024**2)throw Error('Choose an image smaller than 32 MB.');
    if(!['image/jpeg','image/png','image/webp'].includes(file.type))throw Error('Choose a JPG, PNG or WebP image.');
    url=URL.createObjectURL(file);
    const img=await image(url);
    if(id!==serial){URL.revokeObjectURL(url);return}
    const w=img.naturalWidth,h=img.naturalHeight;
    if(w*h>16000000||Math.max(w,h)>16384)throw Error('Choose an image up to 16 megapixels.');
    const previous=photo;
    if(window.ImageDecoder && !sample && file.type!=='image/jpeg' && await ImageDecoder.isTypeSupported(file.type)){
      const reader=new ImageDecoder({data:await file.arrayBuffer(),type:file.type});
      try{
        await reader.tracks.ready;
        if(reader.tracks.selectedTrack?.animated) throw new Error('Choose a still image. Animated files are not supported.');
      }finally{reader.close()}
    }
    if(id!==serial){URL.revokeObjectURL(url);return}
    scene.classList.toggle('sampleView',sample);
    if(!sample){++openToken; clearRestore()}
    photo={file,downloads:new Set(),img,url,w,h,bytes:file.size,name:file.name,id:++sourceId,alpha:false,preferred:'jpg'};
    if(file.type!=='image/jpeg'&&!sample){
      const data=canvas(Math.min(w,768),Math.min(h,768)).getContext('2d').getImageData(0,0,Math.min(w,768),Math.min(h,768)).data;
      for(let i=3;i<data.length;i+=4)if(data[i]<255){photo.alpha=true;photo.preferred='png';break}
    }
    if(previous)URL.revokeObjectURL(previous.url);
    document.querySelector('.workspace').inert=false;
    $('before').hidden=false;$('before').src=url;$('filename').textContent=$('filename').title=file.name;
    $('dimensions').textContent=w+' × '+h+' px';$('sample').hidden=!sample;
    $('oldSize').textContent=sizes(file.size);
    $('error').hidden=true;reset($('lossless').checked);
    if(!sample&&location.hash&&location.hash!=='#compress')location.hash='compress';
    else if(!sample)window.scrollTo(0,0);
  }catch(e){if(url)URL.revokeObjectURL(url);if(id===serial){error(e.message);if(!photo)$('processing').textContent='Choose your own image to start.'}}
}
$('choose').onclick=()=>$('file').click();
$('file').onchange=e=>{if(e.target.files.length)receive(e.target.files[0]);e.target.value=''};
$('reset').onclick=()=>reset();
let previousFormat='jpg';
$('lossless').onchange=()=>{
  if($('lossless').checked)previousFormat=fmt();
  const target=$('lossless').checked?'vcomp':previousFormat;
  formatList.find(r=>r.value===target).checked=true;
  if(!$('lossless').checked)fillSizes();
  schedule();
};
$('download').addEventListener('click',()=>{
  if(currentKey)photo.downloads.add(currentKey);
});
formatList.forEach(r=>r.onchange=()=>{if(photo){$('lossless').checked=false;fillSizes();schedule()}});
quality.oninput=()=>schedule(fmt()==='vcomp'?330:70);
scale.onchange=()=>schedule();
let selectedCopy,originalURL;
function showOriginal(original,portable){
  originalURL=URL.createObjectURL(original);
  $('decoded').src=originalURL;
  $('decoded').hidden=$('saveOriginal').hidden=false;
  $('saveOriginal').href=originalURL;
  $('saveOriginal').download=original.name;
  $('openName').textContent=original.name;
  $('openStatus').textContent=(portable?'Original recovered from the file. ':'Matched your download to the original in this tab. ')+sizes(original.size)+' · Full resolution and metadata preserved.';
}
function clearRestore(){
  URL.revokeObjectURL(openURL);URL.revokeObjectURL(originalURL);
  selectedCopy=null;
  $('decoded').removeAttribute('src');
  $('saveOriginal').removeAttribute('href');$('savePNG').removeAttribute('href');
  $('saveOriginal').hidden=$('savePNG').hidden=$('decoded').hidden=$('editCopy').hidden=true;
  $('openPreview').hidden=false;
  $('openName').textContent=$('openStatus').textContent='';
}
async function receive(file,restore=false){
  const token=++openToken;
  const isArchive=/\.vcomp$/i.test(file.name);
  const panel=restore||isArchive;
  if(panel){
    location.hash='open';
    clearRestore();$('openPreview').hidden=true;
    $('openName').textContent=file.name;
    $('openStatus').textContent=isArchive?'Opening the file on this device…':'Checking for an original…';
  }
  try{
    if(file.size>(isArchive?64:100)*1024**2)throw Error('This file is too large to restore. Choose an unchanged VectorCompress download.');
    const source=photo;
    let original,portable=false,preview,verified=false;
    if(isArchive){
      const result=await runWorker({open:true,data:await file.arrayBuffer()});
      const [png,copy,backup]=result;
      verified=result.length===2 && new TextDecoder().decode(copy)==='v4';
      preview=new Blob([png],{type:'image/png'});
      if(backup)original=await originalFrom(new Blob([copy]),backup);
    }else original=await readPicture(file);
    if(original)portable=true;
    else if(!verified && source?.downloads.size && source.downloads.has(await fingerprint(file)))original=source.file;
    if(token!==openToken)return;
    if(!panel&&!original){await loadPhoto(file);return}
    if(!panel){location.hash='open';clearRestore();$('openPreview').hidden=true}
    if(preview){
      openURL=URL.createObjectURL(preview);
      $('savePNG').href=openURL;$('savePNG').download=stem(file.name)+'-recovered.png';
      $('savePNG').lastChild.textContent=verified?'Download restored PNG':'Download PNG preview';
      $('savePNG').hidden=false;
    }else if(file.size<=32*1024**2){
      selectedCopy=file;$('editCopy').hidden=false;
    }
    if(original){
      showOriginal(original,portable);
    }else if(preview){
      $('decoded').src=openURL;$('decoded').hidden=false;
      $('openStatus').textContent=verified?'All pixels verified. Your full-resolution PNG is ready. Original file metadata was not stored.':'Preview only. This .vcomp has no original attached and no matching source is open. You can still save the reconstructed image.';
    }else{
      $('openStatus').textContent='No original found. This file has no backup and doesn’t match a download from the current photo. Lost detail can’t be recovered from this copy alone.';
    }
  }catch(e){
    if(token!==openToken)return;
    if(panel)$('openStatus').textContent=e.message;
    else error(e.message);
  }
}
$('editCopy').onclick=()=>{if(selectedCopy)loadPhoto(selectedCopy)};
$('openBtn').onclick=()=>$('archive').click();
$('archive').onchange=e=>{if(e.target.files.length)receive(e.target.files[0],true);e.target.value=''};
window.ondragover=e=>{if(e.dataTransfer.types.includes('Files')){e.preventDefault();$('drop').hidden=false}};
window.ondragleave=e=>{if(!e.relatedTarget)$('drop').hidden=true};
window.ondrop=e=>{
  e.preventDefault();$('drop').hidden=true;
  const f=e.dataTransfer.files[0];if(!f)return;
  if($('help').open)$('help').close();
  receive(f,location.hash==='#open');
};
function route(){
  const page=['#open','#lab'].includes(location.hash)?location.hash.slice(1):'compress';
  if(viewer.classList.contains('expanded'))expand(false);
  document.title=({compress:'Compress image',open:'Restore image',lab:'Image lab'})[page]+' · VectorCompress';
  for(const a of document.querySelectorAll('nav a')){
    if(a.hash==='#'+page)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
  }
  $('compress').hidden=page!=='compress';$('open').hidden=page!=='open';$('lab').hidden=page!=='lab';
  $('theme').hidden=document.querySelector('.utilities .divider').hidden=page==='lab';
  if(page==='lab'&&photo&&labSource!==photo.id){
    labSource=photo.id;
    // The lab receives a separate working copy for experiments, without uploading it.
    const frame=document.createElement('iframe');
    frame.title='Image lab';frame.src='lab.html';
    window.labInput={url:photo.url,name:photo.name};
    $('lab').replaceChildren(frame);
  }
  window.scrollTo(0,0);
}
window.onhashchange=route;
route();loadPhoto().then(route);
