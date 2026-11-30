const $=id=>document.getElementById(id);
let mode='video',busy=false,ready=false,current={},region=null,stroke=[],drawing=false,tool='region',include=[],exclude=[],lastSequence=-1,polling=true;
function message(title,detail=''){$('status').textContent=title;$('detail').textContent=detail;}
async function api(path,options={}){const response=await fetch(path,options);let data;try{data=await response.json();}catch(error){throw Error('Native service did not return a valid response. Open Focus Local again.');}if(!response.ok)throw Error(data.error||'Native operation failed');return data;}
async function control(action,extra={}){return api('/api/native/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,...extra})});}
function clearSelection(){region=null;stroke=[];include=[];exclude=[];drawing=false;draw();}
function update(){
 const running=!!current.running;const modeSelect=document.getElementById('processingMode');if(modeSelect){modeSelect.disabled=busy||running;modeSelect.hidden=false;}const isWhole=modeSelect?.value==='whole';
 const canSelect=ready&&!busy&&!running&&!!current.image&&(mode!=='camera'||(current.cameraOpen&&current.frozen));
 $('find').disabled=!canSelect||(isWhole?!region:!(region||include.length));$('run').disabled=!ready||busy||running||!current.selected;
 for(const id of ['region','include','exclude','clear'])$(id).disabled=!canSelect;
 $('include').disabled=!canSelect||isWhole;
 $('stop').hidden=!running&&!current.cameraOpen;$('stop').disabled=busy;
 $('freeze').hidden=mode!=='camera'||!current.cameraOpen;
 $('freeze').disabled=busy||!current.image;
 $('freeze').textContent=current.frozen?'Resume camera preview':'Freeze & select target';
 $('stop').textContent=current.source==='camera'?'Stop camera':'Pause tracking';
 $('uploadButton').disabled=busy||running;$('useTest').disabled=busy||running;$('openCamera').disabled=busy||running||current.cameraOpen;
 $('pointCount').textContent=current.selected?'Object confirmed':region?'Region selected':`${include.length} points`;
 $('hint').hidden=!!region||!!include.length||running||!!current.selected;
}
function draw(){
 const c=$('marks'),rect=$('stage').getBoundingClientRect();c.width=Math.max(1,rect.width*devicePixelRatio);c.height=Math.max(1,rect.height*devicePixelRatio);const context=c.getContext('2d');context.scale(devicePixelRatio,devicePixelRatio);
 const box=drawing?strokeBounds():region;
 if(box){const [x0,y0,x1,y1]=box;context.strokeStyle='#ff4238';context.lineWidth=3;context.strokeRect(x0*rect.width,y0*rect.height,(x1-x0)*rect.width,(y1-y0)*rect.height);}
 update();
}
function strokeBounds(){
 if(!stroke.length)return null;
 const xs=stroke.map(p=>p[0]),ys=stroke.map(p=>p[1]);return [Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)];
}
new ResizeObserver(draw).observe($('stage'));$('frame').onload=draw;$('camera').hidden=true;$('result').hidden=true;
function point(event){const rect=$('marks').getBoundingClientRect();return [Math.min(1,Math.max(0,(event.clientX-rect.left)/rect.width)),Math.min(1,Math.max(0,(event.clientY-rect.top)/rect.height))];}
$('marks').onpointerdown=event=>{if(busy||current.running||(mode==='camera'&&!current.frozen))return;event.preventDefault();const p=point(event);if(tool==='region'){drawing=true;stroke=[p];region=null;include=[];$('marks').setPointerCapture(event.pointerId);}else(tool==='include'?include:exclude).push(p);draw();};
$('marks').onpointermove=event=>{if(drawing){stroke.push(point(event));draw();}};
$('marks').onpointerup=event=>{if(!drawing)return;stroke.push(point(event));drawing=false;const [x0,y0,x1,y1]=strokeBounds();region=x1-x0>.015&&y1-y0>.015?[x0,y0,x1,y1]:null;stroke=[];draw();message(region?'Object box ready':'Draw a larger box',region?'Check that the box encloses one entire object, then find it.':'Drag from one corner of the object to the opposite corner.');};
$('marks').onpointercancel=()=>{drawing=false;stroke=[];draw();};
for(const id of ['region','include','exclude'])$(id).onclick=()=>{tool=id;for(const other of ['region','include','exclude'])$(other).classList.toggle('active',other===id);};
$('region').textContent='Box whole object';$('hint').textContent='Drag a box around one whole object';
$('clear').onclick=()=>{clearSelection();message('Choose a target','Draw around the intended object.');};
function applyState(value){
 if(value.source==='camera'&&value.cameraOpen===false){current={...value};$('frame').hidden=true;}
 if(value.image){current={...value};lastSequence=value.sequence;$('frame').src=value.image;$('frame').hidden=false;}else current={...current,...value};
 $('sourceTitle').textContent=`${current.source==='camera'?'CAMERA':'VIDEO'} / ${current.sourceName||'native source'}`;
 $('badge').textContent=(current.state||'ready').toUpperCase();$('sourceMeta').textContent=`${current.tracker==='stride-whole'?'WHOLE OBJECT':current.tracker==='stride-joint'?'STRIDE · JOINT + ASSIGN + CORRECT':current.processingMode==='accuracy'?'ACCURACY FIRST':current.processingMode==='live'?'LIVE · LATEST IMAGE':'Android native'} · processed ${(current.seconds||0).toFixed(1)} sec${current.duration?' / '+current.duration.toFixed(1):''}${current.analysisSeconds!==undefined?' · analysis '+current.analysisSeconds.toFixed(1)+' sec':''} · ${current.width||0} × ${current.height||0}`;
 $('progress').hidden=!current.duration;$('progress').value=current.duration?100*current.seconds/current.duration:0;
 const titles={tracking:'Following with EdgeTAM target memory',searching:'Playback continues — background lookup',uncertain:'Target uncertain — memory protected',complete:'Video complete',preview:'Native camera preview',frozen:'Choose a target in this frame','target selected':'Target confirmed'};
 if(!busy)message(current.tracker==='stride-whole'&&current.state==='tracking'?'Following the selected object':current.tracker==='stride-joint'&&current.state==='tracking'?'Following two objects':titles[current.state]||'Native service ready',current.detail||'');
 $('metrics').hidden=!current.modelUpdates;$('metrics').innerHTML=`<div><strong>${current.modelMs||0}</strong><small>LAST MODEL MS</small></div><div><strong>${current.memoryFrames||0}</strong><small>MEMORY FRAMES</small></div>`;
 reselect.hidden=!current.uncertain;$('download').hidden=!current.resultReady;$('download').textContent='↓ Download processed video';$('download').href='/api/native/result.mp4?download=1';$('download').download='focus-native-result.mp4';report.hidden=!current.modelUpdates;
 if(!current.resultReady)$('result').hidden=true;
 if(current.resultReady&&$('output').getAttribute('data-run')!==current.runId){$('output').src='/api/native/result.mp4?run='+encodeURIComponent(current.runId);$('output').setAttribute('data-run',current.runId);$('result').hidden=false;}draw();
}
async function operation(title,work){if(busy)return;busy=true;update();message(title);try{return await work();}catch(error){message('Action unavailable',error.message);}finally{busy=false;update();}}
async function openSource(kind,file=null){return operation(kind==='camera'?'Opening native camera':'Preparing video in Android',async()=>{
 const name=file?file.name:kind==='test'?'pepper-cans.mp4':'Camera2';const state=await api(`/api/native/source?kind=${kind}&name=${encodeURIComponent(name)}`,{method:'POST',body:file||''});clearSelection();current={};lastSequence=-1;applyState(state);
 });}
function showMode(next){
 mode=next;
 $('videoMode').classList.toggle('active',next==='video');$('cameraMode').classList.toggle('active',next==='camera');
 $('videoTools').hidden=next!=='video';$('cameraTools').hidden=next!=='camera';
}
async function switchMode(next){
 if(busy||current.running)return;
 showMode(next);processingMode.value='whole';$('region').click();clearSelection();
 if(next==='video')await openSource('test');
 else if(!current.cameraOpen)await openSource('camera');
 update();
}
$('videoMode').onclick=()=>switchMode('video');$('cameraMode').onclick=()=>switchMode('camera');
$('useTest').textContent='Use pepper-can example';$('useTest').onclick=()=>openSource('test');$('uploadButton').onclick=()=>$('uploadVideo').click();
$('uploadVideo').onchange=async()=>{const file=$('uploadVideo').files[0];if(file)await openSource('upload',file);$('uploadVideo').value='';};
$('openCamera').textContent='Open camera';$('openCamera').onclick=()=>openSource('camera');
$('freeze').onclick=()=>operation('Freezing native frame',async()=>{applyState(await control(current.frozen?'preview':'freeze'));clearSelection();});
$('find').onclick=()=>operation('Finding objects in Android',async()=>{
 const useBox=region && (processingMode.value==='whole'||!include.length);
 const prompts=include.slice(-3).map(([x,y])=>[x,y,x,y]);
 const result=await control('find',useBox?{box:region,exclude}:{prompts,exclude});applyState(result.snapshot);$('choices').replaceChildren();if(!result.choices.length){message('No clear object found','Draw more tightly or add an include point.');return;}
 for(const choice of result.choices){const button=document.createElement('button'),image=document.createElement('img'),text=document.createElement('span');image.src=choice.image;image.alt=`Candidate ${choice.index+1}`;text.textContent=`Choose object ${choice.index+1}`;button.append(image,text);button.onclick=()=>operation('Confirming target',async()=>{applyState(await control('select',{index:choice.index}));$('candidateDialog').hidden=true;clearSelection();});$('choices').append(button);}
 $('candidateDialog').hidden=false;message('Choose one object','Tap the intended highlighted object.');
});
$('closeChoices').onclick=()=>{$('candidateDialog').hidden=true;};
const processingMode=document.createElement('select');processingMode.id='processingMode';processingMode.className='secondary wide';processingMode.setAttribute('aria-label','Tracking mode');
processingMode.innerHTML='<option value="whole">Whole object &middot; red box + hidden exclusion</option><option value="adaptive">STRIDE · whole objects · adaptive video</option><option value="joint">STRIDE · two similar objects · sequential video</option><option value="live">Live playback · latest image + MP4</option><option value="accuracy">Accuracy first · sequential + MP4 export</option>';
processingMode.onchange=()=>{if(processingMode.value==='whole'){tool='region';for(const id of ['region','include','exclude'])$(id).classList.toggle('active',id==='region');clearSelection();}update();};
$('run').before(processingMode);$('run').innerHTML='Start tracking <span>↗</span>';
$('run').onclick=()=>operation('Starting local tracking',async()=>{clearSelection();applyState(await control('start',{mode:processingMode.value,tracker:processingMode.value==='whole'?'stride-whole':['adaptive','joint'].includes(processingMode.value)?'stride-joint':'edgetam-memory'}));});
$('stop').onclick=()=>operation('Stopping native processing',async()=>{applyState(await control(current.source==='camera'?'closeCamera':'stop'));});
const reselect=document.createElement('button');reselect.id='reselectTarget';reselect.className='secondary wide';reselect.textContent='Freeze and confirm the original target';reselect.hidden=true;$('stop').before(reselect);
const report=document.createElement('a');report.className='secondary wide';report.textContent='↓ Download run report';report.href='/api/native/diagnostics';report.download='focus-native-run.json';report.hidden=true;$('download').after(report);
reselect.onclick=()=>operation('Freezing current native frame',async()=>{applyState(await control('freeze'));clearSelection();message('Confirm the original target','Draw around it and choose the correct candidate.');});
$('run').before($('find'));
window.addEventListener('pagehide',()=>{polling=false;});
(async()=>{
 try{for(;;){const status=await api('/api/status');if(status.state==='error')throw Error(status.error);if(status.state==='ready')break;message('Loading on-tablet model','Android is preparing the inference runtime.');await new Promise(resolve=>setTimeout(resolve,1000));}ready=true;const state=await api('/api/native/state');if(state.image||state.source==='camera'){showMode(state.source==='camera'?'camera':'video');applyState(state);}else await openSource('test');
 while(polling){try{applyState(await api(`/api/native/state?after=${lastSequence}`));}catch(error){message('Native connection interrupted',error.message);}await new Promise(resolve=>setTimeout(resolve,150));}
 }catch(error){message('Local service unavailable',error.message+' Open the Focus Local icon again.');}
})();
