import {$,el,icon,button,copy,notice,initArt} from './ui.js';
import {list,openStore,save,removeChat} from './store.js';
import {markdown} from './render.js';

initArt();
const narrow=matchMedia('(max-width:930px)');
const defaults={temperature:1,top_p:.95,top_k:64,max_tokens:4096,system:'',effort:'medium',seed:'',draft:'auto'};
const settings={...defaults};
try { Object.assign(settings,JSON.parse(localStorage.getItem('glimmer.settings')||'{}')); } catch {}
let chat=blank(),attachments=[],pending=null,reading=0,autoScroll=true,engineState={},engineBusy=false;
let editing=null,thumbnails=[],counterTimer,counterController;
const prompt=$('prompt'), thread=$('thread'),send=$('send');
const label={direct:'Direct',low:'Low',medium:'Medium',high:'High',xhigh:'Extra high'};
function blank(){
  // LAN HTTP does not expose randomUUID in all browsers.
  const id=crypto.randomUUID?.() ?? Array.from(crypto.getRandomValues(new Uint8Array(16)),
    b=>b.toString(16).padStart(2,'0')).join('');
  return {id,title:'New chat',messages:[],date:Date.now()};
}
function storeSettings(){
  try { localStorage.setItem('glimmer.settings',JSON.stringify(settings)); } catch {}
}
function theme(dark) {
  document.documentElement.dataset.theme=dark?'dark':'light';
  icon($('theme'),dark?'sun':'moon',dark?'Use light mode':'Use dark mode');
}
theme(settings.dark??matchMedia('(prefers-color-scheme:dark)').matches);
$('theme').onclick=()=>{
  settings.dark=document.documentElement.dataset.theme!=='dark';
  theme(settings.dark);storeSettings();
};
function updateSettings(){
  Object.keys(defaults).forEach(k=>{
    $(k).value=settings[k];
    if($(k+'-val'))$(k+'-val').value=Number(settings[k]).toFixed(2);
  });
  $('effort-name').textContent=label[settings.effort];
}
updateSettings();
for(const k in defaults) {
  const input=$(k);
  input.oninput=()=>{
    if(!input.validity.valid || input.value==='' && !['system','seed'].includes(k))return;
    settings[k]=['system','effort','draft'].includes(k) || input.value===''?input.value:Number(input.value);
    if($(k+'-val'))$(k+'-val').value=Number(settings[k]).toFixed(2);
    if(k==='effort')$('effort-name').textContent=label[input.value];
    storeSettings();
    if(k==='system'||k==='effort')updateCounter();
  };
  input.onblur=()=>{if(!input.validity.valid||!input.value)input.value=settings[k];};
}
$('defaults').onclick=()=>{Object.assign(settings,defaults);updateSettings();storeSettings();updateCounter();};
function sidebar(open){
  $('layout').classList.toggle('collapsed',!open);
  $('shade').hidden=!narrow.matches||!open;
}
sidebar(!narrow.matches);
narrow.onchange=()=>sidebar(!narrow.matches);
$('expand').onclick=()=>sidebar(true);
$('collapse').onclick=$('shade').onclick=()=>sidebar(false);
function drawer(tab) {
  $('drawer-title').textContent=tab==='tuning'?'Settings':'Engine monitor';
  for(const btn of document.querySelectorAll('.tabs button')) {
    btn.classList.toggle('selected',btn.dataset.tab===tab);
    $(btn.dataset.tab).hidden=btn.dataset.tab!==tab;
  }
  if(tab==='hardware'){status();statistics();}
  if(!$('drawer').open)$('drawer').showModal();
}
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>drawer(b.dataset.tab));
$('settings').onclick=()=>drawer('tuning');
$('model').onclick=$('engine').onclick=()=>drawer('hardware');
document.querySelectorAll('dialog').forEach(d=>{
  const close=d.querySelector('.close');if(close)close.onclick=()=>d.close();
  d.onclick=e=>{
    if(e.target!==d)return;
    const r=d.getBoundingClientRect();
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)d.close('cancel');
  };
});
$('endpoint').textContent=location.origin+'/v1';
$('copy-url').onclick=()=>copy($('endpoint').textContent,$('copy-url'));
function metrics(dest,pairs) {
  const rows=pairs.filter(([,v])=>v!=null).map(([k,v])=>{
    const row=el('div','row metric');
    row.append(el('span','',k),el('strong','',String(v)));
    return row;
  });
  dest.replaceChildren(...rows);
}
function latency(ms) {
  if(ms==null)return null;
  if(ms<1000)return ms.toFixed(1)+' ms';
  if(ms<60000)return (ms/1000).toFixed(2)+' s';
  return Math.floor(ms/60000)+' min '+Math.floor(ms%60000/1000)+' s';
}
function statistics() {
  const last=chat.messages.findLast(m=>m.timings);
  if(!last){$('stats').textContent='Send a message to see timing and token counts.';return;}
  const t=last.timings,u=last.usage;
  metrics($('stats'),[
    ['Prompt',u.prompt_tokens.toLocaleString()+' tokens'],
    ['Cached prefix',u.prompt_tokens_details.cached_tokens.toLocaleString()+' tokens'],
    ['Restored from RAM',t.ram_cache_tokens?t.ram_cache_tokens.toLocaleString()+' tokens':null],
    ['From shared prompt',t.forked_tokens?t.forked_tokens.toLocaleString()+' tokens':null],
    ['Mixed precision',t.fast_prefill_tokens?t.fast_prefill_tokens.toLocaleString()+' prompt tokens':null],
    ['Sparse prefill',t.sparse_prefill_tokens?t.sparse_prefill_tokens.toLocaleString()+' tokens (experimental)':null],
    ['Visual input',u.prompt_tokens_details.visual_tokens?u.prompt_tokens_details.visual_tokens.toLocaleString()+' tokens':null],
    ['Vision cache',u.prompt_tokens_details.cached_visual_tokens?u.prompt_tokens_details.cached_visual_tokens.toLocaleString()+' tokens':null],
    ['Media processing',t.vision_ms?(t.vision_ms/1000).toFixed(2)+' s':null],
    ['Generated',u.completion_tokens.toLocaleString()+' tokens'],
    ['Reasoning',u.completion_tokens_details.reasoning_tokens.toLocaleString()+' tokens'],
    ['Queue',t.queue_ms>=1?latency(t.queue_ms):null],
    ['Waiting for VRAM',t.memory_wait_ms>=1?latency(t.memory_wait_ms):null],
    ['Peak batch',t.peak_batch>1?t.peak_batch+' sessions':null],
    ['Shared prompt work',t.batched_prompt_tokens?t.batched_prompt_tokens.toLocaleString()+' tokens':null],
    ['Model load',t.load_ms?latency(t.load_ms):null],
    ['First token',latency(t.first_token_ms)],
    ['First text',latency(t.first_text_ms)],
    ['Prompt speed',t.prompt_tokens_per_second?t.prompt_tokens_per_second.toFixed(1)+' tok/s':'Fully cached'],
    ['Decode speed',t.tokens_per_second.toFixed(1)+' tok/s'],
    ['Verified blocks',t.draft_blocks||null],
    ['Prompt lookup',t.lookup_blocks?t.lookup_tokens.toLocaleString()+' tokens':null],
    ['Repeated output',t.repeat_tokens?t.repeat_tokens.toLocaleString()+' tokens':null],
    ['Tool predictions',t.tool_draft_tokens?t.tool_draft_tokens.toLocaleString()+' tokens':null],
    ['Tokens per block',t.draft_blocks?t.tokens_per_block.toFixed(2):null],
    ['Total time',latency(t.elapsed_ms??t.total_ms)]]);
}
async function api(path,body) {
  const r=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{cache:'no-store'});
  const obj=await r.json();
  if(!r.ok||obj.error)throw Error(obj.error?.message||'Request failed');
  return obj;
}
async function status() {
  try {
    const lastCapacity=engineState.context,lastSparse=engineState.sparse_prefill,lastFast=engineState.fast_prefill;
    const s=engineState=await api('/api/status');
    const loaded=s.state==='loaded';
    $('draft').disabled=!s.draft_available;
    $('draft-note').textContent=s.draft_available?
      'DFlash-2 proposes several tokens at once. Glimmer checks every prediction before it appears.':
      s.draft_mode==='off'?'DFlash-2 is disabled on this server.':'The optional DFlash-2 assistant is unavailable.';
    $('status-dot').dataset.state=s.state;
    $('model').title='Model '+s.state+' · Open engine monitor';
    $('device').textContent=(s.device||'CUDA GPU').replace(/^NVIDIA GeForce /,'');
    $('gpu-name').textContent=s.device||'Local GPU';
    const used=(s.vram_total-s.vram_free)/2**30;
    const memory=s.vram_total?used.toFixed(1)+' / '+(s.vram_total/2**30).toFixed(1)+' GiB':null;
    $('vram').value=s.vram_total?(1-s.vram_free/s.vram_total)*100:0;
    $('memory').textContent=memory||'VRAM unavailable';
    $('temp').textContent=s.temperature_c?s.temperature_c+'°C':'';
    const state=s.state[0].toUpperCase()+s.state.slice(1);
    metrics($('metrics'),[
      ['Model',state],['Vision encoder',s.vision_loaded?'Loaded':'On demand'],
      ['DFlash-2',s.draft_loaded?'Loaded':s.draft_available?'On demand':'Unavailable'],
      ['GPU utilization',s.gpu_percent!=null?s.gpu_percent+'%':null],['Memory',memory],
      ['Temperature',s.temperature_c?s.temperature_c+' °C':null],['Board power',s.watts!=null?Math.round(s.watts)+' W':null],
      ['KV cache',s.kv_bytes!=null?((s.physical_kv_bytes??s.kv_bytes)/2**20).toLocaleString(undefined,{maximumFractionDigits:0})+' MiB'+(s.paged_kv?' · paged':''):s.cached_tokens.toLocaleString()+' tokens'],
      ['Saved by sharing',s.shared_kv_bytes?(s.shared_kv_bytes/2**20).toLocaleString(undefined,{maximumFractionDigits:0})+' MiB':null],
      ['Cached tokens',s.slots?.length?s.slots.reduce((sum,slot)=>sum+slot.cached_tokens,0).toLocaleString():null],
      ['Parked chats',s.parked_sessions?s.parked_sessions+' in '+(s.parked_bytes/2**30).toFixed(2)+' GiB RAM':null],
      ['Previous prompt',s.ram_cache_tokens?s.ram_cache_tokens.toLocaleString()+' tokens in '+(s.ram_cache_bytes/2**20).toLocaleString(undefined,{maximumFractionDigits:0})+' MiB RAM':s.ram_cache?'Empty':null],
      ['Idle prefix',s.idle_cache_tokens?s.idle_cache_tokens.toLocaleString()+' tokens in '+(s.idle_cache_bytes/2**20).toLocaleString(undefined,{maximumFractionDigits:0})+' MiB RAM':null],
      ['Edit checkpoints',s.checkpoint_bytes?(s.checkpoint_bytes/2**20).toLocaleString()+' MiB RAM':null],
      ['Saved windows',s.host_window_bytes?(s.host_window_bytes/2**20).toLocaleString()+' MiB RAM':null],
      ['Idle timeout',s.idle_timeout?s.idle_timeout%60===0?(s.idle_timeout/60)+' min':s.idle_timeout+' s':null],
      ['Active requests',s.parallel!=null?s.active+' / '+s.parallel:s.queued],
      ['Waiting for VRAM',s.memory_waiting?String(s.memory_waiting):null],
      ['Waiting for a document',s.waiting_for_source?String(s.waiting_for_source):null],
      ['Waiting',s.waiting!=null?s.waiting+' / '+s.queue_limit:null],
      ['Replies served',s.totals?.completed?s.totals.completed.toLocaleString():null],
      ['Output while busy',s.totals?.completed?s.totals.tokens_per_busy_second.toFixed(1)+' tok/s':null],
      ['Queue full',s.totals?.queue_full?s.totals.queue_full.toLocaleString():null]]);
    $('power').textContent=loaded?'Unload model':'Load model';
    $('power').disabled=engineBusy||s.queued>0||!!pending;
    $('capacity').disabled=$('power').disabled;
    $('prefill-mode').disabled=!!pending;
    const prefill=s.sparse_prefill?(s.fast_prefill?'Sparse + fast':'Sparse'):(s.fast_prefill?'Fast':'Full');
    $('prefill-default').textContent='Server default · '+prefill;
    if(!engineBusy) {
      const custom=$('custom-capacity');
      custom.hidden=s.context===262144||s.context===1048576;
      if(!custom.hidden) {
        custom.value=s.context;
        custom.textContent=s.context.toLocaleString()+' tokens';
      }
      $('capacity').value=s.context;
    }
    if(lastCapacity&&(lastCapacity!==s.context||lastSparse!==s.sparse_prefill||lastFast!==s.fast_prefill))updateCounter();
    $('clear').disabled=$('power').disabled||!largestCache(s);
    $('state-description').textContent=loaded?
      'Unload to release GPU memory. Your saved conversations will stay here.':
      'Send a message to load the model automatically, or load it here.';
    $('privacy').textContent=loaded?'Runs locally · Chats stay in this browser':
      s.state==='unloaded'?'Local model loads on first message':'Model '+s.state+'…';
  } catch {
    $('privacy').textContent='Server disconnected · Restart Glimmer to reconnect';
    $('status-dot').dataset.state='offline';
    $('power').disabled=$('clear').disabled=$('capacity').disabled=true;
  }
}
function largestCache(s){
  return s.largest_cached_tokens??Math.max(s.cached_tokens,s.idle_cache_tokens||0,s.ram_cache_tokens||0);
}
async function control(action,context) {
  engineBusy=true;
  $('power').disabled=$('clear').disabled=$('capacity').disabled=true;
  $('state-description').textContent='Working…';
  try{await api('/api/engine',{action,context});}
  catch(e){$('state-description').textContent=e.message;alert(e.message);}
  finally{engineBusy=false;await status();}
}
$('power').onclick=()=>control(engineState.state==='loaded'?'unload':'load');
$('clear').onclick=()=>control('clear');
$('capacity').onchange=()=>{
  const next=Number($('capacity').value);
  if(next<largestCache(engineState)&&!window.confirm(
    'Switching will clear cached prompts that exceed this window. Saved conversations will stay here. Continue?')) {
    $('capacity').value=engineState.context;
    return;
  }
  control('context',next);
};
setInterval(()=>{if(!document.hidden)status();},3000);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)status();});
status();
function confirmDelete(item) {
  if(pending)return notice('Stop the current answer first.');
  if(reading)return;
  const dialog=$('confirm');
  $('confirm-title').textContent=item?'Delete this chat?':'Delete all chats?';
  $('confirm-text').textContent=(item?'“'+item.title+'” and its attachments':'All chats and attachments')+
    ' will be removed from this browser. This cannot be undone.';
  dialog.returnValue='cancel';
  dialog.onclose=()=>{
    if(dialog.returnValue!=='ok')return;
    removeChat(item?.id);
    if(!item||item.id===chat.id)switchChat(blank());
    else history();
  };
  dialog.showModal();
}
function history() {
  const search=$('search').value.trim().toLowerCase(),box=$('history');
  const all=list();
  $('clear-list').hidden=!all.length;
  const items=all.filter(c=>!search||c.title.toLowerCase().includes(search)||c.messages.some(m=>m.text.toLowerCase().includes(search)));
  box.replaceChildren();
  if(!items.length)box.append(el('div','blank',search?'No matching chats':'Your chats will appear here.'));
  for(const item of items) {
    const row=el('div','history-item'+(chat.id===item.id?' main':''));
    const b=el('button','',item.title);
    b.title=item.title;b.onclick=()=>switchChat(item);
    row.append(b,button('trash','Delete chat',()=>confirmDelete(item)));
    box.append(row);
  }
}
function switchChat(next){
  if(pending)return notice('Stop the current answer first.');
  if(reading)return notice('Please wait for the file to finish loading.');
  chat=next;attachments=[];editing=null;
  prompt.value='';$('search').value='';
  if(narrow.matches)sidebar(false);
  autoScroll=true;
  render();history();updateComposer();scrollDown();
  prompt.focus();
}
$('clear-list').onclick=()=>confirmDelete(null);
$('search').oninput=history;
$('new').onclick=()=>switchChat(blank());
$('export').onclick=()=>{
  const source=chat.messages.map(m=>'## '+(m.role==='user'?'You':'Glimmer')+'\n\n'+
    (m.files||[]).map(f=>'Attachment — '+f.name+'\n\n').join('')+m.text).join('\n\n');
  const a=el('a');
  a.href=URL.createObjectURL(new Blob([source],{type:'text/markdown'}));
  a.download='glimmer-'+chat.id.slice(0,8)+'.md';
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
};

function thumbnail(f,remove){
  const wrap=el('div','attachment');
  const b=el('button','file');b.title=f.name;
  if(f.kind==='text')b.append(icon(el('i'),'file'));
  else {
    const media=el(f.kind==='image'?'img':'video');
    media.src=f.data;
    if(f.kind==='image')media.alt=f.name;
    else {media.muted=true;media.preload='metadata';}
    b.append(media);
  }
  b.append(el('span','name',f.name));
  b.onclick=()=>{
    const container=$('preview-body');
    const node=el(f.kind==='image'?'img':f.kind==='video'?'video':'pre');
    if(f.kind==='text')node.textContent=f.data;
    else {node.src=f.data;node.controls=true;node.alt=f.name;}
    container.replaceChildren(node);$('preview').showModal();
    $('preview').onclose=()=>container.replaceChildren();
  };
  wrap.append(b);
  if(remove)wrap.append(button('close','Remove '+f.name,remove));
  return wrap;
}
function updateComposer() {
  prompt.style.height='0';
  prompt.style.height=prompt.scrollHeight+'px';
  send.disabled=!pending && (reading>0 || (!prompt.value.trim()&&!attachments.length));
  $('attach').disabled=!!pending||reading>0;
  $('editing').hidden=!editing;
  if(thumbnails.length!==attachments.length||attachments.some((file,i)=>file!==thumbnails[i])) {
    $('attachments').replaceChildren(...attachments.map((file,i)=>thumbnail(file,()=>{
      attachments.splice(i,1);updateComposer();
    })));
    thumbnails=attachments.slice();
  }
  updateCounter();
}
$('prefill-mode').onchange=updateCounter;
function updateCounter() {
  clearTimeout(counterTimer);counterController?.abort();
  const counter=$('counter'),n=prompt.value.length;
  counter.classList.remove('warning');
  counter.title='';
  counter.textContent=reading?'Reading…':n>600?n.toLocaleString()+' chars':'';
  if(reading||pending||(!n&&!attachments.length))return;
  if(n<=600&&!attachments.length&&!chat.messages.length)return;
  // Avoid decoding a video each time the user presses a key.
  const history=editing?chat.messages.slice(0,editing.index):chat.messages;
  if(attachments.some(f=>f.kind!=='text')||history.some(m=>m.files?.some(f=>f.kind!=='text')))return;
  counterTimer=setTimeout(async()=>{
    const user={role:'user',text:prompt.value.trim(),files:attachments};
    const options=payload([...history,user]);
    const {signal}=counterController=new AbortController();
    try {
      const r=await fetch('/api/tokenize',{method:'POST',headers:{'Content-Type':'application/json'},
        signal,body:JSON.stringify({...options,return_tokens:false})});
      if(!r.ok)return;
      const {count}=await r.json();
      if(signal.aborted)return;
      const media=options.messages.some(m=>Array.isArray(m.content)&&m.content.some(p=>p.type!=='text'));
      const sparse=!media&&(options.sparse_prefill??engineState.sparse_prefill)&&count>=43008;
      const fast=!media&&(options.fast_prefill??engineState.fast_prefill)&&count>=26624;
      counter.textContent=(sparse?'Sparse · ':'')+(fast?'Fast · ':'')+count.toLocaleString()+' tokens';
      const limit=engineState.context;
      counter.title=limit?count.toLocaleString()+' of '+limit.toLocaleString()+' context tokens including history':'Prompt including history';
      if(count>=limit&&count<1048576)counter.title+=' · Select 1M in Engine → Context window';
      counter.classList.toggle('warning',count>=limit);
    }catch{}
  },380);
}
async function attach(files){
  if(pending||reading)return;
  reading++;updateComposer();
  try {
    for(const file of files) {
      const kind=file.type.startsWith('image/')?'image':file.type.startsWith('video/')?'video':'text';
      if(attachments.length>=16)throw Error('Attach up to 16 files at a time.');
      if(file.size>44*1024*1024 || kind==='text'&&file.size>32*1024*1024)throw Error('Use media up to 44 MiB. The text budget is 32 MiB including conversation history.');
      if(kind==='text' && !file.type.startsWith('text/') && !/\.(md|txt|tex|js|jsx|ts|tsx|mjs|c|cc|cpp|h|hpp|cuh?|rs|go|py|rb|java|jsonl?|yml|yaml|css|html|xml|csv|log|sh|toml|sql|swift)$/i.test(file.name))
        throw Error('Choose a supported image, video or UTF-8 text file.');
      const data=kind==='text'?await file.text():await new Promise((resolve,reject)=>{
        const reader=new FileReader();
        reader.onload=()=>resolve(reader.result);reader.onerror=()=>reject(reader.error);reader.readAsDataURL(file);
      });
      if(kind==='text'&&data.includes('\0'))throw Error('Expected UTF-8 text.');
      attachments.push({name:file.name,data,kind});
    }
  } catch(e){notice(e.message);}
  finally{reading--;updateComposer();prompt.focus();}
}
$('attach').onclick=()=>$('files').click();
$('files').onchange=()=>{attach(Array.from($('files').files));$('files').value='';};
document.addEventListener('paste',e=>{
  if(e.clipboardData?.files.length&&!document.querySelector('dialog[open]')) {
    e.preventDefault();attach(e.clipboardData.files);
  }
});
let dragDepth=0;
document.addEventListener('dragenter',e=>{
  if(e.dataTransfer.types.includes('Files')){dragDepth++;$('drop').hidden=false;}
});
document.addEventListener('dragover',e=>e.preventDefault());
document.addEventListener('dragleave',()=>{dragDepth=Math.max(0,dragDepth-1);if(!dragDepth)$('drop').hidden=true;});
document.addEventListener('drop',e=>{
  e.preventDefault();dragDepth=0;$('drop').hidden=true;
  if(!document.querySelector('dialog[open]'))attach(e.dataTransfer.files);
});
const ideas={
  code:'Write a Python script that finds duplicate files by content. Include a dry-run mode and a few tests.',
  media:'Describe the image and point out the most important details.',
  ideas:'Help me brainstorm five small projects I could build over a weekend. Ask me about my interests first.',
  explain:'Explain how a GPU runs a neural network. Use a small numerical example.'
};
document.querySelectorAll('.suggest').forEach(b=>b.onclick=()=>{
  const kind=b.dataset.suggest;
  prompt.value=ideas[kind];updateComposer();prompt.focus();
  if(kind==='media')$('files').click();
});

function scrollDown() {
  if(autoScroll){thread.scrollTop=thread.scrollHeight;$('jump').hidden=true;}
}
thread.addEventListener('scroll',()=>{
  autoScroll=thread.scrollHeight-thread.scrollTop-thread.clientHeight<85;
  $('jump').hidden=autoScroll;
},{passive:true});
$('jump').onclick=()=>{autoScroll=true;scrollDown();};
function edit(i,retry=false){
  if(pending||reading)return;
  const m=chat.messages[i];
  const saved=editing?.saved||{text:prompt.value,attachments};
  editing={index:i,retry,saved};
  prompt.value=m.text;attachments=[...(m.files||[])];
  updateComposer();prompt.focus();
  if(retry)submit();
}
function cancelEdit(){
  if(!editing||reading)return;
  prompt.value=editing.saved.text;attachments=editing.saved.attachments;
  editing=null;updateComposer();prompt.focus();
}
$('cancel-edit').onclick=cancelEdit;
function userText(value){
  const box=el('div','user-text');
  if(value.length<=8192){box.textContent=value;return box;}
  // Keep a million-token paste out of layout while streaming. Copy, edit,
  // history and inference all use the original message.
  const content=el('div'),more=el('button','show-message');
  const preview=value.slice(0,640).replace(/[\uD800-\uDBFF]$/,'')+'\n…\n'+
    value.slice(-640).replace(/^[\uDC00-\uDFFF]/,'');
  function display(full){
    content.textContent=full?value:preview;
    more.textContent=full?'Show less':'Show full message · '+value.length.toLocaleString()+' characters';
    more.setAttribute('aria-expanded',String(full));
  }
  more.onclick=()=>display(more.getAttribute('aria-expanded')!=='true');
  display(false);
  box.append(content,more);
  return box;
}
function messageNode(m,i,active=false) {
  const user=m.role==='user';
  const parent=el('article','entry '+(user?'user':'assistant'));
  if(user){
    if(m.files?.length){
      const files=el('div','user-media');
      files.append(...m.files.map(f=>thumbnail(f)));
      parent.append(files);
    }
    if(m.text)parent.append(userText(m.text));
  }else {
    const head=el('div','row reply-name');
    const mark=el('span','mark'),img=el('img');
    img.src='/glimmer.svg';img.alt='';mark.append(img);
    head.append(mark,'Glimmer');parent.append(head);
    const body=el('div','markdown');
    if(m.text)markdown(body,m.text,true);
    parent.append(body);
    if(active)parent.append(el('div','phase','Preparing…'));
    if(m.error)parent.append(el('div','problem',m.error));
    if(m.finish==='length')parent.append(el('div','problem','Output limit reached. Increase the token limit or choose Direct.'));
    if(m.stopped)parent.append(el('div','muted','Stopped'));
  }
  if(!active) {
    const bar=el('div','actions');
    if(m.text){
      const b=button('copy','Copy message',()=>copy(m.text,b));bar.append(b);
    }
    if(user)bar.append(button('edit','Edit from here',()=>edit(i)));
    else if(i===chat.messages.length-1 && i>0){
      const retry=button('retry','Regenerate answer',()=>edit(i-1,true));
      retry.classList.add('retry');bar.append(retry);
    }
    if(m.timings) {
      const stat=el('button','',m.usage.completion_tokens.toLocaleString()+' tokens · '+
        m.timings.tokens_per_second.toFixed(1)+' tok/s · '+((m.timings.elapsed_ms??m.timings.total_ms)/1000).toFixed(1)+' s');
      stat.title='View performance';stat.onclick=()=>drawer('hardware');bar.append(stat);
    }
    parent.append(bar);
  }
  return parent;
}
function render(append=false){
  const empty=!chat.messages.length;
  $('main').classList.toggle('empty',empty);
  $('export').hidden=thread.hidden=empty;
  const entries=$('entries');
  if(append && entries.childElementCount===chat.messages.length-1){
    // Preserve highlighted code and loaded media across follow-up turns.
    entries.lastElementChild?.querySelector('.actions .retry')?.remove();
    entries.append(messageNode(chat.messages.at(-1),chat.messages.length-1));
  }else entries.replaceChildren(...chat.messages.map((m,i)=>messageNode(m,i)));
  document.title=(empty?'Local chat':chat.title)+' · Glimmer';
  if(empty)$('jump').hidden=true;
}

function payload(turns=chat.messages) {
  const messages=[];
  if(settings.system.trim())messages.push({role:'system',content:settings.system.trim()});
  for(const m of turns) {
    if(m.role==='assistant'&&!m.text)continue;
    let content=m.text;
    if(m.files?.length) {
      content=m.files.map(f=>{
        if(f.kind==='text')return {type:'text',text:'File '+f.name+'\n\n'+f.data+'\n\n'};
        const type=f.kind+'_url';
        return {type,[type]:{url:f.data}};
      });
      if(m.text)content.push({type:'text',text:m.text});
    }
    messages.push({role:m.role,content});
  }
  const direct=settings.effort==='direct';
  const data={model:'glimmer',messages,prompt_cache_key:chat.id,stream:true,glimmer_events:true,
    stream_options:{include_usage:true},reasoning_effort:direct?'low':settings.effort,direct};
  if(engineState.draft_available)data.draft=settings.draft;
  const mode=$('prefill-mode').value;
  if(mode!=='server'){
    data.sparse_prefill=mode==='sparse';
    data.fast_prefill=mode==='fast';
  }
  for(const k of ['temperature','top_k','top_p','max_tokens','seed'])
    if(settings[k]!=='')data[k]=settings[k];
  return data;
}

async function streamReply(signal,source,onItem) {
  const data=payload();
  if(source)data.prompt_cache_source=source;
  const body=JSON.stringify(data);
  // A UTF-16 code unit uses at most three bytes in UTF-8. Only measure
  // the encoded length when it could exceed the server's request limit.
  const limit=64*1024*1024;
  if(body.length*3>limit && new Blob([body]).size>limit)throw Error('This chat exceeds the 64 MiB request size. Start a new chat or use smaller files.');
  const r=await fetch('/v1/chat/completions',{
    method:'POST',headers:{'Content-Type':'application/json'},body,signal
  });
  if(!r.ok) {
    const obj=await r.json().catch(()=>({}));
    throw Error(obj.error?.message||'Local server returned '+r.status);
  }
  const reader=r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer='';
  for(;;) {
    const {done,value}=await reader.read();
    if(done)throw Error('The reply stream ended early.');
    buffer+=value;
    const lines=buffer.split('\n');
    buffer=lines.pop();
    for(const line of lines){
      if(!line.startsWith('data: '))continue;
      const data=line.slice(6).trim();
      if(data==='[DONE]')return;
      const item=JSON.parse(data);
      if(item.error)throw Error(item.error.message);
      onItem(item);
    }
  }
}
async function submit(){
  if(pending){pending.abort();return;}
  if(reading||(!prompt.value.trim()&&!attachments.length))return;
  const user={role:'user',text:prompt.value.trim(),files:attachments};
  const append=!editing;
  let restore=null,source=null;
  if(editing){
    const previous=chat.messages.slice(0,editing.index);
    if(editing.retry){
      chat.messages=previous;
      restore=editing.saved;
    }else{
      source=chat.id;
      chat={...blank(),messages:previous};
    }
    editing=null;
  }
  if(chat.title==='New chat'||!chat.messages.length){
    const title=(user.text||user.files[0].name).slice(0,1024).replace(/\s+/g,' ');
    chat.title=chat.messages.length?'Edit · '+title.slice(0,58):title.slice(0,64);
  }
  chat.messages.push(user);
  pending=new AbortController();
  prompt.value=restore?.text||'';attachments=restore?.attachments||[];
  autoScroll=true;render(append);updateComposer();
  icon(send,'stop','Stop generating');send.disabled=false;
  const answer={role:'assistant',text:''};
  const node=messageNode(answer,chat.messages.length,true);
  $('entries').append(node);
  const text=node.querySelector('.markdown'),phase=node.querySelector('.phase');
  const since=performance.now();
  let paint=0,label='Preparing…',promptStart=null;
  const tick=()=>{
    const elapsed=performance.now()-since;
    phase.textContent=label+(elapsed>2000?' · '+latency(elapsed):'');
    scrollDown();
  };
  const draw=()=>{paint=0;markdown(text,answer.text,false);tick();};
  const timer=setInterval(tick,500);
  scrollDown();
  try {
    const response=streamReply(pending.signal,source,item=>{
      if(item.glimmer){
        const {stage,current,total}=item.glimmer;
        if(stage==='draft')label='Loading DFlash-2';
        else if(stage==='vision_cached')label='Reusing visual tokens';
        else if(stage==='vision')label='Reading media · '+current+' / '+total;
        else if(stage==='prompt'){
          const now=performance.now();
          if(!promptStart)promptStart={time:now,count:current};
          const ms=now-promptStart.time;
          label='Reading prompt · '+current.toLocaleString()+' / '+total.toLocaleString();
          if(ms>=250&&current>promptStart.count)
            label+=' · '+Math.round(1000*(current-promptStart.count)/ms).toLocaleString()+' tok/s';
        }
        else label=(answer.text?'Writing':'Thinking')+(current?' · '+current.toLocaleString()+' tokens':'');
        tick();return;
      }
      if(item.usage){answer.usage=item.usage;answer.timings=item.timings;}
      const choice=item.choices?.[0];
      if(choice?.finish_reason)answer.finish=choice.finish_reason;
      if(choice?.delta?.content) {
        label='Writing';
        const first=!answer.text;
        answer.text+=choice.delta.content;
        // Show the first fragment immediately. Coalesce later chunks to
        // avoid repeatedly parsing a large Markdown reply in the same frame.
        if(first)draw();
        else if(!paint)paint=setTimeout(draw,answer.text.length>12000?150:answer.text.length>3000?50:16);
      }
    });
    // Start the request before cloning large attachments into IndexedDB.
    save(chat);history();
    await response;
  } catch(e) {
    if(e.name==='AbortError')answer.stopped=true;
    else answer.error=e.message||'The local engine stopped responding.';
  } finally {
    clearInterval(timer);clearTimeout(paint);
    chat.messages.push(answer);
    pending=null;save(chat);
    node.replaceWith(messageNode(answer,chat.messages.length-1));
    icon(send,'up','Send message');
    history();updateComposer();scrollDown();status();
    if(!narrow.matches)prompt.focus();
  }
}
send.onclick=submit;
prompt.oninput=updateComposer;
prompt.onkeydown=e=>{
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing) {
    e.preventDefault();if(!pending)submit();
  }
};
document.addEventListener('keydown',e=>{
  if(document.querySelector('dialog[open]'))return;
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k') {
    e.preventDefault();switchChat(blank());
  }else if(e.key==='Escape'){
    if(pending)pending.abort();
    else if(editing)cancelEdit();
    else if(narrow.matches)sidebar(false);
  }
});
await openStore();history();render();updateComposer();
