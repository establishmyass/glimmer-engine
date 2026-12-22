// A browser-local IndexedDB store supports images and video well beyond
// localStorage's small quota. With storage blocked the current tab still works.
import {notice} from './ui.js';
const memory=new Map();
let db;
export async function openStore(){
  try {
    db=await new Promise((resolve,reject)=>{
      const request=indexedDB.open('glimmer-local',1);
      request.onupgradeneeded=()=>request.result.createObjectStore('chats',{keyPath:'id'});
      request.onsuccess=()=>resolve(request.result);
      request.onerror=()=>reject(request.error);
    });
    const items=await transaction('readonly',s=>s.getAll());
    for(const item of items)memory.set(item.id,item);
  } catch {
    db=null;notice('Browser storage is unavailable. Chats will stay in this tab only.');
  }
}
function transaction(mode,fn) {
  return new Promise((resolve,reject)=>{
    const tx=db.transaction('chats',mode),req=fn(tx.objectStore('chats'));
    tx.oncomplete=()=>resolve(req.result);
    tx.onabort=tx.onerror=()=>reject(tx.error);
  });
}
export const list=()=>Array.from(memory.values()).sort((a,b)=>b.date-a.date);
export function save(chat){
  if(!chat.messages.length)return;
  chat.date=Date.now();
  memory.set(chat.id,chat);
  if(db)transaction('readwrite',s=>s.put(chat)).catch(()=>notice('This chat could not be saved. Check browser storage space.'));
}
export function removeChat(id) {
  if(id)memory.delete(id);else memory.clear();
  if(db)transaction('readwrite',s=>id?s.delete(id):s.clear()).catch(()=>notice('Could not delete the saved chat.'));
}
