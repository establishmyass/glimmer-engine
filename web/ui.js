// Small, hand-drawn interface icons with a shared 24-unit stroke grid.
const icons = {
  panel:'M5 4h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V6q0-2 2-2M9 4v16',
  plus:'M12 5v14M5 12h14',
  search:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0M16 16l5 5',
  trash:'M3.5 6h17M9 6V3h6v3M6 6l1 14q0 1 1 1h8q1 0 1-1l1-14M10 10v7m4-7v7',
  gpu:'M2 6h20v12H2zM5 18v2h7v-2m3 2h3M12 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0M16 10h2m-2 4h2',
  arrow:'M6 18 18 6M7 6h11v11',
  down:'M6 9l6 6 6-6',
  up:'M12 20V4M5 11l7-7 7 7',
  export:'M12 15V3M7 8l5-5 5 5M4 13v6q0 2 2 2h12q2 0 2-2v-6',
  moon:'M20.5 15.1A9 9 0 0 1 8.9 3.5 9 9 0 1 0 20.5 15.1Z',
  sun:'M16.3 12a4.3 4.3 0 1 1-8.6 0 4.3 4.3 0 0 1 8.6 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M19 5l-1.5 1.5m-11 11L5 19',
  sliders:'M3 6h5m4 0h9M3 12h10m4 0h4M3 18h3m4 0h11M8 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0m5 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0m-7 6a2 2 0 1 0 4 0 2 2 0 1 0-4 0',
  clip:'m20.5 11.5-8.6 8.6a6.1 6.1 0 0 1-8.6-8.6l9-9a4.2 4.2 0 0 1 6 6l-9.1 9.1a2.1 2.1 0 0 1-3-3l8.2-8.2',
  think:'M12 5a3.5 3.5 0 0 0-6.9 1A4 4 0 0 0 3 12a4.5 4.5 0 0 0 2.8 7A3.5 3.5 0 0 0 12 18V5a3.5 3.5 0 0 1 6.9 1A4 4 0 0 1 21 12a4.5 4.5 0 0 1-2.8 7A3.5 3.5 0 0 1 12 18M5 6q0 2.5 2.5 3M12 13q4 0 4-3M5.8 19Q5 15 8.5 15M21 12h-2',
  code:'M7 6 1.8 12 7 18m10-12 5.2 6-5.2 6M14 4l-4 16',
  image:'M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2M3 17l6-6 3 3 4-5 5 5M9 7.5a1 1 0 1 1-2 0 1 1 0 1 1 2 0',
  bulb:'M9 17h6c0-3 4-4 4-8A7 7 0 1 0 5 9c0 4 4 5 4 8ZM10 21h4M9 9q0-2 2-3',
  book:'M12 6C9 4 6 4 2 4v15q6-1 10 1 4-2 10-1V4q-7 0-10 2v14',
  lock:'M7 10V7a5 5 0 1 1 10 0v3M6 10h12q2 0 2 2v7q0 2-2 2H6q-2 0-2-2v-7q0-2 2-2M12 14v3',
  close:'M6 6l12 12M6 18 18 6',
  copy:'M9 8h10q2 0 2 2v9q0 2-2 2H10q-2 0-2-2v-9q0-2 1-2M15 5q0-2-2-2H5Q3 3 3 5v9q0 2 2 2',
  retry:'M3 10A9 9 0 1 1 5 18M3 4v6h6',
  edit:'M4 16 16 4a2.5 2.5 0 0 1 4 4L8 20l-5 1 1-5M14 6l4 4',
  stop:'M6 6h12v12H6z',
  file:'M5 2h9l5 5v15H5zM13 2v6h6M9 12h6m-6 4h4',
  check:'M4 13l5 5L20 6'
};
export const $ = id => document.getElementById(id);
export function el(tag, cls='', text='') {
  const node=document.createElement(tag);
  if(cls)node.className=cls;
  if(text)node.textContent=text;
  return node;
}
export function icon(node,name,label) {
  const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('viewBox','0 0 24 24');
  svg.setAttribute('aria-hidden','true');
  svg.classList.add('ico');
  const path=document.createElementNS(svg.namespaceURI,'path');
  path.setAttribute('d',icons[name]);
  if(name==='stop')path.setAttribute('fill','currentColor');
  svg.append(path);
  node.replaceChildren(svg);
  if(label)node.setAttribute('aria-label',label);
  const title=label||node.getAttribute('aria-label');
  if(title)node.title=title;
  return node;
}
export function button(name,label,click) {
  const b=icon(el('button','icon'),name,label);
  b.onclick=click;
  return b;
}
let timer;
export function notice(message) {
  const n=$('notice');
  n.textContent=message;
  n.hidden=false;
  clearTimeout(timer);timer=setTimeout(()=>n.hidden=true,3400);
}
export async function copy(text,btn) {
  try {
    await navigator.clipboard.writeText(text);
    icon(btn,'check');
    setTimeout(()=>icon(btn,'copy'),1400);
  } catch { notice('Clipboard unavailable. Select the text to copy it.'); }
}
export function initArt() {
  document.querySelectorAll('[data-i]').forEach(node=>icon(node,node.dataset.i));
  const petals=$('petals');
  for(let i=0;i<68;i++) {
    const p=document.createElementNS(petals.namespaceURI,'path');
    const u=i/67;
    const points=[];
    for(let j=0;j<=180;j++){
      const t=j*Math.PI/90;
      const r=1+0.17*Math.cos(4*t+u*3.3);
      const x=120+78*r*Math.cos(t)+13*Math.cos(2*t+5*u);
      const y=70+34*r*Math.sin(t)+23*Math.sin(2*t+3.8*u)-7*Math.cos(t+2*u);
      points.push((j?'L':'M')+x.toFixed(2)+' '+y.toFixed(2));
    }
    p.setAttribute('d',points.join('')+'Z');
    p.setAttribute('opacity',(.28+.41*Math.sin(Math.PI*u)).toFixed(2));
    petals.append(p);
  }
}
