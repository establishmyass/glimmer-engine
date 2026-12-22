import {marked} from './vendor/marked.js';
import sanitize from './vendor/purify.js';
import {el,button,copy} from './ui.js';

// No remote images or executable HTML. Math and code are produced from
// text nodes only, after sanitizing Markdown with an explicit allowlist.
const allowedTags='p h1 h2 h3 h4 h5 h6 span em strong del pre code blockquote ul ol li hr br a table thead tbody tr td th sup sub'.split(' ');
const options={ALLOWED_TAGS:allowedTags,ALLOWED_ATTR:['href','class','start'],ALLOW_DATA_ATTR:false,
  ALLOW_ARIA_ATTR:false,RETURN_DOM_FRAGMENT:true,SANITIZE_NAMED_PROPS:true};
export function markdown(dest,text,complete) {
  const math=[];
  const input=text.replace(/```[\s\S]*?(?:```|$)|`[^`\n]*`|\\\[[\s\S]*?\\\]|\\\([^\n]*?\\\)|\$\$[\s\S]*?\$\$|\$(?!\s|\d+\s)[^$\n]*?[^\s$]\$/g, m=>{
    if(m[0]==='`')return m;
    const display=m.startsWith('$$')||m.startsWith('\\[');
    const raw=m.slice(m[0]==='$'&&!display?1:2,m[0]==='$'&&!display?-1:-2);
    return 'GLIMMERMATH'+(math.push({raw,display})-1)+'END';
  });
  try {
    const dom=sanitize.sanitize(marked.parse(input,{gfm:true,breaks:true}),options);
    dom.querySelectorAll('a').forEach(a=>{
      if(!/^https?:\/\//i.test(a.getAttribute('href')||''))a.removeAttribute('href');
      else {a.target='_blank';a.rel='noopener noreferrer';}
    });
    for(const element of dom.querySelectorAll('[class]')) {
      if(element.tagName!=='CODE'|| !/^language-[\w+#-]+$/.test(element.className))element.removeAttribute('class');
    }
    if(math.length) {
      const walker=document.createTreeWalker(dom,NodeFilter.SHOW_TEXT);
      const nodes=[];
      while(walker.nextNode())if(walker.currentNode.data.includes('GLIMMERMATH'))nodes.push(walker.currentNode);
      for(const node of nodes) {
        const parts=node.data.split(/GLIMMERMATH(\d+)END/);
        const items=parts.map((part,i)=>{
          if(!(i%2))return part;
          const value=math[Number(part)];
          if(!value)return '';
          const mathBox=el('span');
          if(window.katex)katex.render(value.raw,mathBox,{displayMode:value.display,throwOnError:false,
            trust:false,maxSize:20,maxExpand:500,strict:'ignore'});
          else mathBox.textContent=value.raw;
          return mathBox;
        });
        node.replaceWith(...items);
      }
    }
    dom.querySelectorAll('pre > code').forEach(code=>{
      const name=(code.className||'').replace(/^language-/,'').slice(0,35)||'text';
      const source=code.textContent;
      const head=el('div','code-head',name);
      const btn=button('copy','Copy code',()=>copy(source,btn));
      head.append(btn);code.parentElement.before(head);
      if(complete && name!=='text' && source.length<60000 && window.Prism &&
          Object.hasOwn(Prism.languages,name))Prism.highlightElement(code);
    });
    dest.replaceChildren(dom);
  } catch { dest.replaceChildren(el('div','user-text',text)); }
}
