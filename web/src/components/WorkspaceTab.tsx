import React, {useEffect, useRef, useState} from 'react';
import {AlertCircle, ArrowUpRight, Check, Crosshair, FileText, RefreshCw} from 'lucide-react';
import katex from 'katex';
import 'katex/dist/katex.min.css';
import {bridge} from '../bridge';
import type {ExperimentMaterial, MarkdownDocData, ReviewBlock, WorkflowStatusSummary} from '../types';

interface Props {
  onBusy:(value:boolean)=>void;
  disabled?:boolean;
  activeMd: string;
  activeWorkspaceId?: string | null;
  activeWorkspaceDir?: string | null;
  paper?: string;
  header?: Record<string, string>;
  flushHeader: () => Promise<number | undefined>;
  workflowStatus?: WorkflowStatusSummary | null;
  materials: ExperimentMaterial[];
  syncTick: number;
  onRefreshState: () => Promise<void>;
  onDirtyChange?: (dirty: boolean) => void;
  onStep2ConfirmAndRender: () => void;
  notify: (msg: string, kind?: 'ok' | 'err' | 'info') => void;
}

function formula(tex:string, displayMode:boolean) {
  // Legacy reports may contain a literal percentage or Chinese \text{...} inside a formula.
  return katex.renderToString(tex.replace(/(?<!\\)%/g, '\\%'), {
    displayMode, trust:false, throwOnError:true, maxSize:20, maxExpand:500,
    strict:(code:string)=>code==='unicodeTextInMathMode'?'ignore':'error',
  });
}

function parts(b:ReviewBlock) {
  return b.kind==='math' ? [{math:true,text:b.text}] :
    (b.prefix+b.text).split(/(\$[^$\n]+\$)/).map((s,i)=>({math:i%2===1,text:i%2?s.slice(1,-1):s}));
}

function Figure({block,wid,ready}:{block:ReviewBlock;wid?:string|null;ready:()=>void}) {
  const [src,setSrc]=useState('');
  useEffect(()=>{
    let live=true;
    if (block.path) bridge.callTool('hwlab_app_image_preview',{workspace_id:wid,image_path:block.path,max_width:1600})
      .then(r=>{if(live)setSrc(r.sha256===block.version?r.data_url:'error')}).catch(()=>{if(live)setSrc('error')});
    return ()=>{live=false};
  },[block.path,block.version,wid]);
  return <figure>{src==='error'||!block.path?'图表不可用':src?<img onLoad={ready} src={src} alt={block.text}/>: '正在读取图表…'}<figcaption>{block.text}</figcaption></figure>;
}

export function WorkspaceTab({onBusy,disabled,activeMd, activeWorkspaceId:wid,activeWorkspaceDir,paper,header,flushHeader,
 workflowStatus:flow,materials,syncTick,onRefreshState,onStep2ConfirmAndRender,notify}:Props){
 const live=React.useRef(true);
 useEffect(()=>{live.current=true;return ()=>{live.current=false;onBusy(false)}},[]);
 const [doc,setDoc]=useState<MarkdownDocData>();
 const [error,setError]=useState('');
 const [generation,nextGeneration]=useState(0);
 const [seen,setSeen]=useState<Set<string>>(new Set());
 const [busy,setBusy]=useState(false);
 const [refresh,reload]=useState(0);
 const [selected,select]=useState(-1);
 const [request,ask]=useState('');
 const [hitLine,setHitLine]=useState<number|null>(null);
 const scrollRef=useRef<HTMLDivElement>(null);
 useEffect(()=>{
   let live=true;
   if(activeMd) bridge.callTool<MarkdownDocData>('hwlab_app_read_md',{md_path:activeMd,workspace_id:wid||undefined})
    .then(data=>{if(live){setSeen(new Set());nextGeneration(n=>n+1);setDoc(data);setError('')}})
    .catch(e=>{if(live){setDoc(undefined);setError(e.message)}});
   return ()=>{live=false};
 },[activeMd,wid,syncTick,refresh]);
 useEffect(()=>{select(-1);ask('')},[doc?.content_hash]);
 const view=React.useMemo(()=>doc?.blocks.map(b=>{
   try{return {parts:parts(b).map(p=>p.math?{html:formula(p.text,b.kind==='math')}:{text:p.text}),error:b.warning}}
   catch(e){return {parts:[],error:'印刷排版无法解析该公式，请核对原文'}}
 })||[],[doc]);
 if(!activeMd)return <div className="fh-empty"><FileText size={38}/><h2>打开实验，开始审阅</h2><p>从左栏选择报告，或请外部 AI 在实验目录中生成 Markdown。</p></div>;
 if(!doc || doc.path.toLowerCase()!==activeMd.toLowerCase())return <div className="fh-empty">{error||'正在读取报告…'}<button className="btn" onClick={()=>reload(n=>n+1)}>重新读取</button></div>;
 const issues=flow?.issues.filter(i=>i.status==='open'&&['blocker','confirmation'].includes(i.severity))||[];
 const attachments=materials.filter(m=>m.append_to_pdf);
 const draft=wid&&!flow;
 const incomplete=doc.blocks.some(b=>b.kind==='image'&&!seen.has(b.path!+b.version!));
 const invalid=incomplete||doc.math_warnings.length>0||view.some(v=>v.error);
 async function approve(){
   if(!doc||invalid||busy)return;
   setBusy(true);onBusy(true);
   try{
     const revision=await flushHeader();
     if(flow){
       await bridge.callTool('hwlab_app_approve_report',{md_path:activeMd,expected_hash:doc.content_hash, expected_figures_hash:doc.figures_hash,
        expected_header_revision:revision,paper,header,workspace_id:wid||undefined,workspace_dir:activeWorkspaceDir||undefined});
       await onRefreshState();
     }
     if(live.current)onStep2ConfirmAndRender();
   }catch(e:any){notify(e.message,'err');reload(n=>n+1)}finally{if(live.current){setBusy(false);onBusy(false)}}
 }
 async function send(b:ReviewBlock){
   if(!doc)return;
   const text=['请修改报告 '+doc.name+' 第 '+b.line+' 行附近，先核对文件版本 '+doc.content_hash,
      '原文片段：'+(b.path||b.text),'修改要求：'+request].join('\n');
   try{
     const how=await bridge.sendToAgent(text);
     notify(how==='sent'?'已发送给 AI':how==='context'?'已加入 AI 上下文':'已复制，请粘贴到外部 AI 对话','ok');
     select(-1);ask('');
   }catch(e:any){notify(e.message,'err')}
 }
 function locateLine(line:number){
   const root=scrollRef.current;
   if(!root)return;
   const nodes=Array.from(root.querySelectorAll<HTMLElement>('.fh-block[data-line]'));
   const target=nodes.find(el=>Number(el.dataset.line)===line)
     || nodes.reduce<HTMLElement|null>((best,el)=>{
       const cur=Number(el.dataset.line);
       if(!best)return el;
       return Math.abs(cur-line)<Math.abs(Number(best.dataset.line)-line)?el:best;
     },null);
   if(target){
     target.scrollIntoView({behavior:'smooth',block:'center'});
     const targetLine=Number(target.dataset.line);
     setHitLine(targetLine);
     window.setTimeout(()=>setHitLine(prev=>prev===targetLine?null:prev),1800);
   }
 }
 async function askFixWarning(w:{line:number;message:string;expression?:string}){
   if(!doc)return;
   const lines=[
     '请修复报告 '+doc.name+' 第 '+w.line+' 行的公式问题，先核对文件版本 '+doc.content_hash,
     '诊断提示：'+w.message,
   ];
   if(w.expression)lines.push('原式：'+w.expression);
   lines.push('请改写为手写引擎支持的等价规范公式。');
   try{
     const how=await bridge.sendToAgent(lines.join('\n'));
     notify(how==='sent'?'已发送给 AI 改写':how==='context'?'已加入 AI 上下文':'已复制修复指令，请粘贴到外部 AI 对话','ok');
   }catch(e:any){notify(e.message,'err')}
 }
 return <section className="fh-review">
  <div className="fh-tools">
    <strong title={activeMd}>{doc.name}</strong>
    {incomplete&&<span role='alert'>请等待图表加载，失败时刷新</span>}<span>{attachments.length} 份附页</span>
    <button className="btn sm" title="重新读取" onClick={()=>reload(n=>n+1)}><RefreshCw size={14}/></button>
    <button className="btn primary" disabled={disabled||busy||invalid||!doc.content_hash} onClick={approve}><Check size={15}/>{busy?'正在校验…':draft?'预览草稿':flow?'确认定稿并生成':'生成手写预览'}</button>
  </div>
  {(issues.length>0||doc.math_warnings.length>0)&&<div className="fh-diag-stack">
    {issues.map(i=><div className="fh-diag-bar" key={i.id}>
      <AlertCircle size={14} className="fh-diag-icon"/>
      <span className="fh-diag-text"><strong>{i.title}</strong> · {i.message} {i.suggested_action}</span>
    </div>)}
    {doc.math_warnings.map((w,i)=><div role="alert" className="fh-diag-bar" key={i}>
      <AlertCircle size={14} className="fh-diag-icon"/>
      <span className="fh-diag-text">第 {w.line} 行 · {w.message}</span>
      <div className="fh-diag-actions">
        <button className="btn sm ghost" onClick={()=>locateLine(w.line)}><Crosshair size={12}/>定位</button>
        <button className="btn sm primary" onClick={()=>askFixWarning(w)}><ArrowUpRight size={12}/>请 AI 改写</button>
      </div>
    </div>)}
  </div>}
  <div className="fh-scroll" ref={scrollRef}>
    <article className="fh-print">
     {header && <header>{[header.title,header.name,header.date].filter(Boolean).join('　·　')}</header>}
     {doc.blocks.map((b,i)=>{
       const v=view[i];
       const body=v.error?<span className="fh-warn">{v.error} · {b.text}</span>:v.parts.map((p,j)=>
        'html' in p?<span key={j} dangerouslySetInnerHTML={{__html:p.html!}}/>:<React.Fragment key={j}>{p.text}</React.Fragment>);
       const cls='fh-block '+b.kind+(b.kind==='paragraph'&&b.prefix?' has-prefix':'')+(hitLine===b.line?' fh-locate-hit':'');
       return <div key={i} className={cls} data-line={b.line}>
        {b.kind==='image'?<Figure ready={()=>setSeen(prev=>new Set(prev).add(b.path!+b.version!))} block={b} wid={wid} key={generation+String(b.path)+b.version}/>:b.kind==='heading'?
          React.createElement('h'+b.level,null,body):body}
        {b.kind!=='spacer'&&<button className="fh-ask" title="请外部 AI 修改此处" onClick={()=>{select(i===selected?-1:i);ask('')}}><ArrowUpRight size={14}/>AI</button>}
        {selected===i&&<div className="fh-request"><input autoFocus className="input" value={request} onChange={e=>ask(e.target.value)} placeholder="希望怎样修改这段内容？"/>
        <button className="btn primary" disabled={!request.trim()} onClick={()=>send(b)}>{bridge.caps.canSendMessage?'发给 AI':bridge.caps.canUpdateContext?'加入上下文':'复制指令'}</button></div>}
       </div>
     })}
    </article>
  </div>
 </section>
}
