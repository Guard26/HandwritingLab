import React,{useEffect,useRef,useState} from 'react';
import {Check, Download, Lock, PenLine, Undo2, Unlock} from 'lucide-react';
import {bridge} from '../bridge';
import type {StudioState} from '../types';
import {HandwritingPadTab} from './HandwritingPadTab';

type Sample={id:string;source:'pen'|'scan'|'unknown'|'ai';image:string;locked:boolean;sha256:string};
type Catalog={labels:string[];locked:string[];generated:string[];packs:Record<string,string>};
type Messages={notify:(text:string,kind?:'ok'|'err'|'info')=>void};
const library=(action:string,params:Record<string,unknown>={})=>bridge.callTool('hwlab_app_library',{action,...params});
const origins={pen:'亲笔',scan:'扫描',ai:'AI',unknown:'来源待核实'};

export function GlyphEditor({text,notify,changed,used}:{text:string;changed:()=>Promise<void>;used?:string}&Messages){
 const [rows,setRows]=useState<Sample[]>([]);
 const [undo,setUndo]=useState(false);
 const [busy,setBusy]=useState(false);
 const [writing,setWriting]=useState(false);
 const [reload,refresh]=useState(0);
 const pad=useRef<HTMLCanvasElement>(null);
 const pointer=useRef<number|undefined>(undefined);
 const ink=useRef(false);
 useEffect(()=>{
  let live=true;
  library('candidates',{text}).then(r=>{if(live){setRows(r.items);setUndo(r.undo)}})
    .catch(e=>{if(live)notify(e.message,'err')});
  return ()=>{live=false};
 },[text,reload]);
 async function update(action:string,id?:string){
   if(busy)return;
   setBusy(true);
   try{
    if(action==='save'){
      if(!ink.current||!pad.current)throw Error('请先在方格中书写');
      const saved=await bridge.callTool('hwlab_app_save_char',{char:text,image_data_url:pad.current.toDataURL('image/png')});
      id=saved.id;
      action='lock';
      ink.current=false;
      setWriting(false);
    }
    await library(action,{text,sample_id:id});
    refresh(n=>n+1);
    notify(action==='lock'?'已锁定亲笔，适用于此字库的所有项目':action==='undo'?'已恢复上一次偏好':'已解除锁定','ok');
    await changed();
   }catch(e:any){notify(e.message,'err')}finally{setBusy(false)}
 }
 function point(e:React.PointerEvent<HTMLCanvasElement>){
  const rect=e.currentTarget.getBoundingClientRect();
  return [(e.clientX-rect.left)*420/rect.width,(e.clientY-rect.top)*420/rect.height] as const;
 }
 return <section className="glyph-editor">
  <div className="glyph-line"><b>{text}</b><span>选择候选可锁定此字</span>
    <button className="btn sm" disabled={busy} onClick={()=>{ink.current=false;setWriting(!writing)}}><PenLine size={13}/>{writing?'收起':'手动补写'}</button>
  </div>
  <div className="glyph-samples">
   {!rows.length&&<small>尚未采集，可直接补写。</small>}
   {rows.map(row=><button key={row.id} disabled={busy||!['pen','scan'].includes(row.source)}
    className={row.locked?'chosen':''} title={row.id+' · '+row.sha256} onClick={()=>update('lock',row.id)}>
     <img src={row.image} alt={text}/><span>{row.locked&&<Lock size={11}/>} {origins[row.source]}</span>
     {used===row.id&&<small>当前纸面</small>}
   </button>)}
  </div>
  {writing&&<div className="glyph-write">
   <canvas width={420} height={420} ref={pad} aria-label={'补写'+text}
    onPointerDown={e=>{
      if(busy||!e.isPrimary)return;
      e.currentTarget.setPointerCapture(e.pointerId);pointer.current=e.pointerId;
      const ctx=e.currentTarget.getContext('2d')!;
      ctx.beginPath();ctx.lineJoin='round';ctx.lineCap='round';ctx.moveTo(...point(e));
    }}
    onPointerMove={e=>{
      if(pointer.current!==e.pointerId)return;
      const ctx=e.currentTarget.getContext('2d')!;
      ctx.lineWidth=5+9*(e.pressure||.5);ctx.lineTo(...point(e));ctx.stroke();
      ctx.beginPath();ctx.moveTo(...point(e));ink.current=true;
    }}
    onLostPointerCapture={()=>{pointer.current=undefined}}/>
   <div className="glyph-line">
    <button className="btn sm" disabled={busy} onClick={()=>{pad.current!.getContext('2d')!.clearRect(0,0,420,420);ink.current=false}}>重写</button>
    <button className="btn sm primary" disabled={busy} onClick={()=>update('save')}><Check size={13}/>追加并锁定</button>
   </div>
  </div>}
  <div className="glyph-line">
   <button className="btn sm ghost" disabled={busy||!rows.some(r=>r.locked)} onClick={()=>update('unlock')}><Unlock size={13}/>解除锁定</button>
   <button className="btn sm ghost" disabled={busy||!undo} onClick={()=>update('undo')}><Undo2 size={13}/>撤回偏好</button>
  </div>
 </section>
}

export function GlyphLibrary({state,notify,onRefreshState}:{state:StudioState;onRefreshState:()=>Promise<void>}&Messages){
 const [catalog,setCatalog]=useState<Catalog>();
 const [active,activate]=useState('');
 const [batch,setBatch]=useState(false);
 const [selection,select]=useState('');
 const [loading,setLoading]=useState(false);
 const [query,search]=useState('');
 async function load(){
  try{
   const c:Catalog=await library('list');setCatalog(c);
   activate(prev=>prev||c.locked[0]||c.labels[0]||'入');
  }catch(e:any){notify(e.message,'err')}
 }
 useEffect(()=>{if(!batch)void load()},[batch]);
 async function download(){
  setLoading(true);
  try{
    const labels=Array.from(new Set(Array.from(selection).filter(c=>c.trim())));
    const res=await library('export',{labels});
    const url=URL.createObjectURL(new Blob([Uint8Array.from(atob(res.archive),c=>c.charCodeAt(0))],{type:'application/zip'}));
    const a=document.createElement('a');a.href=url;a.download='FreeHand-Glyphs.zip';document.body.append(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),30000);
    notify('已生成 '+res.count+' 个亲笔样本的交换包','ok');
  }catch(e:any){notify(e.message,'err')}finally{setLoading(false)}
 }
 const labels=Array.from(new Set([...(catalog?.locked||[]),...(catalog?.labels||[]),...(catalog?.generated||[])]));
 return <>
  <div className="glyph-nav">
   <button className={'btn '+(!batch?'primary':'')} onClick={()=>setBatch(false)}>字形管理</button>
   <button className={'btn '+(batch?'primary':'')} onClick={()=>setBatch(true)}>批量采字</button>
  </div>
  {batch?<HandwritingPadTab state={state} onRefreshState={onRefreshState} notify={notify}/>:<div className="glyph-manager">
    <div>
     <h3>字库与补写表</h3>
     <input className="input" placeholder="输入任意汉字、字母或符号" value={query}
       onChange={e=>{const value=e.target.value;search(value);if(Array.from(value.trim()).length===1)activate(value.trim())}}/>
     <div className="glyph-labels">{labels.filter(c=>!query||query.includes(c)).map(c=>
       <button className={c===active?'chosen':''} key={c} onClick={()=>activate(c)}>{c}{catalog?.locked.includes(c)&&<Lock size={10}/>}</button>)}</div>
     <h3>科学符号采字包</h3>
     {Object.entries(catalog?.packs||{}).map(([name,chars])=><details key={name}>
      <summary>{name}</summary><div className="glyph-labels">{Array.from(chars).map(c=><button key={c} onClick={()=>activate(c)}>{c}</button>)}</div>
      <button className="btn sm" onClick={async()=>{
        try{await bridge.callTool('hwlab_app_patch_chars',{chars:Array.from(chars).filter(c=>!catalog?.labels.includes(c)).join(''),locked:true});
        notify('未采集的符号已加入补写表','ok');await load()}catch(e:any){notify(e.message,'err')}
      }}>缺字加入补写表</button></details>)}
    </div>
    <div>
     {active&&<GlyphEditor key={active} text={active} notify={notify} changed={async()=>{await load();await onRefreshState()}}/>}
     <h3>导出个人字库</h3>
     <p>仅导出所选字符的亲笔与扫描原图。AI、来源未核实的候选及个人资料不随包导出。</p>
     <input className="input" aria-label="导出字符" placeholder="输入字符，例如 入人ω°Aa" value={selection} onChange={e=>select(e.target.value)}/>
     <div className="glyph-line">
      <button className="btn sm" onClick={()=>select(prev=>prev+active)}>添加当前字</button>
      <button className="btn primary" disabled={loading||!selection.trim()} onClick={download}><Download size={14}/>导出 ZIP</button>
     </div>
    </div>
  </div>}
 </>
}
