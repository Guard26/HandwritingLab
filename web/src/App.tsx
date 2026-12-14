import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  PanelLeft, Plus, FolderOpen, FileText, X, AlertTriangle,
  BookCheck,
  Cpu,
  Download,
  FileCheck2,
  FileEdit,
  Loader2,
  Monitor,
  Moon,
  PenLine,
  PenTool,
  RefreshCw,
  ScrollText,
  Settings,
  SlidersHorizontal,
  Sparkles,
  Sun,
} from 'lucide-react';
import {initialView} from './renderMode';
import { bridge } from './bridge';
import {GlyphLibrary} from './components/GlyphLibrary';
import { PrepareTab } from './components/PrepareTab';
import { RenderTab } from './components/RenderTab';
import { RulesPapersModal } from './components/RulesPapersModal';
import { WorkspaceTab } from './components/WorkspaceTab';
import { WorkspaceRecovery } from './components/WorkspaceRecovery';
import type { StudioState, TabId, ThemeMode } from './types';

interface ToastItem {
  id: number;
  msg: string;
  kind: 'ok' | 'err' | 'info';
}

function headerQueue(revision: number) {
  return { revision, tail: Promise.resolve(), pending: 0, failed: false };
}

export const App: React.FC = () => {
  const [tab, setTab] = useState<TabId>('workspace');
  const [railExpanded, setRailExpanded] = useState<boolean>(() => typeof window === 'undefined' ? true : window.innerWidth > 960);
  const [themeMode, setThemeMode] = useState<ThemeMode>('system');
  const [resolvedTheme, setResolvedTheme] = useState<'light' | 'dark'>('light');
  const [ready, setReady] = useState(false);
  const [state, setState] = useState<StudioState | null>(null);
  const [loadError, setLoadError] = useState('');
  const [activeMd, setActiveMd] = useState<string>('');
  const [header, setHeader] = useState<Record<string, string>>({});
  const [extractedChapter, setExtractedChapter] = useState<any>(null);
  const [refreshToken, setRefreshToken] = useState<number>(0);
  const [syncTick, setSyncTick] = useState<number>(0);
  const [autoGpuTrigger, setAutoGpuTrigger] = useState<number>(0);
  const [modalMode, setModalMode] = useState<'rules' | 'papers' | null>(null);
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const [coverage, setCoverage] = useState<any>(null);
  const [loadingCoverage, setLoadingCoverage] = useState(false);

  // 记录上次同步时间戳，实现零闪烁左右自动同步
  const lastSyncSig = useRef<string>('');

  const dismissToast = useCallback((id: number) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const notify = useCallback((msg: string, kind: 'ok' | 'err' | 'info' = 'info') => {
    const id = Date.now() + Math.random();
    setToasts((prev) => [...prev.slice(-3), { id, msg, kind }]);
    setTimeout(() => dismissToast(id), 3600);
  }, [dismissToast]);

  const [exportingDiagnostics, setExportingDiagnostics] = useState(false);
  const exportDiagnostics = async () => {
    setExportingDiagnostics(true);
    try {
      const report = await bridge.callTool('hwlab_app_diagnostics', {});
      const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'handwritinglab-diagnostics.json';
      document.body.append(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error: any) {
      notify(error.message || '导出诊断日志失败', 'err');
    } finally {
      setExportingDiagnostics(false);
    }
  };

  // 跟随系统 / 宿主亮暗主题
  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)');
    const compute = () => {
      let eff: 'light' | 'dark' = 'light';
      if (themeMode === 'light' || themeMode === 'dark') {
        eff = themeMode;
      } else if (bridge.caps.hostTheme) {
        eff = bridge.caps.hostTheme;
      } else {
        eff = mq.matches ? 'dark' : 'light';
      }
      setResolvedTheme(eff);
      document.documentElement.setAttribute('data-theme', eff);
    };
    compute();
    mq.addEventListener('change', compute);
    const unsub = bridge.onHostTheme(() => compute());
    return () => {
      mq.removeEventListener('change', compute);
      unsub();
    };
  }, [themeMode]);

  const lastLoadedWsId = useRef<string | null | undefined>(undefined);
  const editorDirtyRef = useRef<boolean>(false);
  const handleEditorDirtyChange = useCallback((d: boolean) => {
    editorDirtyRef.current = d;
  }, []);

  const changeTab = (next: TabId) => {
    if (next === tab) return;
    if (editorDirtyRef.current && !window.confirm('离开将丢弃当前未保存的修改，继续吗？')) return;
    editorDirtyRef.current = false;
    setTab(next);
  };

  const writes = useRef(headerQueue(0));
  const currentHeader = useRef(header);
  const [headerError, setHeaderError] = useState('');
  // Navigation waits for completion. Approval also requires successful persistence.
  const flushHeader = async () => {
    const queue = writes.current;
    await queue.tail;
    if (queue !== writes.current || queue.pending || header !== currentHeader.current) {
      throw new Error('表头已变化，请核对后重试');
    }
    if (queue.failed) throw new Error('表头尚未保存，请返回配置页处理');
    return state?.active_workspace_id ? queue.revision : undefined;
  };
  const editHeader: typeof setHeader = (update) => {
    const value = typeof update === 'function' ? update(currentHeader.current) : update;
    currentHeader.current = value;
    setHeader(value);
    const workspace_id = state?.active_workspace_id;
    if (!workspace_id) return;
    const queue = writes.current;
    queue.pending++;
    queue.tail = queue.tail.then(async () => {
      try {
        const saved = await bridge.callTool('hwlab_app_workspaces', {
          action: 'save_header', workspace_id, header: value, expected_revision: queue.revision,
        });
        queue.revision = saved.header_revision;
        queue.failed = false;
        if (queue === writes.current) setHeaderError('');
      } catch (e: any) {
        queue.failed = true;
        if (queue === writes.current) setHeaderError(e.message || '表头保存失败');
      } finally {
        queue.pending--;
      }
    });
  };
  const [approving,setApproving]=useState(false);
  const [isRendering,setRenderBusy]=useState(false);
  const renderBusy=approving||isRendering;
  const [entry,setEntry]=useState<'new'|'open'|null>(null);
  const [input,setInput]=useState('');
  const [changing,setChanging]=useState(false);
  const [drawer,setDrawer]=useState<'capture'|'settings'|null>(null);

  const selectReport=async(path:string)=>{
    try{
      if(!path.trim())return;
      await flushHeader();
      if(state?.active_workspace_id) await bridge.callTool('hwlab_app_workspaces',{action:'bind_md',active_md:path,workspace_id:state.active_workspace_id});
      selectedMarkdown.current=path;
      // Publish the selection together with the matching workspace response.
      await loadState();
      setSyncTick(n=>n+1);
    }catch(e:any){notify(e.message,'err')}
  };
  async function openProject(){
    setChanging(true);
    try{
      await flushHeader();
      const name=input.trim();
      if(entry==='new'){
        if(!name)return;
        await bridge.callTool('hwlab_create_workspace',{name,activate:true});
      }else{
        const directory=name||(await bridge.callTool('hwlab_app_workspaces',{action:'choose_dir'})).directory;
        if(!directory)return;
        await bridge.callTool('hwlab_app_workspaces',{action:'open',directory});
      }
      setEntry(null);await loadState();setSyncTick(n=>n+1);
    }catch(e:any){notify(e.message,'err')}finally{setChanging(false)}
  }
  const initialized=useRef('');
  const stateRequest = useRef(0);
  const selectedMarkdown = useRef(activeMd);
  selectedMarkdown.current = activeMd;
  const loadState = useCallback(async (reloadHeader = false) => {
    const request = ++stateRequest.current;
    try {
      let s = await bridge.callTool<StudioState>('hwlab_app_state', {});
      const selected = selectedMarkdown.current;
      if (!s.active_workspace_id && /\.md$/i.test(selected) && selected !== s.session.active_md) {
        s = await bridge.callTool<StudioState>('hwlab_app_state', { md_path: selected });
      }
      if (request !== stateRequest.current) return;
      if (editorDirtyRef.current && lastLoadedWsId.current !== s.active_workspace_id) return;
      const key=JSON.stringify([s.active_workspace_id,s.session.active_md]);
      if(initialized.current!==key){
        initialized.current=key;
        const first=initialView({hasDocument:!!s.session.active_md,hasInk:!!s.doctor.glyphs.natural_unique_chars,
          cached:!!s.session.cached_render,tier:s.doctor.hardware?.tier||s.doctor.gpu.tier,seconds:s.session.render_seconds});
        setTab(first);
        setAutoGpuTrigger(0);
      }
      setState(s);
      setLoadError('');
      const wsChanged = lastLoadedWsId.current !== undefined && lastLoadedWsId.current !== s.active_workspace_id;
      lastLoadedWsId.current = s.active_workspace_id;
      if (wsChanged || (!s.active_workspace_id && selected && s.session.active_md === selected)) {
        setActiveMd(s.session.active_md || '');
      } else {
        setActiveMd((prev) => {
          if (!prev) return s.session.active_md || '';
          if (s.active_workspace_id && s.session.active_md && s.session.active_md !== prev && !editorDirtyRef.current) {
            return s.session.active_md;
          }
          return prev;
        });
      }
      const version = s.session.header_revision || 0;
      const queue = writes.current;
      const manualReload = reloadHeader && s.active_workspace_id && version >= queue.revision;
      const newerHeader = version > queue.revision || !Object.keys(currentHeader.current).length;
      if (wsChanged || (!queue.pending && (manualReload || (!queue.failed && newerHeader)))) {
        writes.current = headerQueue(version);
        setHeaderError('');
        currentHeader.current = { ...(s.session.last_header || s.default_header || {}) };
        setHeader(currentHeader.current);
      }
    } catch (e: any) {
      if (request !== stateRequest.current) return;
      const message = e.message || '初始化状态失败';
      setLoadError(message);
      notify(message, 'err');
    }
  }, [notify]);

  useEffect(() => {
    if (/\.md$/i.test(activeMd) && !lastLoadedWsId.current) void loadState();
  }, [activeMd, loadState]);

  const handleSwitchWorkspace = useCallback(
    async (wsId: string) => {
      try {
        await flushHeader();
        await bridge.callTool('hwlab_app_workspaces', { action: 'switch', workspace_id: wsId });
        setExtractedChapter(null);
        await loadState();
        setSyncTick((n) => n + 1);
        setRefreshToken((n) => n + 1);
        notify('已切换实验工作区（材料与报告已完全隔离）', 'ok');
      } catch (e: any) {
        notify(e.message || '切换工作区失败', 'err');
      }
    },
    [loadState, notify, header, state?.active_workspace_id],
  );

  useEffect(() => {
    let mounted = true;
    bridge.init().then(async (caps) => {
      if (!mounted) return;
      if (caps.hostTheme) {
        document.documentElement.setAttribute('data-theme', caps.hostTheme);
        setResolvedTheme(caps.hostTheme);
      }
      await loadState();
      setReady(true);
    });

    const unsub = bridge.onPush((payload: any) => {
      if (payload?.pdf_path || payload?._event === 'session_updated') {
        loadState().then(() => {
          setRefreshToken((n) => n + 1);
          setSyncTick((n) => n + 1);
          if (payload?.pdf_path && !editorDirtyRef.current) {
            setTab('render');
            notify('检测到左侧 AI 完成手写渲染，已自动刷新仿真纸', 'ok');
          }
        });
      }
    });
    return () => {
      mounted = false;
      unsub();
    };
  }, [loadState, notify]);

  // 2.5 秒超轻量左右自动同步心跳（同时兼容 Antigravity 插件侧栏与独立浏览器）
  useEffect(() => {
    if (!ready) return;
    let alive = true;
    const timer = setInterval(async () => {
      if (!alive || document.hidden) return;
      try {
        const res = await bridge.callTool('hwlab_app_sync_check', {
          md_path: activeMd || undefined,
          workspace_id: state?.active_workspace_id || undefined,
        });
        if (!alive) return;
        const sig = `${res.active_workspace_id || ''}|${res.session_mtime}|${res.md_hash || ''}|${res.figures_sig || res.figures_count}|${res.state_revision || 0}|${res.last_preview_dir || ''}`;
        if (lastSyncSig.current && sig !== lastSyncSig.current) {
          lastSyncSig.current = sig;
          if (res.last_md && !activeMd) {
            setActiveMd(res.last_md);
          }
          await loadState();
          setSyncTick((n) => n + 1);
          setRefreshToken((n) => n + 1);
        } else if (!lastSyncSig.current) {
          lastSyncSig.current = sig;
        }
      } catch {
        // 静默忽略单次心跳波动
      }
    }, 2500);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, [ready, activeMd, state?.active_workspace_id, loadState]);

  const loadCoverage = async () => {
    setLoadingCoverage(true);
    try {
      const res = await bridge.callTool('hwlab_sheet_coverage', {});
      setCoverage(res);
    } catch (e: any) {
      notify(e.message || '字库覆盖体检失败', 'err');
    } finally {
      setLoadingCoverage(false);
    }
  };

  useEffect(() => {
    if (drawer === 'settings' && !coverage) {
      loadCoverage();
    }
  }, [drawer]);

  const cycleTheme = () => {
    const order: ThemeMode[] = ['system', 'light', 'dark'];
    const next = order[(order.indexOf(themeMode) + 1) % order.length];
    setThemeMode(next);
    notify(next === 'system' ? '外观：跟随系统/宿主' : next === 'dark' ? '外观：深色工作室' : '外观：浅色纸墨', 'info');
  };

  if (ready && !state && loadError) {
    return <WorkspaceRecovery error={loadError} reload={loadState} />;
  }

  if (!ready || !state) {
    return (
      <div style={{ height: '100vh', display: 'grid', placeItems: 'center' }}>
        <div className="card" style={{ padding: '22px 28px', display: 'flex', alignItems: 'center', gap: 10 }}>
          <Loader2 size={18} className="spin" color="var(--accent)" />
          <span>正在连接 FreeHand 内核...</span>
        </div>
      </div>
    );
  }

  const doc = state.doctor;
  const missingHandwriting = !doc.glyphs.natural_index_ready || doc.glyphs.natural_unique_chars === 0;
  const missingPersonalModel = !doc.models.personal_ckpt_ready;

  return (
    <div className="fh-shell">
      <header className="fh-bar">
        <button className="fh-icon" title="折叠或展开侧栏" aria-expanded={railExpanded} onClick={()=>setRailExpanded(v=>!v)}><PanelLeft size={18}/></button>
        <div className="fh-brand"><PenLine size={19}/>FreeHand</div>
        <select disabled={renderBusy||changing} className="fh-project" aria-label="切换实验" value={state.active_workspace_id||''} onChange={e=>handleSwitchWorkspace(e.target.value)}>
          {!state.active_workspace_id&&<option value="">独立报告</option>}
          {state.workspaces?.map(w=><option key={w.id} value={w.id}>{w.name}</option>)}
        </select>
        <button disabled={renderBusy||changing} className="btn ghost sm" onClick={()=>{setEntry('new');setInput('')}}><Plus size={15}/>新建实验</button>
        <button disabled={renderBusy||changing} className="btn ghost sm" onClick={()=>{setEntry('open');setInput('')}}><FolderOpen size={15}/>打开目录</button>
        <div className="fh-tabs">
          <button aria-pressed={tab==='workspace'} onClick={()=>changeTab('workspace')}><FileText size={15}/>印刷审阅</button>
          <button disabled={approving} aria-pressed={tab==='render'} onClick={()=>changeTab('render')}><PenLine size={15}/>手写预览</button>
        </div>
        <button className="fh-icon" title="切换外观" onClick={cycleTheme}>{resolvedTheme==='dark'?<Moon size={16}/>:<Sun size={16}/>}</button>
        <button className="fh-icon" title="高级设置" onClick={()=>setDrawer('settings')}><Settings size={17}/></button>
      </header>
      <div className="fh-area">
      <aside className="fh-side" hidden={!railExpanded}>
        <PrepareTab key={state.active_workspace_id || "standalone"} state={state} activeMd={activeMd}
          setActiveMd={path=>renderBusy?notify("请等当前渲染结束再切换","info"):selectReport(path)} header={header} setHeader={editHeader} onRefreshState={loadState} notify={notify}/>
        <button className="fh-library" onClick={()=>setDrawer('capture')}><PenTool size={17}/>个人字库 <span>{doc.glyphs.natural_unique_chars} 字</span></button>
      </aside>
      <main className="fh-stage">
        {missingHandwriting && tab==='render'&&<div className="review-checks">尚未录入个人笔迹。请先在个人字库采字，再生成手写报告。 <button className="btn sm" onClick={()=>setDrawer('capture')}>开始采字</button></div>}
        {headerError && (
          <div role="alert" className="review-checks">
            表头未保存。{headerError}。请先复制修改，再刷新或切换项目。
            <button className="btn sm" onClick={async () => {
              await writes.current.tail;
              await loadState(true);
            }}>重新载入表头</button>
          </div>
        )}

        {tab === 'workspace' && (
          <WorkspaceTab onBusy={setApproving} key={JSON.stringify([state.active_workspace_id,activeMd])}
            disabled={renderBusy||missingHandwriting||!!headerError}
            activeMd={activeMd}
            activeWorkspaceId={state.active_workspace_id}
            activeWorkspaceDir={state.active_workspace?.workspace_dir}
            paper={state.session.last_paper || state.render_defaults.paper}
            header={header}
            flushHeader={flushHeader}
            workflowStatus={state.workflow_status}
            materials={state.materials || []}
            syncTick={syncTick}
            onRefreshState={loadState}
            onDirtyChange={handleEditorDirtyChange}
            onStep2ConfirmAndRender={() => {
              if(lastLoadedWsId.current!==state.active_workspace_id||selectedMarkdown.current!==activeMd)return;
              if(missingHandwriting){setDrawer('capture');return;}
              setTab('render');
              setAutoGpuTrigger((n) => n + 1);
            }}
            notify={notify}
          />
        )}

        <div className="fh-hand" hidden={tab!=='render'}>
          <RenderTab onBusy={setRenderBusy} visible={tab==='render'&&!drawer&&!entry}
            key={JSON.stringify([state.active_workspace_id, activeMd,state.session.md_hash])}
            state={state}
            activeMd={activeMd}
            activeWorkspaceId={state.active_workspace_id}
            header={header}
            flushHeader={flushHeader}
            materials={state.materials || []}
            syncTick={syncTick}
            refreshToken={refreshToken}
            autoGpuTrigger={autoGpuTrigger}
            onConsumeTrigger={() => setAutoGpuTrigger(0)}
            onRefreshState={loadState}
            onDirtyChange={handleEditorDirtyChange}
            notify={notify}
          />
        </div>
      </main>
      </div>
      {entry&&<div className="fh-shade" onClick={()=>!changing&&setEntry(null)}>
        <form className="fh-dialog" role="dialog" aria-label="实验目录" onClick={e=>e.stopPropagation()} onSubmit={e=>{e.preventDefault();openProject()}}>
          <h2>{entry==='new'?'新建实验':'打开目录'}</h2>
          <input autoFocus className="input" aria-label={entry==='new'?'实验名称':'实验目录路径'} placeholder={entry==='new'?'输入实验名称':'输入完整路径，或留空浏览本机目录'} value={input} onChange={e=>setInput(e.target.value)}/>
          <footer><button type="button" className="btn" disabled={changing} onClick={()=>setEntry(null)}>取消</button>
          <button type="submit" className="btn primary" disabled={changing||(entry==='new'&&!input.trim())}>{entry==='new'?'创建并打开':input.trim()?'打开实验':'选择目录'}</button></footer>
        </form>
      </div>}
      {drawer&&<div className="fh-shade" onClick={()=>setDrawer(null)}>
        <aside className="fh-drawer" role="dialog" onClick={e=>e.stopPropagation()}>
          <header><b>{drawer==='capture'?'个人字库':'高级设置'}</b><button className="fh-icon" title="关闭面板" onClick={()=>setDrawer(null)}><X size={18}/></button></header>
        {drawer === 'capture' && (
          <GlyphLibrary state={state} onRefreshState={loadState} notify={notify} />
        )}

        {drawer === 'settings' && (
          <div className="page-scroll">
            <div className="card" style={{ marginBottom: 14 }}>
              <div className="card-header">
                <span>本地诊断日志</span>
                <button className="btn sm" onClick={exportDiagnostics} disabled={exportingDiagnostics}>
                  <Download size={13} /> 导出诊断日志
                </button>
              </div>
              <div className="card-body">
                保存最近的操作结果和耗时。导出的 JSON 不含报告内容、笔迹、文件路径或令牌。
              </div>
            </div>
            <div className="grid-2">
              <div className="card">
                <div className="card-header">
                  <span>个人字库与 Unicode IDS 部件覆盖体检</span>
                  <button className="btn sm" onClick={loadCoverage} disabled={loadingCoverage}>
                    <RefreshCw size={13} className={loadingCoverage ? 'spin' : ''} /> 刷新体检
                  </button>
                </div>
                <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                  {coverage ? (
                    <>
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 8 }}>
                        <div className="card" style={{ padding: 12, textAlign: 'center' }}>
                          <div style={{ fontSize: 20, fontWeight: 700, color: 'var(--accent)' }} className="tabular">
                            {(coverage.weighted_component_coverage * 100).toFixed(1)}%
                          </div>
                          <div style={{ fontSize: 11.5, color: 'var(--text-sub)' }}>加权部件覆盖率</div>
                        </div>
                        <div className="card" style={{ padding: 12, textAlign: 'center' }}>
                          <div style={{ fontSize: 20, fontWeight: 700, color: 'var(--success)' }} className="tabular">
                            {coverage.idc_structures_covered} / {coverage.idc_structures_total}
                          </div>
                          <div style={{ fontSize: 11.5, color: 'var(--text-sub)' }}>汉字拓扑结构</div>
                        </div>
                        <div className="card" style={{ padding: 12, textAlign: 'center' }}>
                          <div style={{ fontSize: 20, fontWeight: 700 }} className="tabular">
                            {doc.glyphs.natural_unique_chars}
                          </div>
                          <div style={{ fontSize: 11.5, color: 'var(--text-sub)' }}>已采集亲笔字数</div>
                        </div>
                      </div>

                      {coverage.missing_top_components?.length > 0 && (
                        <div style={{ fontSize: 12, color: 'var(--text-sub)' }}>
                          <div style={{ marginBottom: 6 }}>最缺高频偏旁（在「在线采字」补写 150 字可跃升至 91%+）：</div>
                          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}>
                            {coverage.missing_top_components.slice(0, 10).map((m: any) => (
                              <span key={m.component} className="pill warn">
                                {m.component} <span className="tabular">({m.freq_in_3500})</span>
                              </span>
                            ))}
                          </div>
                        </div>
                      )}

                      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                        <button className="btn sm primary" onClick={() => setDrawer('capture')}>
                          <PenTool size={13} /> 打开在线手写采字板
                        </button>
                        <button
                          className="btn sm"
                          disabled={!activeMd}
                          onClick={async () => {
                            const r = await bridge.callTool('hwlab_generate_sheet', { from_md: activeMd, compound_only: true });
                            notify(`已按当前报告提取高频带角标变量表：${r.out_dir}`, 'ok');
                          }}
                        >
                          提取当前报告高频带角标页
                        </button>
                      </div>
                    </>
                  ) : (
                    <div style={{ color: 'var(--text-muted)' }}>正在加载字库体检数据...</div>
                  )}
                </div>
              </div>

              <div className="card">
                <div className="card-header">
                  <span>规则、纸张与跨平台接入</span>
                  <span className="pill ok">{bridge.caps.mode === 'mcp_app' ? 'MCP App 插件模式' : '独立浏览器模式'}</span>
                </div>
                <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 10, fontSize: 12.5, color: 'var(--text-sub)' }}>
                  <div style={{ display: 'flex', gap: 8 }}>
                    <button className="btn sm primary" style={{ flex: 1 }} onClick={() => setModalMode('rules')}>
                      <ScrollText size={13} /> 编辑实验规范与环境规则
                    </button>
                    <button className="btn sm" style={{ flex: 1 }} onClick={() => setModalMode('papers')}>
                      <FileCheck2 size={13} /> 管理/导入报告纸模板
                    </button>
                  </div>
                  <div>
                    <strong>· Antigravity 用户</strong>：左侧对话 + 右侧画布 2.5 秒自动同步，吃原有 Google Pro 订阅（¥0 额外 API 费）。
                  </div>
                  <div>
                    <strong>· Codex / DeepSeek / Claude / Cursor 用户</strong>：接入标准 <code>hwlab mcp</code> 并运行 <code>hwlab studio</code>，浏览器中打开完全相同的画布与在线采字板。
                  </div>
                  <div>
                    <strong>· 个人资产路径</strong>：<code>{doc.models.personal_ckpt_dir}</code>（多端共享，永不重复采字）。
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}
        </aside>
      </div>}

      {/* 规则入口与纸张入口弹窗 */}
      <RulesPapersModal
        mode={modalMode}
        onClose={() => setModalMode(null)}
        onUpdated={loadState}
        notify={notify}
      />

      <div className="toast-wrap">
        {toasts.map((t) => (
          <div key={t.id} className={`toast ${t.kind}`}>
            <span role={t.kind === 'err' ? 'alert' : 'status'}>{t.msg}</span>
            <button className="btn sm ghost" aria-label="关闭提示" onClick={() => dismissToast(t.id)}>×</button>
          </div>
        ))}
      </div>
    </div>
  );
};
