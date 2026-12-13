import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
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
import { bridge } from './bridge';
import { HandwritingPadTab } from './components/HandwritingPadTab';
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
  const [tab, setTab] = useState<TabId>('prepare');
  const [railExpanded, setRailExpanded] = useState<boolean>(false);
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
      setState(s);
      setLoadError('');
      const wsChanged = lastLoadedWsId.current !== undefined && lastLoadedWsId.current !== s.active_workspace_id;
      lastLoadedWsId.current = s.active_workspace_id;
      if (wsChanged) {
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
        await writes.current.tail;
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
    [loadState, notify],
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
    if (tab === 'settings' && !coverage) {
      loadCoverage();
    }
  }, [tab]);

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
    <div className="shell">
      {/* 左侧轻盈导航栏 */}
      <aside className={`rail ${railExpanded ? 'expanded' : ''}`}>
        <div className="brand" onClick={() => setRailExpanded((v) => !v)} title="点击展开/收起导航标题">
          <div className="brand-badge">
            <PenLine size={18} />
          </div>
          {railExpanded && <span className="brand-title">FreeHand</span>}
        </div>

        <button className={`nav-btn ${tab === 'prepare' ? 'active' : ''}`} onClick={() => changeTab('prepare')} title="1. 配置与材料">
          <SlidersHorizontal size={18} />
          {railExpanded && <span>配置</span>}
        </button>

        <button className={`nav-btn ${tab === 'workspace' ? 'active' : ''}`} onClick={() => changeTab('workspace')} title="2. 工作区审稿">
          <FileEdit size={18} />
          {railExpanded && <span>工作区</span>}
        </button>

        <button className={`nav-btn ${tab === 'render' ? 'active' : ''}`} onClick={() => changeTab('render')} title="3. 渲染与框选修字">
          <Sparkles size={18} />
          {railExpanded && <span>渲染导出</span>}
        </button>

        <button className={`nav-btn ${tab === 'capture' ? 'active' : ''}`} onClick={() => changeTab('capture')} title="在线压感手写采字板">
          <PenTool size={18} />
          {railExpanded && <span>在线采字</span>}
        </button>

        <div className="rail-spacer" />

        <button className="nav-btn" onClick={cycleTheme} title="切换明暗外观（跟随系统 / 浅色 / 深色）">
          {themeMode === 'system' ? <Monitor size={17} /> : resolvedTheme === 'dark' ? <Moon size={17} /> : <Sun size={17} />}
          {railExpanded && <span>{themeMode === 'system' ? '跟随系统' : resolvedTheme === 'dark' ? '深色' : '浅色'}</span>}
        </button>

        <button className={`nav-btn ${tab === 'settings' ? 'active' : ''}`} onClick={() => changeTab('settings')} title="设置与字库体检">
          <Settings size={18} />
          {railExpanded && <span>设置</span>}
        </button>
      </aside>

      {/* 右侧主区域 */}
      <div className="main">
        {/* 顶部就绪状态胶囊 + 规则入口 + 纸张入口 */}
        <header className="topbar">
          <span className="pill ok" title="左右工作区 2.5s 实时自动同步">
            <span className="dot pulse" />
            {bridge.caps.mode === 'mcp_app' ? '插件已同步' : '本地画布已同步'}
          </span>

          <button
            className={`pill ${!missingHandwriting && !missingPersonalModel ? 'ok' : 'warn'}`}
            style={{ cursor: 'pointer' }}
            onClick={() => changeTab('capture')}
            title="点击打开在线压感手写采字板"
          >
            <span className="dot" />
            笔迹 {doc.glyphs.natural_unique_chars}字 · {doc.models.personal_ckpt_ready ? `${doc.models.personal_ckpt_mb}MB` : '未微调'}
          </button>

          <span className={`pill ${state.textbooks.length > 0 ? 'ok' : 'warn'}`}>
            <BookCheck size={13} />
            实验书 {state.textbooks.length > 0 ? `${state.textbooks[0].chapter_count}章` : '未导入'}
          </span>

          <button
            className="pill accent"
            style={{ cursor: 'pointer' }}
            onClick={() => setModalMode('papers')}
            title="切换、预览或导入新学校报告纸模板"
          >
            <FileCheck2 size={13} />
            纸张：{state.render_defaults.paper}
          </button>

          <button
            className="pill"
            style={{ cursor: 'pointer' }}
            onClick={() => setModalMode('rules')}
            title="查看或自定义实验报告规范与 AI 环境规则"
          >
            <ScrollText size={13} />
            规则
          </button>

          <span
            className={`pill ${doc.gpu.available ? 'accent' : doc.gpu.diagnostic_warning ? 'warn' : ''}`}
            title={
              doc.gpu.available
                ? `后端: ${doc.gpu.backend?.toUpperCase() || 'GPU'} · 精度: ${doc.gpu.amp_dtype || 'auto'} · 自动批大小: ${doc.gpu.recommended_batch ?? '-'} · 步数: ${doc.gpu.recommended_steps ?? 12}`
                : doc.gpu.diagnostic_warning || 'CPU 轻量化模式（已自动精简步数与变体上限）'
            }
          >
            <Cpu size={13} />
            {doc.gpu.available
              ? `${(doc.gpu.name || 'GPU').replace('NVIDIA GeForce ', '').replace(' Laptop GPU', ' Laptop')}${doc.gpu.amp_dtype ? ` · ${doc.gpu.amp_dtype}` : ''}`
              : doc.gpu.diagnostic_warning
              ? 'CPU (需修复CUDA)'
              : 'CPU 轻量模式'}
          </span>

          <div style={{ flex: 1 }} />
          <button
            className="btn sm ghost"
            onClick={async () => {
              await writes.current.tail;
              await loadState(true);
              setSyncTick((n) => n + 1);
              setRefreshToken((n) => n + 1);
            }}
            title="手动立即刷新"
          >
            <RefreshCw size={13} />
          </button>
        </header>

        {/* NVIDIA 显卡驱动/PyTorch 失配诊断条：防止有独显用户静默回退 CPU 龟速运行 */}
        {doc.gpu.diagnostic_warning && (
          <div
            style={{
              padding: '8px 14px',
              background: 'var(--warn-soft)',
              borderBottom: '1px solid rgba(245,158,11,0.32)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 10,
              fontSize: 12.2,
              color: 'var(--text)',
            }}
          >
            <span style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
              <AlertTriangle size={14} color="var(--warn)" />
              {doc.gpu.diagnostic_warning}
            </span>
            {doc.gpu.diagnostic_fix_cmd && (
              <button
                className="btn sm"
                onClick={async () => {
                  try {
                    await navigator.clipboard.writeText(doc.gpu.diagnostic_fix_cmd || '');
                    notify('已复制 CUDA 修复命令，请在终端粘贴执行', 'ok');
                  } catch {
                    notify(doc.gpu.diagnostic_fix_cmd || '', 'info');
                  }
                }}
              >
                复制一键修复命令
              </button>
            )}
          </div>
        )}

        {/* 硬性手写数据缺失强提示横幅（只要没录字或没微调，全页面顶部强制可见并直达在线手写板！） */}
        {(missingHandwriting || missingPersonalModel) && tab !== 'capture' && (
          <div
            style={{
              padding: '9px 14px',
              background: 'var(--danger-soft)',
              borderBottom: '1px solid rgba(239,68,68,0.32)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 10,
              fontSize: 12.5,
              color: 'var(--danger)',
              fontWeight: 500,
            }}
          >
            <span style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
              <AlertTriangle size={15} />
              {missingHandwriting
                ? '硬性提示：你尚未录入任何手写字库数据！请先在内置画布直接书写采字后再渲染个人手写报告。'
                : '硬性提示：已录入亲笔字但尚未微调个人笔迹模型（personal_ckpt 缺失），无法用 AI 生成你的专属手写汉字。'}
            </span>
            <button className="btn sm primary" onClick={() => changeTab('capture')}>
              <PenTool size={13} /> 立即去手写录入 / 微调
            </button>
          </div>
        )}

        {headerError && (
          <div role="alert" className="review-checks">
            表头未保存。{headerError}。请先复制修改，再刷新或切换项目。
            <button className="btn sm" onClick={async () => {
              await writes.current.tail;
              await loadState(true);
            }}>重新载入表头</button>
          </div>
        )}

        {tab === 'prepare' && (
          <PrepareTab key={state.active_workspace_id || "standalone"}
            state={state}
            activeMd={activeMd}
            setActiveMd={setActiveMd}
            header={header}
            setHeader={editHeader}
            waitForHeaderWrites={() => writes.current.tail}
            extractedChapter={extractedChapter}
            setExtractedChapter={setExtractedChapter}
            onRefreshState={loadState}
            onSwitchWorkspace={handleSwitchWorkspace}
            onGoTab={(t) => setTab(t)}
            notify={notify}
          />
        )}

        {tab === 'workspace' && (
          <WorkspaceTab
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
              setTab('render');
              setAutoGpuTrigger((n) => n + 1);
            }}
            notify={notify}
          />
        )}

        {tab === 'render' && (
          <RenderTab
            key={JSON.stringify([state.active_workspace_id, activeMd])}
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
        )}

        {tab === 'capture' && (
          <HandwritingPadTab state={state} onRefreshState={loadState} notify={notify} />
        )}

        {tab === 'settings' && (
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
                        <button className="btn sm primary" onClick={() => changeTab('capture')}>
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
      </div>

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
