import {GlyphEditor} from './GlyphLibrary';
import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Download,
  Eye,
  FileCode2,
  Loader2,
  Paperclip,
  PenTool,
  RefreshCw,
  Save,
  Send,
  SlidersHorizontal,
  Sparkles,
  Wrench,
  X,
  Zap,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { bridge } from '../bridge';
import { pageSummary, previewOutput, renderRequest, requiresApproval, type RenderMode } from '../renderMode';
import type { ExperimentMaterial, GlyphBox, GlyphCompareItem, RenderPageData, StudioState } from '../types';

interface Props {
  onBusy:(busy:boolean)=>void;
  visible: boolean;
  state: StudioState;
  activeMd: string;
  activeWorkspaceId?: string | null;
  header: Record<string, string>;
  flushHeader: () => Promise<number | undefined>;
  materials: ExperimentMaterial[];
  syncTick?: number;
  refreshToken: number;
  autoGpuTrigger: number;
  onConsumeTrigger: () => void;
  onRefreshState: () => Promise<void>;
  onDirtyChange?: (dirty: boolean) => void;
  notify: (msg: string, kind?: 'ok' | 'err' | 'info') => void;
}

interface Rect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export const RenderTab: React.FC<Props> = ({
  state, visible,onBusy,
  activeMd,
  activeWorkspaceId,
  header,
  flushHeader,
  materials,
  syncTick = 0,
  refreshToken,
  autoGpuTrigger,
  onConsumeTrigger,
  onRefreshState,
  onDirtyChange,
  notify,
}) => {
  const [paper, setPaper] = useState(state.session.last_paper || state.render_defaults.paper || 'nju_physics');
  const [strokeWeight, setStrokeWeight] = useState<number>(
    state.session.last_stroke_weight ?? state.render_defaults.stroke_weight ?? 1.0,
  );
  const [previewDir, setPreviewDir] = useState<string>(state.session.last_preview_dir || '');
  const [pdfPath, setPdfPath] = useState<string>(state.session.last_pdf || '');
  const [pageNum, setPageNum] = useState<number>(1);
  const [pageData, setPageData] = useState<RenderPageData | null>(null);
  const [loadingPage, setLoadingPage] = useState(false);
  const [renderMode, setRenderMode] = useState<RenderMode | null>(null);
  const rendering = renderMode !== null;
  const [isDraft, setIsDraft] = useState(false);
  const [zoom, setZoom] = useState<number>(100);
  const [showSuspects, setShowSuspects] = useState<boolean>(true);
  const [showStylePop, setShowStylePop] = useState<boolean>(false);
  const stylePopRef = useRef<HTMLDivElement | null>(null);
  const pendingApproval = requiresApproval(activeWorkspaceId, state.workflow_status);
  useEffect(() => {
    if (!showStylePop) return;
    const onDown = (e: MouseEvent) => {
      if (stylePopRef.current && !stylePopRef.current.contains(e.target as Node)) setShowStylePop(false);
    };
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setShowStylePop(false); };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [showStylePop]);
  // 鼠标框选修字状态
  const frameRef = useRef<HTMLDivElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [lasso, setLasso] = useState<Rect | null>(null);
  const [selectedBoxes, setSelectedBoxes] = useState<GlyphBox[]>([]);
  const [compareItems, setCompareItems] = useState<GlyphCompareItem[]>([]);
  const [checkedKeys, setCheckedKeys] = useState<Record<string, boolean>>({});
  const [loadingCompare, setLoadingCompare] = useState(false);
  const [repairing, setRepairing] = useState(false);
  const [cfgBoost, setCfgBoost] = useState<number>(8.0);

  // 第 ③ 步集成导出悬浮弹窗（原始实验数据记录固定自动附在 PDF 末尾，零冗余开关！）
  const [showExport, setShowExport] = useState(false);
  const [exportFilename, setExportFilename] = useState('');
  const [exportFormat, setExportFormat] = useState<'pdf' | 'png_dir'>('pdf');
  const [exportDir, setExportDir] = useState('');
  const [choosingDir, setChoosingDir] = useState(false);
  const [saveMethod, setSaveMethod] = useState<'picker' | 'download' | 'server'>('picker');
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState('');
  const [exportNotice, setExportNotice] = useState('');
  const exportDialog = useRef<HTMLDialogElement>(null);
  const exportButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const dialog = exportDialog.current;
    if (!showExport || !dialog) return;
    const trigger = exportButton.current;
    dialog.showModal();
    return () => {
      dialog.close();
      trigger?.focus();
    };
  }, [showExport]);

  const appendCandidates = useMemo(
    () =>
      materials.filter(
        (m) => m.kind === 'raw_data' && Boolean(m.append_to_pdf) && ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.pdf'].includes(m.ext),
      ),
    [materials],
  );

  useEffect(() => {
    setIsDraft(false);
    setPreviewDir(state.session.last_preview_dir || '');
    setPdfPath(state.session.last_pdf || '');
    setPageData(null);

    setShowExport(false);
    setExportFilename('');
    setExportNotice('');
  }, [state.session.last_preview_dir, state.session.last_pdf]);

  useEffect(() => { setPageNum(1); }, [activeMd]);
  useEffect(() => {
    if(!visible)return;
    const navigate = (e: KeyboardEvent) => {
      if (!pageData || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || e.defaultPrevented ||
          (e.target as HTMLElement)?.closest?.('input,textarea,select,[contenteditable],dialog,[role="dialog"]') ||
          showExport || !['ArrowLeft', 'ArrowRight'].includes(e.key)) return;
      e.preventDefault();
      setPageNum(n => Math.max(1, Math.min(pageData.total_pages, n + (e.key === 'ArrowRight' ? 1 : -1))));
    };
    window.addEventListener('keydown', navigate);
    return () => window.removeEventListener('keydown', navigate);
  }, [pageData, showExport, visible]);

  const pageRequest = useRef(0);
  const loadPage = async (dir: string, num: number) => {
    const request = ++pageRequest.current;
    if (!dir) return;
    setLoadingPage(true);
    try {
      const res = await bridge.callTool<RenderPageData>('hwlab_app_page', {
        preview_dir: dir,
        workspace_id: activeWorkspaceId || undefined,
        page_num: num,
        max_width: 1120,
      });
      if (request !== pageRequest.current) return;
      setPageData(res);
      setPageNum(res.page_num);
    } catch (e: any) {
      if (request === pageRequest.current) setPageData(null);
      if (request === pageRequest.current) notify(e.message || '加载手写预览页失败', 'err');
    } finally {
      if (request === pageRequest.current) setLoadingPage(false);
    }
  };

  useEffect(() => {
    if (visible && previewDir) loadPage(previewDir, pageNum);
    return () => { pageRequest.current++; };
  }, [previewDir, pageNum, refreshToken,visible]);

  const triggerRender = async (mode: RenderMode) => {
    if(!state.doctor.glyphs.natural_unique_chars)return notify("请先录入个人笔迹","err");
    if (!activeMd) {
      notify('请先在「配置」页选择一份 Markdown 报告', 'err');
      return;
    }
    if (mode !== 'draft' && pendingApproval) {
      notify('请先完成实验分析并在印刷审阅中定稿，或使用草稿预览。', 'info');
      return;
    }
    setRenderMode(mode);
    try {
      await flushHeader();
      const { tool, noGpu } = renderRequest(mode);
      const res = await bridge.callTool(tool, {
        input_md: activeMd,
        paper,
        header,
        stroke_weight: strokeWeight,
        no_gpu: noGpu,
        workspace_id: activeWorkspaceId || undefined,
      });
      const output = previewOutput(mode, res);
      setIsDraft(output.draft);
      setPdfPath(output.pdf);
      setPreviewDir(output.dir);
      setPageData(null);
      setPageNum(n => Math.min(n, res.pages || n));
      setExportFilename('');
      setExportNotice('');
      if (!output.draft) await onRefreshState();
      notify(output.draft
        ? `草稿预览已生成，共 ${res.pages} 页`
        : `渲染完成：共 ${res.pages} 页（耗时 ${res.total_seconds}s，GPU 新补字 ${res.gpu_stats?.generated_images || 0} 张）`,
        'ok',
      );
    } catch (e: any) {
      notify(e.message || '渲染失败', 'err');
    } finally {
      setRenderMode(null);
    }
  };

  // 纯 Markdown 工作区的第 ② 步仅生成草稿，完成审批后按设备选择正式渲染方式。
  const canAccelerate=state.doctor.gpu.available && !!state.doctor.models.base_models_ready;
  useEffect(()=>{onBusy(rendering||repairing);return ()=>onBusy(false)},[rendering,repairing,onBusy]);
  const opened=useRef(false);
  useEffect(()=>{
    if(!visible||opened.current||activeMd!==state.session.active_md||!activeMd||!state.doctor.glyphs.natural_unique_chars)return;
    opened.current=true;
    // Opening a view never approves or launches generation of a final report.
    if(!previewDir&&!autoGpuTrigger&&!rendering) void triggerRender('draft');
  },[visible,activeMd,previewDir,autoGpuTrigger]);
  const lastHandledTrigger = useRef(0);
  useEffect(() => {
    if (autoGpuTrigger > 0 && autoGpuTrigger !== lastHandledTrigger.current) {
      lastHandledTrigger.current = autoGpuTrigger;
      onConsumeTrigger();
      triggerRender(pendingApproval ? 'draft' : canAccelerate ? 'gpu' : 'cpu');
    }
  }, [autoGpuTrigger]);

  const compareRequest = useRef(0);
  useEffect(() => {
    compareRequest.current++;
    setSelectedBoxes([]);
    setCompareItems([]);
    setLasso(null);
    setLoadingCompare(false);
  }, [activeMd, previewDir, pageNum, pdfPath]);

  const openCompareForBoxes = async (boxes: GlyphBox[]) => {
    const request = ++compareRequest.current;
    setCompareItems([]);
    if (!boxes.length || loadingPage || pageData?.page_num !== pageNum) {
      setSelectedBoxes([]);
      setLoadingCompare(false);
      return;
    }
    setSelectedBoxes(boxes);
    const samples: {id?:string;sha256?:string}[]=[];
    const uniqueTokens: string[] = [];
    const seen = new Set<string>();
    for (const b of boxes) {
      const tok = b.v > 0 ? `${b.ch}:${b.v}` : b.ch;
      if (!seen.has(b.sample_id||tok)) {
        seen.add(b.sample_id||tok);
        samples.push({id:b.sample_id,sha256:b.sha256});
        uniqueTokens.push(tok);
      }
    }
    const initChecked: Record<string, boolean> = {};
    uniqueTokens.forEach((k) => {
      initChecked[k] = true;
    });
    setCheckedKeys(initChecked);
    setLoadingCompare(true);
    try {
      const res = await bridge.callTool<{ items: GlyphCompareItem[] }>('hwlab_app_glyph_compare', {
        items: uniqueTokens, samples,
      });
      if (request !== compareRequest.current) return;
      setCompareItems(res.items || []);
    } catch (e: any) {
      if (request !== compareRequest.current) return;
      notify(e.message || '读取字形对比失败', 'err');
    } finally {
      if (request === compareRequest.current) setLoadingCompare(false);
    }
  };

  const getRelativePct = (ev: React.MouseEvent): { x: number; y: number } | null => {
    const el = frameRef.current;
    if (!el) return null;
    const rect = el.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height));
    return { x, y };
  };

  const onMouseDown = (ev: React.MouseEvent) => {
    if (ev.button !== 0 || !pageData || pageData.is_attachment || pageData.page_num!==pageNum) return;
    const pt = getRelativePct(ev);
    if (!pt) return;
    setDragging(true);
    setDragStart(pt);
    setLasso({ x0: pt.x, y0: pt.y, x1: pt.x, y1: pt.y });
  };

  const onMouseMove = (ev: React.MouseEvent) => {
    if (!dragging || !dragStart) return;
    const pt = getRelativePct(ev);
    if (!pt) return;
    setLasso({
      x0: Math.min(dragStart.x, pt.x),
      y0: Math.min(dragStart.y, pt.y),
      x1: Math.max(dragStart.x, pt.x),
      y1: Math.max(dragStart.y, pt.y),
    });
  };

  const onMouseUp = () => {
    if (!dragging || !lasso || !pageData) {
      setDragging(false);
      return;
    }
    setDragging(false);
    const [ow, oh] = pageData.orig_size;
    const rx0 = lasso.x0 * ow;
    const ry0 = lasso.y0 * oh;
    const rx1 = lasso.x1 * ow;
    const ry1 = lasso.y1 * oh;
    const isClick = Math.abs(rx1 - rx0) < 12 && Math.abs(ry1 - ry0) < 12;

    const hits = pageData.boxes.filter((b) => {
      const bx0 = b.x;
      const by0 = b.y;
      const bx1 = b.x + b.w;
      const by1 = b.y + b.h;
      if (isClick) {
        return rx0 >= bx0 - 8 && rx0 <= bx1 + 8 && ry0 >= by0 - 8 && ry0 <= by1 + 8;
      }
      return !(bx1 < rx0 || bx0 > rx1 || by1 < ry0 || by0 > ry1);
    });
    setLasso(null);
    if (hits.length > 0) {
      openCompareForBoxes(hits);
    } else if (!isClick) {
      notify('选框内未命中字符，请拖动框住手写文字区域', 'info');
    }
  };

  const selectedItems = compareItems.filter(it => checkedKeys[it.sample_id||`${it.char}:${it.variant}`] !== false);
  const activeTokens = selectedItems.map(it => `${it.char}:${it.variant}`);
  const selectedChars = Array.from(new Set(selectedItems.map(it => it.char))).join('');
  const repairTokens = activeTokens.filter(token => /^[\u3400-\u4dbf\u4e00-\u9fff]/u.test(token));

  const handleRepairSelected = async () => {
    if (repairTokens.length === 0) return;
    setRepairing(true);
    try {
      const res = await bridge.callTool('hwlab_repair_glyphs', {
        items: repairTokens,
        cfg_boost: cfgBoost,
        num_candidates: 4,
        warp_strength: 0.18,
      });
      notify(`已完成 ${res.repaired?.length || repairTokens.length} 个字个性化重修，正在刷新纸面...`, 'ok');
      setSelectedBoxes([]);
      setCompareItems([]);
      await triggerRender(isDraft || pendingApproval ? 'draft' : 'cpu');
    } catch (e: any) {
      notify(e.message || '定向修字失败', 'err');
    } finally {
      setRepairing(false);
    }
  };

  const setLock = async (locked: boolean) => {
    try {
      await bridge.callTool('hwlab_app_patch_chars', { chars: selectedChars, locked });
      notify(locked ? '已加入在线采字的锁定补写表，重新渲染时优先使用最新亲笔' : '已解除亲笔锁定', 'ok');
    } catch (e:any) { notify(e.message, 'err'); }
  };

  const handleMakePatchSheet = async () => {
    if (!selectedChars) return;
    try {
      const res = await bridge.callTool('hwlab_generate_sheet', { extra_chars: selectedChars });
      notify(`已为「${selectedChars}」生成顽固字补写格：${res.out_dir}`, 'ok');
    } catch (e: any) {
      notify(e.message || '生成补写格失败', 'err');
    }
  };

  const handleSendBoxesToAI = async () => {
    const prompt = `我在手写报告第 ${pageNum} 页框选了以下字符需要核查/调整：[${activeTokens.join(', ')}]（字符：${selectedChars}），报告文件：${activeMd}`;
    try {
      const mode = await bridge.sendToAgent(prompt);
      notify(mode === 'copied' ? '已复制框选批注指令至剪贴板' : '已将框选批注发回 AI 对话', 'ok');
    } catch {
      notify('未能发送或复制批注，请重试。', 'err');
    }
  };

  const canExport = Boolean(
    !isDraft && !pendingApproval && !rendering && !repairing && !loadingPage
    && pageData && pageData.page_num === pageNum && pageData.preview_dir === previewDir,
  );
  const pdfInBrowser = exportFormat === 'pdf' && bridge.caps.mode === 'local_http';
  const showSaveFilePicker = window === window.top ? (window as Window & {
    showSaveFilePicker?: (options: { suggestedName: string; types: Array<{
      description: string;
      accept: Record<string, string[]>;
    }> }) => Promise<FileSystemFileHandle>;
  }).showSaveFilePicker : undefined;
  const saveViaBrowser = pdfInBrowser && saveMethod !== 'server';
  const chooseLocation = saveViaBrowser && saveMethod === 'picker' && !!showSaveFilePicker;
  const suggestedFilename = (pdfPath.split(/[\\/]/).pop()?.replace(/\.pdf$/i, '') || '实验报告') + '_final';
  const recordPages = appendCandidates.every(m => m.page_count)
    ? appendCandidates.reduce((n, m) => n + (m.page_count ?? 0), 0) : undefined;
  const handleExport = async () => {
    if (!canExport) return;
    setExportError('');
    setExportNotice('');
    setExporting(true);
    try {
      await flushHeader();
      const appendIds = exportFormat === 'pdf' && appendCandidates.length ? appendCandidates.map(m => m.id) : undefined;
      if (saveViaBrowser) {
        const name = (exportFilename.trim() || suggestedFilename).replace(/[\\/:*?"<>|]/g, '_');
        const filename = /\.pdf$/i.test(name) ? name : `${name}.pdf`;
        const handle = chooseLocation ? await showSaveFilePicker!.call(window, {
          suggestedName: filename,
          types: [{ description: 'PDF 文档', accept: { 'application/pdf': ['.pdf'] } }],
        }) : null;
        const protectedNames = [pdfPath.split(/[\\/]/).pop(), ...materials.map((m) => m.name)];
        if (handle && protectedNames.some((name) => name?.toLowerCase() === handle.name.toLowerCase())) {
          throw new Error('所选文件名与正文或已登记材料同名，请使用新文件名以保留原件。');
        }
        const response = await bridge.downloadReportPdf({
          workspace_id: activeWorkspaceId || undefined,
          expected_preview_dir: previewDir,
          append_material_ids: appendIds,
        });
        if (handle) {
          if (!response.body) throw new Error('未收到 PDF 内容，请重试。');
          const writable = await handle.createWritable().catch(async (error) => {
            await response.body?.cancel().catch(() => {});
            throw error;
          });
          await response.body.pipeTo(writable);
          notify(`已保存 PDF：${handle.name}`, 'ok');
        } else {
          const url = URL.createObjectURL(await response.blob());
          const link = document.createElement('a');
          link.href = url;
          link.download = filename;
          document.body.append(link);
          link.click();
          link.remove();
          window.setTimeout(() => URL.revokeObjectURL(url), 1000);
          notify('PDF 已交给浏览器下载。', 'ok');
        }
        setExportNotice(pageSummary(
          Number(response.headers.get('X-HWLAB-Body-Pages')),
          Number(response.headers.get('X-HWLAB-Attachment-Pages')),
          Number(response.headers.get('X-HWLAB-Total-Pages')),
        ) + (response.headers.get('X-HWLAB-PDF-Over-Limit') === '1' ? ' PDF 仍超过配置的大小上限。' : ''));
        setShowExport(false);
        return;
      }
      const res = await bridge.callTool('hwlab_app_export', {
        src_pdf: pdfPath || undefined,
        preview_dir: previewDir || undefined,
        expected_preview_dir: previewDir,
        export_format: exportFormat,
        filename: exportFilename.trim() || undefined,
        target_dir: exportDir.trim() || undefined,
        append_material_ids: appendIds,
        workspace_id: activeWorkspaceId || undefined,
      });
      setExportNotice(exportFormat === 'pdf'
        ? pageSummary(res.body_pages, res.appended_pages, res.total_pages)
            + (res.compression_warning ? ` ${res.compression_warning}` : '')
        : `共 ${res.pages} 页。`);
      notify(`导出完成：${res.exported_path}`, 'ok');
      setShowExport(false);
    } catch (e: any) {
      if (e.name === 'AbortError') return;
      if (['NotAllowedError', 'NoModificationAllowedError', 'SecurityError'].includes(e.name)
          || /permission denied|access is denied|拒绝访问|winerror 32/i.test(e.message || '')) {
        setExportError('无法保存到该位置。请关闭已打开的同名文件，或选择有写入权限的文件夹并使用新文件名。');
      } else {
        setExportError(e.message || '导出失败');
      }
    } finally {
      setExporting(false);
    }
  };

  const suspectBoxes = useMemo(() => {
    if (!pageData || !showSuspects) return [];
    return pageData.boxes.filter((b) => {
      const key = `${b.ch}:${b.v}`;
      return Boolean(pageData.fidelity_map[key]?.flagged);
    });
  }, [pageData, showSuspects]);

  const fallbackCount = useMemo(() => {
    if (!pageData) return 0;
    return pageData.boxes.filter((b) => b.src === 'fallback').length;
  }, [pageData]);

  const frameWidthPx = Math.round(680 * (zoom / 100));

  return (
    <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
      {/* 单行极简顶栏（与印刷审阅保持一致的简洁度） */}
      <div className="fh-tools fh-hand-tools">
        <div className="fh-page-nav">
          <button
            className="btn sm ghost mat-icon-btn"
            aria-label="上一页"
            disabled={!pageData || pageNum <= 1 || loadingPage}
            onClick={() => setPageNum((p) => Math.max(1, p - 1))}
          >
            <ChevronLeft size={14} />
          </button>
          <span className="tabular fh-page-indicator">
            {pageData ? <><input key={pageNum} aria-label="跳转页码" type="number" min={1} max={pageData.total_pages}
              defaultValue={pageNum} className="fh-page-input" onKeyDown={e => { if (e.key === 'Enter') e.currentTarget.blur(); }}
              onBlur={e => {
                const n = Math.max(1, Math.min(pageData.total_pages, Math.trunc(e.currentTarget.valueAsNumber) || pageNum));
                e.currentTarget.value = String(n);
                setPageNum(n);
              }} />/{pageData.total_pages}</> : '暂无'}
          </span>
          <button
            className="btn sm ghost mat-icon-btn"
            aria-label="下一页"
            disabled={!pageData || pageNum >= pageData.total_pages || loadingPage}
            onClick={() => setPageNum((p) => Math.min(pageData?.total_pages ?? 1, p + 1))}
          >
            <ChevronRight size={14} />
          </button>
          <span className="fh-vsep" />
          <button className="btn sm ghost mat-icon-btn" aria-label="缩小" onClick={() => setZoom((z) => Math.max(60, z - 15))}>
            <ZoomOut size={13} />
          </button>
          <span className="tabular" style={{ fontSize: 11.5, minWidth: 32, textAlign: 'center' }}>{zoom}%</span>
          <button className="btn sm ghost mat-icon-btn" aria-label="放大" onClick={() => setZoom((z) => Math.min(165, z + 15))}>
            <ZoomIn size={13} />
          </button>
        </div>

        {/* 纸面样式与渲染模式收纳气泡 */}
        <div className="fh-style-wrap" ref={stylePopRef}>
          <button
            className={`btn sm ${showStylePop ? 'active' : ''}`}
            aria-expanded={showStylePop}
            onClick={() => setShowStylePop((v) => !v)}
            title={`调整报告纸模板、笔迹粗细（当前 ${strokeWeight.toFixed(2)}×）与重排方式`}
          >
            <SlidersHorizontal size={13} />
            样式
          </button>
          {showStylePop && (
            <div className="fh-style-pop" role="dialog" aria-label="纸面样式与重排">
              <label className="fh-pop-field">
                <span>报告纸模板</span>
                <select className="select" value={paper} onChange={(e) => setPaper(e.target.value)}>
                  {state.papers.map((p) => (
                    <option key={p.name} value={p.name}>{p.name}</option>
                  ))}
                </select>
              </label>
              <label className="fh-pop-field">
                <span style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span>笔迹粗细</span>
                  <strong className="tabular">{strokeWeight.toFixed(2)}×</strong>
                </span>
                <input
                  type="range"
                  min={0.75}
                  max={1.35}
                  step={0.05}
                  value={strokeWeight}
                  onChange={(e) => setStrokeWeight(parseFloat(e.target.value))}
                  style={{ width: '100%', accentColor: 'var(--accent)' }}
                />
              </label>
              <div className="fh-pop-actions">
                <button className="btn sm" disabled={!activeMd || rendering || repairing}
                  onClick={() => { setShowStylePop(false); triggerRender('draft'); }}>
                  <Eye size={12} /> 草稿预览
                </button>
                <button className="btn sm" disabled={rendering || repairing || pendingApproval}
                  onClick={() => { setShowStylePop(false); triggerRender('cpu'); }}>
                  <Zap size={12} /> 极速重排
                </button>
                {canAccelerate && (
                  <button className="btn sm primary" disabled={rendering || repairing || pendingApproval}
                    onClick={() => { setShowStylePop(false); triggerRender('gpu'); }}>
                    <Sparkles size={12} /> GPU 补字
                  </button>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="fh-hand-right">
          <button
            className={`btn sm ${showSuspects && (pageData?.flagged_count ?? 0) > 0 ? 'fh-suspect-on' : 'ghost'}`}
            onClick={() => setShowSuspects((v) => !v)}
            title="高亮骨架保真度低于 0.42 的可疑 AI 字"
          >
            <AlertTriangle size={13} />
            可疑 ({pageData?.flagged_count ?? 0})
          </button>

          {pendingApproval ? (
            <button className="btn sm" disabled={!activeMd || rendering || repairing}
              onClick={() => triggerRender('draft')} title="使用现有字形预览排版，不更改定稿记录">
              {renderMode === 'draft' ? <Loader2 size={13} className="spin" /> : <Eye size={13} />}
              {renderMode === 'draft' ? '预览中...' : '草稿预览'}
            </button>
          ) : (
            <button className="btn sm" disabled={rendering || repairing}
              onClick={() => triggerRender(canAccelerate ? 'gpu' : 'cpu')}
              title={canAccelerate ? '应用当前纸面样式并 GPU 补字重排' : '应用当前纸面样式重新排版'}>
              {rendering ? <Loader2 size={13} className="spin" /> : canAccelerate ? <Sparkles size={13} /> : <RefreshCw size={13} />}
              {rendering ? '渲染中...' : canAccelerate ? 'GPU 重排' : '重新排版'}
            </button>
          )}

          <button
            className="btn sm primary"
            ref={exportButton}
            onClick={() => { setExportError(''); setShowExport(true); }}
            disabled={!canExport}
            title={isDraft || pendingApproval ? '请先定稿并正式渲染' : rendering ? '渲染完成后可导出' : undefined}
          >
            <Download size={13} /> 导出 PDF
          </button>
        </div>
      </div>

      {exportNotice && <div role="status" className="fh-diag-bar"><span className="fh-diag-text">{exportNotice}</span></div>}
      {(isDraft || pendingApproval || (state.workflow_status && !state.workflow_status.approval_valid && state.workflow_status.approval_stale_reason)) && (
        <div role="status" className="fh-diag-bar">
          <AlertTriangle size={13} className="fh-diag-icon" />
          <span className="fh-diag-text">
            {isDraft && <strong>草稿预览 · </strong>}
            {state.workflow_status && !state.workflow_status.approval_valid && state.workflow_status.approval_stale_reason
              ? `请返回印刷审阅重新确认定稿：${state.workflow_status.approval_stale_reason}`
              : pendingApproval
                ? '完成实验分析并在印刷审阅中确认定稿后，即可正式渲染并导出 PDF。'
                : '点击「重新排版」或「样式」生成正式稿后即可导出。'}
          </span>
        </div>
      )}

      {fallbackCount > 0 && !rendering && (
        <div className="fh-diag-bar">
          <span className="fh-diag-text">
            本页回退 · 汉字 {pageData?.fallback_hanzi ?? 0} 处，符号及其他 {pageData?.fallback_symbols ?? 0} 处。
          </span>
          {!isDraft && !pendingApproval && !!pageData?.fallback_hanzi && <button className="btn sm primary" disabled={repairing} onClick={() => triggerRender('gpu')}>
            <Sparkles size={12} /> GPU 补齐汉字
          </button>}
        </div>
      )}

      {/* 主舞台：仿真手写纸框选画布 */}
      <div className="render-stage">
        <div className="paper-viewport">
          {pageData && (
            <div className="fh-paper-hint">
              {pageData.is_attachment ? '原始记录 · 只读附页' : '提示：点击可疑红框或拖动框选纸面文字，即可原地补写锁定'}
            </div>
          )}

          {loadingPage && !pageData && (
            <div style={{ padding: 48, color: 'var(--text-muted)', display: 'flex', gap: 8, alignItems: 'center' }}>
              <Loader2 size={18} className="spin" /> 正在加载仿真手写纸与单字坐标...
            </div>
          )}

          {!loadingPage && !pageData && (
            <div className="card" style={{ padding: 32, textAlign: 'center', maxWidth: 420 }}>
              <div style={{ fontWeight: 600, fontSize: 15, marginBottom: 8 }}>还没有渲染预览</div>
              <div style={{ color: 'var(--text-sub)', fontSize: 13, marginBottom: 16 }}>
                {!activeMd ? '请先在侧栏选择一份 Markdown 报告。'
                  : '点击上方「草稿预览」即可翻页、查看回退字形和框选修字。'}
              </div>
            </div>
          )}

          {pageData && (
            <div
              ref={frameRef}
              className="paper-frame"
              style={{ width: frameWidthPx, maxWidth: '100%' }}
              onMouseDown={onMouseDown}
              onMouseMove={onMouseMove}
              onMouseUp={onMouseUp}
            >
              <img src={pageData.data_url} alt={`手写第 ${pageData.page_num} 页`} draggable={false} />

              <div className="box-overlay">
                {suspectBoxes.map((b, i) => (
                  <div
                    key={`sus_${i}`}
                    className="glyph-suspect"
                    style={{
                      left: `${(b.x / pageData.orig_size[0]) * 100}%`,
                      top: `${(b.y / pageData.orig_size[1]) * 100}%`,
                      width: `${(b.w / pageData.orig_size[0]) * 100}%`,
                      height: `${(b.h / pageData.orig_size[1]) * 100}%`,
                    }}
                    title={`可疑字「${b.ch}#v${b.v}」保真分 ${pageData.fidelity_map[`${b.ch}:${b.v}`]?.score ?? '-'}，点击修补`}
                    onClick={(ev) => {
                      ev.stopPropagation();
                      openCompareForBoxes([b]);
                    }}
                  />
                ))}

                {selectedBoxes.map((b, i) => (
                  <div
                    key={`sel_${i}`}
                    className="glyph-selected"
                    style={{
                      left: `${(b.x / pageData.orig_size[0]) * 100}%`,
                      top: `${(b.y / pageData.orig_size[1]) * 100}%`,
                      width: `${(b.w / pageData.orig_size[0]) * 100}%`,
                      height: `${(b.h / pageData.orig_size[1]) * 100}%`,
                    }}
                  />
                ))}

                {lasso && (
                  <div
                    className="lasso-rect"
                    style={{
                      left: `${lasso.x0 * 100}%`,
                      top: `${lasso.y0 * 100}%`,
                      width: `${(lasso.x1 - lasso.x0) * 100}%`,
                      height: `${(lasso.y1 - lasso.y0) * 100}%`,
                    }}
                  />
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Antigravity 式纸面框选修字悬浮批注卡 */}
      {selectedBoxes.length > 0 && (
        <div className="popover-card">
          <div className="card-header" style={{ padding: '10px 14px' }}>
            <span style={{ display: 'flex', alignItems: 'center', gap: 7 }}>
              <Wrench size={15} color="var(--accent)" />
              框选修字批注（命中 {compareItems.length} 个变体）
            </span>
            <button
              className="btn sm ghost"
              aria-label="关闭修字对比"
              onClick={() => {
                compareRequest.current++;
                setLoadingCompare(false);
                setSelectedBoxes([]);
                setCompareItems([]);
              }}
            >
              <X size={14} />
            </button>
          </div>

          {loadingCompare ? (
            <div style={{ padding: 24, textAlign: 'center', color: 'var(--text-muted)' }}>
              <Loader2 size={16} className="spin" /> 正在比对标准宋体骨架...
            </div>
          ) : (
            <div className="glyph-compare-grid">
              {compareItems.map((it) => {
                const key = it.sample_id||`${it.char}:${it.variant}`;
                const checked = checkedKeys[key] !== false;
                return (
                  <div
                    key={key}
                    className={`glyph-tile ${checked ? 'checked' : ''}`}
                    onClick={() => setCheckedKeys((p) => ({ ...p, [key]: !checked }))}
                  >
                    <div className="glyph-pair">
                      <img src={it.ref_data_url} alt={`参照 ${it.char}`} />
                      {it.gen_data_url ? (
                        <img src={it.gen_data_url} alt={`手写 ${it.char}`} />
                      ) : (
                        <div style={{ display: 'grid', placeItems: 'center', fontSize: 10, color: '#999' }}>未生成</div>
                      )}
                    </div>
                    <div style={{ marginTop: 4, display: 'flex', justifyContent: 'space-between', fontSize: 11.5 }}>
                      <strong>
                        {it.char} <span style={{ color: 'var(--text-muted)', fontWeight: 400 }}>{it.source==='ai'?'AI':it.source==='natural'?'亲笔':'回退'}</span>
                      </strong>
                      <span
                        className="tabular"
                        style={{
                          color: it.fidelity && it.fidelity.score < 0.42 ? 'var(--danger)' : 'var(--text-sub)',
                        }}
                      >
                        {it.fidelity ? it.fidelity.score.toFixed(2) : '-'}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          <div
            style={{
              padding: '10px 12px',
              borderTop: '1px solid var(--border)',
              display: 'flex',
              flexDirection: 'column',
              gap: 8,
            }}
          >
            {selectedItems.length===1&&<GlyphEditor key={selectedItems[0].char} text={selectedItems[0].char}
             used={selectedItems[0].sample_id} notify={notify} changed={async()=>{
               await onRefreshState();
               await triggerRender(isDraft||pendingApproval?'draft':'cpu');
             }}/>}
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <button
                className="btn sm primary"
                style={{ flex: 1 }}
                disabled={!canAccelerate || rendering || repairing || repairTokens.length === 0}
                onClick={handleRepairSelected}
              >
                {repairing ? <Loader2 size={13} className="spin" /> : <RefreshCw size={13} />}
                {repairing ? 'GPU 重修中...' : `重新生成 (${repairTokens.length})`}
              </button>
              <button className="btn sm" disabled={loadingCompare || !activeTokens.length} onClick={() => setLock(true)}>补写并锁定亲笔</button>
              <button className="btn sm" disabled={loadingCompare || !activeTokens.length} onClick={() => setLock(false)}>解锁</button>
              <button className="btn sm" onClick={handleMakePatchSheet} disabled={activeTokens.length === 0}>
                <PenTool size={13} /> 生成补写单
              </button>
              <button className="btn sm" onClick={handleSendBoxesToAI} disabled={activeTokens.length === 0}>
                <Send size={13} /> 发给 AI
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 第 ③ 步集成导出悬浮弹窗（含自动将原始数据记录附在 PDF 末尾！） */}
      {showExport && (
        <dialog ref={exportDialog} className="modal-box export-dialog" aria-labelledby="export-title"
          onCancel={(event) => { event.preventDefault(); setShowExport(false); }}>
            <div className="card-header">
              <span id="export-title" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Download size={16} color="var(--accent)" />
                导出最终手写实验报告
              </span>
              <button className="btn sm ghost" aria-label="关闭导出窗口" onClick={() => setShowExport(false)}>
                <X size={14} />
              </button>
            </div>
            <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 11 }}>
              {pageData?.fallback_count != null && (
                <span style={{ fontSize: 12 }}>正文楷体回退：{pageData.fallback_count} 处</span>
              )}
              <label style={{ fontSize: 12, color: 'var(--text-sub)' }}>
                文件名
                <input
                  className="input"
                  style={{ marginTop: 4 }}
                  value={exportFilename}
                  placeholder={exportFormat === 'pdf' ? suggestedFilename : '使用当前预览目录名'}
                  onChange={(e) => setExportFilename(e.target.value)}
                />
              </label>
              <label style={{ fontSize: 12, color: 'var(--text-sub)' }}>
                导出格式
                <select
                  className="select"
                  style={{ marginTop: 4 }}
                  value={exportFormat}
                  onChange={(e) => setExportFormat(e.target.value as 'pdf' | 'png_dir')}
                >
                  <option value="pdf">多页高清 PDF（支持末尾自动附原始实验数据页）</option>
                  <option value="png_dir">逐页 PNG 图片文件夹</option>
                </select>
              </label>
              {pdfInBrowser && (
                <label style={{ fontSize: 12, color: 'var(--text-sub)' }}>
                  保存方式
                  <select className="select" style={{ marginTop: 4 }}
                    value={saveMethod === 'picker' && !showSaveFilePicker ? 'download' : saveMethod}
                    onChange={(event) => setSaveMethod(event.target.value as typeof saveMethod)}>
                    {showSaveFilePicker && <option value="picker">选择文件夹和文件名</option>}
                    <option value="download">浏览器下载</option>
                    <option value="server">保存到工作区或指定路径</option>
                  </select>
                </label>
              )}
              {!saveViaBrowser && <label style={{ fontSize: 12, color: 'var(--text-sub)' }}>
                保存位置（留空使用默认位置）
                <input
                  className="input"
                  style={{ marginTop: 4 }}
                  placeholder={state.default_export_dir || '当前工作区的输出目录'}
                  value={exportDir}
                  onChange={(e) => setExportDir(e.target.value)}
                />
                <button type="button" className="btn sm" disabled={choosingDir || exporting} onClick={async () => {
                  setChoosingDir(true);
                  try {
                    const path = (await bridge.callTool('hwlab_app_workspaces', { action:'choose_dir' })).directory;
                    if (path) setExportDir(path);
                  } catch (e: any) { setExportError(e.message || '系统选择器不可用，请输入目录路径'); }
                  finally { setChoosingDir(false); }
                }}>{choosingDir ? '正在选择…' : '选择目录'}</button>
              </label>}

              {exportFormat === 'pdf' && (
                <div
                  style={{
                    padding: '10px 12px',
                    borderRadius: 11,
                    background: 'var(--bg-subtle)',
                    border: '1px solid var(--border)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 8,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12.5, fontWeight: 600 }}>
                    <Paperclip size={13} color="var(--accent)" />
                    {pageSummary(pageData?.body_pages ?? pageData?.total_pages, recordPages)}
                  </div>
                  {appendCandidates.length > 0 ? (
                    <ol style={{ margin: 0, paddingInlineStart: 20 }}>
                      {appendCandidates.map((m) => (
                        <li key={m.id}>{m.thumbnail && <img width={52} src={m.thumbnail} alt="" />} {m.name} · {m.page_count ?? "?"} 页{m.missing ? '（文件缺失）' : ''}</li>
                      ))}
                    </ol>
                  ) : (
                    <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                      当前清单没有附件。
                    </div>
                  )}
                  <div>如需调整附件，请回到「配置与材料」，修改后重新定稿。</div>
                  {!!state.pending_materials_count && (
                    <div>还有 {state.pending_materials_count} 份材料尚未绑定。要附在本报告，请先到「配置与材料」绑定。</div>
                  )}
                </div>
              )}

              {pendingApproval && <div role="alert">当前报告需要重新定稿并渲染后才能导出 PDF。</div>}
              {exportError && <div role="alert">{exportError}</div>}
              <div style={{ display: 'flex', gap: 8, marginTop: 4 }}>
                <button className="btn" style={{ flex: 1 }} onClick={() => setShowExport(false)}>
                  取消
                </button>
                <button className="btn primary" style={{ flex: 1 }} disabled={choosingDir || exporting || !canExport} onClick={handleExport}>
                  {exporting ? <Loader2 size={14} className="spin" /> : <Download size={14} />}
                  {chooseLocation ? '选择位置并保存' : saveViaBrowser ? '下载 PDF' : '确认导出'}
                </button>
              </div>
            </div>
        </dialog>
      )}
    </div>
  );
};
