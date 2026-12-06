import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  Eye,
  FileSpreadsheet,
  FileText,
  FolderPlus,
  Loader2,
  Paperclip,
  Plus,
  Presentation,
  Scissors,
  Search,
  Send,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { bridge } from '../bridge';
import type { ChapterHit, ExperimentMaterial, StudioState } from '../types';

interface Props {
  state: StudioState;
  activeMd: string;
  setActiveMd: (path: string) => void;
  header: Record<string, string>;
  setHeader: React.Dispatch<React.SetStateAction<Record<string, string>>>;
  extractedChapter: any;
  setExtractedChapter: (val: any) => void;
  onRefreshState: () => Promise<void>;
  onGoTab: (tab: 'workspace' | 'render') => void;
  notify: (msg: string, kind?: 'ok' | 'err' | 'info') => void;
}

export const PrepareTab: React.FC<Props> = ({
  state,
  activeMd,
  setActiveMd,
  header,
  setHeader,
  extractedChapter,
  setExtractedChapter,
  onRefreshState,
  onGoTab,
  notify,
}) => {
  // 搜索引擎式下拉目录状态（平时收起不占空间）
  const [query, setQuery] = useState('');
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [hits, setHits] = useState<ChapterHit[]>([]);
  const [searching, setSearching] = useState(false);
  const [extractingId, setExtractingId] = useState<string | null>(null);
  const [previewImg, setPreviewImg] = useState<{ title: string; page_num: number; data_url: string } | null>(null);
  const searchBoxRef = useRef<HTMLDivElement | null>(null);

  // 材料上传与路径登记状态（课堂 PPT/自编讲义 + 原始实验数据）
  const [dragKind, setDragKind] = useState<'handout' | 'raw_data' | null>(null);
  const [uploadingKind, setUploadingKind] = useState<'handout' | 'raw_data' | null>(null);
  const [pathInputKind, setPathInputKind] = useState<'handout' | 'raw_data' | null>(null);
  const [manualPaths, setManualPaths] = useState('');
  const [uploadingBook, setUploadingBook] = useState(false);
  const [starting, setStarting] = useState(false);
  const [newWsName, setNewWsName] = useState('');
  const [creatingWs, setCreatingWs] = useState(false);

  const materials: ExperimentMaterial[] = state.materials || [];
  const handouts = materials.filter((m) => m.kind === 'handout');
  const rawDatas = materials.filter((m) => m.kind === 'raw_data');

  // 点击搜索框外部收起下拉
  useEffect(() => {
    const onDocClick = (ev: MouseEvent) => {
      if (searchBoxRef.current && !searchBoxRef.current.contains(ev.target as Node)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, []);

  // 全量目录检索（limit=150，绝不截断全部 60 章）
  useEffect(() => {
    if (!dropdownOpen) return;
    const t = setTimeout(async () => {
      setSearching(true);
      try {
        const res = await bridge.callTool('hwlab_textbook_search', { query, limit: 150 });
        setHits(res.hits || []);
      } catch (e: any) {
        notify(e.message || '检索实验书失败', 'err');
      } finally {
        setSearching(false);
      }
    }, 120);
    return () => clearTimeout(t);
  }, [query, dropdownOpen, state.textbooks.length]);

  const handlePreviewPage = async (hit: ChapterHit) => {
    try {
      const res = await bridge.callTool('hwlab_app_textbook_page', {
        book_id: hit.book_id,
        page_num: hit.start_page,
        dpi: 110,
      });
      setPreviewImg({ title: hit.title, page_num: res.page_num, data_url: res.data_url });
    } catch (e: any) {
      notify(e.message || '预览书页失败', 'err');
    }
  };

  const handleSelectAndExtract = async (hit: ChapterHit) => {
    setExtractingId(hit.id);
    try {
      const res = await bridge.callTool('hwlab_textbook_extract', {
        book_id: hit.book_id,
        start_page: hit.start_page,
        end_page: hit.end_page,
        dpi: 160,
      });
      setExtractedChapter({ ...res, chapter_title: hit.title });
      const cleanTitle = hit.title.replace(/^实验[一二三四五六七八九十百0-9]+\s*/, '').trim();
      setHeader((prev) => ({ ...prev, title: cleanTitle || hit.title }));
      setQuery(hit.title);
      setDropdownOpen(false);
      notify(`已挂载《${hit.title}》（${res.page_count} 页原图，${res.elapsed_seconds}s）`, 'ok');
    } catch (e: any) {
      notify(e.message || '切出实验书页面失败', 'err');
    } finally {
      setExtractingId(null);
    }
  };

  const handleFilesDropOrPick = async (files: FileList | null, kind: 'handout' | 'raw_data') => {
    if (!files || files.length === 0) return;
    if (!bridge.caps.canUploadFiles) {
      setPathInputKind(kind);
      notify('插件内嵌模式请粘贴本地文件路径，或直接拖进左侧 AI 对话框', 'info');
      return;
    }
    setUploadingKind(kind);
    try {
      for (const f of Array.from(files)) {
        await bridge.uploadMaterial(f, kind);
      }
      await onRefreshState();
      notify(`已添加 ${files.length} 个${kind === 'handout' ? '讲义/PPT' : '原始数据'}文件`, 'ok');
    } catch (e: any) {
      notify(e.message || '上传失败', 'err');
    } finally {
      setUploadingKind(null);
    }
  };

  const handleAddManualPaths = async (kind: 'handout' | 'raw_data') => {
    const lines = manualPaths
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (lines.length === 0) return;
    try {
      await bridge.callTool('hwlab_app_materials', { action: 'add_paths', kind, paths: lines });
      setManualPaths('');
      setPathInputKind(null);
      await onRefreshState();
      notify(`已登记 ${lines.length} 份材料路径`, 'ok');
    } catch (e: any) {
      notify(e.message || '登记路径失败', 'err');
    }
  };

  const handleToggleAppend = async (itemId: string) => {
    await bridge.callTool('hwlab_app_materials', { action: 'toggle_append', item_id: itemId });
    await onRefreshState();
  };

  const handleRemoveMaterial = async (itemId: string) => {
    await bridge.callTool('hwlab_app_materials', { action: 'remove', item_id: itemId });
    await onRefreshState();
  };

  const handleUploadPdf = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadingBook(true);
    try {
      const res = await bridge.uploadTextbookPdf(file);
      notify(`已导入《${res.title}》（${res.total_pages} 页 / ${res.chapter_count} 章）`, 'ok');
      await onRefreshState();
    } catch (err: any) {
      notify(err.message || '导入 PDF 失败', 'err');
    } finally {
      setUploadingBook(false);
      e.target.value = '';
    }
  };

  // 核心理念「第 ① 次点击」：上传完材料后点一下，打包全部材料交给 AI 开始做实验，并进入工作区！
  const handleStep1StartExperiment = async () => {
    setStarting(true);
    try {
      const expTitle = header.title || extractedChapter?.chapter_title || '物理实验';
      const lines: string[] = [
        `请开始本次大学物理实验《${expTitle}》（页眉：院系=${header.dept || ''}，学号=${header.sid || ''}，姓名=${header.name || ''}，实验号=${header.exp_no || ''}，日期=${header.date || ''}）：`,
      ];
      if (extractedChapter?.image_paths?.length) {
        lines.push(`\n【1. 实验书原书高清扫描页（p.${extractedChapter.start_page}-${extractedChapter.end_page}）】`);
        extractedChapter.image_paths.forEach((p: string) => lines.push(`- ${p}`));
      }
      if (handouts.length > 0) {
        lines.push('\n【2. 自编讲义 / 课堂 PPT】');
        handouts.forEach((m) => lines.push(`- ${m.path}`));
      }
      if (rawDatas.length > 0) {
        lines.push('\n【3. 实验原始数据照 / 原始记录】');
        rawDatas.forEach((m) => lines.push(`- ${m.path}${m.append_to_pdf ? '（最终将附在 PDF 末尾）' : ''}`));
      }
      if (activeMd) {
        lines.push(`\n【已有报告草稿路径】\n- ${activeMd}`);
      }
      lines.push(
        '\n请严格按我们的大学物理实验标准执行（零 TeX Live、先数据物理一致性体检、用 Python 出 300 DPI 中文图与三线表并逐张目视复查、精简 1-3 部分 + 严谨 4-7 部分 Markdown 报告），完成后停在人类审核闸门等我审稿！',
      );
      const mode = await bridge.sendToAgent(lines.join('\n'));
      notify(
        mode === 'sent'
          ? '第 ① 步完成：已将全部实验材料发给左侧 AI 对话，AI 开始处理！'
          : mode === 'context'
            ? '第 ① 步完成：已将全部材料附加为 AI 上下文，可直接发送启动'
            : '第 ① 步完成：已复制完整材料与规范启动包，直接粘贴给 Codex / Antigravity / 网页 AI 即可！',
        'ok',
      );
      onGoTab('workspace');
    } finally {
      setStarting(false);
    }
  };

  const handleCreateWorkspace = async () => {
    if (!newWsName.trim()) return;
    setCreatingWs(true);
    try {
      const res = await bridge.callTool('hwlab_create_workspace', { name: newWsName.trim() });
      setNewWsName('');
      notify(`工作区已创建：${res.workspace_dir}`, 'ok');
      await onRefreshState();
    } catch (e: any) {
      notify(e.message || '创建工作区失败', 'err');
    } finally {
      setCreatingWs(false);
    }
  };

  return (
    <div className="page-scroll">
      <div className="grid-2">
        {/* 左主区：顶部搜索引擎式实验书检索 + 下方大区投递课堂PPT与原始数据 */}
        <div className="card" style={{ display: 'flex', flexDirection: 'column', overflow: 'visible' }}>
          <div className="card-header">
            <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <BookOpen size={16} color="var(--accent)" />
              实验方案与原始材料投递
            </span>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              {state.textbooks.length > 0 && (
                <span className="pill tabular">
                  已录 {state.textbooks[0].chapter_count} 章
                </span>
              )}
              {bridge.caps.canUploadFiles && (
                <label className="btn sm" style={{ cursor: 'pointer' }}>
                  {uploadingBook ? <Loader2 size={13} className="spin" /> : <Upload size={13} />}
                  导入其他实验书
                  <input type="file" accept=".pdf" hidden onChange={handleUploadPdf} />
                </label>
              )}
            </div>
          </div>

          <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 14, flex: 1 }}>
            {/* 1. 搜索引擎式实验书下拉框（平时干净收起，点击或输入即展开全量 60 章） */}
            <div ref={searchBoxRef} style={{ position: 'relative' }}>
              <div style={{ display: 'flex', gap: 6 }}>
                <div style={{ position: 'relative', flex: 1 }}>
                  <Search size={15} style={{ position: 'absolute', left: 11, top: 10, color: 'var(--text-muted)' }} />
                  <input
                    className="input"
                    style={{ paddingLeft: 34, paddingRight: 32 }}
                    placeholder="搜索实验书章节（如：霍尔、杨氏模量、RLC、迈克耳孙、示波器...）"
                    value={query}
                    onFocus={() => setDropdownOpen(true)}
                    onChange={(e) => {
                      setQuery(e.target.value);
                      setDropdownOpen(true);
                    }}
                  />
                  {query && (
                    <button
                      className="btn sm ghost"
                      style={{ position: 'absolute', right: 3, top: 3, padding: '4px 6px' }}
                      onClick={() => {
                        setQuery('');
                        setDropdownOpen(true);
                      }}
                    >
                      <X size={13} />
                    </button>
                  )}
                </div>
                <button
                  className="btn sm"
                  onClick={() => setDropdownOpen((v) => !v)}
                  title="展开或收起全部实验书目录"
                >
                  全部目录 <ChevronDown size={13} />
                </button>
              </div>

              {dropdownOpen && (
                <div className="search-dropdown">
                  {searching && (
                    <div style={{ padding: 12, color: 'var(--text-muted)', display: 'flex', gap: 6, alignItems: 'center' }}>
                      <Loader2 size={14} className="spin" /> 检索全书目录...
                    </div>
                  )}
                  {!searching && hits.length === 0 && (
                    <div style={{ padding: 14, color: 'var(--text-muted)', textAlign: 'center', fontSize: 12.5 }}>
                      未在实验书中找到该实验 — 可能是自编讲义，请在下方直接贴入课堂 PPT！
                    </div>
                  )}
                  {!searching &&
                    hits.map((h) => (
                      <div key={`${h.book_id}_${h.id}`} className="chapter-row" onClick={() => handleSelectAndExtract(h)}>
                        <div style={{ minWidth: 0 }}>
                          <div
                            style={{
                              fontWeight: h.level === 1 ? 600 : 500,
                              fontSize: 12.5,
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap',
                            }}
                          >
                            {h.title}
                          </div>
                          <div style={{ fontSize: 11, color: 'var(--text-muted)' }} className="tabular">
                            p.{h.start_page}–{h.end_page} · {h.page_count} 页 · {h.book_title}
                          </div>
                        </div>
                        <div style={{ display: 'flex', gap: 4, flexShrink: 0 }}>
                          <button
                            className="btn sm ghost"
                            title="预览原书首页"
                            onClick={(ev) => {
                              ev.stopPropagation();
                              handlePreviewPage(h);
                            }}
                          >
                            <Eye size={13} />
                          </button>
                          <button
                            className="btn sm primary"
                            disabled={extractingId === h.id}
                            onClick={(ev) => {
                              ev.stopPropagation();
                              handleSelectAndExtract(h);
                            }}
                          >
                            {extractingId === h.id ? <Loader2 size={12} className="spin" /> : <Scissors size={12} />}
                            选用
                          </button>
                        </div>
                      </div>
                    ))}
                </div>
              )}
            </div>

            {/* 已选实验书章节紧凑胶囊 */}
            {extractedChapter && (
              <div
                style={{
                  padding: '9px 12px',
                  borderRadius: 11,
                  background: 'var(--success-soft)',
                  border: '1px solid rgba(16,185,129,0.28)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 8,
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12.5 }}>
                  <CheckCircle2 size={15} color="var(--success)" />
                  <span>
                    已挂载教材：<strong>{extractedChapter.chapter_title}</strong>（p.{extractedChapter.start_page}–
                    {extractedChapter.end_page}，已切 {extractedChapter.page_count} 页原图）
                  </span>
                </div>
                <button
                  className="btn sm ghost"
                  onClick={() => setExtractedChapter(null)}
                  title="移除已挂载章节"
                >
                  <X size={13} />
                </button>
              </div>
            )}

            {/* 2. 下方大空白区：投喂课堂 PPT/自编讲义 + 实验原始数据（支持拖拽上传与路径粘贴） */}
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, flex: 1 }}>
              {/* 课堂 PPT / 自编讲义投递区 */}
              <div
                className={`dropzone ${dragKind === 'handout' ? 'active' : ''}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragKind('handout');
                }}
                onDragLeave={() => setDragKind(null)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragKind(null);
                  handleFilesDropOrPick(e.dataTransfer.files, 'handout');
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600, fontSize: 13 }}>
                    <Presentation size={15} color="var(--accent)" />
                    课堂 PPT / 自编讲义
                  </span>
                  <div style={{ display: 'flex', gap: 4 }}>
                    {bridge.caps.canUploadFiles && (
                      <label className="btn sm" style={{ cursor: 'pointer' }}>
                        {uploadingKind === 'handout' ? <Loader2 size={12} className="spin" /> : <Upload size={12} />}
                        选择
                        <input
                          type="file"
                          multiple
                          accept=".pdf,.ppt,.pptx,.doc,.docx,.md,.png,.jpg,.jpeg"
                          hidden
                          onChange={(e) => handleFilesDropOrPick(e.target.files, 'handout')}
                        />
                      </label>
                    )}
                    <button
                      className="btn sm ghost"
                      onClick={() => setPathInputKind(pathInputKind === 'handout' ? null : 'handout')}
                      title="粘贴本地文件路径"
                    >
                      <Plus size={13} />
                    </button>
                  </div>
                </div>

                {handouts.length === 0 ? (
                  <div style={{ flex: 1, display: 'grid', placeItems: 'center', textAlign: 'center', padding: '18px 8px', color: 'var(--text-muted)', fontSize: 12 }}>
                    若本次实验为自编讲义或有补充要求<br />拖入 PPT / PDF 到此，不给则自动用上方实验书
                  </div>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 160, overflowY: 'auto' }}>
                    {handouts.map((m) => (
                      <div key={m.id} className="mat-chip">
                        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={m.path}>
                          {m.name}
                        </span>
                        <button className="btn sm ghost" style={{ padding: 2 }} onClick={() => handleRemoveMaterial(m.id)}>
                          <Trash2 size={12} />
                        </button>
                      </div>
                    ))}
                  </div>
                )}

                {pathInputKind === 'handout' && (
                  <div style={{ display: 'flex', gap: 6 }}>
                    <input
                      className="input"
                      style={{ fontSize: 12 }}
                      placeholder="粘贴讲义/PPT绝对路径后回车..."
                      value={manualPaths}
                      onChange={(e) => setManualPaths(e.target.value)}
                      onKeyDown={(e) => e.key === 'Enter' && handleAddManualPaths('handout')}
                    />
                    <button className="btn sm primary" onClick={() => handleAddManualPaths('handout')}>
                      添加
                    </button>
                  </div>
                )}
              </div>

              {/* 实验原始数据照 / 原始记录投递区 */}
              <div
                className={`dropzone ${dragKind === 'raw_data' ? 'active' : ''}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragKind('raw_data');
                }}
                onDragLeave={() => setDragKind(null)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragKind(null);
                  handleFilesDropOrPick(e.dataTransfer.files, 'raw_data');
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600, fontSize: 13 }}>
                    <FileSpreadsheet size={15} color="var(--success)" />
                    原始实验数据 / 记录页
                  </span>
                  <div style={{ display: 'flex', gap: 4 }}>
                    {bridge.caps.canUploadFiles && (
                      <label className="btn sm" style={{ cursor: 'pointer' }}>
                        {uploadingKind === 'raw_data' ? <Loader2 size={12} className="spin" /> : <Upload size={12} />}
                        选择
                        <input
                          type="file"
                          multiple
                          accept=".png,.jpg,.jpeg,.webp,.pdf,.csv,.xlsx,.txt"
                          hidden
                          onChange={(e) => handleFilesDropOrPick(e.target.files, 'raw_data')}
                        />
                      </label>
                    )}
                    <button
                      className="btn sm ghost"
                      onClick={() => setPathInputKind(pathInputKind === 'raw_data' ? null : 'raw_data')}
                      title="粘贴本地文件路径"
                    >
                      <Plus size={13} />
                    </button>
                  </div>
                </div>

                {rawDatas.length === 0 ? (
                  <div style={{ flex: 1, display: 'grid', placeItems: 'center', textAlign: 'center', padding: '18px 8px', color: 'var(--text-muted)', fontSize: 12 }}>
                    拖入手机拍的原始数据记录照 / 表格 / PDF<br />图片与 PDF 默认会在导出时自动附在报告末尾！
                  </div>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 160, overflowY: 'auto' }}>
                    {rawDatas.map((m) => (
                      <div key={m.id} className="mat-chip">
                        <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }} title={m.path}>
                          {m.name}
                        </span>
                        <button
                          className={`btn sm ${m.append_to_pdf ? 'primary' : 'ghost'}`}
                          style={{ padding: '2px 6px', fontSize: 11 }}
                          onClick={() => handleToggleAppend(m.id)}
                          title="导出最终 PDF 时是否将此原始记录附在末尾"
                        >
                          <Paperclip size={11} />
                          {m.append_to_pdf ? '附末尾' : '不附'}
                        </button>
                        <button className="btn sm ghost" style={{ padding: 2 }} onClick={() => handleRemoveMaterial(m.id)}>
                          <Trash2 size={12} />
                        </button>
                      </div>
                    ))}
                  </div>
                )}

                {pathInputKind === 'raw_data' && (
                  <div style={{ display: 'flex', gap: 6 }}>
                    <input
                      className="input"
                      style={{ fontSize: 12 }}
                      placeholder="粘贴原始数据照片/PDF绝对路径..."
                      value={manualPaths}
                      onChange={(e) => setManualPaths(e.target.value)}
                      onKeyDown={(e) => e.key === 'Enter' && handleAddManualPaths('raw_data')}
                    />
                    <button className="btn sm primary" onClick={() => handleAddManualPaths('raw_data')}>
                      添加
                    </button>
                  </div>
                )}
              </div>
            </div>

            {/* 三步极简理念：第 ① 次点击按钮 */}
            <button
              className="btn primary"
              style={{ width: '100%', padding: '11px 16px', fontSize: 13.5, borderRadius: 12 }}
              disabled={starting}
              onClick={handleStep1StartExperiment}
            >
              <span className="step-badge">1</span>
              {starting ? <Loader2 size={15} className="spin" /> : <Send size={15} />}
              {bridge.caps.canSendMessage
                ? '开始实验 · 将全部材料交给左侧 AI 处理 →'
                : '开始实验 · 打包材料指令给 AI 并进入工作区 →'}
            </button>
          </div>
        </div>

        {/* 右侧：本次实验页眉 + 已有报告快速直达渲染 */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="card">
            <div className="card-header">
              <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <FileText size={16} color="var(--accent)" />
                本次报告页眉与已有草稿
              </span>
              <span className="pill accent">南大物实默认标准</span>
            </div>
            <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                <label style={{ fontSize: 12, color: 'var(--text-sub)' }}>
                  实验名称
                  <input
                    className="input"
                    style={{ marginTop: 4 }}
                    value={header.title || ''}
                    onChange={(e) => setHeader((p) => ({ ...p, title: e.target.value }))}
                  />
                </label>
                <label style={{ fontSize: 12, color: 'var(--text-sub)' }}>
                  实验编号
                  <input
                    className="input"
                    style={{ marginTop: 4 }}
                    value={header.exp_no || ''}
                    onChange={(e) => setHeader((p) => ({ ...p, exp_no: e.target.value }))}
                  />
                </label>
                <label style={{ fontSize: 12, color: 'var(--text-sub)' }}>
                  姓名
                  <input
                    className="input"
                    style={{ marginTop: 4 }}
                    value={header.name || ''}
                    onChange={(e) => setHeader((p) => ({ ...p, name: e.target.value }))}
                  />
                </label>
                <label style={{ fontSize: 12, color: 'var(--text-sub)' }}>
                  学号
                  <input
                    className="input"
                    style={{ marginTop: 4 }}
                    value={header.sid || ''}
                    onChange={(e) => setHeader((p) => ({ ...p, sid: e.target.value }))}
                  />
                </label>
                <label style={{ fontSize: 12, color: 'var(--text-sub)' }}>
                  院系
                  <input
                    className="input"
                    style={{ marginTop: 4 }}
                    value={header.dept || ''}
                    onChange={(e) => setHeader((p) => ({ ...p, dept: e.target.value }))}
                  />
                </label>
                <label style={{ fontSize: 12, color: 'var(--text-sub)' }}>
                  日期
                  <input
                    className="input"
                    style={{ marginTop: 4 }}
                    value={header.date || ''}
                    onChange={(e) => setHeader((p) => ({ ...p, date: e.target.value }))}
                  />
                </label>
              </div>

              <div style={{ borderTop: '1px solid var(--border)', paddingTop: 10 }}>
                <div style={{ fontSize: 12, color: 'var(--text-sub)', marginBottom: 6 }}>
                  切换已有 Markdown 报告（想试另一份报告时直接在这里切）
                </div>
                <select className="select" value={activeMd} onChange={(e) => setActiveMd(e.target.value)}>
                  {!activeMd && <option value="">-- 请选择或粘贴 Markdown 报告路径 --</option>}
                  {activeMd && !state.recent_mds.some((m) => m.path === activeMd) && (
                    <option value={activeMd}>{activeMd}</option>
                  )}
                  {state.recent_mds.map((m) => (
                    <option key={m.path} value={m.path}>
                      {m.name} ({m.parent})
                    </option>
                  ))}
                </select>
                <input
                  className="input"
                  style={{ marginTop: 6, fontSize: 12 }}
                  placeholder="可直接粘贴任意本地 .md 报告绝对路径..."
                  value={activeMd}
                  onChange={(e) => setActiveMd(e.target.value)}
                />
              </div>

              <div style={{ display: 'flex', gap: 8 }}>
                <button className="btn" style={{ flex: 1 }} onClick={() => onGoTab('workspace')}>
                  进工作区看稿
                </button>
                <button className="btn" style={{ flex: 1 }} onClick={() => onGoTab('render')}>
                  直达渲染与修字 <ArrowRight size={14} />
                </button>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <FolderPlus size={15} color="var(--accent)" />
                快速新建规范实验工作区
              </span>
            </div>
            <div className="card-body" style={{ display: 'flex', gap: 8 }}>
              <input
                className="input"
                placeholder="输入新实验名称（如：霍尔效应_2026）"
                value={newWsName}
                onChange={(e) => setNewWsName(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && handleCreateWorkspace()}
              />
              <button className="btn primary" disabled={creatingWs || !newWsName.trim()} onClick={handleCreateWorkspace}>
                {creatingWs ? <Loader2 size={14} className="spin" /> : '创建'}
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* 实验书单页预览弹窗 */}
      {previewImg && (
        <div className="modal-backdrop" onClick={() => setPreviewImg(null)}>
          <div className="modal-box" style={{ width: 'min(640px, calc(100vw - 32px))' }} onClick={(e) => e.stopPropagation()}>
            <div className="card-header">
              <span>原书预览 · {previewImg.title}（第 {previewImg.page_num} 页）</span>
              <button className="btn sm ghost" onClick={() => setPreviewImg(null)}>
                <X size={14} />
              </button>
            </div>
            <div style={{ maxHeight: '78vh', overflow: 'auto', background: '#fff', padding: 8 }}>
              <img src={previewImg.data_url} alt="原书预览" style={{ width: '100%', display: 'block' }} />
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
