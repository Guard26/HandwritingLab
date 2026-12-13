import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  Eye,
  FileText,
  FolderPlus,
  Inbox,
  Loader2,
  Plus,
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
  waitForHeaderWrites: () => Promise<void>;
  setHeader: React.Dispatch<React.SetStateAction<Record<string, string>>>;
  extractedChapter: any;
  setExtractedChapter: (val: any) => void;
  onRefreshState: () => Promise<void>;
  onSwitchWorkspace: (wsId: string) => Promise<void>;
  onGoTab: (tab: 'workspace' | 'render') => void;
  notify: (msg: string, kind?: 'ok' | 'err' | 'info') => void;
}

export const PrepareTab: React.FC<Props> = ({
  state,
  activeMd,
  setActiveMd,
  header,
  setHeader, waitForHeaderWrites,
  extractedChapter,
  setExtractedChapter,
  onRefreshState,
  onSwitchWorkspace,
  onGoTab,
  notify,
}) => {
  const [query, setQuery] = useState('');
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [hits, setHits] = useState<ChapterHit[]>([]);
  const [searching, setSearching] = useState(false);
  const [extractingId, setExtractingId] = useState<string | null>(null);
  const [previewImg, setPreviewImg] = useState<{ title: string; page_num: number; data_url: string } | null>(null);
  const searchBoxRef = useRef<HTMLDivElement | null>(null);

  // 单一统一实验材料投递区（讲义/PPT + 原始数据混丢即可，AI 自动视觉分辨！）
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [showPathInput, setShowPathInput] = useState(false);
  const [manualPaths, setManualPaths] = useState('');
  const [uploadingBook, setUploadingBook] = useState(false);
  const [starting, setStarting] = useState(false);
  const [manualPrompt, setManualPrompt] = useState('');
  const [promptCopied, setPromptCopied] = useState(false);
  const [newWsName, setNewWsName] = useState('');
  const [creatingWs, setCreatingWs] = useState(false);

  const materials: ExperimentMaterial[] = state.materials || [];
  const attachments = materials.filter((material) => material.append_to_pdf);
  const moveAttachment = async (id: string, direction: number) => {
    const ids = attachments.map((item) => item.id);
    const from = ids.indexOf(id);
    const to = from + direction;
    if (from < 0 || to < 0 || to >= ids.length) return;
    [ids[from], ids[to]] = [ids[to], ids[from]];
    let index = 0;
    try {
      await bridge.callTool('hwlab_app_materials', {
        action: 'reorder', ordered_ids: materials.map((item) => item.append_to_pdf ? ids[index++] : item.id),
        workspace_id: state.active_workspace_id, md_path: activeMd,
      });
      await onRefreshState();
    } catch (error: any) {
      notify(error.message || '调整附件顺序失败', 'err');
    }
  };

  useEffect(() => {
    const onDocClick = (ev: MouseEvent) => {
      if (searchBoxRef.current && !searchBoxRef.current.contains(ev.target as Node)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', onDocClick);
    return () => document.removeEventListener('mousedown', onDocClick);
  }, []);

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

  const [failed, setFailed] = useState<File[]>([]);
  const [directory, setDirectory] = useState('');
  const [choosingDir, setChoosingDir] = useState(false);
  const handleFilesDropOrPick = async (files: FileList | File[] | null) => {
    if (uploading || !files || files.length === 0) return;
    if (!bridge.caps.canUploadFiles) {
      setShowPathInput(true);
      notify('插件内嵌模式请粘贴本地文件路径，或直接拖进左侧 AI 对话框', 'info');
      return;
    }
    setUploading(true);
    try {
      const retry: File[] = [];
      for (const f of Array.from(files)) {
        try {
        await bridge.uploadMaterial(f, 'auto', state.active_workspace_id, activeMd);
        } catch { retry.push(f); }
      }
      setFailed(retry);
      await onRefreshState();
      if (retry.length) return notify('部分上传失败，请重试', 'err');
      notify(`已投递 ${files.length} 份实验材料（AI 将自动识别讲义与原始数据）`, 'ok');
    } catch (e: any) {
      notify(e.message || '上传失败', 'err');
    } finally {
      setUploading(false);
    }
  };

  const handleAddManualPaths = async () => {
    const lines = manualPaths
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (!lines.length || uploading) return;
    setUploading(true);
    const retry: string[] = [];
    for (const path of lines) try {
      await bridge.callTool('hwlab_app_materials', {
        action: 'add_paths',
        kind: 'auto',
        paths: [path],
        workspace_id: state.active_workspace_id,
        md_path: activeMd,
      });
    } catch (e: any) {
      retry.push(path);
      notify(e.message || '登记路径失败', 'err');
    }
    setManualPaths(retry.join('\n'));
    setShowPathInput(!!retry.length);
    setUploading(false);
    await onRefreshState();
  };

  const handleRemoveMaterial = async (itemId: string) => {
    await bridge.callTool('hwlab_app_materials', {
      action: 'remove',
      item_id: itemId,
      workspace_id: state.active_workspace_id,
      md_path: activeMd,
    });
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

  // 第 ① 次点击：混丢的全部材料交给 AI 自动视觉分拣（讲义/PPT vs 原始数据照），按规范跑图写稿
  const handleStep1StartExperiment = async () => {
    setStarting(true);
    setManualPrompt('');
    setPromptCopied(false);
    let prompt = '';
    try {
      const expTitle = header.title || extractedChapter?.chapter_title || '物理实验';
      const lines: string[] = [
        `请开始本次大学物理实验《${expTitle}》（页眉：院系=${header.dept || ''}，学号=${header.sid || ''}，姓名=${header.name || ''}，实验号=${header.exp_no || ''}，日期=${header.date || ''}）：`,
      ];
      if (state.active_workspace?.workspace_dir) {
        lines.push(`\n【当前隔离实验工作区目录（所有数据/图表/状态文件请放在此目录内）】\n- ${state.active_workspace.workspace_dir}`);
      }
      if (extractedChapter?.image_paths?.length) {
        lines.push(`\n【实验书原书高清扫描页（p.${extractedChapter.start_page}-${extractedChapter.end_page}）】`);
        extractedChapter.image_paths.forEach((p: string) => lines.push(`- ${p}`));
      }
      if (materials.length > 0) {
        lines.push('\n【本次投递的全部实验材料（可能混有课堂自编讲义/PPT 与手写原始实验数据照，请先自行视觉识别分类再处理）】');
        materials.forEach((m) => lines.push(`- ${m.path}`));
      }
      if (activeMd) {
        lines.push(`\n【已有报告草稿路径】\n- ${activeMd}`);
      }
      lines.push(
        '\n请严格按我们的大学物理实验标准执行（零 TeX Live、自行分拣讲义与原始数据、先做数据物理一致性体检、用 Python 出 300 DPI 中文图与三线表并逐张目视复查、精简 1-3 部分 + 严谨 4-7 部分 Markdown 报告），完成后停在人类审核闸门等我审稿；最终导出 PDF 末尾将自动附原始实验数据记录页！',
      );
      prompt = lines.join('\n');
      const mode = await bridge.sendToAgent(prompt);
      if (mode === 'copied') {
        setPromptCopied(true);
        return;
      }
      notify(
        mode === 'sent'
          ? '第 ① 步完成：已将全部材料交给左侧 AI 自动分拣与处理！'
          : '第 ① 步完成：已将全部材料附加为 AI 上下文',
        'ok',
      );
      onGoTab('workspace');
    } catch {
      setManualPrompt(prompt);
    } finally {
      setStarting(false);
    }
  };

  const handleCreateWorkspace = async () => {
    if (!newWsName.trim()) return;
    setCreatingWs(true);
    try {
      await waitForHeaderWrites();
      const res = await bridge.callTool('hwlab_create_workspace', { name: newWsName.trim(), activate: true });
      setNewWsName('');
      setExtractedChapter(null);
      notify(`工作区已创建并设为当前活动实验：${res.workspace_dir}`, 'ok');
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
        {/* 左主区：搜索引擎式实验书检索 + 单一统一材料混丢区（AI 自动视觉识别分拣，不怕贴反！） */}
        <div className="card" style={{ display: 'flex', flexDirection: 'column', overflow: 'visible' }}>
          <div className="card-header">
            <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <BookOpen size={16} color="var(--accent)" />
              实验方案与材料投递
            </span>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              {state.textbooks.length > 0 && (
                <span className="pill tabular">已录 {state.textbooks[0].chapter_count} 章</span>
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
            {/* 1. 搜索引擎式实验书下拉框 */}
            <div ref={searchBoxRef} style={{ position: 'relative' }}>
              <div style={{ display: 'flex', gap: 6 }}>
                <div style={{ position: 'relative', flex: 1 }}>
                  <Search size={15} style={{ position: 'absolute', left: 11, top: 10, color: 'var(--text-muted)' }} />
                  <input
                    className="input"
                    style={{ paddingLeft: 34, paddingRight: 32 }}
                    placeholder="搜索内置实验书章节（如：霍尔、杨氏模量、RLC、迈克耳孙...）"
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
                <button className="btn sm" onClick={() => setDropdownOpen((v) => !v)}>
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
                      实验书中无此实验 — 直接把课堂自编 PPT / 讲义丢进下方统一材料区即可！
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
                <button className="btn sm ghost" onClick={() => setExtractedChapter(null)}>
                  <X size={13} />
                </button>
              </div>
            )}

            {/* 2. 单一统一大投递区：讲义 PPT 与原始实验数据混丢即可，AI 自动视觉分辨！ */}
            <div
              className={`dropzone ${dragging ? 'active' : ''}`}
              style={{ flex: 1, minHeight: 220 }}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                handleFilesDropOrPick(e.dataTransfer.files);
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <span style={{ display: 'flex', alignItems: 'center', gap: 7, fontWeight: 600, fontSize: 13 }}>
                  <Inbox size={15} color="var(--accent)" />
                  拖入本次全部实验材料（讲义 / PPT / 原始数据照混丢即可）
                </span>
                <div style={{ display: 'flex', gap: 4 }}>
                  {bridge.caps.canUploadFiles && (
                    <label className="btn sm" style={{ cursor: 'pointer' }}>
                      {uploading ? <Loader2 size={12} className="spin" /> : <Upload size={12} />}
                      选择文件
                      <input
                        type="file"
                        multiple
                        accept=".png,.jpg,.jpeg,.webp,.pdf,.ppt,.pptx,.doc,.docx,.csv,.xlsx,.txt,.md"
                        hidden
                        onChange={(e) => handleFilesDropOrPick(e.target.files)}
                      />
                    </label>
                  )}
                  <button
                    className="btn sm ghost"
                    onClick={() => setShowPathInput((v) => !v)}
                    title="粘贴本地文件路径（可多行批量添加）"
                  >
                    <Plus size={13} /> 本机路径批量导入
                  </button>
                </div>
              </div>

              {!!failed.length && <button className="btn" disabled={uploading} onClick={() => handleFilesDropOrPick(failed)}>
                重试失败文件 · {failed.map(f => f.name).join('、')}</button>}
              {materials.length === 0 ? (
                <div
                  style={{
                    flex: 1,
                    display: 'grid',
                    placeItems: 'center',
                    textAlign: 'center',
                    padding: '22px 12px',
                    color: 'var(--text-muted)',
                    fontSize: 12.5,
                    lineHeight: 1.75,
                  }}
                >
                  <div>
                    把<strong>课堂自编 PPT / 讲义</strong>与<strong>手机拍的原始数据照 / 签字记录</strong>一起拖进来即可<br />
                    AI 会识别材料类型。定稿前请勾选要随 PDF 导出的原始记录。
                  </div>
                </div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 195, overflowY: 'auto' }}>
                  {materials.some((material) => material.kind === 'unclassified') && (
                    <p role="status">请确认待分类材料是讲义还是原始记录。只有确认后的原始记录可附入 PDF。</p>
                  )}
                  {materials.map((m) => (
                    <div key={m.id} className="mat-chip">
                      {m.thumbnail && <img src={m.thumbnail} alt={m.name} width={40} />}
                      <span
                        style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}
                        title={m.path}
                      >
                        {m.name}
                      </span>
                      {m.missing && <span className="pill warn">文件缺失</span>}
                      <span className="pill tabular" style={{ padding: '1px 7px', fontSize: 11 }}>
                        {m.size_kb} KB
                      </span>
                      <select className="select" aria-label={`材料类型：${m.name}`} value={m.kind}
                        onChange={async (event) => {
                          try {
                            await bridge.callTool('hwlab_app_materials', {
                              action: 'set_kind', kind: event.target.value, item_id: m.id,
                              workspace_id: state.active_workspace_id, md_path: activeMd,
                            });
                            await onRefreshState();
                          } catch (error: any) {
                            notify(error.message || '确认材料类型失败', 'err');
                          }
                        }}>
                        <option value="unclassified" disabled>待确认</option>
                        <option value="handout">讲义</option>
                        <option value="raw_data">原始记录</option>
                      </select>
                      {m.kind === 'raw_data' && ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.pdf'].includes(m.ext) && (
                        <label>
                          <input type="checkbox" checked={m.append_to_pdf} aria-label={`附入 PDF：${m.name}`}
                            onChange={async (event) => {
                              try {
                                await bridge.callTool('hwlab_app_materials', {
                                  action: 'toggle_append',
                                  item_id: m.id,
                                  append_to_pdf: event.target.checked,
                                  workspace_id: state.active_workspace_id,
                                  md_path: activeMd,
                                });
                                await onRefreshState();
                              } catch (error: any) {
                                notify(error.message || '更新附件选择失败', 'err');
                              }
                            }} /> 附入 PDF
                        </label>
                      )}
                      {m.append_to_pdf && (
                        <>
                          <button className="btn sm" aria-label={`上移附件：${m.name}`}
                            disabled={attachments[0]?.id === m.id} onClick={() => moveAttachment(m.id, -1)}>↑</button>
                          <button className="btn sm" aria-label={`下移附件：${m.name}`}
                            disabled={attachments.at(-1)?.id === m.id} onClick={() => moveAttachment(m.id, 1)}>↓</button>
                        </>
                      )}
                      <button className="btn sm ghost" style={{ padding: 2 }} onClick={() => handleRemoveMaterial(m.id)}>
                        <Trash2 size={12} />
                      </button>
                    </div>
                  ))}
                </div>
              )}

              {!!state.pending_materials_count && (
                <button className="btn sm" onClick={async () => {
                  try {
                    await bridge.callTool('hwlab_app_materials', { action: 'bind_pending', md_path: activeMd });
                    await onRefreshState();
                  } catch (error: any) {
                    notify(error.message || '绑定材料失败', 'err');
                  }
                }}>将 {state.pending_materials_count} 份待归属材料绑定到当前报告</button>
              )}
              {showPathInput && (
                <div style={{ display: 'flex', gap: 6 }}>
                  <input
                    className="input"
                    style={{ fontSize: 12 }}
                    placeholder="粘贴任意讲义/PPT或原始数据照片绝对路径后回车..."
                    value={manualPaths}
                    onChange={(e) => setManualPaths(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && handleAddManualPaths()}
                  />
                  <button className="btn sm primary" onClick={handleAddManualPaths}>
                    添加
                  </button>
                </div>
              )}
            </div>

            {/* 第 ① 次点击按钮 */}
            <button
              className="btn primary"
              style={{ width: '100%', padding: '11px 16px', fontSize: 13.5, borderRadius: 12 }}
              disabled={starting}
              onClick={handleStep1StartExperiment}
            >
              <span className="step-badge">1</span>
              {starting ? <Loader2 size={15} className="spin" /> : <Send size={15} />}
              {bridge.caps.canSendMessage
                ? '开始实验 · 交给左侧 AI 自动分拣与处理 →'
                : '复制实验指令，然后粘贴到 AI 对话'}
            </button>
            {promptCopied && <p role="status">已复制实验指令。请粘贴到 AI 对话并发送，然后回到工作区审稿。</p>}
            {manualPrompt && (
              <label>
                未能发送或复制指令。请手动复制下方文字，粘贴到 AI 对话。
                <textarea className="textarea" readOnly rows={6} value={manualPrompt} onFocus={(event) => event.target.select()} />
              </label>
            )}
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
                实验工作区隔离与新建
              </span>
              {state.active_workspace_id && <span className="pill ok">已隔离</span>}
            </div>
            <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <input className="input" value={directory} placeholder="已有实验目录的完整路径" onChange={e => setDirectory(e.target.value)} />
              <button className="btn" disabled={uploading || choosingDir || creatingWs} onClick={async () => {
                setChoosingDir(true);
                try {
                  await waitForHeaderWrites();
                  const path = directory.trim() || (await bridge.callTool('hwlab_app_workspaces', {action:'choose_dir'})).directory;
                  if (path) {
                    await bridge.callTool('hwlab_app_workspaces', {action:'open', directory:path});
                    setExtractedChapter(null);
                    await onRefreshState();
                  }
                } catch (e:any) { notify(e.message || '请直接输入路径', 'err'); }
                finally { setChoosingDir(false); }
              }}>{choosingDir ? '正在打开目录…' : '打开已有实验目录'}</button>
              <small>表头按项目自动保存。修改后需重新审核定稿。</small>
              {(state.workspaces?.length || 0) > 0 && (
                <select
                  className="select"
                  value={state.active_workspace_id || ''}
                  disabled={choosingDir}
                  onChange={(e) => {
                    if (e.target.value) onSwitchWorkspace(e.target.value);
                  }}
                >
                  {(state.workspaces || []).map((ws) => (
                    <option key={ws.id} value={ws.id}>
                      {ws.name} · 材料 {ws.materials_count} 份
                    </option>
                  ))}
                </select>
              )}
              <div style={{ display: 'flex', gap: 8 }}>
                <input
                  className="input"
                  placeholder="输入新实验名称（如：霍尔效应_2026）"
                  value={newWsName}
                  disabled={choosingDir}
                  onChange={(e) => setNewWsName(e.target.value)}
                  onKeyDown={(e) => e.key === 'Enter' && handleCreateWorkspace()}
                />
                <button className="btn primary" disabled={choosingDir || creatingWs || !newWsName.trim()} onClick={handleCreateWorkspace}>
                  {creatingWs ? <Loader2 size={14} className="spin" /> : '创建并切换'}
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>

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
