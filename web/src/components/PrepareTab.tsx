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
import { ModalBackdrop } from './ModalBackdrop';
import type { ChapterHit, ExperimentMaterial, StudioState } from '../types';

interface Props {
  state: StudioState;
  activeMd: string;
  setActiveMd: (path: string) => void;
  header: Record<string, string>;
  setHeader: React.Dispatch<React.SetStateAction<Record<string, string>>>;
  onRefreshState: () => Promise<void>;
  notify: (msg: string, kind?: 'ok' | 'err' | 'info') => void;
}

export const PrepareTab: React.FC<Props> = ({
  state,
  activeMd,
  setActiveMd,
  header,setHeader,onRefreshState,notify,
}) => {
  const [path,setPath]=useState('');
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [showPathInput, setShowPathInput] = useState(false);
  const [manualPaths, setManualPaths] = useState('');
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
  const [failed, setFailed] = useState<File[]>([]);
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


  return <div className="fh-project-panel">
    <section>
      <h3><FileText size={15}/>实验报告</h3>
      <select className="select" aria-label="选择报告" value={activeMd} onChange={e=>setActiveMd(e.target.value)}>
        {!activeMd&&<option value="">等待生成报告</option>}
        {activeMd&&!state.recent_mds.some(m=>m.path===activeMd)&&<option value={activeMd}>{activeMd}</option>}
        {state.recent_mds.map(m=><option key={m.path} value={m.path}>{m.name}</option>)}
      </select>
      <details><summary>按路径打开报告</summary>
        <form className="fh-inline" onSubmit={e=>{e.preventDefault();setActiveMd(path)}}>
          <input className="input" value={path} placeholder="报告 .md 路径" onChange={e=>setPath(e.target.value)}/>
          <button className="btn sm">打开</button>
        </form>
      </details>
      <details><summary>报告页眉</summary>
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

      </details>
    </section>
    <section>
      <h3><Inbox size={15}/>实验材料 <small>{attachments.length} 份附页</small></h3>
            <div
              className={`dropzone ${dragging ? 'active' : ''}`}
              style={{ flex: 1, minHeight: 138 }}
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
              <div className="dropzone-header">
                <span style={{ display: 'flex', alignItems: 'center', gap: 7, fontWeight: 600, fontSize: 13 }}>
                  <Inbox size={15} color="var(--accent)" />
                  拖入材料
                </span>
                <div className="dropzone-actions">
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
                    <Plus size={13} /> 粘贴路径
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
                    支持图片、PDF、讲义和数据表。<br />
                    确认原始记录后勾选附页。
                  </div>
                </div>
              ) : (
                <div className="mat-list">
                  {materials.some((material) => material.kind === 'unclassified') && (
                    <p role="status">请确认待分类材料是讲义还是原始记录。只有确认后的原始记录可附入 PDF。</p>
                  )}
                  {materials.map((m) => (
                    <div key={m.id} className="mat-chip">
                      <div className="mat-chip-top">
                        {m.thumbnail && <img src={m.thumbnail} alt={m.name} width={34} />}
                        <span
                          style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1, minWidth: 0 }}
                          title={m.path}
                        >
                          {m.name}
                        </span>
                        {m.missing && <span className="pill warn">缺失</span>}
                        <span className="pill tabular" style={{ padding: '1px 6px', fontSize: 11, flexShrink: 0 }}>
                          {m.size_kb} KB
                        </span>
                      </div>
                      <div className="mat-chip-controls">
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
                          <label className="mat-append-toggle">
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
                        <div className="mat-chip-actions">
                          {m.append_to_pdf && (
                            <>
                              <button className="btn sm ghost mat-icon-btn" aria-label={`上移附件：${m.name}`} title="上移"
                                disabled={attachments[0]?.id === m.id} onClick={() => moveAttachment(m.id, -1)}>↑</button>
                              <button className="btn sm ghost mat-icon-btn" aria-label={`下移附件：${m.name}`} title="下移"
                                disabled={attachments.at(-1)?.id === m.id} onClick={() => moveAttachment(m.id, 1)}>↓</button>
                            </>
                          )}
                          <button className="btn sm ghost mat-icon-btn" aria-label={`移除材料：${m.name}`} title="移除" onClick={() => handleRemoveMaterial(m.id)}>
                            <Trash2 size={12} />
                          </button>
                        </div>
                      </div>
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
                  <textarea rows={3}
                    className="input"
                    style={{ fontSize: 12 }}
                    placeholder="每行一个文件路径"
                    value={manualPaths}
                    onChange={(e) => setManualPaths(e.target.value)}

                  />
                  <button className="btn sm primary" onClick={handleAddManualPaths}>
                    添加
                  </button>
                </div>
              )}
            </div>

    </section>
  </div>;
};
