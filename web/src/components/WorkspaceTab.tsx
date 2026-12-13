import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Eye,
  FileSpreadsheet,
  Image as ImageIcon,
  Loader2,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Save,
  Sparkles,
  X,
} from 'lucide-react';
import { bridge } from '../bridge';
import { ModalBackdrop } from './ModalBackdrop';
import type { ExperimentMaterial, MarkdownDocData, MarkdownFigureItem, WorkflowStatusSummary } from '../types';

interface Props {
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

/**
 * 纯净工作区（v0.6.0 零覆盖冲突安全增强）：
 * 1. 追踪文件基线 SHA-256 (baseHash)：后台 Agent 更新报告时，若本地无编辑静默热刷新；若有本地编辑则弹出冲突条绝不静默覆盖；
 * 2. 切换文件前若存在未保存修改 (dirty)，弹出安全确认条决定保存或放弃，绝不带着旧文件文本切换；
 * 3. 图表监听 version (mtime_ns_size)，同名原位覆盖时自动刷新预览大图；
 * 4. 点击「② 确认定稿 · GPU 渲染手写」时保存失败立刻阻断，且先自动完成校验与真人审批快照冻结。
 */
export const WorkspaceTab: React.FC<Props> = ({
  activeMd,
  activeWorkspaceId,
  activeWorkspaceDir,
  paper,
  header,
  flushHeader,
  workflowStatus,
  materials,
  syncTick,
  onRefreshState,
  onDirtyChange,
  onStep2ConfirmAndRender,
  notify,
}) => {
  const [doc, setDoc] = useState<MarkdownDocData | null>(null);
  const [content, setContent] = useState('');
  const [baseHash, setBaseHash] = useState<string>('');
  const [loadedPath, setLoadedPath] = useState<string>('');
  const [dirty, setDirty] = useState(false);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [approving, setApproving] = useState(false);
  const [approvalError, setApprovalError] = useState('');
  const [showSidebar, setShowSidebar] = useState(() => window.innerWidth >= 600);
  const [previewFig, setPreviewFig] = useState<{ name: string; path: string; version?: string; data_url: string } | null>(null);
  const [loadingFig, setLoadingFig] = useState(false);

  // 冲突与未保存切换拦截态
  const [externalConflict, setExternalConflict] = useState<{ diskContent: string; diskHash: string } | null>(null);
  const [pendingSwitchPath, setPendingSwitchPath] = useState<string | null>(null);
  const readSequence = useRef(0);
  const attachments = materials.filter((item) => item.append_to_pdf);
  const previewOnly = activeWorkspaceId && !workflowStatus;
  const unresolvedIssues = workflowStatus?.issues.filter(
    (issue) => issue.status === 'open' && ['blocker', 'confirmation'].includes(issue.severity),
  ) || [];

  useEffect(() => setApprovalError(''), [activeMd]);
  const dirtyRef = useRef(false);
  dirtyRef.current = dirty;
  useEffect(() => {
    onDirtyChange?.(dirty);
  }, [dirty, onDirtyChange]);

  const fetchDoc = async (targetPath: string, silent = false, forceReplace = false) => {
    const sequence = ++readSequence.current;
    if (!targetPath) {
      setDoc(null);
      setContent('');
      setBaseHash('');
      setLoadedPath('');
      setDirty(false);
      setExternalConflict(null);
      return;
    }
    if (!silent) setLoading(true);
    try {
      const res = await bridge.callTool<MarkdownDocData>('hwlab_app_read_md', { md_path: targetPath, workspace_id: activeWorkspaceId || undefined });
      if (sequence !== readSequence.current) return;
      setDoc(res);
      const newHash = res.content_hash || '';
      const isSameFile = loadedPath === targetPath;
      if (!isSameFile || forceReplace) {
        setContent(res.content || '');
        setBaseHash(newHash);
        setLoadedPath(targetPath);
        setDirty(false);
        setExternalConflict(null);
      } else if (newHash && baseHash && newHash !== baseHash) {
        if (!dirtyRef.current) {
          setContent(res.content || '');
          setBaseHash(newHash);
          setExternalConflict(null);
        } else {
          setExternalConflict({ diskContent: res.content || '', diskHash: newHash });
        }
      }

      // 若正在查看大图且同名文件在磁盘被覆盖更新（version 变更），自动刷新大图缓存
      if (previewFig) {
        const matched = (res.figures || []).find((f) => f.path === previewFig.path || f.name === previewFig.name);
        if (matched && matched.version && matched.version !== previewFig.version) {
          handlePreviewFigure(matched);
        }
      }
    } catch (e: any) {
      if (!silent) notify(e.message || '读取 Markdown 失败', 'err');
    } finally {
      if (sequence === readSequence.current) setLoading(false);
    }
  };

  useEffect(() => {
    if (!activeMd) {
      fetchDoc('', false, true);
      return;
    }
    if (loadedPath && loadedPath !== activeMd && dirtyRef.current) {
      // 切文件前发现上一份有未保存改动：暂停切走，由用户抉择
      setPendingSwitchPath(activeMd);
      return;
    }
    setPendingSwitchPath(null);
    fetchDoc(activeMd, false, true);
  }, [activeMd]);

  // 响应左侧 AI 改稿或同名图表覆盖时的自动同步心跳
  useEffect(() => {
    if (syncTick > 0 && loadedPath && loadedPath === activeMd) {
      fetchDoc(loadedPath, true, false);
    }
  }, [syncTick]);

  const handleSave = async (force = false): Promise<string | false> => {
    const saveTarget = loadedPath || activeMd;
    if (!saveTarget) return false;
    setSaving(true);
    try {
      const res = await bridge.callTool('hwlab_app_save_md', {
        workspace_id: activeWorkspaceId || undefined,
        md_path: saveTarget,
        content,
        expected_hash: force ? undefined : (baseHash || undefined),
        force,
      });
      setBaseHash(res.content_hash || '');
      setDirty(false);
      setExternalConflict(null);
      notify('Markdown 报告已保存', 'ok');
      return res.content_hash || false;
    } catch (e: any) {
      const msg = String(e.message || '保存失败');
      if (msg.includes('FILE_CONFLICT')) {
        // 拉取磁盘最新版本提示冲突
        try {
          const disk = await bridge.callTool<MarkdownDocData>('hwlab_app_read_md', { md_path: saveTarget, workspace_id: activeWorkspaceId || undefined });
          setExternalConflict({ diskContent: disk.content || '', diskHash: disk.content_hash || '' });
        } catch {
          // ignore
        }
        notify('检测到后台已修改同一文件，已阻止静默覆盖，请先处理冲突', 'err');
      } else {
        notify(msg, 'err');
      }
      return false;
    } finally {
      setSaving(false);
    }
  };

  const handlePreviewFigure = async (fig: MarkdownFigureItem) => {
    setLoadingFig(true);
    try {
      const res = await bridge.callTool('hwlab_app_image_preview', { image_path: fig.path, max_width: 1100, workspace_id: activeWorkspaceId || undefined });
      setPreviewFig({ name: fig.name, path: fig.path, version: fig.version, data_url: res.data_url });
    } catch (e: any) {
      notify(e.message || '预览图表失败', 'err');
    } finally {
      setLoadingFig(false);
    }
  };

  const handleConfirmAndRender = async () => {
    if (!activeMd || loadedPath !== activeMd || !baseHash || pendingSwitchPath) {
      notify('请等当前报告加载完毕后再确认定稿', 'err');
      return;
    }
    if (externalConflict) {
      notify('请先处理上方报告文件冲突，再确认定稿', 'err');
      return;
    }
    setApprovalError('');
    let reviewedHash = baseHash;
    if (dirty) {
      const saved = await handleSave(false);
      if (!saved) return;
      reviewedHash = saved;
    }
    setApproving(true);
    try {
      const expected_header_revision = await flushHeader();
      if (workflowStatus) {
        await bridge.callTool('hwlab_app_approve_report', {
          md_path: activeMd,
          expected_hash: reviewedHash,
          expected_header_revision,
          paper,
          header,
          workspace_dir: activeWorkspaceDir || undefined,
          workspace_id: activeWorkspaceId || undefined,
        });
        await onRefreshState();
      }
    } catch (e: any) {
      setApprovalError(e.message || '最终校验未通过，请检查报告和实验材料。');
      await onRefreshState();
      return;
    } finally {
      setApproving(false);
    }
    onStep2ConfirmAndRender();
  };

  return (
    <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
      <div
        style={{
          minHeight: 48,
          padding: '6px 14px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 8,
          borderBottom: '1px solid var(--border)',
          background: 'var(--bg-surface)',
          flexShrink: 0,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
          <button
            className="btn sm"
            onClick={() => setShowSidebar((v) => !v)}
            title="一键收起产出栏，专注审查文档"
          >
            {showSidebar ? <PanelLeftClose size={14} /> : <PanelLeftOpen size={14} />}
            {showSidebar ? '收起产出' : '展开产出'}
          </button>
          <span
            style={{
              fontWeight: 600,
              fontSize: 13,
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
            }}
          >
            {doc?.name || activeMd || '等待左侧 AI 生成实验报告...'}
          </span>
          <span className="pill ok" style={{ padding: '2px 8px', fontSize: 11 }}>
            <span className="dot pulse" /> 左右防冲突同步
          </span>
          {dirty && <span className="pill warn">未保存</span>}
          {workflowStatus && workflowStatus.issue_counts?.open_blocker > 0 && (
            <span className="pill warn">阻断 {workflowStatus.issue_counts.open_blocker}</span>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
          <button className="btn sm" onClick={() => fetchDoc(activeMd)} disabled={loading || !activeMd || !!pendingSwitchPath}>
            <RefreshCw size={13} className={loading ? 'spin' : ''} /> 刷新
          </button>
          <button className="btn sm" onClick={() => handleSave(false)} disabled={saving || !dirty || !activeMd}>
            {saving ? <Loader2 size={13} className="spin" /> : <Save size={13} />} 保存
          </button>
          <button
            className="btn sm primary"
            disabled={!activeMd || loadedPath !== activeMd || !baseHash || !!pendingSwitchPath || saving || approving}
            onClick={handleConfirmAndRender}
          >
            <span className="step-badge" style={{ width: 17, height: 17, fontSize: 10.5 }}>2</span>
            {approving ? <Loader2 size={13} className="spin" /> : <Sparkles size={13} />}
            {previewOnly ? '保存并预览草稿' : '确认定稿并渲染'} <ArrowRight size={13} />
          </button>
        </div>
      </div>

      {(approvalError || unresolvedIssues.length > 0) && (
        <section className="review-checks" aria-label="定稿检查">
          {approvalError && <div role="alert">{approvalError}</div>}
          {unresolvedIssues.length > 0 && (
            <ul>
              {unresolvedIssues.map((issue) => (
                <li key={issue.id}>
                  <strong>{issue.title}</strong> {issue.message} {issue.suggested_action}
                </li>
              ))}
            </ul>
          )}
          <div>处理后，再点击「确认定稿并渲染」重新检查。</div>
        </section>
      )}
      {activeMd && (
        <details className="review-checks">
          <summary>定稿附件（{attachments.length} 份）</summary>
          {attachments.length ? (
            <ul>{attachments.map((item) => <li key={item.id}>{item.name}</li>)}</ul>
          ) : <div>当前没有勾选随 PDF 导出的附件。</div>}
          <div>可在「配置与材料」调整附件，定稿时会冻结附件清单。</div>
        </details>
      )}

      {/* 审批失效及时提示条 */}
      {workflowStatus && !workflowStatus.approval_valid && workflowStatus.approval_stale_reason && (
        <div
          style={{
            padding: '7px 14px',
            background: 'var(--warn-soft)',
            borderBottom: '1px solid rgba(245,158,11,0.35)',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            fontSize: 12,
          }}
        >
          <AlertTriangle size={14} color="var(--warn)" />
          <span>审核状态已失效：{workflowStatus.approval_stale_reason}</span>
        </div>
      )}

      {/* 切换文件未保存拦截条 */}
      {pendingSwitchPath && (
        <div
          style={{
            padding: '8px 14px',
            background: 'var(--warn-soft)',
            borderBottom: '1px solid rgba(245,158,11,0.35)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
            fontSize: 12.2,
          }}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <AlertTriangle size={14} color="var(--warn)" />
            当前文档「{doc?.name || loadedPath}」有未保存修改，是否保存后再切换到新文档？
          </span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              className="btn sm primary"
              onClick={async () => {
                const ok = await handleSave(false);
                if (ok) {
                  const next = pendingSwitchPath;
                  setPendingSwitchPath(null);
                  fetchDoc(next, false, true);
                }
              }}
            >
              保存并切换
            </button>
            <button
              className="btn sm"
              onClick={() => {
                const next = pendingSwitchPath;
                setPendingSwitchPath(null);
                setDirty(false);
                fetchDoc(next, false, true);
              }}
            >
              放弃修改并切换
            </button>
          </div>
        </div>
      )}

      {/* 外部修改文件冲突提示条（绝不静默丢稿/覆盖） */}
      {externalConflict && (
        <div
          style={{
            padding: '8px 14px',
            background: 'var(--danger-soft)',
            borderBottom: '1px solid rgba(239,68,68,0.35)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
            fontSize: 12.2,
          }}
        >
          <span style={{ display: 'flex', alignItems: 'center', gap: 6, color: 'var(--danger)', fontWeight: 500 }}>
            <AlertTriangle size={14} />
            检测到后台 Agent 更新了磁盘报告，而你本地有未保存修改（已阻止静默覆盖）：
          </span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              className="btn sm primary"
              onClick={() => {
                setContent(externalConflict.diskContent);
                setBaseHash(externalConflict.diskHash);
                setDirty(false);
                setExternalConflict(null);
                notify('已重新加载磁盘最新报告', 'ok');
              }}
            >
              重新加载新稿
            </button>
            <button className="btn sm" onClick={() => handleSave(true)}>
              用本地内容覆盖保存
            </button>
          </div>
        </div>
      )}

      {/* 主体：可一键关闭的左侧产出抽屉 + 宽敞文档审查编辑区 */}
      <div style={{ flex: 1, minHeight: 0, display: 'flex', overflow: 'hidden' }}>
        {showSidebar && (
          <div
            style={{
              width: 'min(248px, 42%)',
              flexShrink: 0,
              borderRight: '1px solid var(--border)',
              background: 'var(--bg-surface)',
              display: 'flex',
              flexDirection: 'column',
              overflow: 'hidden',
            }}
          >
            <div style={{ padding: '10px 12px 6px', fontSize: 12, fontWeight: 600, color: 'var(--text-sub)' }}>
              产出图表 ({doc?.figures?.length || 0}) · 点击审大图
            </div>
            <div style={{ flex: 1, overflowY: 'auto', padding: '0 8px 10px', display: 'flex', flexDirection: 'column', gap: 5 }}>
              {(!doc?.figures || doc.figures.length === 0) && (
                <div style={{ padding: 10, fontSize: 12, color: 'var(--text-muted)' }}>
                  当前工作区 `figures/` 或 `output/` 暂无 PNG 图表；左侧 AI 出图后自动同步出现。
                </div>
              )}
              {(doc?.figures || []).map((f) => (
                <div key={`${f.path}_${f.version || ''}`} className="chapter-row" style={{ padding: '6px 8px' }} onClick={() => handlePreviewFigure(f)}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 }}>
                    <ImageIcon size={13} color="var(--accent)" style={{ flexShrink: 0 }} />
                    <span style={{ fontSize: 12, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={f.name}>
                      {f.name}
                    </span>
                  </div>
                  <button
                    className="btn sm ghost"
                    style={{ padding: '2px 5px' }}
                    onClick={(ev) => {
                      ev.stopPropagation();
                      handlePreviewFigure(f);
                    }}
                  >
                    {loadingFig ? <Loader2 size={12} className="spin" /> : <Eye size={12} />}
                  </button>
                </div>
              ))}
            </div>

            {materials.length > 0 && (
              <div style={{ borderTop: '1px solid var(--border)', padding: '8px 10px', maxHeight: 150, overflowY: 'auto' }}>
                <div style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-sub)', marginBottom: 6 }}>
                  当前工作区材料 ({materials.length})
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  {materials.map((m) => (
                    <div key={m.id} style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11.5, color: 'var(--text-muted)' }}>
                      <FileSpreadsheet size={12} />
                      <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{m.name}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        <div style={{ flex: 1, minWidth: 0, display: 'flex', flexDirection: 'column', padding: 14 }}>
          {!activeMd ? (
            <div style={{ flex: 1, display: 'grid', placeItems: 'center' }}>
              <div className="card" style={{ padding: 26, textAlign: 'center', maxWidth: 420 }}>
                <div style={{ fontWeight: 600, fontSize: 14.5, marginBottom: 6 }}>等待左侧 AI 写出实验报告</div>
                <div style={{ color: 'var(--text-sub)', fontSize: 12.5 }}>
                  左侧对话一旦生成或更新 `.md` 报告与图表，本区会自动同步显示；也可到「配置」页切换已有报告或实验工作区。
                </div>
              </div>
            </div>
          ) : (
            <>
              <textarea
                className="textarea"
                style={{ flex: 1, height: '100%' }}
                value={content}
                onChange={(e) => {
                  setContent(e.target.value);
                  setDirty(true);
                }}
                onKeyDown={(e) => {
                  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
                    e.preventDefault();
                    handleSave(false);
                  }
                }}
                placeholder="在此实时审查和微调 Markdown 实验报告与 LaTeX 公式（Ctrl+S 保存）..."
              />
              <div style={{ marginTop: 6, display: 'flex', justifyContent: 'space-between', fontSize: 11.5, color: 'var(--text-muted)' }}>
                <span className="tabular">字符数：{content.length} · 行数：{content ? content.split('\n').length : 0}</span>
                <span>{previewOnly ? '预览草稿后，完成实验分析即可审阅定稿。' : '左侧 AI 改稿与同名覆盖自动刷新 · 满意后点「② 确认定稿并渲染」'}</span>
              </div>
            </>
          )}
        </div>
      </div>

      {previewFig && (
        <ModalBackdrop label="图表目视审查" onClose={() => setPreviewFig(null)}>
          <div className="modal-box" style={{ width: 'min(760px, calc(100vw - 32px))' }}>
            <div className="card-header">
              <span>图表目视审查 · {previewFig.name}</span>
              <button className="btn sm ghost" onClick={() => setPreviewFig(null)}>
                <X size={14} />
              </button>
            </div>
            <div style={{ maxHeight: '78vh', overflow: 'auto', background: '#fff', padding: 10 }}>
              <img src={previewFig.data_url} alt={previewFig.name} style={{ width: '100%', display: 'block' }} />
            </div>
          </div>
        </ModalBackdrop>
      )}
    </div>
  );
};
