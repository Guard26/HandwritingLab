import React, { useEffect, useState } from 'react';
import {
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
import type { ExperimentMaterial, MarkdownDocData } from '../types';

interface Props {
  activeMd: string;
  materials: ExperimentMaterial[];
  syncTick: number;
  onStep2ConfirmAndRender: () => void;
  notify: (msg: string, kind?: 'ok' | 'err' | 'info') => void;
}

/**
 * 纯净工作区（已彻底移除冗余 AI 聊天框）：
 * 左侧 Antigravity 对话负责写图/改报告，本页每 2.5 秒自动静默左右同步；
 * 可一键折叠产出图表栏专注审查文档，看完稿直接点 ② 自动 GPU 补字渲染手写！
 */
export const WorkspaceTab: React.FC<Props> = ({
  activeMd,
  materials,
  syncTick,
  onStep2ConfirmAndRender,
  notify,
}) => {
  const [doc, setDoc] = useState<MarkdownDocData | null>(null);
  const [content, setContent] = useState('');
  const [dirty, setDirty] = useState(false);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [showSidebar, setShowSidebar] = useState(true);
  const [previewFig, setPreviewFig] = useState<{ name: string; data_url: string } | null>(null);
  const [loadingFig, setLoadingFig] = useState(false);

  const loadDoc = async (silent = false) => {
    if (!activeMd) return;
    if (!silent) setLoading(true);
    try {
      const res = await bridge.callTool<MarkdownDocData>('hwlab_app_read_md', { md_path: activeMd });
      setDoc(res);
      if (!dirty) {
        setContent(res.content || '');
      }
    } catch (e: any) {
      if (!silent) notify(e.message || '读取 Markdown 失败', 'err');
    } finally {
      if (!silent) setLoading(false);
    }
  };

  useEffect(() => {
    loadDoc(false);
  }, [activeMd]);

  // 响应左侧 AI 改稿或新出图时的自动同步信号（若用户未本地编辑冲突，静默热刷新！）
  useEffect(() => {
    if (syncTick > 0 && activeMd) {
      loadDoc(true);
    }
  }, [syncTick]);

  const handleSave = async () => {
    if (!activeMd) return;
    setSaving(true);
    try {
      await bridge.callTool('hwlab_app_save_md', { md_path: activeMd, content });
      setDirty(false);
      notify('Markdown 报告已保存', 'ok');
    } catch (e: any) {
      notify(e.message || '保存失败', 'err');
    } finally {
      setSaving(false);
    }
  };

  const handlePreviewFigure = async (fig: { name: string; path: string }) => {
    setLoadingFig(true);
    try {
      const res = await bridge.callTool('hwlab_app_image_preview', { image_path: fig.path, max_width: 1100 });
      setPreviewFig({ name: fig.name, data_url: res.data_url });
    } catch (e: any) {
      notify(e.message || '预览图表失败', 'err');
    } finally {
      setLoadingFig(false);
    }
  };

  return (
    <div style={{ flex: 1, minHeight: 0, display: 'flex', flexDirection: 'column', overflow: 'hidden' }}>
      <div
        style={{
          height: 48,
          padding: '0 14px',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 8,
          borderBottom: '1px solid var(--border)',
          background: 'var(--bg-surface)',
          flexShrink: 0,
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
            <span className="dot pulse" /> 左右自动同步
          </span>
          {dirty && <span className="pill warn">未保存</span>}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <button className="btn sm" onClick={() => loadDoc(false)} disabled={loading || !activeMd}>
            <RefreshCw size={13} className={loading ? 'spin' : ''} /> 刷新
          </button>
          <button className="btn sm" onClick={handleSave} disabled={saving || !dirty || !activeMd}>
            {saving ? <Loader2 size={13} className="spin" /> : <Save size={13} />} 保存
          </button>
          <button
            className="btn sm primary"
            disabled={!activeMd}
            onClick={async () => {
              if (dirty) await handleSave();
              onStep2ConfirmAndRender();
            }}
          >
            <span className="step-badge" style={{ width: 17, height: 17, fontSize: 10.5 }}>2</span>
            <Sparkles size={13} />
            确认定稿 · GPU 渲染手写 <ArrowRight size={13} />
          </button>
        </div>
      </div>

      {/* 主体：可一键关闭的左侧产出抽屉 + 宽敞文档审查编辑区（无多余聊天框） */}
      <div style={{ flex: 1, minHeight: 0, display: 'flex', overflow: 'hidden' }}>
        {showSidebar && (
          <div
            style={{
              width: 248,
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
                  同目录 `figures/` 或 `output/` 暂无 PNG 图表；左侧 AI 出图后自动同步出现。
                </div>
              )}
              {(doc?.figures || []).map((f) => (
                <div key={f.path} className="chapter-row" style={{ padding: '6px 8px' }} onClick={() => handlePreviewFigure(f)}>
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
                  本次原始材料 ({materials.length})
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
                  左侧对话一旦生成或更新 `.md` 报告与图表，本区会自动同步显示；也可到「配置」页切换已有报告试渲。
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
                    handleSave();
                  }
                }}
                placeholder="在此实时审查和微调 Markdown 实验报告与 LaTeX 公式（Ctrl+S 保存）..."
              />
              <div style={{ marginTop: 6, display: 'flex', justifyContent: 'space-between', fontSize: 11.5, color: 'var(--text-muted)' }}>
                <span className="tabular">字符数：{content.length} · 行数：{content ? content.split('\n').length : 0}</span>
                <span>左侧 AI 改稿后自动热刷新 · 满意后点「② 确认定稿 · GPU 渲染手写」</span>
              </div>
            </>
          )}
        </div>
      </div>

      {previewFig && (
        <div className="modal-backdrop" onClick={() => setPreviewFig(null)}>
          <div className="modal-box" style={{ width: 'min(760px, calc(100vw - 32px))' }} onClick={(e) => e.stopPropagation()}>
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
        </div>
      )}
    </div>
  );
};
