import React, { useEffect, useState } from 'react';
import { Check, FileCheck2, Loader2, Plus, Save, ScrollText, X } from 'lucide-react';
import { bridge } from '../bridge';
import { ModalBackdrop } from './ModalBackdrop';

interface Props {
  mode: 'rules' | 'papers' | null;
  onClose: () => void;
  onUpdated: () => Promise<void>;
  notify: (msg: string, kind?: 'ok' | 'err' | 'info') => void;
}

export const RulesPapersModal: React.FC<Props> = ({ mode, onClose, onUpdated, notify }) => {
  const [rulesText, setRulesText] = useState('');
  const [rulesPath, setRulesPath] = useState('');
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);

  // 纸张管理状态
  const [papers, setPapers] = useState<any[]>([]);
  const [defaultPaper, setDefaultPaper] = useState('');
  const [previewPaper, setPreviewPaper] = useState<any>(null);
  const [newPaperName, setNewPaperName] = useState('');
  const [newPaperBg, setNewPaperBg] = useState('');
  const [newPaperDesc, setNewPaperDesc] = useState('');

  useEffect(() => {
    if (!mode) return;
    setLoading(true);
    if (mode === 'rules') {
      bridge
        .callTool('hwlab_app_rules', { action: 'read' })
        .then((res) => {
          setRulesText(res.content || '');
          setRulesPath(res.path || '');
        })
        .catch((e) => notify(e.message || '读取规则失败', 'err'))
        .finally(() => setLoading(false));
    } else {
      bridge
        .callTool('hwlab_app_papers', { action: 'list' })
        .then(async (res) => {
          setPapers(res.papers || []);
          setDefaultPaper(res.default_paper || '');
          const first = res.default_paper || res.papers?.[0]?.name;
          if (first) {
            const pv = await bridge.callTool('hwlab_app_papers', { action: 'preview', paper_name: first });
            setPreviewPaper(pv);
          }
        })
        .catch((e) => notify(e.message || '读取纸张模板失败', 'err'))
        .finally(() => setLoading(false));
    }
  }, [mode]);

  if (!mode) return null;

  const handleSaveRules = async () => {
    setSaving(true);
    try {
      await bridge.callTool('hwlab_app_rules', { action: 'save', content: rulesText });
      notify('实验报告与环境规则已保存并同步生效！', 'ok');
      await onUpdated();
    } catch (e: any) {
      notify(e.message || '保存规则失败', 'err');
    } finally {
      setSaving(false);
    }
  };

  const handlePreviewPaper = async (name: string) => {
    try {
      const pv = await bridge.callTool('hwlab_app_papers', { action: 'preview', paper_name: name });
      setPreviewPaper(pv);
    } catch (e: any) {
      notify(e.message || '预览纸张失败', 'err');
    }
  };

  const handleSetDefaultPaper = async (name: string) => {
    try {
      await bridge.callTool('hwlab_app_papers', { action: 'set_default', paper_name: name });
      setDefaultPaper(name);
      notify(`已将「${name}」设为默认实验报告纸`, 'ok');
      await onUpdated();
    } catch (e: any) {
      notify(e.message || '设置默认纸张失败', 'err');
    }
  };

  const handleCreatePaper = async () => {
    if (!newPaperName.trim()) return;
    setSaving(true);
    try {
      const res = await bridge.callTool('hwlab_app_papers', {
        action: 'create',
        paper_name: newPaperName.trim(),
        bg_image_path: newPaperBg.trim() || undefined,
        description: newPaperDesc.trim() || undefined,
        set_default: true,
      });
      setPapers(res.papers || []);
      setDefaultPaper(res.created);
      setNewPaperName('');
      setNewPaperBg('');
      setNewPaperDesc('');
      notify(`已创建并启用纸张模板「${res.created}」`, 'ok');
      await handlePreviewPaper(res.created);
      await onUpdated();
    } catch (e: any) {
      notify(e.message || '创建纸张失败', 'err');
    } finally {
      setSaving(false);
    }
  };

  return (
    <ModalBackdrop label={mode === 'rules' ? '实验报告规范与 AI 环境规则' : '报告纸模板管理与导入'} onClose={onClose}>
      <div
        className="modal-box"
        style={{ width: mode === 'rules' ? 'min(720px, calc(100vw - 32px))' : 'min(780px, calc(100vw - 32px))' }}
      >
        <div className="card-header">
          <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            {mode === 'rules' ? <ScrollText size={16} color="var(--accent)" /> : <FileCheck2 size={16} color="var(--accent)" />}
            {mode === 'rules' ? '实验报告规范与 AI 环境规则' : '报告纸模板管理与导入'}
          </span>
          <button className="btn sm ghost" onClick={onClose}>
            <X size={14} />
          </button>
        </div>

        <div className="card-body" style={{ maxHeight: '78vh', overflowY: 'auto' }}>
          {loading ? (
            <div style={{ padding: 28, textAlign: 'center', color: 'var(--text-muted)' }}>
              <Loader2 size={16} className="spin" /> 加载中...
            </div>
          ) : mode === 'rules' ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div style={{ fontSize: 12, color: 'var(--text-sub)' }}>
                规则文件：<code>{rulesPath}</code>（插件启用时每轮对话自动注入给 AI，可随时自定义精简程度、作图规范与 Python 环境路径）
              </div>
              <textarea
                className="textarea"
                style={{ minHeight: 360 }}
                value={rulesText}
                onChange={(e) => setRulesText(e.target.value)}
              />
              <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
                <button className="btn" onClick={onClose}>关闭</button>
                <button className="btn primary" disabled={saving} onClick={handleSaveRules}>
                  {saving ? <Loader2 size={14} className="spin" /> : <Save size={14} />}
                  保存规则
                </button>
              </div>
            </div>
          ) : (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 14 }}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div style={{ fontSize: 12.5, fontWeight: 600 }}>已有纸张模板</div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {papers.map((p) => (
                    <div
                      key={p.name}
                      className={`chapter-row ${previewPaper?.name === p.name ? 'selected' : ''}`}
                      onClick={() => handlePreviewPaper(p.name)}
                    >
                      <div style={{ minWidth: 0 }}>
                        <div style={{ fontWeight: 600, fontSize: 13 }}>{p.name}</div>
                        <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>{p.description}</div>
                      </div>
                      {defaultPaper === p.name ? (
                        <span className="pill ok"><Check size={11} /> 默认</span>
                      ) : (
                        <button
                          className="btn sm"
                          onClick={(ev) => {
                            ev.stopPropagation();
                            handleSetDefaultPaper(p.name);
                          }}
                        >
                          设为默认
                        </button>
                      )}
                    </div>
                  ))}
                </div>

                <div style={{ borderTop: '1px solid var(--border)', paddingTop: 10, display: 'flex', flexDirection: 'column', gap: 8 }}>
                  <div style={{ fontSize: 12.5, fontWeight: 600 }}>导入新学校空白报告纸（新建模板）</div>
                  <input
                    className="input"
                    placeholder="模板英文标识（如：pku_physics）"
                    value={newPaperName}
                    onChange={(e) => setNewPaperName(e.target.value)}
                  />
                  <input
                    className="input"
                    placeholder="空白报告纸 JPG/PNG 绝对路径（留空则生成通用横线纸）"
                    value={newPaperBg}
                    onChange={(e) => setNewPaperBg(e.target.value)}
                  />
                  <input
                    className="input"
                    placeholder="简介（可选，如：物理实验通用报告纸）"
                    value={newPaperDesc}
                    onChange={(e) => setNewPaperDesc(e.target.value)}
                  />
                  <button className="btn sm primary" disabled={saving || !newPaperName.trim()} onClick={handleCreatePaper}>
                    {saving ? <Loader2 size={13} className="spin" /> : <Plus size={13} />}
                    新建并设为默认纸张
                  </button>
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <div style={{ fontSize: 12.5, fontWeight: 600 }}>
                  纸张预览 {previewPaper ? `· ${previewPaper.name} (${previewPaper.page_size?.join('×')})` : ''}
                </div>
                {previewPaper?.data_url ? (
                  <div style={{ borderRadius: 10, overflow: 'hidden', border: '1px solid var(--border)', background: '#fff' }}>
                    <img src={previewPaper.data_url} alt="纸张预览" style={{ width: '100%', display: 'block' }} />
                  </div>
                ) : (
                  <div style={{ padding: 36, textAlign: 'center', color: 'var(--text-muted)' }}>点击左侧模板预览</div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </ModalBackdrop>
  );
};
