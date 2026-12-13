import React, { useEffect, useRef, useState } from 'react';
import {
  Check,
  Eraser,
  Loader2,
  PenTool,
  Play,
  SkipForward,
  Sparkles,
  Undo2,
} from 'lucide-react';
import { bridge } from '../bridge';
import type { StudioState } from '../types';

interface Props {
  state: StudioState;
  onRefreshState: () => Promise<void>;
  notify: (msg: string, kind?: 'ok' | 'err' | 'info') => void;
}

interface StrokePt {
  x: number;
  y: number;
  p: number;
}

export const HandwritingPadTab: React.FC<Props> = ({ state, onRefreshState, notify }) => {
  const [preset, setPreset] = useState<'150' | '300' | '300-delta' | 'patch' | 'custom'>('150');
  const [customInput, setCustomInput] = useState('');
  const [queue, setQueue] = useState<string[]>([]);
  const [doneCount, setDoneCount] = useState(0);
  const [totalCount, setTotalCount] = useState(0);
  const [curIdx, setCurIdx] = useState(0);
  const [loadingQueue, setLoadingQueue] = useState(false);
  const [saving, setSaving] = useState(false);
  const [training, setTraining] = useState(false);
  const [penSize, setPenSize] = useState(9);

  // Canvas 压感书写状态（原生 Pointer Events，兼容数位板压感 / 触控笔 / 鼠标）
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const strokesRef = useRef<StrokePt[][]>([]);
  const drawingRef = useRef(false);
  const [hasInk, setHasInk] = useState(false);

  const loadQueue = async (p: string, customStr?: string) => {
    setLoadingQueue(true);
    try {
      const res = await bridge.callTool('hwlab_app_capture_queue', {
        preset: p === 'custom' ? '150' : p,
        custom_chars: p === 'custom' ? (customStr ?? customInput) : undefined,
        skip_existing: p !== 'custom',
      });
      setQueue(res.chars || []);
      setDoneCount(res.done_count || 0);
      setTotalCount(res.total || 0);
      setCurIdx(0);
    } catch (e: any) {
      notify(e.message || '加载采字队列失败', 'err');
    } finally {
      setLoadingQueue(false);
    }
  };

  useEffect(() => {
    if (preset !== 'custom') {
      loadQueue(preset);
    }
  }, [preset]);

  const redrawCanvas = () => {
    const cv = canvasRef.current;
    if (!cv) return;
    const ctx = cv.getContext('2d');
    if (!ctx) return;
    const w = cv.width;
    const h = cv.height;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);

    // 柔和米字格参考线（仅预览辅助，导出时自动剥离重绘纯白底黑墨！）
    ctx.save();
    ctx.strokeStyle = '#dbeafe';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 6]);
    ctx.beginPath();
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.moveTo(0, 0);
    ctx.lineTo(w, h);
    ctx.moveTo(w, 0);
    ctx.lineTo(0, h);
    ctx.stroke();
    ctx.restore();

    // 绘制已落笔迹
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#141414';
    for (const stroke of strokesRef.current) {
      if (stroke.length === 1) {
        ctx.beginPath();
        ctx.fillStyle = '#141414';
        ctx.arc(stroke[0].x, stroke[0].y, Math.max(2, penSize * stroke[0].p * 0.55), 0, Math.PI * 2);
        ctx.fill();
        continue;
      }
      for (let i = 1; i < stroke.length; i++) {
        const a = stroke[i - 1];
        const b = stroke[i];
        ctx.lineWidth = Math.max(2.2, penSize * (0.45 + 0.85 * ((a.p + b.p) * 0.5)));
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
    }
  };

  const currentChar = queue[curIdx] || '';

  useEffect(() => {
    redrawCanvas();
  }, [curIdx, penSize, currentChar, queue.length]);

  const clearCanvas = () => {
    strokesRef.current = [];
    setHasInk(false);
    redrawCanvas();
  };

  const undoStroke = () => {
    strokesRef.current.pop();
    setHasInk(strokesRef.current.length > 0);
    redrawCanvas();
  };

  const getPt = (ev: React.PointerEvent<HTMLCanvasElement>): StrokePt => {
    const cv = canvasRef.current!;
    const rect = cv.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / rect.width) * cv.width;
    const y = ((ev.clientY - rect.top) / rect.height) * cv.height;
    const p = ev.pointerType === 'pen' && ev.pressure > 0 ? ev.pressure : 0.65;
    return { x, y, p };
  };

  const onPointerDown = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    ev.currentTarget.setPointerCapture(ev.pointerId);
    drawingRef.current = true;
    strokesRef.current.push([getPt(ev)]);
    setHasInk(true);
    redrawCanvas();
  };

  const onPointerMove = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current) return;
    const cur = strokesRef.current[strokesRef.current.length - 1];
    if (!cur) return;
    cur.push(getPt(ev));
    redrawCanvas();
  };

  const onPointerUp = () => {
    drawingRef.current = false;
  };

  // 导出纯净无米字格的白底黑墨图发给后端落盘
  const exportCleanPngDataUrl = (): string => {
    const off = document.createElement('canvas');
    off.width = 360;
    off.height = 360;
    const ctx = off.getContext('2d')!;
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, 360, 360);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#121212';
    for (const stroke of strokesRef.current) {
      if (stroke.length === 1) {
        ctx.beginPath();
        ctx.fillStyle = '#121212';
        ctx.arc(stroke[0].x, stroke[0].y, Math.max(2, penSize * stroke[0].p * 0.55), 0, Math.PI * 2);
        ctx.fill();
        continue;
      }
      for (let i = 1; i < stroke.length; i++) {
        const a = stroke[i - 1];
        const b = stroke[i];
        ctx.lineWidth = Math.max(2.2, penSize * (0.45 + 0.85 * ((a.p + b.p) * 0.5)));
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
    }
    return off.toDataURL('image/png');
  };

  const handleSaveAndNext = async () => {
    if (!currentChar || !hasInk) return;
    setSaving(true);
    try {
      const dataUrl = exportCleanPngDataUrl();
      const res = await bridge.callTool('hwlab_app_save_char', {
        char: currentChar,
        image_data_url: dataUrl,
      });
      setDoneCount((n) => n + 1);
      clearCanvas();
      if (curIdx + 1 < queue.length) {
        setCurIdx((i) => i + 1);
      } else {
        notify(`当前队列已全部手写完成！总亲笔字数：${res.total_natural_chars}`, 'ok');
        await onRefreshState();
      }
    } catch (e: any) {
      notify(e.message || '保存手写字失败', 'err');
    } finally {
      setSaving(false);
    }
  };

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === 'Enter' && hasInk && currentChar && !saving) {
        ev.preventDefault();
        handleSaveAndNext();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [hasInk, currentChar, saving, curIdx, queue]);

  const handleStartTrain = async () => {
    setTraining(true);
    notify('正在启动本地 GPU 个人笔迹微调（约 1~2 分钟，请耐心等待）...', 'info');
    try {
      await bridge.callTool('hwlab_app_train', { steps: 600 });
      await onRefreshState();
      notify('个人手写模型微调完成！可以开始渲染报告了', 'ok');
    } catch (e: any) {
      notify(e.message || '微调训练失败', 'err');
    } finally {
      setTraining(false);
    }
  };

  const doc = state.doctor;

  return (
    <div className="page-scroll">
      <div className="grid-2">
        {/* 左：在线压感手写直采板 */}
        <div className="card">
          <div className="card-header">
            <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <PenTool size={16} color="var(--accent)" />
              在线压感手写采字板（免 OneNote · 直写直入库）
            </span>
            <span className="pill ok tabular">
              进度 {doneCount} / {totalCount}
            </span>
          </div>

          <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 12, alignItems: 'center' }}>
            {/* 字表模式切换 */}
            <div style={{ width: '100%', display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
              {(['150', '300-delta', '300', 'patch', 'custom'] as const).map((k) => (
                <button
                  key={k}
                  className={`btn sm ${preset === k ? 'primary' : ''}`}
                  onClick={() => setPreset(k)}
                >
                  {k === 'patch' ? '锁定补写表' : k === '150' ? '基础 150 字' : k === '300-delta' ? '老用户补盲 150 字' : k === '300' ? '最优 300 字' : '自定义补字'}
                </button>
              ))}
            </div>

            {preset === 'custom' && (
              <div style={{ width: '100%', display: 'flex', gap: 6 }}>
                <input
                  className="input"
                  placeholder="输入想亲笔补写的字符（如：入YJ9θ）..."
                  value={customInput}
                  onChange={(e) => setCustomInput(e.target.value)}
                />
                <button className="btn sm primary" onClick={() => loadQueue('custom', customInput)}>
                  载入
                </button>
              </div>
            )}

            {/* 当前书写目标大字提示 */}
            {loadingQueue ? (
              <div style={{ padding: 36, color: 'var(--text-muted)' }}>
                <Loader2 size={18} className="spin" /> 载入待写字队列...
              </div>
            ) : !currentChar ? (
              <div style={{ padding: 36, textAlign: 'center', color: 'var(--success)' }}>
                <strong>🎉 当前字表已全部录完！</strong>
                <div style={{ fontSize: 12.5, color: 'var(--text-sub)', marginTop: 6 }}>
                  可切换「老用户补盲 150 字」继续扩充偏旁覆盖率，或直接点击右侧启动模型微调。
                </div>
              </div>
            ) : (
              <>
                <div style={{ display: 'flex', alignItems: 'baseline', gap: 14 }}>
                  <span style={{ fontSize: 12.5, color: 'var(--text-sub)' }}>请照常自然书写：</span>
                  <span style={{ fontSize: 38, fontWeight: 700, fontFamily: 'SimSun, serif', lineHeight: 1 }}>
                    {currentChar}
                  </span>
                  <span className="pill tabular">
                    剩余 {queue.length - curIdx} 字
                  </span>
                </div>

                {/* 360x360 压感手写画布 */}
                <canvas
                  ref={canvasRef}
                  width={360}
                  height={360}
                  style={{
                    width: 'min(340px, 100%)',
                    aspectRatio: '1 / 1',
                    borderRadius: 14,
                    border: '2px solid var(--border-strong)',
                    boxShadow: 'var(--shadow-card)',
                    touchAction: 'none',
                    cursor: 'crosshair',
                    background: '#fff',
                  }}
                  onPointerDown={onPointerDown}
                  onPointerMove={onPointerMove}
                  onPointerUp={onPointerUp}
                  onPointerCancel={onPointerUp}
                />

                {/* 笔粗与控制条 */}
                <div style={{ width: '100%', maxWidth: 360, display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, color: 'var(--text-sub)' }}>
                    笔粗
                    <input
                      type="range"
                      min={5}
                      max={15}
                      step={1}
                      value={penSize}
                      onChange={(e) => setPenSize(parseInt(e.target.value, 10))}
                      style={{ width: 80, accentColor: 'var(--accent)' }}
                    />
                  </label>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <button className="btn sm" onClick={undoStroke} disabled={!hasInk} title="撤销上一笔">
                      <Undo2 size={13} />
                    </button>
                    <button className="btn sm" onClick={clearCanvas} disabled={!hasInk} title="清空重写">
                      <Eraser size={13} /> 清空
                    </button>
                    <button
                      className="btn sm ghost"
                      onClick={() => {
                        clearCanvas();
                        setCurIdx((i) => Math.min(queue.length - 1, i + 1));
                      }}
                    >
                      <SkipForward size={13} /> 跳过
                    </button>
                  </div>
                </div>

                <button
                  className="btn primary"
                  style={{ width: '100%', maxWidth: 360, padding: '10px 16px' }}
                  disabled={!hasInk || saving}
                  onClick={handleSaveAndNext}
                >
                  {saving ? <Loader2 size={15} className="spin" /> : <Check size={15} />}
                  保存并下一字（Enter）
                </button>
              </>
            )}
          </div>
        </div>

        {/* 右：当前笔迹资产状态 + 一键微调训练 */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="card">
            <div className="card-header">
              <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                <Sparkles size={16} color="var(--accent)" />
                我的手写资产与个人模型
              </span>
              <span className={`pill ${doc.models.personal_ckpt_ready ? 'ok' : 'warn'}`}>
                {doc.models.personal_ckpt_ready ? '模型已就绪' : '待微调训练'}
              </span>
            </div>
            <div className="card-body" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
                <div className="card" style={{ padding: 12, textAlign: 'center' }}>
                  <div style={{ fontSize: 22, fontWeight: 700, color: 'var(--accent)' }} className="tabular">
                    {doc.glyphs.natural_unique_chars}
                  </div>
                  <div style={{ fontSize: 11.5, color: 'var(--text-sub)' }}>已录入亲笔字数</div>
                </div>
                <div className="card" style={{ padding: 12, textAlign: 'center' }}>
                  <div style={{ fontSize: 22, fontWeight: 700, color: 'var(--success)' }} className="tabular">
                    {doc.models.personal_ckpt_mb} MB
                  </div>
                  <div style={{ fontSize: 11.5, color: 'var(--text-sub)' }}>个人模型增量权重</div>
                </div>
              </div>

              <div style={{ fontSize: 12.5, color: 'var(--text-sub)', lineHeight: 1.65 }}>
                • 使用数位板 / Apple Pencil / 鼠标直接在左侧米字格书写，每保存一字即自动归档为标准 <code>chars_96 / chars_128 / chars_natural</code>。<br />
                • 建议至少录入 <strong>150 字（基础）</strong>或 <strong>300 字（94%+ 部件覆盖）</strong>后点击下方启动本地 GPU 微调，约 1~2 分钟即可产出你的专属个人字迹模型！
              </div>

              <button
                className="btn primary"
                disabled={training || doc.glyphs.natural_unique_chars < 20}
                onClick={handleStartTrain}
              >
                {training ? <Loader2 size={14} className="spin" /> : <Play size={14} />}
                {training ? '正在 GPU 微调个人模型...' : '启动本地 GPU 个人模型微调 (600步)'}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
