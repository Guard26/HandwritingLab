import { useEffect, useState } from 'react';
import { bridge } from '../bridge';
import type { WorkspaceSummary } from '../types';

type Project = Pick<WorkspaceSummary, 'id' | 'name' | 'workspace_dir'>;

export function WorkspaceRecovery({ error, reload }: { error: string; reload: () => Promise<void> }) {
  const [projects, setProjects] = useState<Project[]>([]);
  const [directory, setDirectory] = useState('');
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState('');

  useEffect(() => {
    let active = true;
    bridge.callTool<{ workspaces: Project[] }>('hwlab_app_workspaces', { action: 'list' })
      .then(result => { if (active) setProjects(result.workspaces); })
      .catch(e => { if (active) setMessage(e.message || '无法获取项目列表'); });
    return () => { active = false; };
  }, []);

  const recover = async (action?: 'switch' | 'open', workspace_id?: string) => {
    setBusy(true);
    setMessage('');
    try {
      if (action) {
        await bridge.callTool('hwlab_app_workspaces', action === 'switch'
          ? { action, workspace_id } : { action, directory: directory.trim() });
      }
      await reload();
    } catch (e: any) {
      setMessage(e.message || '无法打开该项目');
    } finally {
      setBusy(false);
    }
  };

  return (
    <main style={{ height: '100vh', display: 'grid', placeItems: 'center', overflow: 'auto' }}>
      <section className="card" style={{ width: 'min(460px, 92vw)' }}>
        <div className="card-header">无法加载当前工作区</div>
        <div className="card-body" style={{ display: 'grid', gap: 12, minWidth: 0 }}>
          <div role="alert" style={{ overflowWrap: 'anywhere' }}>{error}</div>
          <button className="btn" disabled={busy} onClick={() => recover()}>重试加载</button>
          {projects.length > 0 && (
            <select className="select" aria-label="切换工作区" disabled={busy} value=""
              onChange={e => void recover('switch', e.target.value)}>
              <option value="" disabled>切换到已登记的工作区</option>
              {projects.map(ws => <option key={ws.id} value={ws.id}>{ws.name} · {ws.workspace_dir}</option>)}
            </select>
          )}
          <input className="input" placeholder="已有实验目录的完整路径" aria-label="实验目录完整路径"
            disabled={busy} value={directory} onChange={e => setDirectory(e.target.value)} />
          <button className="btn primary" disabled={busy || !directory.trim()} onClick={() => recover('open')}>
            打开已有实验目录
          </button>
          {message && <div role="alert" style={{ color: 'var(--danger)' }}>{message}</div>}
        </div>
      </section>
    </main>
  );
}
