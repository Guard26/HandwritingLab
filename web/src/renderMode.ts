import type { WorkflowStatusSummary } from './types';

export type RenderMode = 'draft' | 'cpu' | 'gpu';

export function pageSummary(body?: number, records?: number, total?: number) {
  const pages = total ?? (body !== undefined && records !== undefined ? body + records : undefined);
  return `正文 ${body ?? '?'} 页 + 原始记录 ${records ?? '?'} 页 = 共 ${pages ?? '?'} 页`;
}

export function requiresApproval(workspaceId?: string | null, status?: Pick<WorkflowStatusSummary, 'approval_valid'> | null) {
  // Standalone Markdown without an experiment retains its existing render path.
  return (Boolean(workspaceId) || Boolean(status)) && status?.approval_valid !== true;
}

export function renderRequest(mode: RenderMode) {
  return {
    tool: mode === 'draft' ? 'hwlab_preview_markdown' : 'hwlab_render_markdown',
    noGpu: mode !== 'gpu',
  };
}

export function previewOutput(mode: RenderMode, result: {
  preview_paths?: string[];
  pdf_path?: string;
  is_draft_preview?: boolean;
}) {
  const page = result.preview_paths?.[0];
  if (!page || !/[\\/]/.test(page)) throw new Error('未收到预览页面，请重新生成');
  const draft = mode === 'draft' || !!result.is_draft_preview;
  return {
    dir: page.replace(/[\\/][^\\/]+$/, ''),
    pdf: draft ? '' : result.pdf_path || '',
    draft,
  };
}

export function initialView({hasDocument,hasInk,cached,tier,seconds}:{
  hasDocument:boolean;hasInk:boolean;cached:boolean;tier?:string;seconds?:number;
}):'workspace'|'render' {
  if (!hasDocument || !hasInk) return 'workspace';
  if (cached) return 'render';
  if (seconds !== undefined && seconds >= 8) return 'workspace';
  if (tier==='cuda_high'||tier==='cuda_mid') return 'render';
  if ((tier==='mps'||tier==='xpu') && typeof seconds==='number' && seconds<3) return 'render';
  return 'workspace';
}
