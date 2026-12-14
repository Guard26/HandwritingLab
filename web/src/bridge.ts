import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from '@modelcontextprotocol/ext-apps';
import type { BridgeMode } from './types';

export interface BridgeCapabilities {
  mode: BridgeMode;
  canSendMessage: boolean;
  canUpdateContext: boolean;
  canUploadFiles: boolean;
  hostTheme?: 'light' | 'dark';
}

type ToolPushListener = (payload: Record<string, unknown>) => void;
type ThemeListener = (theme: 'light' | 'dark') => void;

/**
 * 双通道通信适配器（HwlabBridge）：
 * 1. 内嵌在 Antigravity 或其他支持 SEP-1865 MCP Apps 的客户端 iframe 内时，自动走 postMessage JSON-RPC；
 * 2. 在普通浏览器通过 `hwlab studio` 打开（供 Codex / DeepSeek / 网页 AI 用户）时，自动走本地 FastAPI HTTP + SSE 热监听。
 */
export class HwlabBridge {
  private mcpApp: App | null = null;
  private sse: EventSource | null = null;
  private authToken: string = '';
  private toolListeners = new Set<ToolPushListener>();
  private themeListeners = new Set<ThemeListener>();

  public caps: BridgeCapabilities = {
    mode: 'local_http',
    canSendMessage: false,
    canUpdateContext: false,
    canUploadFiles: true,
  };

  private resolveSessionToken(): string {
    if (this.authToken) return this.authToken;
    if (typeof window === 'undefined' || typeof document === 'undefined') return '';
    // 1) 优先从后端凭启动 ?token= 注入的 <meta name="hwlab-token"> 读取，同时立刻抹除地址栏 token 参数
    const meta = document.querySelector('meta[name="hwlab-token"]') as HTMLMetaElement | null;
    if (meta?.content) {
      this.authToken = meta.content.trim();
      try {
        window.sessionStorage.setItem('hwlab_studio_token', this.authToken);
        const url = new URL(window.location.href);
        if (url.searchParams.has('token')) {
          url.searchParams.delete('token');
          window.history.replaceState({}, '', url.toString());
        }
      } catch {
        // ignore
      }
      return this.authToken;
    }
    // 2) 局域网首次凭 ?token=... 打开后存入 sessionStorage 并清洗地址栏
    try {
      const url = new URL(window.location.href);
      const qTok = (url.searchParams.get('token') || '').trim();
      if (qTok) {
        this.authToken = qTok;
        window.sessionStorage.setItem('hwlab_studio_token', qTok);
        url.searchParams.delete('token');
        window.history.replaceState({}, '', url.toString());
        return this.authToken;
      }
      const saved = window.sessionStorage.getItem('hwlab_studio_token') || '';
      if (saved) {
        this.authToken = saved;
        return saved;
      }
    } catch {
      // ignore
    }
    return '';
  }

  private authHeaders(extra: Record<string, string> = {}): Record<string, string> {
    const tok = this.resolveSessionToken();
    return tok ? { ...extra, 'X-HWLAB-Token': tok } : { ...extra };
  }

  async init(): Promise<BridgeCapabilities> {
    const inIframe = typeof window !== 'undefined' && window.parent !== window;
    const isHttpHosted =
      typeof window !== 'undefined' &&
      (window.location.search.includes('mode=http') ||
        window.location.protocol === 'http:' ||
        window.location.protocol === 'https:');

    // 当作为 DeepSeek Harness 侧栏 iframe (http://127.0.0.1:8767) 或独立浏览器打开时，0ms 瞬连本地 HTTP + SSE
    if (inIframe && (!isHttpHosted || document.querySelector('meta[name="hwlab-ui-nonce"]'))) {
      try {
        const app = new App({ name: 'FreeHand Studio', version: '0.6.2-alpha.2' }, {});
        app.ontoolresult = (result: any) => {
          const sc = result?.structuredContent;
          if (sc && typeof sc === 'object') {
            this.toolListeners.forEach((cb) => cb(sc));
          }
        };
        app.onhostcontextchanged = (ctx: any) => {
          if (ctx?.theme) {
            applyDocumentTheme(ctx.theme);
            this.caps.hostTheme = ctx.theme;
            this.themeListeners.forEach((cb) => cb(ctx.theme));
          }
          if (ctx?.styles?.variables) {
            applyHostStyleVariables(ctx.styles.variables);
          }
        };

        await Promise.race([
          app.connect(),
          new Promise((_, reject) => setTimeout(() => reject(new Error('mcp_connect_timeout')), 1400)),
        ]);

        this.mcpApp = app;
        const hostCaps: any = app.getHostCapabilities() || {};
        const ctx: any = app.getHostContext() || {};
        if (ctx?.theme) {
          applyDocumentTheme(ctx.theme);
        }
        if (ctx?.styles?.variables) {
          applyHostStyleVariables(ctx.styles.variables);
        }

        this.caps = {
          mode: 'mcp_app',
          canSendMessage: Boolean(hostCaps.message),
          canUpdateContext: Boolean(hostCaps.updateModelContext),
          canUploadFiles: false,
          hostTheme: ctx?.theme,
        };
        if (ctx?.theme) this.themeListeners.forEach(cb => cb(ctx.theme));
        return this.caps;
      } catch {
        // 降级为本地 HTTP 模式
        this.mcpApp = null;
      }
    }

    // 独立浏览器模式（hwlab studio）：先提取会话 Token，再订阅 SSE 工作区热更新
    this.resolveSessionToken();
    this.caps = {
      mode: 'local_http',
      canSendMessage: false,
      canUpdateContext: false,
      canUploadFiles: true,
    };
    this.startLocalSSE();
    return this.caps;
  }

  private startLocalSSE(): void {
    try {
      const tok = this.resolveSessionToken();
      const url = tok ? `/api/events?token=${encodeURIComponent(tok)}` : '/api/events';
      this.sse = new EventSource(url);
      this.sse.onmessage = (ev) => {
        try {
          const data = JSON.parse(ev.data);
          if (data?.type === 'session_updated') {
            this.toolListeners.forEach((cb) => cb({ _event: 'session_updated', ...data }));
          }
        } catch {
          // ignore
        }
      };
    } catch {
      // ignore
    }
  }

  onPush(cb: ToolPushListener): () => void {
    this.toolListeners.add(cb);
    return () => this.toolListeners.delete(cb);
  }

  onHostTheme(cb: ThemeListener): () => void {
    this.themeListeners.add(cb);
    return () => this.themeListeners.delete(cb);
  }

  async callTool<T = any>(name: string, args: Record<string, unknown> = {}): Promise<T> {
    if (this.mcpApp) {
      if (this.caps.mode === 'mcp_app' && ['hwlab_app_approve_report', 'hwlab_exp_approve_report', 'hwlab_app_library'].includes(name)) {
        const nonce = document.querySelector<HTMLMetaElement>('meta[name="hwlab-ui-nonce"]')?.content;
        if (nonce) args = { ...args, _ui_nonce: nonce };
      }
      const res: any = await this.mcpApp.callServerTool({ name, arguments: args });
      if (res?.isError) {
        const txt = res?.content?.[0]?.text || `工具调用失败: ${name}`;
        throw new Error(txt);
      }
      if (res?.structuredContent !== undefined) {
        return res.structuredContent as T;
      }
      const rawText = res?.content?.[0]?.text;
      if (rawText) {
        try {
          return JSON.parse(rawText) as T;
        } catch {
          return rawText as unknown as T;
        }
      }
      return {} as T;
    }

    const resp = await fetch(`/api/tool/${encodeURIComponent(name)}`, {
      method: 'POST',
      headers: this.authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(args),
    });
    const body = await resp.json().catch(() => ({}));
    if (!resp.ok || !body?.ok) {
      throw new Error(body?.detail || `HTTP ${resp.status}: ${name}`);
    }
    return body.result as T;
  }

  async downloadReportPdf(args: {
    workspace_id?: string;
    expected_preview_dir: string;
    append_material_ids?: string[];
  }): Promise<Response> {
    const response = await fetch('/api/export/pdf', {
      method: 'POST',
      headers: this.authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(args),
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || '生成导出 PDF 失败');
    }
    return response;
  }

  async uploadTextbookPdf(file: File, title?: string): Promise<any> {
    const fd = new FormData();
    fd.append('file', file);
    if (title) fd.append('title', title);
    const resp = await fetch('/api/upload/textbook', {
      method: 'POST',
      headers: this.authHeaders(),
      body: fd,
    });
    const body = await resp.json().catch(() => ({}));
    if (!resp.ok || !body?.ok) {
      throw new Error(body?.detail || '上传实验书 PDF 失败');
    }
    return body.result;
  }

  async uploadMaterial(
    file: File,
    kind: 'auto' | 'handout' | 'raw_data' = 'auto',
    workspaceId?: string | null,
    mdPath?: string,
  ): Promise<any> {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('kind', kind);
    if (workspaceId) {
      fd.append('workspace_id', workspaceId);
    }
    if (mdPath) fd.append('md_path', mdPath);
    const resp = await fetch('/api/upload/material', {
      method: 'POST',
      headers: this.authHeaders(),
      body: fd,
    });
    const body = await resp.json().catch(() => ({}));
    if (!resp.ok || !body?.ok) {
      throw new Error(body?.detail || '上传实验材料失败');
    }
    return body.result;
  }

  /**
   * 双向联动：在 Antigravity 内嵌模式直接发往对话或附加上下文；
   * 在 Codex / DeepSeek / 网页 AI 独立浏览器模式下自动复制到剪贴板，零报错无缝协作！
   */
  async sendToAgent(text: string): Promise<'sent' | 'context' | 'copied'> {
    if (this.mcpApp && this.caps.canSendMessage) {
      await this.mcpApp.sendMessage({
        role: 'user',
        content: [{ type: 'text', text }],
      });
      return 'sent';
    }
    if (this.mcpApp && this.caps.canUpdateContext) {
      await this.mcpApp.updateModelContext({
        content: [{ type: 'text', text }],
      });
      return 'context';
    }
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      try {
        if (!document.execCommand('copy')) throw new Error('无法写入剪贴板');
      } finally {
        ta.remove();
      }
    }
    return 'copied';
  }
}

export const bridge = new HwlabBridge();
