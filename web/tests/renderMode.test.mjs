import test from 'node:test';
import assert from 'node:assert/strict';
import { HwlabBridge } from '../src/bridge.ts';
import { pageSummary, previewOutput, renderRequest, requiresApproval } from '../src/renderMode.ts';

test('only embedded approval calls carry the UI nonce', async (t) => {
  const bridge = new HwlabBridge();
  const calls = [];
  bridge.caps.mode = 'mcp_app';
  bridge.mcpApp = { callServerTool: async request => {
    calls.push(request);
    return { structuredContent: {} };
  } };
  const args = { expected_hash: 'synthetic' };
  const original = globalThis.document;
  t.after(() => {
    if (original === undefined) delete globalThis.document;
    else globalThis.document = original;
  });
  globalThis.document = { querySelector: selector => {
    assert.equal(selector, 'meta[name="hwlab-ui-nonce"]');
    return { content: 'fixture' };
  } };
  await bridge.callTool('hwlab_app_approve_report', args);
  await bridge.callTool('hwlab_exp_approve_report', args);
  await bridge.callTool('hwlab_app_state', args);
  assert.deepEqual(calls.map(call => call.arguments._ui_nonce), ['fixture', 'fixture', undefined]);
  assert.deepEqual(args, { expected_hash: 'synthetic' });
});

test('registered workspaces need explicit approval even without experiment state', () => {
  assert.equal(requiresApproval('synthetic', null), true);
  assert.equal(requiresApproval('synthetic', { approval_valid: false }), true);
  assert.equal(requiresApproval('synthetic', { approval_valid: true }), false);
  assert.equal(requiresApproval(null, null), false);
  assert.equal(requiresApproval(null, { approval_valid: false }), true);
});

test('export panel counts record pages and keeps unknown counts visible', () => {
  assert.equal(pageSummary(2, 3), '正文 2 页 + 原始记录 3 页 = 共 5 页');
  assert.equal(pageSummary(2, 0, 2), '正文 2 页 + 原始记录 0 页 = 共 2 页');
  assert.equal(pageSummary(2), '正文 2 页 + 原始记录 ? 页 = 共 ? 页');
});

test('draft uses the CPU preview tool and keeps the PDF out of export state', () => {
  assert.deepEqual(renderRequest('draft'), { tool: 'hwlab_preview_markdown', noGpu: true });
  const draft = { preview_paths: ['D:\\test\\pages\\page_01.png'], pdf_path: 'draft.pdf' };
  assert.deepEqual(previewOutput('draft', draft), { dir: 'D:\\test\\pages', pdf: '', draft: true });
  assert.equal(previewOutput('cpu', { ...draft, is_draft_preview: true }).pdf, '');
  assert.throws(() => previewOutput('draft', { preview_paths: [] }), /未收到预览页面/);
});

test('approved CPU and GPU renders keep the formal tool and PDF', () => {
  for (const mode of ['cpu', 'gpu']) {
    assert.deepEqual(renderRequest(mode), { tool: 'hwlab_render_markdown', noGpu: mode === 'cpu' });
    assert.deepEqual(previewOutput(mode, { preview_paths: ['/test/pages/page_01.png'], pdf_path: '/test/final.pdf' }),
      { dir: '/test/pages', pdf: '/test/final.pdf', draft: false });
  }
});

import {initialView} from '../src/renderMode.ts';

test('first view uses hardware, previous duration, valid cache and ink', ()=>{
 const cfg={hasDocument:true,hasInk:true,cached:false,tier:'cuda_high'};
 assert.equal(initialView(cfg),'render');
 assert.equal(initialView({...cfg,seconds:12}),'workspace');
 assert.equal(initialView({...cfg,tier:'cpu'}),'workspace');
 assert.equal(initialView({...cfg,tier:'cpu',cached:true}),'render');
 assert.equal(initialView({...cfg,hasInk:false}),'workspace');
 assert.equal(initialView({...cfg,tier:'mps',seconds:null}),'workspace');
 assert.equal(initialView({...cfg,tier:'xpu',seconds:1.2}),'render');
 assert.equal(initialView({...cfg,hasDocument:false}),'workspace');
});
