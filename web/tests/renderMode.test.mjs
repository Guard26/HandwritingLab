import test from 'node:test';
import assert from 'node:assert/strict';
import { previewOutput, renderRequest, requiresApproval } from '../src/renderMode.ts';

test('registered workspaces need explicit approval even without experiment state', () => {
  assert.equal(requiresApproval('synthetic', null), true);
  assert.equal(requiresApproval('synthetic', { approval_valid: false }), true);
  assert.equal(requiresApproval('synthetic', { approval_valid: true }), false);
  assert.equal(requiresApproval(null, null), false);
  assert.equal(requiresApproval(null, { approval_valid: false }), true);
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
