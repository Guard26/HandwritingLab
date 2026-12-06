'use strict';

const fs = require('node:fs');
const path = require('node:path');
const http = require('node:http');
const { spawn } = require('node:child_process');

/**
 * HandwritingLab DeepSeek Harness (Cordis) 服务端插件：
 * 1. 自动随 DSH 后台拉起本地 HandwritingLab Studio 画布服务（供右侧栏 iframe 0 延迟加载），并在插件停用时优雅回收；
 * 2. 若宿主启用了 ctx.skills，自动将物理实验全链路规范与手写审字技能注册进渐进披露技能表。
 */
exports.name = 'handwriting-lab-studio-host';
exports.inject = { optional: ['skills'] };

function probeHealth(host, port) {
  return new Promise((resolve) => {
    const req = http.get(
      { host, port, path: '/api/health', timeout: 800 },
      (res) => {
        res.resume();
        resolve(res.statusCode === 200);
      },
    );
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

function readSkillFile(rootDir, relPath) {
  const full = path.join(rootDir, relPath);
  if (!fs.existsSync(full)) return null;
  return fs.readFileSync(full, 'utf8');
}

exports.apply = function apply(ctx, config = {}) {
  const hwlabRoot =
    config.hwlabRoot && !String(config.hwlabRoot).includes('<HWLAB_ROOT>')
      ? path.resolve(config.hwlabRoot)
      : path.resolve(__dirname, '..', '..', '..');
  const host = config.allowLan ? '0.0.0.0' : (config.studioHost || '127.0.0.1');
  const probeHost = host === '0.0.0.0' ? '127.0.0.1' : host;
  const port = Number(config.studioPort || 8767);
  const pyExe =
    process.platform === 'win32'
      ? path.join(hwlabRoot, '.venv', 'Scripts', 'python.exe')
      : path.join(hwlabRoot, '.venv', 'bin', 'python');

  let child = null;

  const ensureStudioRunning = async () => {
    const alive = await probeHealth(probeHost, port);
    if (alive) return;
    if (!fs.existsSync(pyExe)) {
      console.warn(`[HandwritingLab DSH] 未找到虚拟环境 Python: ${pyExe}，请先运行 setup_windows.ps1`);
      return;
    }
    child = spawn(
      pyExe,
      ['-m', 'hwlab.cli', 'studio', '--host', host, '--port', String(port), '--no-open'],
      {
        cwd: hwlabRoot,
        env: { ...process.env, HWLAB_ROOT: hwlabRoot, PYTHONUTF8: '1' },
        stdio: 'ignore',
        windowsHide: true,
      },
    );
    child.on('exit', () => {
      child = null;
    });
  };

  void ensureStudioRunning();

  ctx.on('dispose', () => {
    if (child && !child.killed) {
      try {
        child.kill();
      } catch (_) {
        // ignore
      }
      child = null;
    }
  });

  // 向 DeepSeek Harness 注册渐进披露物理实验与手写规范技能
  if (ctx.skills && typeof ctx.skills.registerProvider === 'function') {
    const catalog = [
      {
        name: 'physics-to-handwriting',
        description:
          '大学物理实验全链路作业规范：自动分拣混丢讲义与原始数据、图片版实验书切图、零TeX Live 300 DPI作图、精简报告、人类审稿闸门与末尾附原始记录手写终稿。',
        rel: path.join('.agents', 'skills', 'physics-to-handwriting', 'SKILL.md'),
        fallbackRel: path.join('skills', 'physics-to-handwriting', 'SKILL.md'),
      },
      {
        name: 'handwriting-lab',
        description:
          '个人手写笔迹采字、IDS结构检索、AI视觉审字高CFG定向纠错与仿真报告纸排版技能。',
        rel: path.join('.agents', 'skills', 'handwriting-lab', 'SKILL.md'),
        fallbackRel: path.join('skills', 'handwriting-lab', 'SKILL.md'),
      },
    ];

    ctx.skills.registerProvider({
      name: 'handwriting-lab-skills',
      async list() {
        return catalog.map((item) => ({
          name: item.name,
          description: item.description,
        }));
      },
      async get(name) {
        const hit = catalog.find((c) => c.name === name);
        if (!hit) return null;
        const body = readSkillFile(hwlabRoot, hit.rel) || readSkillFile(hwlabRoot, hit.fallbackRel);
        return body ? { name: hit.name, description: hit.description, content: body } : null;
      },
    });
  }
};
