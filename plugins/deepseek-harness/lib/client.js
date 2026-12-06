/* HandwritingLab DeepSeek Harness 右侧栏原生图形化画布插件 (Cordis Client) */
(function () {
  const TAB_ID = 'handwriting-lab-studio';
  const STUDIO_URL = 'http://127.0.0.1:8767/?mode=http&host=dsh';

  function HandwritingLabPane() {
    const React = window.React;
    if (!React) return null;
    const [reloadKey, setReloadKey] = React.useState(0);

    return React.createElement(
      'div',
      {
        style: {
          display: 'flex',
          flexDirection: 'column',
          width: '100%',
          height: '100%',
          minHeight: '520px',
          overflow: 'hidden',
          background: 'transparent',
        },
      },
      React.createElement(
        'div',
        {
          style: {
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            padding: '4px 10px',
            fontSize: '12px',
            borderBottom: '1px solid rgba(128,128,128,0.2)',
            opacity: 0.9,
          },
        },
        React.createElement('span', null, 'HandwritingLab 手写工坊（DeepSeek Harness 右侧画布）'),
        React.createElement(
          'div',
          { style: { display: 'flex', gap: '8px' } },
          React.createElement(
            'button',
            {
              type: 'button',
              onClick: () => setReloadKey((k) => k + 1),
              style: {
                cursor: 'pointer',
                border: '1px solid rgba(128,128,128,0.35)',
                background: 'transparent',
                color: 'inherit',
                borderRadius: '6px',
                padding: '2px 8px',
                fontSize: '11px',
              },
            },
            '重载画布',
          ),
          React.createElement(
            'a',
            {
              href: STUDIO_URL,
              target: '_blank',
              rel: 'noreferrer',
              style: {
                color: 'inherit',
                textDecoration: 'underline',
                fontSize: '11px',
                lineHeight: '22px',
              },
            },
            '浏览器打开',
          ),
        ),
      ),
      React.createElement('iframe', {
        key: reloadKey,
        src: STUDIO_URL,
        title: 'HandwritingLab Studio',
        allow: 'clipboard-read; clipboard-write',
        style: {
          flex: 1,
          width: '100%',
          height: '100%',
          border: 'none',
          background: 'transparent',
        },
      }),
    );
  }

  function apply(ctx) {
    if (ctx.sidebarRightTabs && typeof ctx.sidebarRightTabs.register === 'function') {
      ctx.sidebarRightTabs.register({
        id: TAB_ID,
        kind: TAB_ID,
        priority: 10,
        title: () => 'HandwritingLab',
        guide: {
          title: 'HandwritingLab 物理实验手写工坊',
          description: '实验书 60 章按章切图 · 在线压感采字板 · 仿真手写纸鼠标框选修字 · 末尾自动附原始记录导出 PDF',
        },
      });
    }

    if (ctx.slots && typeof ctx.slots.register === 'function') {
      ctx.slots.register(
        {
          name: 'sidebar.right.pane.tab',
          key: TAB_ID,
        },
        HandwritingLabPane,
      );
    }
  }

  if (typeof window !== 'undefined' && window.__ModuleLoader__ && typeof window.__ModuleLoader__.load === 'function') {
    window.__ModuleLoader__.load({
      id: 'dsh-plugin-handwriting-lab/client',
      factory: () => ({ apply }),
    });
  } else if (typeof module !== 'undefined' && module.exports) {
    module.exports = { apply };
  }
})();
