import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from './App';
import './styles.css';

class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  { err: Error | null }
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { err: null };
  }
  static getDerivedStateFromError(err: Error) {
    return { err };
  }
  render() {
    if (this.state.err) {
      return (
        <div style={{ padding: 24, fontFamily: 'monospace', color: '#ef4444' }}>
          <h3>HandwritingLab UI 渲染异常</h3>
          <pre style={{ whiteSpace: 'pre-wrap' }}>{String(this.state.err.stack || this.state.err.message)}</pre>
        </div>
      );
    }
    return this.props.children;
  }
}

window.addEventListener('error', (ev) => {
  const root = document.getElementById('root');
  if (root && root.innerHTML.trim() === '') {
    root.innerHTML = `<pre style="padding:24px;color:#ef4444;white-space:pre-wrap">Runtime Error: ${ev.message}\n${ev.error?.stack || ''}</pre>`;
  }
});

ReactDOM.createRoot(document.getElementById('root')!).render(
  <ErrorBoundary>
    <App />
  </ErrorBoundary>,
);
