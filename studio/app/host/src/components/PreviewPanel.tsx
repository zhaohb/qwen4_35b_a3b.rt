import { useEffect, useRef, useState } from 'react';
import type { PreviewRequest } from './Markdown';
import { Markdown } from './Markdown';
import { highlight } from '../lib/markdown';
import { useI18n } from '../i18n';

/** Parse CSV/TSV (quotes, doubled quotes, newlines inside quotes). */
export function parseDelimited(text: string, sep: string, maxRows = 2000): string[][] {
  const rows: string[][] = [];
  let row: string[] = [], cell = '', quoted = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"' && cell === '') quoted = true;
    else if (c === sep) { row.push(cell); cell = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(cell); rows.push(row); row = []; cell = '';
      if (rows.length >= maxRows) return rows;
    } else cell += c;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows;
}

function PdfView({ dataUrl }: { dataUrl: string }) {
  const { t } = useI18n();
  const ref = useRef<HTMLDivElement>(null);
  const [pages, setPages] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const pdfjs = await import('pdfjs-dist');
        const worker = await import('pdfjs-dist/build/pdf.worker.min.mjs?url');
        pdfjs.GlobalWorkerOptions.workerSrc = worker.default;
        const bytes = Uint8Array.from(atob(dataUrl.split(',')[1] ?? ''), c => c.charCodeAt(0));
        const doc = await pdfjs.getDocument({ data: bytes }).promise;
        if (cancelled) return;
        setPages(doc.numPages);
        const host = ref.current!;
        host.innerHTML = '';
        for (let p = 1; p <= Math.min(doc.numPages, 100); p++) {
          const page = await doc.getPage(p);
          if (cancelled) return;
          const viewport = page.getViewport({ scale: 1.4 });
          const canvas = document.createElement('canvas');
          canvas.width = viewport.width; canvas.height = viewport.height;
          canvas.className = 'pdf-page';
          host.appendChild(canvas);
          await page.render({ canvasContext: canvas.getContext('2d')!, viewport, canvas } as any).promise;
        }
      } catch (e: any) { setError(e.message); }
    })();
    return () => { cancelled = true; };
  }, [dataUrl]);
  return <div>{error ? <div className="error-box">{error}</div> : null}{pages ? <div className="muted small">{t('{0} pages', pages)}</div> : null}<div ref={ref} className="pdf-pages" /></div>;
}

/** The right-hand preview: html (sandboxed), markdown, code, tables, pdf, images, and a small browser for web pages. */
export function PreviewPanel({ request, onClose }: { request: PreviewRequest; onClose: () => void }) {
  const { t } = useI18n();
  const [url, setUrl] = useState(request.url ?? '');
  const [frameUrl, setFrameUrl] = useState(request.url ?? '');
  useEffect(() => { setUrl(request.url ?? ''); setFrameUrl(request.url ?? ''); }, [request]);
  let body: React.ReactNode = null;
  switch (request.kind) {
    case 'html': body = <iframe className="preview-frame" sandbox="allow-scripts allow-popups" srcDoc={request.content ?? ''} title={request.title} />; break;
    case 'markdown': body = <div className="preview-doc"><Markdown text={request.content ?? ''} /></div>; break;
    case 'code': body = <pre className="preview-code"><code dangerouslySetInnerHTML={{ __html: highlight(request.content ?? '', request.lang ?? '') }} /></pre>; break;
    case 'table': {
      const rows = parseDelimited(request.content ?? '', request.lang === 'tsv' ? '\t' : ',');
      body = (
        <div className="preview-table">
          <div className="muted small">{t('{0} rows', Math.max(0, rows.length - 1))}{rows.length >= 2000 ? ` (${t('first 2000 shown')})` : ''}</div>
          <table className="grid">
            <thead><tr>{(rows[0] ?? []).map((h, i) => <th key={i}>{h}</th>)}</tr></thead>
            <tbody>{rows.slice(1).map((r, i) => <tr key={i}>{r.map((c, j) => <td key={j}>{c}</td>)}</tr>)}</tbody>
          </table>
        </div>
      );
      break;
    }
    case 'pdf': body = request.dataUrl ? <PdfView dataUrl={request.dataUrl} /> : null; break;
    case 'image': body = <div className="preview-image"><img src={request.dataUrl ?? request.url} alt={request.title} /></div>; break;
    case 'url': body = (
      <div className="browser">
        <form className="browser-bar" onSubmit={e => { e.preventDefault(); setFrameUrl(/^https?:\/\//.test(url) ? url : `https://${url}`); }}>
          <input value={url} onChange={e => setUrl(e.target.value)} placeholder="https://" />
          <button type="submit">{t('Go')}</button>
          <button type="button" onClick={() => window.open(frameUrl, '_blank', 'noopener')}>{t('Open outside')}</button>
        </form>
        <div className="muted small">{t('Some sites refuse to be shown inside another app; use Open outside for those.')}</div>
        {frameUrl ? <iframe className="preview-frame" src={frameUrl} sandbox="allow-scripts allow-same-origin allow-forms allow-popups" title="browser" /> : null}
      </div>
    ); break;
  }
  return (
    <aside className="preview">
      <div className="preview-head">
        <span className="preview-title" title={request.title}>{request.title}</span>
        <span className="spacer" />
        {request.content && request.kind !== 'url' ? <button className="link" onClick={() => navigator.clipboard.writeText(request.content!)}>{t('Copy')}</button> : null}
        <button className="x" onClick={onClose}>×</button>
      </div>
      <div className="preview-body">{body}</div>
    </aside>
  );
}

/** A local file (from the agent's `present` tool) as a preview request. */
export async function filePreview(path: string): Promise<PreviewRequest> {
  const res = await fetch(`/api/file?path=${encodeURIComponent(path)}`);
  const name = path.split(/[\\/]/).pop() ?? path;
  if (!res.ok) { const j = await res.json().catch(() => ({})); throw new Error(j.error ?? `HTTP ${res.status}`); }
  const type = res.headers.get('content-type') ?? '';
  if (/pdf|image\//.test(type)) {
    const blob = await res.blob();
    const dataUrl = await new Promise<string>(resolve => { const r = new FileReader(); r.onload = () => resolve(String(r.result)); r.readAsDataURL(blob); });
    return type.includes('pdf') ? { kind: 'pdf', title: name, dataUrl } : { kind: 'image', title: name, dataUrl };
  }
  const text = await res.text();
  if (/html/.test(type)) return { kind: 'html', title: name, content: text };
  if (/markdown/.test(type)) return { kind: 'markdown', title: name, content: text };
  if (/csv/.test(type)) return { kind: 'table', title: name, content: text, lang: 'csv' };
  if (/tab-separated/.test(type)) return { kind: 'table', title: name, content: text, lang: 'tsv' };
  return { kind: 'code', title: name, content: text, lang: name.split('.').pop() };
}
