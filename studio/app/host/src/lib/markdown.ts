import { Marked, type Tokens } from 'marked';
import DOMPurify from 'dompurify';
import Prism from 'prismjs';
import 'prismjs/components/prism-clike';
import 'prismjs/components/prism-markup';
import 'prismjs/components/prism-css';
import 'prismjs/components/prism-javascript';
import 'prismjs/components/prism-typescript';
import 'prismjs/components/prism-jsx';
import 'prismjs/components/prism-tsx';
import 'prismjs/components/prism-python';
import 'prismjs/components/prism-bash';
import 'prismjs/components/prism-powershell';
import 'prismjs/components/prism-json';
import 'prismjs/components/prism-yaml';
import 'prismjs/components/prism-markdown';
import 'prismjs/components/prism-c';
import 'prismjs/components/prism-cpp';
import 'prismjs/components/prism-rust';
import 'prismjs/components/prism-go';
import 'prismjs/components/prism-java';
import 'prismjs/components/prism-sql';
import 'prismjs/components/prism-diff';
import 'prismjs/components/prism-toml';

const ALIAS: Record<string, string> = { js: 'javascript', ts: 'typescript', py: 'python', sh: 'bash', shell: 'bash', zsh: 'bash', ps1: 'powershell', pwsh: 'powershell', html: 'markup', xml: 'markup', svg: 'markup', yml: 'yaml', md: 'markdown', 'c++': 'cpp', rs: 'rust' };
/** Languages whose code block gets a Preview button (the preview panel can render them). */
export const PREVIEWABLE = new Set(['markup', 'markdown', 'csv', 'tsv', 'svg']);

export const escapeHtml = (s: string) => s.replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]!));

export function highlight(code: string, lang: string): string {
  const l = ALIAS[lang] ?? lang;
  const grammar = Prism.languages[l];
  return grammar ? Prism.highlight(code, grammar, l) : escapeHtml(code);
}

/** Code blocks are kept in a list so the copy/preview buttons can find their text by index. */
export interface Rendered { html: string; blocks: { lang: string; code: string }[] }

export function renderMarkdown(text: string, labels: { copy: string; preview: string }): Rendered {
  const blocks: { lang: string; code: string }[] = [];
  const md = new Marked({ gfm: true, breaks: false });
  md.use({
    renderer: {
      code(token: Tokens.Code) {
        const raw = (token.lang ?? '').trim().split(/\s+/)[0].toLowerCase();
        const lang = ALIAS[raw] ?? raw;
        const i = blocks.push({ lang: raw, code: token.text }) - 1;
        const canPreview = PREVIEWABLE.has(lang) || raw === 'csv' || raw === 'tsv';
        return `<div class="codeblock"><div class="codebar"><span>${escapeHtml(raw || 'text')}</span><span class="spacer"></span>`
          + (canPreview ? `<button data-preview="${i}">${escapeHtml(labels.preview)}</button>` : '')
          + `<button data-copy="${i}">${escapeHtml(labels.copy)}</button></div><pre class="language-${escapeHtml(lang || 'text')}"><code>${highlight(token.text, lang)}</code></pre></div>`;
      },
    },
  });
  const html = md.parse(text, { async: false }) as string;
  const clean = DOMPurify.sanitize(html, { ADD_ATTR: ['data-copy', 'data-preview', 'target'], FORBID_TAGS: ['style', 'form', 'input'] });
  return { html: clean, blocks };
}
