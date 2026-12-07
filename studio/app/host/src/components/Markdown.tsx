import { useMemo, useRef, type MouseEvent } from 'react';
import { renderMarkdown } from '../lib/markdown';
import { useI18n } from '../i18n';

export interface PreviewRequest { kind: 'html' | 'markdown' | 'code' | 'table' | 'pdf' | 'image' | 'url'; title: string; content?: string; lang?: string; url?: string; dataUrl?: string }

export function Markdown({ text, onPreview }: { text: string; onPreview?: (p: PreviewRequest) => void }) {
  const { t } = useI18n();
  const rendered = useMemo(() => renderMarkdown(text, { copy: t('Copy'), preview: t('Preview') }), [text, t]);
  const ref = useRef<HTMLDivElement>(null);
  const onClick = (e: MouseEvent) => {
    const el = e.target as HTMLElement;
    const copy = el.closest('[data-copy]') as HTMLElement | null;
    const preview = el.closest('[data-preview]') as HTMLElement | null;
    const link = el.closest('a') as HTMLAnchorElement | null;
    if (copy) {
      const b = rendered.blocks[Number(copy.dataset.copy)];
      if (b) { void navigator.clipboard.writeText(b.code); copy.textContent = t('Copied'); setTimeout(() => { copy.textContent = t('Copy'); }, 1200); }
    } else if (preview && onPreview) {
      const b = rendered.blocks[Number(preview.dataset.preview)];
      if (!b) return;
      const lang = b.lang;
      const kind = /^(html|xml|svg|markup)$/.test(lang) ? 'html' : /^(md|markdown)$/.test(lang) ? 'markdown' : /^(csv|tsv)$/.test(lang) ? 'table' : 'code';
      onPreview({ kind, title: `${lang || 'code'} block`, content: b.code, lang });
    } else if (link && link.href && /^https?:/.test(link.href)) {
      e.preventDefault();
      if (onPreview && e.ctrlKey) onPreview({ kind: 'url', title: link.href, url: link.href });
      else window.open(link.href, '_blank', 'noopener');
    }
  };
  return <div ref={ref} className="markdown" onClick={onClick} dangerouslySetInnerHTML={{ __html: rendered.html }} />;
}
