import type { Attachment } from './types';
import { uid } from './api';

const TEXT_EXT = /\.(txt|md|markdown|json|jsonl|ya?ml|toml|ini|cfg|conf|log|py|js|mjs|cjs|ts|tsx|jsx|c|cc|cpp|h|hpp|rs|go|java|kt|cs|rb|php|sh|bash|ps1|bat|sql|html?|css|scss|xml|svg|csv|tsv|tex|r|m|swift|lua|pl|diff|patch)$/i;
export const MAX_TEXT_CHARS = 200_000;
export const MAX_IMAGE_SIDE = 2048;
export const MAX_FILE_BYTES = 25 * 1024 * 1024;

const readAs = (file: Blob, how: 'text' | 'dataUrl' | 'buffer') => new Promise<any>((resolve, reject) => {
  const r = new FileReader();
  r.onload = () => resolve(r.result);
  r.onerror = () => reject(r.error);
  if (how === 'text') r.readAsText(file); else if (how === 'dataUrl') r.readAsDataURL(file); else r.readAsArrayBuffer(file);
});

/** Shrink a picture so its long side is at most MAX_IMAGE_SIDE (JPEG for photos, PNG kept for small/transparent ones). */
async function imageDataUrl(file: File): Promise<string> {
  const url: string = await readAs(file, 'dataUrl');
  const img = new Image();
  await new Promise((resolve, reject) => { img.onload = resolve; img.onerror = reject; img.src = url; });
  const scale = Math.min(1, MAX_IMAGE_SIDE / Math.max(img.width, img.height));
  if (scale === 1 && file.size < 4 * 1024 * 1024 && /^data:image\/(png|jpeg|webp)/.test(url)) return url;
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(img.width * scale); canvas.height = Math.round(img.height * scale);
  canvas.getContext('2d')!.drawImage(img, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL(file.type === 'image/png' && file.size < 2 * 1024 * 1024 ? 'image/png' : 'image/jpeg', 0.9);
}

export async function pdfText(data: ArrayBuffer, maxPages = 50): Promise<string> {
  const pdfjs = await import('pdfjs-dist');
  const worker = await import('pdfjs-dist/build/pdf.worker.min.mjs?url');
  pdfjs.GlobalWorkerOptions.workerSrc = worker.default;
  const doc = await pdfjs.getDocument({ data: new Uint8Array(data) }).promise;
  const parts: string[] = [];
  for (let p = 1; p <= Math.min(doc.numPages, maxPages); p++) {
    const page = await doc.getPage(p);
    const content = await page.getTextContent();
    parts.push(content.items.map((i: any) => i.str ?? '').join(' '));
  }
  if (doc.numPages > maxPages) parts.push(`[… ${doc.numPages - maxPages} more pages not included]`);
  return parts.join('\n\n');
}

export async function toAttachment(file: File): Promise<Attachment> {
  if (file.size > MAX_FILE_BYTES) throw new Error(`${file.name}: larger than 25 MB`);
  const base = { id: uid(), name: file.name || 'pasted', mime: file.type || 'application/octet-stream', size: file.size };
  if (file.type.startsWith('image/') && !/svg/.test(file.type)) return { ...base, kind: 'image', dataUrl: await imageDataUrl(file) };
  if (file.type === 'application/pdf' || /\.pdf$/i.test(file.name)) {
    const buf: ArrayBuffer = await readAs(file, 'buffer');
    let text = '';
    try { text = await pdfText(buf); } catch { text = ''; }
    return { ...base, kind: 'pdf', dataUrl: await readAs(file, 'dataUrl'), text: text.slice(0, MAX_TEXT_CHARS) };
  }
  if (/\.(csv|tsv)$/i.test(file.name) || /csv|tab-separated/.test(file.type)) return { ...base, kind: 'table', text: String(await readAs(file, 'text')).slice(0, MAX_TEXT_CHARS) };
  if (file.type.startsWith('text/') || TEXT_EXT.test(file.name) || /json|xml|javascript/.test(file.type)) return { ...base, kind: 'text', text: String(await readAs(file, 'text')).slice(0, MAX_TEXT_CHARS) };
  return { ...base, kind: 'other' };
}

/** What the model reads for the message: the typed text plus each attached file's text. */
export function messageText(text: string, attachments: Attachment[] = []): string {
  const files = attachments.filter(a => a.text);
  if (!files.length) return text;
  return [text, ...files.map(a => `\n\n[Attached file: ${a.name}]\n\`\`\`${a.kind === 'table' ? (a.name.toLowerCase().endsWith('.tsv') ? 'tsv' : 'csv') : ''}\n${a.text}\n\`\`\``)].join('');
}

/** OpenAI content: a string, or text + image_url parts when there are pictures. */
export function openAiContent(text: string, attachments: Attachment[] = []): string | Array<Record<string, unknown>> {
  const images = attachments.filter(a => a.kind === 'image' && a.dataUrl);
  const body = messageText(text, attachments);
  if (!images.length) return body;
  return [{ type: 'text', text: body }, ...images.map(a => ({ type: 'image_url', image_url: { url: a.dataUrl } }))];
}

export const formatBytes = (n: number) => n >= 1 << 30 ? `${(n / (1 << 30)).toFixed(1)} GB` : n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : n >= 1024 ? `${(n / 1024).toFixed(0)} KB` : `${n} B`;
