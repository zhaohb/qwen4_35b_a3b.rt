/** Local files for the preview panel: only inside the allowed folders (the agent's workspaces), at most 25 MB. */
import { existsSync, readFileSync, statSync, realpathSync } from 'node:fs';
import { extname, resolve, sep } from 'node:path';
import { HttpError } from './util.mjs';

const MIME = {
  '.pdf': 'application/pdf', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.gif': 'image/gif', '.webp': 'image/webp', '.svg': 'image/svg+xml',
  '.html': 'text/html; charset=utf-8', '.htm': 'text/html; charset=utf-8', '.md': 'text/markdown; charset=utf-8', '.csv': 'text/csv; charset=utf-8', '.tsv': 'text/tab-separated-values; charset=utf-8',
  '.json': 'application/json; charset=utf-8', '.txt': 'text/plain; charset=utf-8',
};
export const MAX_PREVIEW = 25 * 1024 * 1024;

const inside = (file, root) => { const r = resolve(root); const f = resolve(file); return f === r || f.startsWith(r.endsWith(sep) ? r : r + sep); };

export function readPreviewFile(path, { roots = [] } = {}) {
  if (!path) throw new HttpError(400, 'No file given.');
  let file = resolve(path);
  if (!existsSync(file)) throw new HttpError(404, 'The file does not exist.');
  file = realpathSync(file);
  const real = roots.filter(r => existsSync(r)).map(r => realpathSync(r));
  if (!real.some(r => inside(file, r))) throw new HttpError(403, 'Only files inside the agent workspace can be previewed.');
  const st = statSync(file);
  if (!st.isFile()) throw new HttpError(400, 'Not a file.');
  if (st.size > MAX_PREVIEW) throw new HttpError(413, 'The file is too large to preview.');
  return { path: file, mime: MIME[extname(file).toLowerCase()] ?? 'text/plain; charset=utf-8', data: readFileSync(file) };
}
