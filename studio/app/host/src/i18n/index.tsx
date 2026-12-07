/**
 * Interface languages: English (the keys themselves) and Chinese (zh.ts). `t('Text with {0}', value)`.
 * A missing translation falls back to the English text, so nothing is ever blank.
 */
import { createContext, useContext, useMemo, type ReactNode } from 'react';
import { zh } from './zh';

export type Lang = 'en' | 'zh';
const DICTS: Record<Lang, Record<string, string>> = { en: {}, zh };

export function resolveLang(setting: string | undefined): Lang {
  if (setting === 'en' || setting === 'zh') return setting;
  return (navigator.language || 'en').toLowerCase().startsWith('zh') ? 'zh' : 'en';
}

export const fill = (text: string, values: unknown[]) => text.replace(/\{(\d+)\}/g, (_, i) => String(values[Number(i)] ?? ''));

export function translate(lang: Lang, key: string, ...values: unknown[]) {
  return fill(DICTS[lang][key] ?? key, values);
}

type T = (key: string, ...values: unknown[]) => string;
const I18nContext = createContext<{ lang: Lang; t: T }>({ lang: 'en', t: (k, ...v) => fill(k, v) });

export function I18nProvider({ lang, children }: { lang: Lang; children: ReactNode }) {
  const value = useMemo(() => ({ lang, t: ((key: string, ...values: unknown[]) => translate(lang, key, ...values)) as T }), [lang]);
  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export const useI18n = () => useContext(I18nContext);
