export function ContextRing({ used, max, size = 18 }: { used: number | null | undefined; max: number | null | undefined; size?: number }) {
  const frac = used && max ? Math.min(1, used / max) : 0;
  const r = size / 2 - 2, c = 2 * Math.PI * r;
  const color = frac > 0.9 ? 'var(--danger)' : frac > 0.7 ? 'var(--warn)' : 'var(--accent)';
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden>
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--line)" strokeWidth="3" />
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={color} strokeWidth="3" strokeDasharray={`${c * frac} ${c}`} transform={`rotate(-90 ${size / 2} ${size / 2})`} strokeLinecap="round" />
    </svg>
  );
}
