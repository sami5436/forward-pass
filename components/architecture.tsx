const ROWS = [
  { y: 20, label: "Character and position", shape: "11 x 64", kind: "io" },
  { y: 96, label: "Attention, 4 heads", shape: "16 wide each", kind: "branch" },
  { y: 196, label: "MLP with ReLU", shape: "64 to 256 to 64", kind: "branch" },
  { y: 312, label: "Norm, then score 12 characters", shape: "11 x 12", kind: "io" },
] as const;

export function Architecture() {
  return (
    <svg viewBox="0 0 400 372" className="w-full max-w-[460px]" role="img" aria-label="The network. Character and position vectors feed a main line. Attention and the MLP each read a normalized copy and add their result back. That pair runs twice. A final norm scores the 12 possible characters.">
      <rect x="6" y="82" width="388" height="208" fill="var(--color-wash)" stroke="var(--color-rule)" />
      <text x="384" y="280" textAnchor="end" fontSize="14" fontWeight="600" fill="var(--color-blue)">Runs twice</text>
      <line x1="50" x2="50" y1="64" y2="312" stroke="var(--color-ink)" strokeWidth="5" />
      {ROWS.map((r) =>
        r.kind === "io" ? (
          <g key={r.label}>
            <rect x="20" y={r.y} width="290" height="44" fill="var(--color-ink)" />
            <text x="34" y={r.y + 28} fontSize="15" fill="#fff">{r.label}</text>
            <text x="320" y={r.y + 28} fontSize="14" fill="var(--color-soft)">{r.shape}</text>
          </g>
        ) : (
          <g key={r.label}>
            <path d={`M50 ${r.y + 4}H104V${r.y + 14}`} fill="none" stroke="var(--color-ink)" strokeWidth="2" />
            <path d={`M104 ${r.y + 58}V${r.y + 74}H62`} fill="none" stroke="var(--color-ink)" strokeWidth="2" />
            <circle cx="50" cy={r.y + 74} r="12" fill="#fff" stroke="var(--color-ink)" strokeWidth="2" />
            <path d={`M44 ${r.y + 74}h12m-6 -6v12`} stroke="var(--color-red)" strokeWidth="2.5" />
            <rect x="84" y={r.y + 14} width="296" height="44" fill="#fff" stroke="var(--color-ink)" strokeWidth="2" />
            <text x="96" y={r.y + 41} fontSize="15" fill="var(--color-ink)">Norm, {r.label}</text>
            <text x="370" y={r.y + 41} textAnchor="end" fontSize="13" fill="var(--color-soft)">{r.shape}</text>
          </g>
        ),
      )}
    </svg>
  );
}
