import training from "@/data/training.json";

const LAST = 500;
const W = 480, H = 300, L = 48, R = 38, T = 14, B = 40;
const x = (step: number) => L + (step / LAST) * (W - L - R);
const y = (v: number) => T + (1 - v) * (H - T - B);

const points = training.filter((p) => p.step <= LAST);
// Label positions are set by hand where each line is alone.
const LINES = [
  { name: "Thousands", at: 3, color: "#8b93b8", step: 50, dx: -4, anchor: "end" },
  { name: "Ones", at: 0, color: "#161d4f", step: 160, dx: -8, anchor: "end" },
  { name: "Tens", at: 1, color: "#2442d4", step: 290, dx: -8, anchor: "end" },
  { name: "Hundreds", at: 2, color: "#d8232a", step: 310, dx: 12, anchor: "start" },
] as const;

export function TrainingChart() {
  return (
    <div className="max-w-[680px] lg:justify-self-end lg:w-full">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Accuracy on unseen sums for each answer digit over the first 500 training steps. Thousands is learned first, then ones, then tens, then hundreds.">
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke="#c9d6f2" />
            <text x={L - 8} y={y(v) + 5} textAnchor="end" fontSize="15" fill="#555c86">{v * 100}%</text>
          </g>
        ))}
        {[0, 100, 200, 300, 400, 500].map((s) => (
          <text key={s} x={x(s)} y={H - 16} textAnchor="middle" fontSize="15" fill="#555c86">{s === 500 ? "500 steps" : s}</text>
        ))}
        {LINES.map((line) => {
          const near = points.reduce((a, p) => (Math.abs(p.step - line.step) < Math.abs(a.step - line.step) ? p : a));
          return (
            <g key={line.name}>
              <polyline fill="none" stroke={line.color} strokeWidth="3" strokeLinejoin="round" points={points.map((p) => `${x(p.step)},${y(p.digits[line.at])}`).join(" ")} />
              <text x={x(near.step) + line.dx} y={y(near.digits[line.at]) + 5} textAnchor={line.anchor} fontSize="16" fontWeight="600" fill={line.color}>{line.name}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
