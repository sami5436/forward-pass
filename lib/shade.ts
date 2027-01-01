/** Cell style for a share between 0 and 1. */
export const shade = (v: number, color = "var(--color-blue)") => ({
  background: `color-mix(in srgb, ${color} ${Math.round(v * 100)}%, var(--color-wash))`,
  color: v > 0.45 ? "#fff" : "var(--color-ink)",
});
