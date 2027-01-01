import { readFileSync } from "node:fs";

/** Lines from the first one containing `from` to the next one containing `to`, so the page always shows the real code. */
export function excerpt(file: string, from: string, to: string): string {
  const lines = readFileSync(file, "utf8").split("\n");
  const start = lines.findIndex((l) => l.includes(from));
  const length = lines.slice(start).findIndex((l) => l.includes(to));
  if (start < 0 || length < 0) throw new Error(`${file} no longer has "${from}" followed by "${to}"`);
  const picked = lines.slice(start, start + length + 1);
  const indent = Math.min(...picked.filter((l) => l.trim()).map((l) => l.search(/\S/)));
  return picked.map((l) => l.slice(indent)).join("\n");
}
