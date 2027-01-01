import { readdirSync, readFileSync } from "node:fs";
import { inflateSync } from "node:zlib";
import { expect, test } from "vitest";
import fixtures from "../data/fixtures.json";
import { add, encode, FIRST_OUT, parseModel, Session } from "../lib/engine";

const file = readFileSync("public/model.bin");
const model = parseModel(file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength));

test.each(fixtures)("matches the C++ logits for $a + $b with heads off $off", ({ a, b, off, logits }) => {
  const session = new Session(model, off);
  const sum = a + b;
  const answer = [sum % 10, Math.floor(sum / 10) % 10, Math.floor(sum / 100) % 10];
  const got = [...encode(a, b), ...answer].map((t) => session.read(t)).slice(FIRST_OUT).flatMap((s) => [...s.logits]);
  const worst = Math.max(...got.map((v, i) => Math.abs(v - logits[i])));
  expect(got).toHaveLength(logits.length);
  expect(worst).toBeLessThan(2e-3);
});

// The maps are 1-bit PNGs with a single data chunk and no row filters.
function readMap(name: string) {
  const png = readFileSync(`public/maps/${name}.png`);
  const at = png.indexOf("IDAT");
  const rows = inflateSync(png.subarray(at + 4, at + 4 + png.readUInt32BE(at - 4)));
  return (a: number, b: number) => ((rows[a * 126 + 1 + (b >> 3)] >> (7 - (b & 7))) & 1) === 1;
}

test.each([null, 0, 1, 2, 3, 4, 5, 6, 7])("fails on the same sums as the error map with head %s off", (head) => {
  const wrong = readMap(head === null ? "intact" : `head${head}`);
  for (let i = 0; i < 1_000_000; i += 4999) {
    const [a, b] = [Math.floor(i / 1000), i % 1000];
    expect(add(model, a, b, head === null ? 0 : 1 << head).correct, `${a} + ${b}`).toBe(!wrong(a, b));
  }
});

test("visible copy has no long dashes", () => {
  const files = ["app", "components"].flatMap((d) => readdirSync(d, { recursive: true, encoding: "utf8" }).filter((f) => f.endsWith(".tsx")).map((f) => `${d}/${f}`));
  expect(files).toContain("app/details/page.tsx");
  for (const f of files) expect(readFileSync(f, "utf8"), f).not.toMatch(/[\u2013\u2014]/);
});
