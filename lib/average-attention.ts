import { add, ANSWER, FIRST_OUT, HEADS, LAYERS, SEQ, type Model } from "./engine";

// Steps through the million sums in golden ratio jumps. Evenly spaced steps would
// repeat the same last digits.
const JUMP = 618_033;

/** Mean attention over a spread of sums, as [answer digit][head][position]. */
export function averageAttention(model: Model, count: number): number[][][] {
  const total = Array.from({ length: ANSWER }, () => Array.from({ length: LAYERS * HEADS }, () => new Array<number>(SEQ).fill(0)));
  for (let i = 0; i < count; i++) {
    const pair = (i * JUMP) % 1_000_000;
    const run = add(model, Math.floor(pair / 1000), pair % 1000);
    for (let digit = 0; digit < ANSWER; digit++)
      run.steps[FIRST_OUT + digit].attention.forEach((row, head) => row.forEach((v, at) => (total[digit][head][at] += v / count)));
  }
  return total;
}
