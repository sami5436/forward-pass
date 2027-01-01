// The browser half of the engine. It reads one token at a time and keeps each
// layer's keys and values, so earlier positions are never computed twice.
// tests/engine.test.ts holds it to the C++ version's numbers.

export const VOCAB = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "+", "="] as const;
export const LAYERS = 2;
export const HEADS = 4;
export const SEQ = 11;
export const FIRST_OUT = 7;
export const ANSWER = 4;
export const STAGES = ["Input", "Layer 1 attention", "Layer 1 MLP", "Layer 2 attention", "Layer 2 MLP"] as const;

const V = VOCAB.length;
const D = 64;
const HD = D / HEADS;
const HIDDEN = 256;
const EPS = 1e-5;

type Layer = Record<"norm1" | "wq" | "wk" | "wv" | "wo" | "norm2" | "w1" | "b1" | "w2", Float32Array>;

export type Model = {
  tok: Float32Array;
  pos: Float32Array;
  layers: Layer[];
  normF: Float32Array;
  unembed: Float32Array;
  means: Float32Array[];
};

/** What happened while the model read one token. */
export type Step = {
  token: number;
  /** attention[layer * HEADS + head][earlier position] */
  attention: number[][];
  /** The model's digit probabilities if it stopped after each stage. */
  lens: number[][];
  logits: Float32Array;
};

/** Bit (layer * HEADS + head) is set when that head is switched off. */
export type HeadMask = number;

export function parseModel(buffer: ArrayBuffer): Model {
  const all = new Float32Array(buffer);
  let at = 0;
  const take = (n: number) => all.subarray(at, (at += n));
  const tok = take(V * D);
  const pos = take(SEQ * D);
  const layers = Array.from({ length: LAYERS }, () => ({
    norm1: take(D),
    wq: take(D * D),
    wk: take(D * D),
    wv: take(D * D),
    wo: take(D * D),
    norm2: take(D),
    w1: take(D * HIDDEN),
    b1: take(HIDDEN),
    w2: take(HIDDEN * D),
  }));
  const normF = take(D);
  const unembed = take(D * V);
  const means = Array.from({ length: LAYERS }, () => take(SEQ * D));
  if (at !== all.length) throw new Error(`model.bin has ${all.length} floats, expected ${at}`);
  return { tok, pos, layers, normF, unembed, means };
}

function project(x: Float32Array, w: Float32Array, n: number): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (v === 0) continue;
    for (let j = 0, k = i * n; j < n; j++, k++) out[j] += v * w[k];
  }
  return out;
}

function norm(x: Float32Array, gain: Float32Array): Float32Array {
  let sum = 0;
  for (const v of x) sum += v * v;
  const inv = 1 / Math.sqrt(sum / D + EPS);
  return x.map((v, i) => v * inv * gain[i]);
}

function softmax(x: ArrayLike<number>): number[] {
  const values = Array.from(x);
  const top = Math.max(...values);
  const e = values.map((v) => Math.exp(v - top));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

export class Session {
  readonly steps: Step[] = [];
  private keys: Float32Array[][] = Array.from({ length: LAYERS }, () => []);
  private values: Float32Array[][] = Array.from({ length: LAYERS }, () => []);

  constructor(
    private model: Model,
    private off: HeadMask = 0,
  ) {}

  read(token: number): Step {
    const m = this.model;
    const t = this.steps.length;
    if (t >= SEQ) throw new Error("The model only has 11 positions");
    const x = new Float32Array(D);
    for (let i = 0; i < D; i++) x[i] = m.tok[token * D + i] + m.pos[t * D + i];

    const unembed = () => project(norm(x, m.normF), m.unembed, V);
    const add = (o: Float32Array) => o.forEach((v, i) => (x[i] += v));
    const attention: number[][] = [];
    const lens = [softmax(unembed())];

    m.layers.forEach((layer, l) => {
      const n1 = norm(x, layer.norm1);
      const q = project(n1, layer.wq, D);
      const keys = this.keys[l];
      const values = this.values[l];
      keys.push(project(n1, layer.wk, D));
      values.push(project(n1, layer.wv, D));
      const z = new Float32Array(D);
      for (let h = 0; h < HEADS; h++) {
        const from = h * HD;
        const scores = keys.map((k) => {
          let dot = 0;
          for (let i = from; i < from + HD; i++) dot += q[i] * k[i];
          return dot / Math.sqrt(HD);
        });
        const a = softmax(scores);
        attention.push(a);
        if ((this.off >> (l * HEADS + h)) & 1) {
          z.set(m.means[l].subarray(t * D + from, t * D + from + HD), from);
        } else {
          a.forEach((w, s) => {
            for (let i = from; i < from + HD; i++) z[i] += w * values[s][i];
          });
        }
      }
      add(project(z, layer.wo, D));
      lens.push(softmax(unembed()));

      const hidden = project(norm(x, layer.norm2), layer.w1, HIDDEN);
      hidden.forEach((v, i) => (hidden[i] = Math.max(0, v + layer.b1[i])));
      add(project(hidden, layer.w2, D));
      lens.push(softmax(unembed()));
    });

    const step: Step = { token, attention, lens, logits: unembed() };
    this.steps.push(step);
    return step;
  }
}

export function best(values: ArrayLike<number>): number {
  let at = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[at]) at = i;
  return at;
}

export function encode(a: number, b: number): number[] {
  const digits = (n: number) => [Math.floor(n / 100), Math.floor(n / 10) % 10, n % 10];
  return [...digits(a), 10, ...digits(b), 11];
}

export type Run = {
  steps: Step[];
  /** Ones digit first, the order the model writes them. */
  written: number[];
  correct: boolean;
};

export function add(model: Model, a: number, b: number, off: HeadMask = 0): Run {
  const session = new Session(model, off);
  const written: number[] = [];
  for (const token of encode(a, b)) session.read(token);
  for (;;) {
    written.push(best(session.steps[session.steps.length - 1].logits));
    if (written.length === ANSWER) break;
    session.read(written[written.length - 1]);
  }
  const sum = a + b;
  const correct = written.every((d, i) => d === Math.floor(sum / 10 ** i) % 10);
  return { steps: session.steps, written, correct };
}
