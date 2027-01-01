import type { Metadata } from "next";
import Link from "next/link";
import type { ReactNode } from "react";
import { alt, size } from "@/app/opengraph-image";
import { Architecture } from "@/components/architecture";
import evaluation from "@/data/eval.json";
import { averageAttention } from "@/lib/average-attention";
import { ANSWER, HEADS } from "@/lib/engine";
import { excerpt } from "@/lib/excerpt";
import { model } from "@/lib/load-model";
import { shade } from "@/lib/shade";

const title = "Technical details of Forward Pass";
const description = "The architecture, backpropagation math, training setup, head by head evidence and test method behind a transformer written from scratch in C++.";

// Setting openGraph here drops the image inherited from the home page, so it is named again.
const image = { url: "/opengraph-image", ...size, alt };

export const metadata: Metadata = {
  title,
  description,
  alternates: { canonical: "/details" },
  openGraph: { title, description, url: "/details", siteName: "Forward Pass", type: "article", images: [image] },
  twitter: { card: "summary_large_image", title, description, images: [image] },
};

const TOTAL = 1_000_000;
const SAMPLE = 1000;
const PLACES = ["Ones", "Tens", "Hundreds", "Thousands"];
const number = (n: number) => n.toLocaleString("en-US");
const headName = (h: number) => `${Math.floor(h / HEADS) + 1}.${(h % HEADS) + 1}`;

const attention = averageAttention(model, SAMPLE);
const HEAD_IDS = evaluation.heads.map((_, h) => h);
// The answer digit at place p belongs to prompt positions 2 - p and 6 - p.
const columnShare = (place: number, head: number, column: number) =>
  column < 0 ? null : attention[place][head][2 - column] + attention[place][head][6 - column];

const wrongShare = (head: number, place: number) => ((1 - evaluation.heads[head].digits[place] / TOTAL) * 100).toFixed(1);

const fiveBit = evaluation.bits.find((b) => b.bits === 5)!;
const missRate = 1 - fiveBit.right / TOTAL;
const passChance = (n: number) => (1 - missRate) ** n;
const neededFor95 = Math.ceil(Math.log(0.05) / Math.log(1 - missRate) / 100) * 100;

const WEIGHTS = [
  ["Character vectors", "12 x 64", 768],
  ["Position vectors", "11 x 64", 704],
  ["Attention, both layers", "2 x 4 x 64 x 64", 32768],
  ["MLP, both layers", "2 x (64 x 256 + 256 + 256 x 64)", 66048],
  ["Norm gains", "5 x 64", 320],
  ["Output scores", "64 x 12", 768],
] as const;

const SETTINGS = [
  ["Optimizer", "AdamW, betas 0.9 and 0.99, weight decay 0.01"],
  ["Learning rate", "Rises to 0.002 over 200 steps, then a cosine curve down to 1% of that"],
  ["Batch", "512 sums, split into 8 parts with one thread each"],
  ["Length", "5,000 steps, so 2.56 million sums drawn with repeats from 99,670"],
  ["Loss", "Cross entropy, averaged over the 4 answer digits only"],
  ["Split", "A hash of the two numbers puts about 1 sum in 10 in training"],
  ["Random numbers", "Fixed seeds and a hand-written normal generator, because the standard library one varies by platform"],
] as const;

const GRADIENTS = [
  {
    title: "Softmax and cross entropy",
    math: "dL/dz_i = p_i - y_i",
    text: "The two derivatives cancel into one subtraction: the predicted probability p, minus y, which is 1 for the right character and 0 for the rest. The code subtracts the largest score before taking exponentials so they cannot overflow.",
    code: excerpt("engine/model.hpp", "const T top = *std::max_element(l, l + kVocab);", "d[i] = (d[i] / sum"),
  },
  {
    title: "Attention weights",
    math: "dL/ds_j = a_j (g_j - sum_k a_k g_k)",
    text: "Here a is an attention weight, s is its score, and g is the incoming gradient dotted with that position's value vector. Each weight is judged against the weighted average of all of them. The weights must add to 1, so raising one lowers the others. The code then divides by 4, the square root of the head width, and passes the result to the query and the key that made the score.",
    code: excerpt("engine/model.hpp", "std::array<T, kSeq> da{};", "dk[ki] += d * C.q[qi];") + "\n  }\n}",
  },
  {
    title: "RMS norm",
    math: "dL/dx_i = g_i w_i r - x_i r^3 / d * sum_j g_j w_j x_j,  r = 1 / rms(x)",
    text: "The first term treats the scale as fixed. The second corrects for the fact that changing one input changes the scale of all 64. Here g is the incoming gradient, w is the learned gain and d is 64.",
    code: excerpt("engine/model.hpp", "void rms_norm_back(", "dx[k] += dy[k] * gain[i]") + "\n    }\n  }\n}",
  },
];

const CHECKS = [
  ["Are the gradients right?", "550 weights, 25 from each weight array, are nudged up and down in 64 bit floats. The measured slope must match the computed one. The worst relative error is 3.4 in 10 million."],
  ["Does it generalize?", `All ${number(evaluation.held)} held out sums are tested, and all are right.`],
  ["Do the two engines agree?", "The browser engine must match the C++ scores to within 0.002 on 5 sums under 3 head settings."],
  ["Are the maps honest?", "About 200 sums per map run in the browser engine, and each result must match its pixel."],
  ["Is it repeatable?", "Training twice from the same seed on the same machine gave byte identical weights."],
] as const;

const SECTIONS = [
  ["setup", "The task"],
  ["architecture", "Architecture"],
  ["backprop", "Backpropagation"],
  ["training", "Training"],
  ["heads", "What each head does"],
  ["rounding", "Rounding"],
  ["inference", "Running it"],
  ["checks", "Checks"],
] as const;

function Section({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <section id={id} className="min-w-0 scroll-mt-6 border-t-[3px] border-ink pb-16 pt-5">
      <h2 className="mb-4 text-[clamp(1.5rem,2.6vw,2rem)] font-semibold leading-tight tracking-[-0.02em]">{title}</h2>
      <div className="grid min-w-0 gap-5">{children}</div>
    </section>
  );
}

const P = ({ children }: { children: ReactNode }) => <p className="max-w-[68ch] leading-relaxed">{children}</p>;
const H3 = ({ children }: { children: ReactNode }) => <h3 className="mt-3 text-lg font-semibold">{children}</h3>;
const Scroll = ({ children }: { children: ReactNode }) => <div className="min-w-0 overflow-x-auto">{children}</div>;
const CELL = "border-b border-rule py-2.5 pr-5 align-top";

export default function Details() {
  return (
    <>
      <header className="mx-auto flex max-w-[1240px] flex-wrap items-center justify-between gap-x-6 px-5 py-4">
        <Link href="/" className="py-2 text-lg font-semibold underline-offset-4 hover:underline">Forward Pass</Link>
        <Link href="/" className="py-2.5 text-[15px] underline-offset-4 hover:underline">Back to the error map</Link>
      </header>
      <main className="mx-auto max-w-[1240px] px-5 pt-8">
        <h1 className="max-w-[18ch] text-[clamp(2.1rem,4.4vw,3.3rem)] font-semibold leading-[1.04] tracking-[-0.03em]">
          How the model is built, trained and tested
        </h1>
        <p className="mb-12 mt-4 max-w-[60ch] text-[17px] leading-relaxed text-soft">
          The code on this page is copied from the repository when the site is built, so it is the code that trained the model.
        </p>
        <div className="grid gap-x-14 lg:grid-cols-[210px_minmax(0,1fr)]">
          <nav aria-label="Sections" className="mb-12 lg:sticky lg:top-6 lg:self-start">
            <ol className="grid grid-cols-2 gap-x-4 lg:grid-cols-1">
              {SECTIONS.map(([id, name]) => (
                <li key={id}><a href={`#${id}`} className="block border-b border-rule py-2.5 text-[15px] hover:text-blue">{name}</a></li>
              ))}
            </ol>
          </nav>

          <div className="min-w-0">
            <Section id="setup" title="The task, one character at a time">
              <P>
                A sum is a row of 11 characters. The model predicts the next character at each position, and only the last four
                predictions count. The answer runs backwards, ones digit first, because a carry moves from right to left. In that
                order, everything a digit depends on has already been read.
              </P>
              <Scroll>
                <table className="border-separate border-spacing-[3px] text-center font-mono text-lg">
                  <tbody>
                    <tr>
                      <th scope="row" className="pr-4 text-left font-sans text-[15px] font-normal text-soft">Reads</th>
                      {[..."348+277=526"].map((c, i) => <td key={i} className={`size-10 ${i > 7 ? "bg-blue text-white" : "bg-wash"}`}>{c}</td>)}
                    </tr>
                    <tr>
                      <th scope="row" className="pr-4 text-left font-sans text-[15px] font-normal text-soft">Predicts</th>
                      {[..."       5260"].map((c, i) => <td key={i} className={`size-10 ${i > 6 ? "bg-ink text-white" : ""}`}>{c.trim()}</td>)}
                    </tr>
                  </tbody>
                </table>
              </Scroll>
              <P>Read the bottom row right to left and it says 0625, the answer to 348 + 277.</P>
            </Section>

            <Section id="architecture" title="Two layers around one main line">
              <P>
                Every position carries a vector of 64 numbers. Attention moves information between positions. The MLP works on each
                position alone. Both add their result to the main line instead of replacing it, so gradients have a direct path back
                to the input.
              </P>
              <div className="grid items-center gap-x-10 gap-y-8 xl:grid-cols-2">
                <Architecture />
                <table className="w-full text-[15px]">
                  <thead><tr className="text-left text-soft"><th className={`${CELL} font-normal`}>Weights</th><th className={`${CELL} font-normal`}>Shape</th><th className="border-b border-rule py-2.5 text-right font-normal">Count</th></tr></thead>
                  <tbody>
                    {WEIGHTS.map(([name, shape, count]) => (
                      <tr key={name}><td className={CELL}>{name}</td><td className={`${CELL} font-mono text-[13px]`}>{shape}</td><td className="border-b border-rule py-2.5 text-right font-mono">{number(count)}</td></tr>
                    ))}
                    <tr className="font-semibold"><td className="py-2.5" colSpan={2}>Total</td><td className="py-2.5 text-right font-mono">{number(WEIGHTS.reduce((s, w) => s + w[2], 0))}</td></tr>
                  </tbody>
                </table>
              </div>
              <P>
                A mask stops each position from seeing later ones. Without it the model could read the answer it is meant to predict.
              </P>
            </Section>

            <Section id="backprop" title="Backpropagation, written by hand">
              <P>
                There is no automatic differentiation. Each operation has a matching backward function, and training runs them in
                reverse order. Three of them take some calculus.
              </P>
              {GRADIENTS.map((g) => (
                <div key={g.title} className="grid min-w-0 gap-3">
                  <H3>{g.title}</H3>
                  <Scroll><p className="w-max border-l-[3px] border-blue py-1 pl-4 font-mono text-[15px]">{g.math}</p></Scroll>
                  <P>{g.text}</P>
                  <pre tabIndex={0} className="overflow-x-auto bg-ink p-4 font-mono text-[13px] leading-relaxed text-white">{g.code}</pre>
                </div>
              ))}
            </Section>

            <Section id="training" title="Training setup">
              <table className="w-full text-[15px]">
                <tbody>
                  {SETTINGS.map(([k, v]) => (
                    <tr key={k}><th scope="row" className={`${CELL} w-32 text-left font-semibold sm:w-44`}>{k}</th><td className="border-b border-rule py-2.5">{v}</td></tr>
                  ))}
                </tbody>
              </table>
              <P>
                Each thread adds up gradients in its own buffer, and the buffers are summed in a fixed order. Floating point addition
                gives slightly different results in a different order, so this is what makes two runs match exactly.
              </P>
            </Section>

            <Section id="heads" title="What each head does">
              <P>
                Attention shows where a head looks. Switching it off shows whether that mattered. The two do not always agree, so both
                are here.
              </P>
              <H3>Where it looks</H3>
              <P>
                Percent of attention on the two digits in the column being written, and on the column to its right, where a carry
                would come from. Averaged over {number(SAMPLE)} sums.
              </P>
              <Scroll>
                <table className="w-full table-fixed border-separate border-spacing-[2px] text-center font-mono text-[14px]">
                  <thead className="font-sans">
                    <tr><th className="w-9 sm:w-14" />{PLACES.slice(0, 3).map((p, i) => <th key={p} colSpan={i ? 2 : 1} className="font-semibold">{p}</th>)}</tr>
                    <tr className="text-[13px] text-soft"><th className="text-left font-normal">Head</th>{[0, 1, 2].flatMap((p) => (p ? ["Same", "Right"] : ["Same"]).map((n) => <th key={p + n} className="pb-1 font-normal">{n}</th>))}</tr>
                  </thead>
                  <tbody>
                    {HEAD_IDS.map((h) => (
                      <tr key={h}>
                        <th scope="row" className="text-left font-normal">{headName(h)}</th>
                        {[0, 1, 2].flatMap((p) => [p, p - 1].map((c) => {
                          const v = columnShare(p, h, c);
                          return v === null ? null : <td key={`${p}${c}`} className="h-9" style={shade(v)}>{Math.round(v * 100)}</td>;
                        }))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Scroll>
              <H3>What breaks without it</H3>
              <P>Percent of all 1,000,000 sums where that digit comes out wrong with the head off. Each digit is scored with the correct earlier digits in place, so one mistake does not count twice.</P>
              <Scroll>
                <table className="w-full table-fixed border-separate border-spacing-[2px] text-center font-mono text-[14px]">
                  <thead className="font-sans"><tr className="text-[13px] text-soft"><th className="w-9 text-left sm:w-14 font-normal">Head</th>{PLACES.slice(0, ANSWER).map((p) => <th key={p} className="pb-1 font-normal">{p}</th>)}</tr></thead>
                  <tbody>
                    {evaluation.heads.map((head, h) => (
                      <tr key={h}>
                        <th scope="row" className="text-left font-normal">{headName(h)}</th>
                        {head.digits.map((right, d) => {
                          const wrong = 1 - right / TOTAL;
                          return <td key={d} className="h-9" style={shade(wrong, "var(--color-red)")}>{right === TOTAL ? "0" : (wrong * 100).toFixed(1)}</td>;
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Scroll>
              <P>
                Head 2.4 matters most. Without it, {wrongShare(7, 1)}% of tens digits are wrong. Head 2.2 is the surprise. For the
                hundreds digit it puts {Math.round(columnShare(2, 5, 1)! * 100)}% of its attention on the column to the right, which
                looks like checking for a carry. Yet without it only {wrongShare(5, 2)}% of hundreds digits are wrong. Attention alone
                would have overstated its job.
              </P>
            </Section>

            <Section id="rounding" title="Where rounding breaks it">
              <P>
                Each row of a weight matrix gets one scale, set by its largest value. Every weight becomes a whole number times that
                scale. At 5 bits there are 31 levels from -15 to 15. Norm gains and biases stay at full precision, and the sizes on
                the home page include them and the scales.
              </P>
              <P>
                At 5 bits, {number(TOTAL - fiveBit.digits[2])} of the {number(TOTAL - fiveBit.right)} failures are in the hundreds digit
                and the other {number(TOTAL - fiveBit.digits[1])} are in the tens. {number(fiveBit.carryTotal[2] - fiveBit.carryRight[2])} of
                them are sums with exactly two carries.
              </P>
              <H3>How big a random test has to be</H3>
              <P>Chance that the 5 bit model gets a perfect score on a random test, by number of questions.</P>
              <div className="grid max-w-[640px] gap-2">
                {[100, 1000, 5000, 10000].map((n) => (
                  <div key={n} className="grid grid-cols-[64px_minmax(0,1fr)_52px] items-center gap-3 font-mono text-[15px]">
                    <span className="text-right">{number(n)}</span>
                    <span className="h-7 bg-wash"><span className="block h-full bg-red" style={{ width: `${passChance(n) * 100}%` }} /></span>
                    <span>{Math.round(passChance(n) * 100)}%</span>
                  </div>
                ))}
              </div>
              <P>
                It takes about {number(neededFor95)} questions to have a 95% chance of seeing even one failure. When failures cluster,
                testing the likely trouble spots on purpose finds them sooner than adding random questions.
              </P>
            </Section>

            <Section id="inference" title="Running it in the browser">
              <P>
                The weights are one 411 KB file of 32 bit floats, including the average head outputs used when a head is off. The
                engine reads one character at a time and stores that position&apos;s key and value vectors in each layer. Later
                positions reuse them.
              </P>
              <P>
                Writing four digits this way takes 11 passes through the network, one per character. Starting over for each digit
                would take 8 + 9 + 10 + 11 = 38. Large language models use the same cache, and it is a main reason long
                conversations use so much memory.
              </P>
              <pre tabIndex={0} className="overflow-x-auto bg-ink p-4 font-mono text-[13px] leading-relaxed text-white">
                {excerpt("lib/engine.ts", "const n1 = norm(x, layer.norm1);", "values.push(")}
              </pre>
            </Section>

            <Section id="checks" title="How I know it works">
              <dl className="grid gap-x-12 gap-y-6 md:grid-cols-2">
                {CHECKS.map(([q, a]) => (
                  <div key={q}><dt className="font-semibold">{q}</dt><dd className="mt-1 max-w-[58ch] leading-relaxed">{a}</dd></div>
                ))}
              </dl>
            </Section>
          </div>
        </div>
      </main>
      <footer className="bg-red text-white">
        <div className="mx-auto flex max-w-[1240px] flex-wrap items-center justify-between gap-4 px-5 py-8">
          <Link href="/" className="py-2.5 font-semibold underline underline-offset-4">Try it on the error map</Link>
          <a className="py-2.5 font-semibold underline underline-offset-4" href="https://github.com/sami5436/forward-pass/blob/main/engine/model.hpp">Read engine/model.hpp</a>
        </div>
      </footer>
    </>
  );
}
