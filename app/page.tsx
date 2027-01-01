import Link from "next/link";
import { Lab } from "@/components/lab";
import { TrainingChart } from "@/components/training-chart";
import evaluation from "@/data/eval.json";
import { add } from "@/lib/engine";
import { model } from "@/lib/load-model";

const START = { a: 348, b: 277 };
const START_HEAD = 4;
const TOTAL = 1_000_000;

const number = (n: number) => n.toLocaleString("en-US");
const fiveBit = evaluation.bits.find((b) => b.bits === 5)!;
const quietPass = Math.round((fiveBit.right / TOTAL) ** 1000 * 100);

const PARTS = [
  {
    title: "Training, in C++20",
    text: "The forward pass, the backward pass and the AdamW optimizer are written by hand with no machine learning libraries. 550 gradients are checked against finite differences, and the worst is off by less than one part in a million.",
  },
  {
    title: "Testing, on every input",
    text: `The model trained on ${number(TOTAL - evaluation.held)} sums. The other ${number(evaluation.held)} were held out, and it gets all of them right. Every error map comes from a full run over the million.`,
  },
  {
    title: "Running, in your browser",
    text: "A second engine in TypeScript runs the same weights on this page with a key and value cache. Tests hold its output to the C++ numbers, including with heads switched off.",
  },
];

const LIMITS = [
  "A head that is off is replaced by its average output, so the rest of the network still sees familiar values.",
  "These head roles belong to this one training run. A different random start would divide the work differently.",
  "Rounding applies to the weight matrices. The arithmetic itself still runs in 32 bit floats.",
  "Language models are far larger and their inputs cannot all be listed. That is why this one only adds.",
];

export default function Page() {
  return (
    <>
      <header className="mx-auto flex max-w-[1240px] flex-wrap items-center justify-between gap-x-6 px-5 py-4">
        <span className="text-lg font-semibold">Forward Pass</span>
        <nav className="flex flex-wrap gap-x-5 text-[15px]">
          {[["Inside", "#inside"], ["Learning", "#learning"], ["Rounding", "#rounding"], ["Build", "#build"]].map(([name, href]) => (
            <a key={href} href={href} className="py-2.5 underline-offset-4 hover:underline">{name}</a>
          ))}
          <Link href="/details" className="py-2.5 font-semibold underline-offset-4 hover:underline">Details</Link>
        </nav>
      </header>
      <main>
        <Lab start={START} startHead={START_HEAD} initial={add(model, START.a, START.b, 1 << START_HEAD)} right={evaluation.heads.map((h) => h.right)} />

        <section id="learning" className="mx-auto grid max-w-[1240px] gap-x-14 gap-y-8 px-5 py-20 lg:grid-cols-[minmax(0,1fr)_minmax(0,760px)] lg:items-center">
          <div>
            <h2 className="text-[clamp(1.7rem,3vw,2.4rem)] font-semibold leading-tight tracking-[-0.02em]">It learns one column at a time</h2>
            <p className="mt-4 max-w-[56ch] leading-relaxed text-soft">
              The thousands digit comes first because it is only ever 0 or 1. The ones digit is next because nothing carries into it.
              Tens and hundreds both need a carry from the column to their right, and they come last.
            </p>
            <p className="mt-4 max-w-[56ch] leading-relaxed text-soft">
              The chart shows accuracy on 4,000 sums the model never trained on.
            </p>
          </div>
          <TrainingChart />
        </section>

        <section id="rounding" className="bg-ink text-white">
          <div className="mx-auto max-w-[1240px] px-5 py-20">
            <h2 className="max-w-[26ch] text-[clamp(1.7rem,3vw,2.4rem)] font-semibold leading-tight tracking-[-0.02em]">
              A 1,000 question test would pass the 5 bit model {quietPass}% of the time
            </h2>
            <p className="mt-4 max-w-[68ch] leading-relaxed text-[#cdd6f5]">
              Storing weights in fewer bits makes a model smaller. At 6 bits this one is {(evaluation.bits[0].bytes / evaluation.bits.find((b) => b.bits === 6)!.bytes).toFixed(1)} times
              smaller and still perfect. At 5 bits it fails {number(TOTAL - fiveBit.right)} sums in a million, packed into a few small
              clusters. A random sample of 1,000 usually misses them all and reports a perfect score.
            </p>
            <ol className="mt-10 grid grid-cols-2 gap-x-5 gap-y-9 sm:grid-cols-3 lg:grid-cols-6">
              {evaluation.bits.filter((b) => b.bits !== 32).map((b) => (
                <li key={b.bits} className="min-w-0">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={`/maps/bits${b.bits}.png`} alt={`Error map at ${b.bits} bits`} width={1000} height={1000} className="block aspect-square w-full bg-white" />
                  <p className="mt-3 text-2xl font-semibold tracking-tight">{b.bits} bits</p>
                  <p className="mt-1 text-[15px] leading-snug text-[#cdd6f5]">
                    {(b.bytes / 1000).toFixed(0)} KB
                    <br />
                    {b.right === TOTAL ? "None wrong" : `${number(TOTAL - b.right)} wrong`}
                  </p>
                </li>
              ))}
            </ol>
          </div>
        </section>

        <section id="build" className="mx-auto max-w-[1240px] px-5 py-20">
          <h2 className="text-[clamp(1.7rem,3vw,2.4rem)] font-semibold leading-tight tracking-[-0.02em]">Written twice, checked against itself</h2>
          <div className="mt-8 grid gap-x-12 gap-y-8 md:grid-cols-3">
            {PARTS.map((p) => (
              <div key={p.title} className="border-t-[3px] border-ink pt-4">
                <h3 className="text-lg font-semibold">{p.title}</h3>
                <p className="mt-2 leading-relaxed text-soft">{p.text}</p>
              </div>
            ))}
          </div>
          <Link href="/details" className="mt-10 inline-flex min-h-11 items-center bg-ink px-5 font-semibold text-white hover:bg-blue">
            Read the technical details
          </Link>
          <h3 className="mt-14 text-lg font-semibold">What to keep in mind</h3>
          <ul className="mt-4 grid gap-x-12 gap-y-4 md:grid-cols-2">
            {LIMITS.map((t) => <li key={t} className="max-w-[62ch] leading-relaxed text-soft">{t}</li>)}
          </ul>
        </section>
      </main>
      <footer className="bg-red text-white">
        <div className="mx-auto flex max-w-[1240px] flex-wrap items-center justify-between gap-4 px-5 py-8">
          <span>Built by Sami Hamdalla</span>
          <a className="py-2.5 font-semibold underline underline-offset-4" href="https://github.com/sami5436/forward-pass">Source code on GitHub</a>
        </div>
      </footer>
    </>
  );
}
