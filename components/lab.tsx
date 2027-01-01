"use client";

import { useEffect, useState, type PointerEvent } from "react";
import { add, ANSWER, FIRST_OUT, HEADS, parseModel, STAGES, VOCAB, type Model, type Run } from "@/lib/engine";

const PLACES = ["Ones", "Tens", "Hundreds", "Thousands"];
const SIDE = 1000;

/** null is the intact model. Otherwise the index of the head that is off. */
type Head = number | null;
type Sum = { a: number; b: number };

const headName = (h: number) => `${Math.floor(h / HEADS) + 1}.${(h % HEADS) + 1}`;
const clamp = (n: number) => Math.min(SIDE - 1, Math.max(0, Math.floor(n) || 0));

export function Lab({ start, startHead, initial, right }: { start: Sum; startHead: Head; initial: Run; right: number[] }) {
  const [model, setModel] = useState<Model | null>(null);
  const [failed, setFailed] = useState(false);
  const [sum, setSum] = useState(start);
  const [head, setHead] = useState<Head>(startHead);

  useEffect(() => {
    fetch("/model.bin")
      .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(String(r.status)))))
      .then((b) => setModel(parseModel(b)))
      .catch(() => setFailed(true));
  }, []);

  const run = model ? add(model, sum.a, sum.b, head === null ? 0 : 1 << head) : initial;
  const correct = head === null ? SIDE * SIDE : right[head];
  const locked = !model;

  return (
    <>
      <section className="mx-auto grid max-w-[1240px] gap-x-14 gap-y-8 px-5 pb-16 pt-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,600px)] lg:items-start">
        <div>
          <h1 className="max-w-[15ch] text-[clamp(2.1rem,4.4vw,3.3rem)] font-semibold leading-[1.04] tracking-[-0.03em]">
            This transformer adds perfectly, until you switch off one head.
          </h1>
          <p className="mt-4 max-w-[52ch] text-[17px] leading-relaxed text-soft">
            It has 101,376 parameters and was trained from scratch in C++. I tested it on every sum from 0 + 0 to 999 + 999
            and it got all 1,000,000 right. Each red pixel is a sum it gets wrong with the chosen head off.
          </p>

          <fieldset className="mt-7" disabled={locked}>
            <legend className="mb-2 font-semibold">Attention head to switch off</legend>
            <div className="grid max-w-[540px] grid-cols-5 gap-2 sm:grid-cols-9">
              {[null, ...right.keys()].map((h) => (
                <button
                  key={String(h)}
                  aria-pressed={h === head}
                  onClick={() => setHead(h)}
                  className="h-11 cursor-pointer border border-ink font-mono text-[15px] hover:bg-wash aria-pressed:border-red aria-pressed:bg-red aria-pressed:text-white"
                >
                  {h === null ? "None" : headName(h)}
                </button>
              ))}
            </div>
          </fieldset>

          <div className="mt-7 flex flex-wrap items-end gap-x-8 gap-y-5">
            <Worksheet sum={sum} run={run} />
            <div className="grid gap-3">
              <NumberField id="first" label="First number" value={sum.a} disabled={locked} onChange={(a) => setSum({ ...sum, a })} />
              <NumberField id="second" label="Second number" value={sum.b} disabled={locked} onChange={(b) => setSum({ ...sum, b })} />
              <button
                disabled={locked}
                onClick={() => setSum({ a: Math.floor(Math.random() * SIDE), b: Math.floor(Math.random() * SIDE) })}
                className="h-11 cursor-pointer bg-ink px-4 font-semibold text-white hover:bg-blue"
              >
                Random sum
              </button>
            </div>
          </div>
          <p className="mt-3 min-h-6" aria-live="polite">
            {failed ? (
              "The model file did not load, so the controls are off. Reload the page to try again."
            ) : run.correct ? (
              "The model wrote the right answer."
            ) : (
              <span className="font-semibold text-red">
                Wrong. {sum.a} + {sum.b} is {sum.a + sum.b}.
              </span>
            )}
          </p>
        </div>

        <ErrorMap head={head} sum={sum} correct={correct} onPick={locked ? undefined : setSum} />
      </section>
      <Inside run={run} sum={sum} head={head} />
    </>
  );
}

function NumberField(props: { id: string; label: string; value: number; disabled: boolean; onChange: (n: number) => void }) {
  return (
    <label htmlFor={props.id} className="grid gap-1 text-[15px]">
      {props.label}
      <input
        id={props.id}
        type="number"
        inputMode="numeric"
        min={0}
        max={SIDE - 1}
        value={String(props.value)}
        disabled={props.disabled}
        onChange={(e) => props.onChange(clamp(Number(e.target.value)))}
        className="h-11 w-36 border border-ink bg-white px-3 font-mono text-lg"
      />
    </label>
  );
}

function Worksheet({ sum, run }: { sum: Sum; run: Run }) {
  const row = (n: number) => String(n).padStart(3, "0").split("");
  const truth = (place: number) => Math.floor((sum.a + sum.b) / 10 ** place) % 10;
  return (
    <div className="squared" role="img" aria-label={`${sum.a} plus ${sum.b}. The model wrote ${Number([...run.written].reverse().map((d) => VOCAB[d]).join(""))}.`}>
      <div>
        <span /> <span />
        {row(sum.a).map((d, i) => <span key={i}>{d}</span>)}
      </div>
      <div className="border-b-[3px] border-ink">
        <span>+</span> <span />
        {row(sum.b).map((d, i) => <span key={i}>{d}</span>)}
      </div>
      <div>
        <span />
        {[...run.written.keys()].reverse().map((place) => (
          <span key={place} className={run.written[place] === truth(place) ? "text-blue" : "bg-red text-white"}>
            {VOCAB[run.written[place]]}
          </span>
        ))}
      </div>
    </div>
  );
}

function ErrorMap({ head, sum, correct, onPick }: { head: Head; sum: Sum; correct: number; onPick?: (s: Sum) => void }) {
  const pick = (e: PointerEvent<HTMLDivElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    onPick?.({ a: clamp(((e.clientY - box.top) / box.height) * SIDE), b: clamp(((e.clientX - box.left) / box.width) * SIDE) });
  };
  const wrong = SIDE * SIDE - correct;
  return (
    <figure className="min-w-0">
      <div className="mb-1 flex justify-between font-mono text-[13px] text-soft">
        <span>0</span>
        <span>Second number</span>
        <span>999</span>
      </div>
      <div
        className="relative aspect-square w-full cursor-crosshair overflow-hidden outline outline-1 outline-ink"
        onPointerDown={pick}
        onPointerMove={(e) => e.pointerType === "mouse" && e.buttons === 1 && pick(e)}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={`/maps/${head === null ? "intact" : `head${head}`}.png`}
          alt={head === null ? "Blank map. No sum is wrong." : `Map of the ${wrong.toLocaleString("en-US")} sums that are wrong with head ${headName(head)} off.`}
          width={SIDE}
          height={SIDE}
          draggable={false}
          className="block size-full select-none"
        />
        <div
          aria-hidden
          className="pointer-events-none absolute size-7 -translate-1/2 border-[3px] border-ink bg-white/40 outline outline-2 outline-white"
          style={{ left: `${(sum.b + 0.5) / 10}%`, top: `${(sum.a + 0.5) / 10}%` }}
        />
      </div>
      <figcaption className="mt-3 flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <span className="text-[1.6rem] font-semibold leading-tight tracking-tight">
          {wrong === 0 ? "No sum is wrong" : `${wrong.toLocaleString("en-US")} sums wrong`}
        </span>
        <span className="text-[15px] text-soft">First number runs down. Click anywhere to run that sum.</span>
      </figcaption>
    </figure>
  );
}

const shade = (v: number) => ({
  background: `color-mix(in srgb, var(--color-blue) ${Math.round(v * 100)}%, var(--color-wash))`,
  color: v > 0.45 ? "#fff" : "var(--color-ink)",
});

function Inside({ run, sum, head }: { run: Run; sum: Sum; head: Head }) {
  const [place, setPlace] = useState(0);
  const at = FIRST_OUT + place;
  const step = run.steps[at];
  const tokens = run.steps.map((s) => VOCAB[s.token]);
  const percent = (v: number) => Math.round(v * 100);

  return (
    <section className="border-y border-rule bg-wash" id="inside">
      <div className="mx-auto max-w-[1240px] px-5 py-16">
        <h2 className="max-w-[24ch] text-[clamp(1.7rem,3vw,2.4rem)] font-semibold leading-tight tracking-[-0.02em]">
          To write each digit, it looks back at the matching column
        </h2>
        <p className="mt-3 max-w-[66ch] leading-relaxed text-soft">
          The model writes the ones digit first, then works left, the way you would on paper. Choose a digit to see what it read and
          when it settled on an answer. This is {sum.a} + {sum.b} with {head === null ? "every head on" : `head ${headName(head)} off`}.
        </p>
        <div role="group" aria-label="Answer digit" className="mt-6 flex flex-wrap gap-2">
          {PLACES.slice(0, ANSWER).map((name, i) => (
            <button
              key={name}
              aria-pressed={i === place}
              onClick={() => setPlace(i)}
              className="h-11 cursor-pointer border border-ink bg-white px-4 hover:border-blue aria-pressed:bg-ink aria-pressed:text-white"
            >
              {name}: <span className="font-mono">{VOCAB[run.written[i]]}</span>
            </button>
          ))}
        </div>

        <div className="mt-8 grid gap-12 lg:grid-cols-2">
          <div className="min-w-0">
            <h3 className="text-lg font-semibold">Where each head looks</h3>
            <p className="mb-4 mt-1 text-[15px] text-soft">Percent of attention on each character read so far.</p>
            <table className="w-full table-fixed border-separate border-spacing-[2px] text-center font-mono">
              <thead>
                <tr>
                  <th scope="col" className="w-10 text-left font-sans text-[13px] font-normal text-soft sm:w-14">Head</th>
                  {tokens.map((t, i) => (
                    <th key={i} scope="col" className={`pb-1 text-xl font-medium sm:text-2xl ${i > at ? "text-rule" : i >= FIRST_OUT + 1 ? "text-blue" : ""}`}>
                      {t}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {step.attention.map((row, h) => (
                  <tr key={h}>
                    <th scope="row" className={`text-left text-[13px] font-normal ${h === HEADS ? "border-t-8 border-transparent" : ""} ${h === head ? "text-red line-through" : ""}`}>
                      {headName(h)}
                    </th>
                    {tokens.map((_, i) => (
                      <td key={i} className={`h-9 text-[13px] ${h === head ? "opacity-30" : ""}`} style={i <= at ? shade(row[i]) : undefined}>
                        {i <= at && percent(row[i]) >= 10 ? percent(row[i]) : ""}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="min-w-0">
            <h3 className="text-lg font-semibold">What it would answer at each stage</h3>
            <p className="mb-4 mt-1 text-[15px] text-soft">Percent chance of each digit if the network stopped there.</p>
            <table className="w-full table-fixed border-separate border-spacing-[2px] text-center font-mono">
              <thead>
                <tr>
                  <th scope="col" className="w-[88px] text-left font-sans text-[13px] font-normal text-soft sm:w-36">After</th>
                  {VOCAB.slice(0, 10).map((d) => (
                    <th key={d} scope="col" className="pb-1 text-xl font-medium sm:text-2xl">{d}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {STAGES.map((name, s) => (
                  <tr key={name}>
                    <th scope="row" className="text-left font-sans text-[13px] font-normal leading-tight sm:text-[15px]">{name}</th>
                    {step.lens[s].slice(0, 10).map((v, d) => (
                      <td key={d} className="h-[60px] text-[13px]" style={shade(v)}>{percent(v) >= 10 ? percent(v) : ""}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}
