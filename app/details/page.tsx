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

const TERMS = [
  ["Weight", "A number inside the model that training can change. This model has 101,376 of them. Together they hold everything it knows."],
  ["Vector", "A list of numbers that stands for something. Here each character becomes a list of 64 numbers the model can work with."],
  ["Prediction", "The model never says just 5. It gives every possible character a probability, and the most likely one is its answer."],
  ["Loss", "One number for how wrong the predictions are. It is near zero when the model puts high probability on the right answer."],
  ["Gradient", "For each weight, how much the loss would change if that weight went up slightly. It says which way to adjust."],
  ["Training", "Show the model some sums, measure the loss, move every weight a little in the direction that lowers it, and repeat."],
  ["Attention", "How one position in the text looks back at earlier ones and pulls in what it needs. In 348 + 277, writing the last digit of the answer means looking at the 8 and the 7."],
  ["Head", "One separate attention unit. Each has its own weights, so each can learn to look for something different. This model has 8."],
  ["MLP", "The step after attention. It takes what one position has gathered and works on it. The name is short for multilayer perceptron."],
  ["Layer", "One round of attention and then an MLP. This model has two. Head 2.4 means layer 2, head 4."],
] as const;

const SCALE = [
  ["Weights", "101,376", "8.0 billion"],
  ["Layers", "2", "32"],
  ["Attention heads in each layer", "4", "32"],
  ["Numbers in each vector", "64", "4,096"],
  ["Pieces of text it knows", "12 characters", "128,256 word pieces"],
  ["Possible inputs", "1,000,000, all tested", "Too many to ever list"],
] as const;

const WEIGHTS = [
  ["Character vectors", "12 x 64", 768],
  ["Position vectors", "11 x 64", 704],
  ["Attention, both layers", "2 x 4 x 64 x 64", 32768],
  ["MLP, both layers", "2 x (64 x 256 + 256 + 256 x 64)", 66048],
  ["Norm gains", "5 x 64", 320],
  ["Output scores", "64 x 12", 768],
] as const;

const SETTINGS = [
  ["Examples", "99,670 sums, picked by a fixed scrambling rule", "About 1 sum in 10. The model never sees the other 900,330, so they show whether it learned to add or only memorized."],
  ["Batch", "512 sums at a time", "Averaging over many sums gives a steadier direction than reacting to one. The batch is split across 8 threads."],
  ["Steps", "5,000", "One step is one batch and one update to every weight. That is 2.56 million sums in total, with repeats."],
  ["Loss", "Cross entropy on the 4 answer digits", "The standard loss for picking one option from a list. The question part is given, so it is not graded."],
  ["Learning rate", "Up to 0.002, then down to 1% of that", "How far each update moves. It rises over 200 steps so early updates are not wild, then shrinks so the model can settle."],
  ["Optimizer", "AdamW, betas 0.9 and 0.99, weight decay 0.01", "The rule that turns gradients into updates. It remembers recent gradients, gives each weight its own step size, and pulls weights gently toward zero."],
  ["Starting point", "Random weights from a fixed seed", "The model begins knowing nothing. A fixed seed means the same random start every time."],
] as const;

const GRADIENTS = [
  {
    title: "1. From wrong answer to correction",
    formal: "Softmax and cross entropy",
    text: "The model's last step gives each character a score, and softmax turns the scores into probabilities that add to 1. The correction for each score is simple: the probability it got, minus the probability it should have had. That target is 1 for the right character and 0 for the rest.",
    math: "dL/dz_i = p_i - y_i",
    symbols: "L is the loss, z is a score, p is the predicted probability, y is the target.",
    example: "The right digit is 5. The model gives 5 a probability of 0.7 and gives 3 a probability of 0.2. The gradients are -0.3 and +0.2. Training moves against the gradient, so the score for 5 goes up and the score for 3 goes down.",
    code: excerpt("engine/model.hpp", "const T top = *std::max_element(l, l + kVocab);", "d[i] = (d[i] / sum"),
  },
  {
    title: "2. Teaching a head where to look",
    formal: "Attention weights",
    text: "Each head splits its attention across the earlier characters, and the shares add to 1. Paying more attention to one means paying less to the others. So each share is judged against the average, not on its own.",
    math: "dL/ds_j = a_j (g_j - sum_k a_k g_k)",
    symbols: "s is the raw score for position j, a is the share of attention it became, g is how much the loss changes if that share grows.",
    example: "Two characters each get half the attention, with g of -2 and 0. The average is -1. The gradients are 0.5 x (-2 + 1) = -0.5 and 0.5 x (0 + 1) = +0.5. Training raises the first score and lowers the second.",
    code: excerpt("engine/model.hpp", "std::array<T, kSeq> da{};", "dk[ki] += d * C.q[qi];") + "\n  }\n}",
  },
  {
    title: "3. Keeping the numbers a steady size",
    formal: "RMS norm",
    text: "Before each step, a vector is divided by its typical size so the numbers never grow or shrink out of control. That makes the gradient harder: changing one number also changes the size that all 64 are divided by. The second half of the formula accounts for that.",
    math: "dL/dx_i = g_i w_i r - x_i r^3 / d * sum_j g_j w_j x_j",
    symbols: "x is the input vector, r is 1 divided by its size, w is a learned multiplier, d is 64, g is the gradient coming back from the next step.",
    example: null,
    code: excerpt("engine/model.hpp", "void rms_norm_back(", "dx[k] += dy[k] * gain[i]") + "\n    }\n  }\n}",
  },
];

const CHECKS = [
  ["Are the gradients right?", "For 550 weights, I also did it the slow way: nudge the weight up and down, and measure the change in loss. The two methods agree to within 3.4 parts in 10 million."],
  ["Did it learn, or memorize?", `It was tested on all ${number(evaluation.held)} sums it never trained on, and got every one right.`],
  ["Do the C++ and browser versions agree?", "Both run 5 sums, each with 3 different head settings. The raw scores must match to within 0.002."],
  ["Are the error maps right?", "For the normal model and each head, about 200 sums are run again in the browser version. Each result must match its pixel on the map."],
  ["Can it be repeated?", "Training it again on the same computer gave exactly the same file, byte for byte."],
] as const;

const SECTIONS = [
  ["start", "Start here"],
  ["terms", "Ten ideas to know"],
  ["setup", "The task"],
  ["architecture", "Architecture"],
  ["backprop", "Backpropagation"],
  ["training", "Training"],
  ["heads", "What each head does"],
  ["rounding", "Rounding"],
  ["inference", "Running it"],
  ["checks", "Checks"],
  ["scale", "Next to a large model"],
] as const;

/** Every section opens with a plain summary that assumes no background. */
function Section({ id, title, lead, children }: { id: string; title: string; lead: string; children: ReactNode }) {
  return (
    <section id={id} className="min-w-0 scroll-mt-6 border-t-[3px] border-ink pb-16 pt-5">
      <h2 className="mb-4 text-[clamp(1.5rem,2.6vw,2rem)] font-semibold leading-tight tracking-[-0.02em]">{title}</h2>
      <p className="mb-6 max-w-[56ch] text-[19px] leading-relaxed text-blue">{lead}</p>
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
        <h1 className="max-w-[20ch] text-[clamp(2.1rem,4.4vw,3.3rem)] font-semibold leading-[1.04] tracking-[-0.03em]">
          How a tiny AI model learned to add, explained from the start
        </h1>
        <p className="mb-12 mt-4 max-w-[60ch] text-[17px] leading-relaxed text-soft">
          You do not need to know any machine learning to read this. It starts with plain ideas, then goes all the way down to the
          math and the C++ code. The blue text at the top of each section is the short version.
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
            <Section
              id="start"
              title="Start here"
              lead="This is a very small version of the kind of AI behind chatbots. It does one thing, which is add two numbers. Because it is small, every part of it can be checked."
            >
              <P>
                Chatbots such as ChatGPT and Claude are built on a type of neural network called a transformer. They have billions of
                internal numbers, and nobody can test every question a person might ask. That makes it hard to say exactly what one
                part does, or how often the whole thing fails.
              </P>
              <P>
                So I built a transformer small enough to check completely. It adds two whole numbers from 0 to 999. There are exactly
                1,000 x 1,000 = 1,000,000 such sums, and a computer can run all of them. When this page says the model is always right,
                it means every sum was tried.
              </P>
              <P>
                A calculator does this faster, and adding is not the goal. Nobody gave this model the rules of addition. It saw examples with
                answers and had to work out the rest, which is how large models learn too. The goal is to see how that happens, and to
                break the model on purpose to find out what each part was for.
              </P>
            </Section>

            <Section
              id="terms"
              title="Ten ideas to know"
              lead="Everything below uses these words. They build on each other, so read them in order."
            >
              <dl className="grid gap-x-12 gap-y-6 md:grid-cols-2">
                {TERMS.map(([term, meaning]) => (
                  <div key={term}><dt className="text-lg font-semibold">{term}</dt><dd className="mt-1 max-w-[58ch] leading-relaxed">{meaning}</dd></div>
                ))}
              </dl>
            </Section>

            <Section
              id="setup"
              title="The task, one character at a time"
              lead="The model reads a sum as text and guesses the next character. It writes the answer backwards, because that is the easier direction."
            >
              <P>
                To the model, 348 + 277 is not two numbers. It is a row of characters, and the only thing it can do is predict the next
                one. It reads 348+277= and predicts a digit. That digit joins the row, and it predicts again, four times in all.
                Chatbots write their replies the same way, one piece at a time.
              </P>
              <P>
                The ones digit comes first, just as you would add on paper. 8 + 7 is 15, so you write 5 and carry 1 into the next
                column. Going in this order, the model has already passed everything the next digit depends on.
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

            <Section
              id="architecture"
              title="Architecture"
              lead="Think of each character as having a notebook. Each part of the model reads the notebook, works something out, and adds a note. Nothing is erased."
            >
              <P>
                The notebook is the vector of 64 numbers, drawn as the thick line below. It starts out saying which character this is
                and where it sits in the row. Attention adds information from earlier characters. The MLP then works on what has been
                gathered. After two rounds, the last step turns the notebook into a score for each of the 12 characters: the ten digits,
                the plus sign and the equals sign.
              </P>
              <P>
                Adding notes instead of overwriting also helps training. Corrections can travel straight back along the thick line to
                the early parts of the model.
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
                Norm is a step that keeps the numbers a steady size. ReLU is the rule the MLP uses to turn negative numbers into zero,
                which lets it learn patterns that a straight line cannot fit. Each position can only look back, never ahead. Otherwise
                the model could read the answer during training instead of working it out.
              </P>
            </Section>

            <Section
              id="backprop"
              title="Backpropagation, written by hand"
              lead="To learn from a mistake, the model has to know which of its 101,376 weights to blame. Backpropagation works that out for all of them in one sweep."
            >
              <P>
                You could find out by nudging each weight and running the model again, but that is over 100,000 runs for one update.
                Backpropagation starts at the loss instead and walks backward through the model. At each step it works out how that
                step&apos;s inputs affected the result, and passes the answer to the step before.
              </P>
              <P>
                Most projects let a library such as PyTorch do this. I wrote it out in C++ because it is the part that makes learning
                work. Most steps are plain multiplication. These three are the harder ones. In the formulas, dL/dx means how much the
                loss changes when x goes up slightly. The code is copied from the repository each time the site is built.
              </P>
              {GRADIENTS.map((g) => (
                <div key={g.title} className="grid min-w-0 gap-3">
                  <H3>{g.title}</H3>
                  <P>{g.text}</P>
                  {g.example && <p className="max-w-[68ch] bg-wash p-4 leading-relaxed"><strong>Example.</strong> {g.example}</p>}
                  <Scroll><p className="w-max border-l-[3px] border-blue py-1 pl-4 font-mono text-[15px]">{g.math}</p></Scroll>
                  <p className="max-w-[68ch] text-[15px] leading-relaxed text-soft">{g.formal}. {g.symbols}</p>
                  <pre tabIndex={0} className="overflow-x-auto bg-ink p-4 font-mono text-[13px] leading-relaxed text-white">{g.code}</pre>
                </div>
              ))}
            </Section>

            <Section
              id="training"
              title="Training"
              lead="The model starts with random weights and gets everything wrong. After 450 rounds of small corrections, it gets every sum in a 4,000 sum check right."
            >
              <table className="w-full text-[15px]">
                <tbody>
                  {SETTINGS.map(([name, value, why]) => (
                    <tr key={name}>
                      <th scope="row" className={`${CELL} w-28 text-left font-semibold sm:w-40`}>{name}</th>
                      <td className="border-b border-rule py-2.5"><span className="font-semibold text-blue">{value}</span><br />{why}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <P>
                Training twice gives exactly the same model. That takes some care, because computers round decimals, and adding them in a
                different order gives a slightly different total. Each thread keeps its own subtotal, and the subtotals are always added
                in the same order.
              </P>
            </Section>

            <Section
              id="heads"
              title="What each head does"
              lead="There are two ways to ask what a part is for. Watch what it looks at, or remove it and see what breaks. They can give different answers."
            >
              <P>
                Nobody assigned jobs to the 8 heads. Training did. To remove a head, its output is replaced with its average output, so
                it stops reacting to the sum in front of it while the rest of the model carries on.
              </P>
              <H3>Where it looks</H3>
              <P>
                Each number is a percent of that head&apos;s attention. Same is the two digits in the column being written. Right is the
                column to its right, where a carry would come from. So in row 1.1, 98 under Ones means that head spends 98% of its
                attention on the two ones digits. Averaged over {number(SAMPLE)} sums.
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
                looks like checking for a carry. Yet without it only {wrongShare(5, 2)}% of hundreds digits are wrong.
              </P>
              <P>
                This matters beyond addition. Pictures of attention are often used to explain what a model is doing. Here they would
                have pointed to a head the model can mostly do without. Removing a part is the stronger test.
              </P>
            </Section>

            <Section
              id="rounding"
              title="Rounding, and how a test can miss it"
              lead="Storing each weight with less detail makes a model smaller and cheaper to run. Go too far and it starts to fail, sometimes so rarely that a normal test says it is fine."
            >
              <P>
                A bit is a single 0 or 1, and each weight normally takes 32 of them. With 5 bits there are only 31 values to choose from, so every weight is
                moved to the nearest one. This is called quantization, and it is common practice for large models because it lets them
                run on smaller hardware.
              </P>
              <P>
                In detail, each row of a weight table gets its own scale, set by its largest value, and each weight is stored as a whole
                number from -15 to 15. The few weights that are not in tables, the norm multipliers and the MLP offsets, keep all 32
                bits. The sizes on the home page count all of this.
              </P>
              <P>
                At 5 bits the model fails {number(TOTAL - fiveBit.right)} of the 1,000,000 sums. The failures are not spread evenly.{" "}
                {number(TOTAL - fiveBit.digits[2])} are in the hundreds digit and the other {number(TOTAL - fiveBit.digits[1])} are in the
                tens, and {number(fiveBit.carryTotal[2] - fiveBit.carryRight[2])} are sums with exactly two carries.
              </P>
              <H3>How big a random test has to be</H3>
              <P>
                Suppose you shrink a model, ask it 1,000 random questions, and it gets them all right. Is it safe to use? Each bar is the
                chance that the 5 bit model gets a perfect score on a random test of that many questions.
              </P>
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
                At 1,000 questions, the broken model usually looks perfect. It takes about {number(neededFor95)} to have a 95% chance of
                seeing even one failure. When failures gather in one kind of question, it is better to find that kind and test it on
                purpose. Here that would be sums with two carries.
              </P>
            </Section>

            <Section
              id="inference"
              title="Running it in the browser"
              lead="The sums on the home page are not recorded. Your own device runs the model, and it saves its work so it never reads the same character twice."
            >
              <P>
                The whole model is one 411 KB file, about the size of a photo. I wrote the code that runs it a second time in TypeScript,
                the language web pages use, so nothing is sent to a server.
              </P>
              <P>
                When a head looks back, it compares what it wants, called a query, with a label on each earlier character, called a key.
                Where they match, it reads that character&apos;s content, called a value. Keys and values never change once a character
                has been read, so the code stores them and uses them again. This is called a key and value cache.
              </P>
              <P>
                With the cache, writing four digits takes 11 passes through the model, one for each character. Without it, each new digit
                would mean reading everything again, and 8 + 9 + 10 + 11 is 38 passes. Large language models use the same cache. It
                grows with the length of the conversation, which is one reason long chats need more memory.
              </P>
              <pre tabIndex={0} className="overflow-x-auto bg-ink p-4 font-mono text-[13px] leading-relaxed text-white">
                {excerpt("lib/engine.ts", "const n1 = norm(x, layer.norm1);", "values.push(")}
              </pre>
            </Section>

            <Section
              id="checks"
              title="How I know it works"
              lead="A mistake in this kind of code often does not crash. The model just learns a little worse. So each part is checked against something independent."
            >
              <dl className="grid gap-x-12 gap-y-6 md:grid-cols-2">
                {CHECKS.map(([q, a]) => (
                  <div key={q}><dt className="font-semibold">{q}</dt><dd className="mt-1 max-w-[58ch] leading-relaxed">{a}</dd></div>
                ))}
              </dl>
            </Section>

            <Section
              id="scale"
              title="Next to a large model"
              lead="The parts are the same kind. The size is not, and that limits what this project can prove."
            >
              <Scroll>
                <table className="w-full text-[15px]">
                  <thead><tr className="text-left"><td className={CELL} /><th scope="col" className={`${CELL} font-semibold`}>This model</th><th scope="col" className="border-b border-rule py-2.5 font-semibold">Llama 3.1 8B</th></tr></thead>
                  <tbody>
                    {SCALE.map(([name, here, there]) => (
                      <tr key={name}><th scope="row" className={`${CELL} text-left font-normal text-soft`}>{name}</th><td className={CELL}>{here}</td><td className="border-b border-rule py-2.5">{there}</td></tr>
                    ))}
                  </tbody>
                </table>
              </Scroll>
              <P>
                Llama 3.1 8B is a small language model that Meta released for anyone to download. It also learns by predicting the next
                piece of text, and it also uses attention, MLPs, norms and a key and value cache.
              </P>
              <P>
                What carries over is the method: remove parts to see what they do, and work out how many questions a test needs before
                trusting it. The specific findings do not carry over. That head 2.4 matters most here says nothing about another model,
                or even about this one trained from a different random start.
              </P>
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
