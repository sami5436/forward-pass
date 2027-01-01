# Forward Pass

**Live: https://forward-pass-swart.vercel.app**

A transformer with 101,376 parameters, trained from scratch in C++20 to add two three-digit numbers, and a site that lets you take it apart.

It gets all 1,000,000 sums from 0 + 0 to 999 + 999 right. It trained on 99,670 of them and never saw the other 900,330. Because the inputs can all be listed, every claim on the site comes from a full test, not a sample.

## What the site shows

- **Switch off a head.** Pick one of the 8 attention heads and see every sum that breaks, as a 1000 by 1000 map. Click the map to run that sum in the browser.
- **Look inside.** See where each head looks for each digit, and what the network would answer after each stage.
- **Round the weights.** At 6 bits the model is still perfect. At 5 bits it fails 296 sums in a million, which a random 1,000 question test misses 74% of the time.

The [details page](https://forward-pass-swart.vercel.app/details) covers the architecture, the backpropagation math, what each head does and how everything is tested.

## How it is built

| Part | File |
| --- | --- |
| Model, forward and hand-written backward pass | `engine/model.hpp` |
| Gradients compared to finite differences | `engine/gradcheck.cpp` |
| Training with AdamW | `engine/train.cpp` |
| Full test, head ablations and weight rounding | `engine/analyze.cpp` |
| Browser engine with a key and value cache | `lib/engine.ts` |
| Browser engine compared to the C++ logits and maps | `tests/engine.test.ts` |

The model is a decoder with 2 layers, 4 heads, width 64, RMS norm and ReLU. It writes the answer ones digit first. A head that is off is replaced by its mean output over the training sums.

## Run it

```sh
pnpm install
pnpm dev      # http://localhost:3100
pnpm check    # types, lint, tests, production build
```

The trained weights and results are committed. To make them again you need a C++20 compiler:

```sh
make gradcheck train analyze assets
```

The seed is fixed. Two runs on the same machine gave byte-identical weights. Another CPU or compiler may round differently.

## Limits

- The roles of the heads belong to this one training run.
- Rounding is simulated on the weight matrices. The arithmetic still runs in 32-bit floats.
