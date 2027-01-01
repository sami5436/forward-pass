@AGENTS.md

# Forward Pass

A transformer trained from scratch in C++20 to add, and a Next.js site that opens it up. `README.md` has the file map.

- `pnpm dev` serves http://localhost:3100. `pnpm check` runs types, lint, tests and the build.
- `make gradcheck` after any change to `engine/model.hpp`.
- `make train analyze assets` rebuilds `data/` and `public/`. It takes about 7 minutes. Rerun all three together, because the maps, `eval.json`, `fixtures.json` and `model.bin` must come from the same weights.
- The parameter order in `Layout` (C++) and `parseModel` (TypeScript) must match.
- Numbers on the page come from `data/`. The exceptions, typed by hand, are the parameter count, 1,000,000 right, the gradient check result the text in `app/layout.tsx`, and the weight table, training settings and checks in `app/details/page.tsx`.
- `/details` is written for a reader with no machine learning background. Define a term before using it, and open each section with a plain summary.
- `app/details/page.tsx` quotes the source through `lib/excerpt.ts`. The build fails if a quoted line changes.
