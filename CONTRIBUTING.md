# Contributing

1. `pnpm install`, then `pnpm typecheck && pnpm test` must pass.
2. **Math first.** New behaviour goes into a pure, tested module (`packages/inference-core` or a machine's `model.ts`) before any drawing uses it.
3. **No decorative controls.** Every control changes the simulation; every number has a formula in `docs/`.
4. **Label origin.** Calculated numbers say so. Nothing is presented as a measurement.

## Drawing machines with Anatomy

Machines are drawn with the [Anatomy](https://github.com/wheresryan22/anatomy) skill. It is not committed (≈40 MB); install it per project:

```sh
git clone --depth 1 https://github.com/wheresryan22/anatomy.git .claude/skills/anatomy
```

Its checks run against the dev server, e.g.:

```sh
node .claude/skills/anatomy/scripts/capture.mjs http://localhost:5173/ --out shots/fig.png
node .claude/skills/anatomy/scripts/lines.mjs  http://localhost:5173/   # every line must end on something
```
