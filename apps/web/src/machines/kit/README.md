# Vendored: Anatomy kit

`iso-kit.ts`, `iso.css` and `react/` are copied unmodified from
[wheresryan22/anatomy](https://github.com/wheresryan22/anatomy) (commit `1482e84`, MIT, see `LICENSE`).

They are the drawing layer only: camera, solids, lines and the React `Plate`/`Solid` components.
No simulation logic lives here. Keep them unmodified so they can be updated from upstream;
the web app's `tsconfig.json` relaxes `noUncheckedIndexedAccess` and `exactOptionalPropertyTypes`
for this reason (the core packages keep both).
