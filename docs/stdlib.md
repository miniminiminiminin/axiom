# AX Standard Library Reference (`stdlib/`)

All 23 modules in `stdlib/` are self-contained (every `use` dependency resolves within `stdlib/`) and use **millimetres (mm), right-handed, +Y up**.

Import any module at the top of a `.ax` file:

```ax
use solids, noise
```

If two imported modules declare the same function or dial name, qualify with `module.symbol` (for example `solids.ball` or `stone.size`).

---

## 1. Core Math, Noise & Solvers

### `noise` *(uses: none)*
Deterministic 3D gradient noise and Voronoi cellular distance (recognized as first-class `Op::Noise` / `Op::Cells` across CPU, AVX2 JIT, WGSL, HLSL, GLSL, CUDA, and AOT Rust).
- `chance(k, use float) float` · `between(k, use, lo, hi float) float` · `chance3(p vec3) float`
- `ease(t vec3) vec3` · `leaning(c, d vec3) float`
- `noise(p vec3) float` — smooth 3D gradient noise
- `fbm(p vec3) float` — multi-octave fractal Brownian motion
- `ridged(p vec3) float` — sharp ridged multifractal
- `cells(p vec3) vec3` — returns `(d_nearest, d_second, cell_hash)`

### `ways` *(uses: none)*
Angles, axis rotations, cubic Bezier paths, swept tube frames, and phyllotaxis/grid seeding.
- `radians(degrees float) float` · `degrees(radians float) float`
- `spinX(p vec3, a float) vec3` · `spinY(p vec3, a float) vec3` · `spinZ(p vec3, a float) vec3`
- `bow(a, b, c, d vec3, t float) vec3` — cubic Bezier point
- `heading(a, b, c, d vec3, t float) vec3` — cubic Bezier tangent direction
- `pipe(at, way, up vec3, r, u float) vec3` — circular cross-section around a path
- `seeded(k, n, r float) vec3` · `ranked(k, wide, count, pitch float) vec3`

### `bends` *(uses: `ways`)*
Symmetry folds, finite tiling, polar repetition, twisting, arching, and tapering domain warps.
- `twin(p vec3) vec3` · `fourfold(p vec3) vec3` · `petalled(p vec3, n float) vec3`
- `rows(p, pitch, n vec3) vec3` · `which(p, pitch, n vec3) vec3`
- `wrung(p vec3, turn float) vec3` · `wringing(turn, wide float) float`
- `arched(p vec3, r float) vec3` · `tapered(p vec3, slim, tall float) vec3` · `eased(d, stretch float) float`

### `quaternion` *(uses: none)*
Unit quaternion algebra and spherical interpolation (`quat` buffers/kernels).
- `qidentity() quat` · `qconj(q quat) quat` · `qunit(q quat) quat`
- `qaxis(axis vec3, radians float) quat` · `qmul(a, b quat) quat`
- `qrotate(q quat, v vec3) vec3` · `qslerp(from, to quat, t float) quat`

### `sparse` *(uses: none)*
Data-parallel kernels for COO sparse matrix-vector multiplication and weighted Jacobi iteration (see `examples/spring_solve.ax`).
- `kernel spmv(i uint, entries Buffer<vec3>, x Buffer<float>, terms Buffer<float>, rows Buffer<float>)`
- `kernel spmv3(i uint, entries Buffer<vec3>, x Buffer<vec3>, terms Buffer<vec3>, rows Buffer<float>)`
- `kernel spdiag(i uint, entries Buffer<vec3>, diagonal Buffer<float>)`
- `kernel spjacobi(...)` · `kernel spjacobi3(...)`

### `spring` *(uses: none)*
Damped harmonic oscillator analytical solutions and semi-implicit symplectic step.
- **Dials**: `pull`, `loss`, `rest`, `from`, `mass`, `stiff`
- `swinging(t, pulled, lost float) float` · `swings(t float) float` · `hung(t float) float` · `spring_step(s vec2, push, dt float) vec2`

---

## 2. Solids, Shapes, Joints & Relief

### `solids` *(uses: none)*
Exact signed-distance primitives (`< 0` inside, mm), smooth booleans, shells, and infinite repetition.
- **Primitives**: `ball(p vec3, r float) float`, `block(p, half vec3, edge float) float`, `rod(p vec3, r, high, edge float) float`, `ring(p vec3, wide, r float) float`, `limb(p, a, b vec3, ra, rb float) float`
- **Booleans & ops**: `melted(a, b, melt float) float` (smooth union), `without(a, b, melt float) float` (smooth subtraction), `both(a, b, melt float) float` (smooth intersection), `shell(d, wall float) float`
- **Repetition**: `again(p, pitch vec3) vec3`, `around(p vec3, n float) vec3`

### `shapes` *(uses: `solids`)*
Higher-level SDF shapes and edge treatments (bevels, fillets, chamfers, cutouts, engraving).
- **Primitives**: `egg(p, half vec3) float`, `cone(p vec3, ra, rb, tall float) float`, `tube(p vec3, r, wall, tall float) float`, `hexbar(p vec3, across, tall float) float`, `under(p, at, way vec3) float`, `gyroid(p vec3, pitch, wall float) float`, `pointed(p vec3, half, out, spring float) float`, `coil(p vec3, wide, r, rise float) float`
- **Edge joins & relief**: `thicker`, `bevelled`, `filleted`, `chamfered`, `cutout`, `engraved`, `raised`

### `joints` *(uses: none)*
2D/3D pivot rotations, analytic 2-bone IK, reach clamping, and gait phase curves.
- `rot(v vec2, a float) vec2` · `way(v vec2) float`
- `turnx(p, at vec3, a float) vec3` · `turny(p, at vec3, a float) vec3` · `turnz(p, at vec3, a float) vec3`
- `opens(from, to vec2, one, two float) float` · `joint(from, to vec2, one, two, side float) vec2` · `within(from, to vec2, most float) vec2`
- `strides(s, duty float) float` · `stood(s, duty float) float` · `swung(s, duty float) float`

### `relief` *(uses: none)*
Procedural surface relief profiles along strokes or tangent discs.
- **Dials**: `depth`, `size`, `span`, `turn`, `seed`
- `ends(u float) float` · `bell(r float) float` · `vein(p, n vec3, b vec4) float` · `wrinkle(p, n vec3, b vec4) float` · `pores(p, n vec3, b vec4) float` · `textile(p, n vec3, b vec4) float`

### `wave` *(uses: none)*
Multi-scale directional wave, swirl, and surface orientation signals.
- `slope(c, f, o vec3, own float) float` · `wave(p vec3, own float) float` · `swirl(p vec3, own float) float` · `facing(p, n vec3) vec2` · `rest(a, b float) float`

---

## 3. Geology, Stone & Fracture

### `stone` *(uses: `noise`)*
Multi-scale impact cleavage and tilted sedimentary bedding planes (used by `examples/crag.ax`).
- **Dials**: `size`, `quiet`
- `blows(p vec3) float` · `hewn(p vec3) float` · `bed(p vec3, thick, dip float) vec2` · `beds(p vec3) vec2`

### `fracture` *(uses: none)*
Brittle edge chipping, ridges, splinters, break lips, and scar geometry.
- `support(pair vec2, plane float) vec2` · `ridgeplane(t float) float` · `chipedge(pair vec2, depth float) float`
- `splinter(q vec3) float` · `breaklip(s, runout, depth float) float` · `battered(pair vec2, q vec3, span, depth float) float`
- `scar(local vec3, span vec2, depth float) float` · `crags(q vec3) float`

### `petrology` *(uses: `noise`)*
Crystalline mineral phases, strata offsets, veins/lodes, mica glint, and weathering patina.
- **Dials**: `seed`, `grit`, `grain`, `rimwidth`, `feldspar`, `mica`, ...
- `shardfield(q vec3) vec2` · `shard(q vec3) float` · `gritspace(p vec3) vec3` · `plates(p vec3) float` · `folio(p vec3) float` · `lensfield(p vec3, h float) float` · `band(p vec3, h float) float` · `lode(p vec3) float` · `patina(...) float` · `crystal(p vec3, fine float) vec2`

### `geology` *(uses: `noise`, `stone`, `petrology`, `fracture`)*
Composite geological surface fields combining strata chipping, weathering patina, and flow ripples.
- **Dials**: `chip_mm`, `joint_mm`, `dust`, `dampness`, `abrasion`
- `stratified_chip(...) vec4` · `weather_patina(...) vec4` · `flow_ripple(...) vec4`

---

## 4. Botany, Patterns & Cellular Automata

### `leaf` *(uses: `ways`)*
Botanical leaf silhouettes, lobing, venation phase, midrib folding, cupping, and ruffled margins.
- **Dials**: `long`, `wide`, `outline`, `fold`, `droop`, `ruffle`, ...
- `phase(...) float` · `between_veins(ph float) float` · `outlined(...) float` · `lobe_back(...) float` · `lobe_wide(...) float` · `crease(...) float` · `section(...) vec2` · `laid_on(...) vec3` · `ruffled(...) float`

### `flora` *(uses: `ways`, `leaf`, `noise`)*
Golden-angle phyllotaxis, tapered stems, gravity-loaded shoots, herbaceous blades, and fissured bark.
- **Dials**: `fissure_mm`, `girth_mm`, `moss_hold`
- `phyllotaxis(k, seed, jitter float) float` · `taper_stem(t, r_base, r_tip, flare float) float` · `shoot_curve(...) vec3` · `fork_dir(...) vec3` · `herb_blade(...) vec3` · `bark_surface(...) vec4`

### `plate` *(uses: none)*
Multi-band spectral reflectance and transmittance plate optics (`PROSPECT`-style leaf/layered-plate absorption).
- `thinned(k float) float` · `crossed(swallowed, plates float, face vec4) vec4` · `band0..band4` · `colour`, `raw_above`, `raw_below`, `raw_through`, `fair`, `plate_above`, `plate_below`

### `patterns` *(uses: `noise`)*
Domain-warped procedural scalar patterns: lumps, creases, plates, pits, patches, ribs, weaves, and stalks.
- `swung`, `drawn`, `bent`, `strewn`, `forked`, `lumps`, `creases`, `plates`, `pits`, `patches`, `ribs`, `woven`, `stalk`, `cut`

### `automata` *(uses: none)*
Programmable cellular automaton and reaction-diffusion PDE step rules (Swift-Hohenberg, Gray-Scott, Turing patterns).
- **Dials**: `dt`, `quad`, `drive`, `cool`, `diff`, `bias`, `sharp`, `feed`, `kill`, `ratio`
- `sh_step`, `sh_lines`, `sh_spots`, `sh_net`, `dermal_furrows`, `pore_inhibit`, `capillary_plexus`, `weather_relax`, `gray_scott`, `lichen_colony`

---

## 5. Optimization, Symbolic Search & Autodiff Helpers

### `fit` *(uses: none)*
Robust loss functions (`square`, `huber`, `cauchy`), Levenberg-Marquardt damping acceptance (`accept`), stopping criteria (`stop`), and `adam` update step.

### `search` *(uses: none)*
Model-selection scoring (`worth`), experiment-design informativeness (`asking`), and distance weighting (`off`).

### `derivatives` *(uses: none)*
Compact `derive grad` example demonstrating `surface(p vec3)`, `distanceGradient(p vec3)`, and unit `normal(p vec3)`.
