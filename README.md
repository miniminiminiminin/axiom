<div align="center">

# Axiom (`.ax`)

**A formula language, symbolic autodiff compiler, and standalone 3D mesh generator in pure Rust.**

Write geometry and fields once in plain text — evaluate on CPU (portable tape + x86-64 AVX2 JIT), differentiate symbolically at compile time, extract watertight `.glb`/`.obj` meshes, and emit standalone CUDA, WGSL, HLSL, GLSL, or Rust code.

[![CI](https://github.com/miniminiminiminin/axiom/actions/workflows/ci.yml/badge.svg)](https://github.com/miniminiminiminin/axiom/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/miniminiminiminin/axiom?label=release)](https://github.com/miniminiminiminin/axiom/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero Deps](https://img.shields.io/badge/ax--lang-0%20external%20deps-brightgreen.svg)](crates/ax-lang)
[![Targets](https://img.shields.io/badge/targets-CPU%20%7C%20AVX2%20%7C%20CUDA%20%7C%20WGSL%20%7C%20HLSL%20%7C%20GLSL%20%7C%20Rust-orange.svg)](#targets--codegen)

[Reproducible Outputs](#reproducible-outputs-10-seconds-from-this-repo) · [Quick Start](#quick-start) · [Language Tour](#language-tour) · [Determinism & Verification](#determinism-fallbacks--verification) · [Benchmarks](#benchmarks) · [Comparison](#how-axiom-compares) · [Full-Engine Showcase](#full-engine-showcase-external-path-tracer) · [Docs](#documentation)

</div>

---

## Reproducible Outputs (10 Seconds from This Repo)

Every mesh below is generated **directly by the `ax` CLI in this repository** from a single bundled `.ax` file (rendered as split wireframe / studio clay in Blender to show the exact exported triangulation):

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/mesh_impeller.jpg" alt="Shrouded centrifugal impeller GLB exported from examples/impeller.ax" width="100%" />
      <br />
      <sub><b>Shrouded Centrifugal Impeller</b> (<a href="examples/impeller.ax"><code>examples/impeller.ax</code></a>, 78 lines)<br />
      <code>ax mesh examples/impeller.ax --fine 1.0 --out impeller.glb</code><br />
      108,440 tris · 61,482 crease-welded verts · <b>closed</b> · 1.42 s</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/mesh_crag.jpg" alt="Stratified fractured limestone crag GLB exported from examples/crag.ax" width="100%" />
      <br />
      <sub><b>Fractured Limestone Crag</b> (<a href="examples/crag.ax"><code>examples/crag.ax</code></a>, 28 lines)<br />
      <code>ax mesh examples/crag.ax --fine 3 --out crag.glb</code><br />
      109,758 tris · 69,018 crease-split verts · <b>closed</b> · 1.90 s</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/mesh_resonance.jpg" alt="Hessian-fluted bowl GLB exported from examples/resonance.ax" width="100%" />
      <br />
      <sub><b>Hessian-Fluted Bowl</b> (<a href="examples/resonance.ax"><code>examples/resonance.ax</code></a>, 62 lines)<br />
      <code>ax mesh examples/resonance.ax --mesh bowl --out resonance.glb</code><br />
      107,520 tris · 54,353 verts · open parametric sheet · 15 ms</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/mesh_fern.jpg" alt="Pinnate sword fern GLB exported from examples/fern.ax" width="100%" />
      <br />
      <sub><b>Pinnate Sword Fern</b> (<a href="examples/fern.ax"><code>examples/fern.ax</code></a>, 4.5 KB)<br />
      <code>ax mesh examples/fern.ax --out fern.glb</code><br />
      36,640 tris · 23,787 crease-welded verts · <b>closed</b> · 19 ms</sub>
    </td>
  </tr>
</table>

---

## Why AX?

- **Zero-dependency compiler core** — [`ax-lang`](crates/ax-lang) builds with Rust `std` only (`0` third-party crates). The entire workspace adds only `glam` and `rayon` (7 crates total in `Cargo.lock`).
- **One formula, six targets** — evaluate on CPU (portable 16-lane tape + x86-64 AVX2 JIT), or compile standalone **CUDA C++**, **WGSL**, **HLSL**, **GLSL**, and **AOT Rust**.
- **Compile-time symbolic autodiff** — declare `derive f = grad(...)`, `hessian(...)`, or partial derivatives directly in `.ax` and feed analytic curvature straight into geometry (see [`examples/resonance.ax`](examples/resonance.ax)).
- **Hybrid SDF + parametric geometry** — combine interval-pruned signed-distance extraction with sharp-edge QEF (`solid`), parametric surfaces (`sheet`), warps, booleans, scattering (`spread`), and instancing (`places`) into crease-welded glTF 2.0 (`.glb`) and Wavefront `.obj`.
- **Single ~3.8 MiB portable executable** — zero Python, zero LLVM, zero external runtime dependencies.
- **Self-contained bundling** — `ax pack` traces transitive `use` imports into one standalone `.ax` file.

---

## Quick Start

### Install or build

Download a prebuilt standalone binary (includes `ax`, `stdlib/`, `examples/`, `docs/`, `SHA256SUMS.txt`, and SLSA build provenance) from **[GitHub Releases](https://github.com/miniminiminiminin/axiom/releases)**:

| Platform | Architecture | Archive |
|---|---|---|
| **Windows** | x86-64 | `ax-v0.1.0-x86_64-pc-windows-msvc.zip` |
| **Windows** | ARM64 (Windows 11 on ARM) | `ax-v0.1.0-aarch64-pc-windows-msvc.zip` |
| **Linux** | x86-64 (glibc) | `ax-v0.1.0-x86_64-unknown-linux-gnu.tar.gz` |
| **Linux** | x86-64 (static musl — Alpine / Docker / any distro) | `ax-v0.1.0-x86_64-unknown-linux-musl.tar.gz` |
| **Linux** | ARM64 (glibc — Graviton / Raspberry Pi) | `ax-v0.1.0-aarch64-unknown-linux-gnu.tar.gz` |
| **Linux** | ARM64 (static musl — ARM containers) | `ax-v0.1.0-aarch64-unknown-linux-musl.tar.gz` |
| **macOS** | Apple Silicon (M1–M4, ARM64) | `ax-v0.1.0-aarch64-apple-darwin.tar.gz` |
| **macOS** | Intel (x86-64) | `ax-v0.1.0-x86_64-apple-darwin.tar.gz` |

Or build from source with Rust 2021+:

```bash
git clone https://github.com/miniminiminiminin/axiom.git
cd axiom
cargo build --release -p ax-cli
```

### Generate meshes, run simulations, and pack modules

```bash
# 1. Type-check all 23 stdlib modules and 6 bundled examples
./target/release/ax check stdlib examples

# 2. Export 3D meshes (.glb or .obj, metres, Y-up) — override any `dial` on the CLI
./target/release/ax mesh examples/fern.ax --out fern.glb
./target/release/ax mesh examples/impeller.ax blades=11 --fine 1.0 --out impeller.glb
./target/release/ax mesh examples/crag.ax struck=28 seed=7 --fine 3 --out crag.glb
./target/release/ax mesh examples/resonance.ax --mesh bowl --out resonance.glb

# 3. Evaluate symbolic derivatives and multi-tick buffer kernels
./target/release/ax run examples/resonance.ax --func fluting --args 0,0
./target/release/ax run examples/spring_solve.ax --ticks 20 --buffer positions

# 4. Bundle a module + transitive `use` dependencies into one standalone `.ax` file
./target/release/ax pack examples/crag.ax --out crag.standalone.ax
```

### Targets & Codegen

```bash
./target/release/ax compile examples/crag.ax      --target cuda --func body        --out crag.cuh
./target/release/ax compile stdlib/noise.ax       --target wgsl                    --out noise.wgsl
./target/release/ax compile examples/crag.ax      --target hlsl --func body --live --out crag.hlsl
./target/release/ax compile examples/fern.ax      --target glsl --func stemPoint   --out stem.glsl
./target/release/ax compile examples/resonance.ax --target rust --func fluting     --out fluting.rs
```

---

## Language Tour

### 1. Watertight SDF Geometry in 28 Lines ([`examples/crag.ax`](examples/crag.ax))

```go
module crag
use stone, solids

dial wide   = 220 in 40..1200 // mm
dial high   = 260 in 40..1500 // mm
dial soft   = 13  in 0..80
dial struck = 17  in 0..80
dial seed   = 1

func body(p vec3) float {
    q    := p + vec3(seed*131.7, seed*17.3, seed*71.9)
    lean := vec3(p.x - 0.16*p.y, p.y, p.z + 0.07*p.y)
    slim := 1 - 0.30*p.y/high
    d    := block(lean - vec3(0, high*0.44, 0), vec3(wide*0.46*slim, high*0.46, wide*0.36*slim), 6)

    hard := bed(q, 27, 0.10)
    d = d + soft*(1 - hard.x) + struck*hewn(q)
    return max(d*0.75, -p.y)
}

mesh result = solid(body, -wide*0.8, -2, -wide*0.6, wide*0.8, high*1.05, wide*0.6)
```

### 2. Compile-Time Symbolic Autodiff ([`examples/resonance.ax`](examples/resonance.ax))

```go
struct Mode { frequency, speed, weight float }

func wave(phase, rise float) float {
    modes := [2]Mode{Mode(1, 1, 1), Mode(2, 1.6, .105)}
    var value float
    for k in 0..2 {
        tone := modes[k]
        value += tone.weight * cos(tone.frequency * phase - tone.speed * rise)
    }
    return value
}

// Differentiated symbolically at compile time — zero finite-difference noise
derive coupling = hessian(wave, phase, rise)
```

---

## Determinism, Fallbacks & Verification

### What "deterministic" means across backends

| Layer | Guarantee | Notes |
|---|---|---|
| **Language semantics** | Pure functional reproducibility | No hidden global RNG state; `hash`, `dice`, `noise`, and `cells` are explicit pure functions of coordinates and `dial` seeds (`same inputs + same backend = identical output`). |
| **CPU interpreter ↔ x86-64 AVX2 JIT** | **Bit-exact parity** | Verified across all 33 primitive ops and 24 IEEE-754 edge floats (`±0.0`, subnormals, `±∞`, `NaN`, large integers) via automated differential testing (`field::tape::tests::the_fast_way_gives_the_bits_of_the_plain_one_at_the_edges_of_numbers`). |
| **ARM64 / Apple Silicon / non-AVX2 CPUs** | **Portable tape fallback** | Runtime feature detection (`is_x86_feature_detected!("avx2")`) selects the x86-64 AVX2 JIT when present and falls back automatically to the 16-lane portable Rust tape interpreter (bit-identical; tested natively on `ubuntu-24.04-arm` in CI and smoke-tested on `windows-11-arm` in Release; typically ~2–4× slower than AVX2 JIT on dense scalar fields). |
| **GPU codegen (`CUDA`, `WGSL`, `HLSL`, `GLSL`) & AOT Rust** | **Same-driver reproducibility** | Transcendental functions (`sin`, `cos`, `pow`, `atan2`) and FMA contraction may differ by a few ULPs across GPU drivers and shader compilers, as expected for cross-vendor IEEE-754 shaders. |

### Mesh topology vs. exported vertex counts

- **Topological welding & watertightness (`closed`)**: Both `ax-space` (`solid`) and `ax-geom` (`build_welded`) weld coincident spatial positions and verify directed half-edge pairing (`closed` means zero unpaired boundary edges, with every closed shell oriented outward).
- **Crease-split normals on `.glb`/`.obj` export**: Smooth vertices remain shared in the indexed vertex buffer; vertices are duplicated **only** across sharp dihedral creases (`> 50°` default, configurable via `--crease`). Consequently, indexed vertex counts sit above the smooth-manifold lower bound ($V \approx F/2$) wherever sharp edges exist (e.g. fractured crag beds or impeller blade rims) and well below unwelded triangle soup ($3F$).

### Automated verification suite

Every push runs **244 automated tests** across `ubuntu-latest`, `ubuntu-24.04-arm`, `windows-latest`, and `macos-15-intel`, alongside Gitleaks, `cargo-audit`, `cargo-deny`, clippy, and compiled-binary path-leak checks:

- **Differential JIT tests** (`ax-lang`, 210 tests): bit-exact interpreter vs. AVX2 JIT equivalence at IEEE-754 edges, constant folding & CSE preservation, guarded lazy evaluation, and shader syntax checks.
- **Interval & region soundness** (`ax-lang` + `ax-space`): verifies that interval/affine bounds conservatively enclose evaluated values (`whatever_it_comes_to_in_a_box_was_told_before`) and pruned regions match full evaluation bit-for-bit.
- **Autodiff accuracy** (`ax-lang`): verifies symbolic first/second derivatives against numerical slopes (`its_slope_is_the_derivative_the_language_gives`).
- **Watertight & accuracy mesh proofs** (`ax-space`, 31 tests + `ax-geom`, 2 tests): verifies manifold sewing (`w.sewn()`), sharp-edge QEF placement, sub-cell thin-feature reporting, closed `crag.ax` mean surface error `< 0.25 mm`, and indexed crease-welded `fern.glb` export (`23,787` verts for `36,640` tris).

---

## Benchmarks

**Test environment**: AMD Ryzen 5 7500F (6 cores / 12 logical threads), Windows 11 x86-64, Rust `1.92.0`, `--profile release` / `--profile ship` (LTO + stripped), Rayon default threads.

| Command | Source | Exported Mesh / Result | Size | Wall Time |
|---|---|---|---:|---:|
| `ax check stdlib examples` | 29 `.ax` files | Full parse + type + IR + bounds check | — | **127 ms** |
| `ax mesh examples/fern.ax` | 4.5 KB | 36,640 tris · 23,787 verts (`closed`) | 1.01 MB | **19 ms** |
| `ax mesh examples/gear.ax` | 1.4 KB | 32,256 tris · 18,552 verts (`closed`) | 833 KB | **18 ms** |
| `ax mesh examples/resonance.ax --mesh bowl` | 2.1 KB | 107,520 tris · 54,353 verts (`open` sheet) | 3.03 MB | **30 ms** |
| `ax mesh examples/impeller.ax --fine 1.0` | 3.3 KB | 108,440 tris · 61,482 verts (`closed`) | 2.78 MB | **1.43 s** |
| `ax mesh examples/crag.ax --fine 3` | 1.1 KB | 109,758 tris · 69,018 verts (`closed`) | 2.97 MB | **1.91 s** |
| `ax run examples/spring_solve.ax --ticks 20` | 1.3 KB | 20 multi-tick state solver steps | — | **3.5 ms** |
| `ax pack examples/crag.ax` | 4 modules | Single-file bundled `.ax` | 7.8 KB | **11 ms** |
| Stripped `ax` binary (`--profile ship`) | — | Self-contained executable (`0` deps in `ax-lang`) | **3.80 MiB** | — |

---

## How Axiom Compares

| Project | Core Model | Differentiable? | GPU / Shader Codegen | Primary Strengths & Trade-offs |
|---|---|---|---|---|
| **Axiom (`.ax`)** | Standalone DSL + SDF (`solid`) + parametric (`sheet`) + multi-tick kernels | Built-in symbolic (`grad`, `hessian`) | CUDA, WGSL, HLSL, GLSL, AOT Rust | Zero-dep Rust core, 3.8 MiB CLI, combines SDF + sheets + shader export; younger ecosystem, no bundled GUI/renderer yet. |
| **[fidget](https://github.com/mkeeter/fidget)** | Rust expression-graph library + JIT/VM | Reverse-mode / gradient tapes | WebAssembly / CPU JIT (x86-64 & ARM64) | Mature Rust SDF library with native ARM64 JIT and active WebAssembly tooling; Rust library-first rather than a standalone multi-shader DSL. |
| **[libfive](https://github.com/libfive/libfive)** | C++ F-rep kernel + Scheme/Python bindings | Interval + gradient | CPU | Battle-tested sharp-feature SDF mesher with Studio GUI; C++ dependency footprint and Scheme/C++ host bindings. |
| **[OpenSCAD](https://openscad.org/)** | CSG mesh language + GUI | No | No | Huge community library and interactive CAD workflow; mesh-boolean CSG rather than analytic fields, autodiff, or GPU codegen. |
| **[Manifold](https://github.com/elalish/manifold)** | Exact topological mesh-boolean library | No | CPU | Ultra-fast guaranteed-manifold mesh booleans for B-rep/triangle pipelines; operates on explicit meshes rather than implicit fields/shaders. |

---

## Architecture

```text
                       ┌──────────────────────┐
                       │       ax-lang        │  0 external crates (std only)
                       │  parser · flow IR ·  │  autodiff · intervals · CPU/JIT
                       │  CUDA/WGSL/HLSL/GLSL │  AOT Rust · module bundler
                       └──────────┬───────────┘
                                  │
                       ┌──────────┴───────────┐
                       │       ax-space       │  interval-pruned SDF meshing
                       │   sharp-edge QEF     │  glam · rayon
                       └──────────┬───────────┘
                                  │
                       ┌──────────┴───────────┐
                       │       ax-geom        │  solid · sheet · warp · join
                       │  OBJ & glTF 2.0 GLB  │  spread · mesh · places
                       └──────────┬───────────┘
                                  │
                       ┌──────────┴───────────┐
                       │     ax-cli (`ax`)    │  check · run · mesh · compile
                       │  portable standalone │  pack · info
                       └──────────────────────┘
```

| Crate | External Dependencies | Role |
|---|---|---|
| [`ax-lang`](crates/ax-lang) | **0** (`std` only) | Grammar, `flow` IR, type checker, symbolic autodiff, interval/region bounds, portable tape + x86-64 AVX2 JIT, CUDA / WGSL / HLSL / GLSL / AOT Rust codegen, module bundler |
| [`ax-space`](crates/ax-space) | `glam`, `rayon` | Interval-pruned signed-distance meshing with sharp-edge QEF |
| [`ax-geom`](crates/ax-geom) | `glam`, `rayon` | Evaluates `solid`, `sheet`, `warp`, `join`, `spread`, `mesh`, and `places` into crease-welded `.obj` and `.glb` meshes |
| [`ax-cli`](crates/ax-cli) | `glam`, `rayon` | Portable standalone CLI (`check`, `run`, `mesh`, `compile`, `pack`, `info`) |

---

## Bundled Standard Library (`stdlib/`)

23 self-contained `.ax` modules ship with `ax`:

- **Noise & Patterns**: `noise`, `patterns`, `wave`, `automata`
- **Geometry & Curves**: `solids`, `shapes`, `ways`, `bends`, `joints`, `quaternion`, `plate`, `relief`
- **Geology & Flora**: `stone`, `fracture`, `petrology`, `geology`, `leaf`, `flora`
- **Solvers & Calculus**: `spring`, `sparse`, `fit`, `search`, `derivatives`

---

## Full-Engine Showcase (External Path-Tracer)

> **Scope note**: This open-source repository provides the standalone `.ax` compiler, geometry mesher (`.glb`/`.obj`), shader/Rust codegen, and standard library — **not** the private path-tracing renderer or full material shaders used below. The images in this section illustrate what `.ax` formulas scale up to when paired with an external path-tracer and procedural material pipeline (zero sculpted meshes, zero scanned textures):

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/anaconda.jpg" alt="Black anaconda in a rainforest pool defined purely by .ax formulas" width="100%" />
      <br />
      <sub><b>Black Anaconda</b> — coils, head shields, micro-scales, water beads, duckweed, and rainforest backdrop defined in <code>.ax</code> formulas</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/moonjar.jpg" alt="Porcelain kintsugi robot holding a dandelion defined by .ax formulas" width="100%" />
      <br />
      <sub><b>Kintsugi Moonjar</b> — procedural porcelain, gold seams, brass joints, and dandelion pappus</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/resonance.jpg" alt="Path-traced jade and gold resonance bowl" width="100%" />
      <br />
      <sub><b>Resonance Bowl (Path-Traced)</b> — shaded render of <a href="examples/resonance.ax"><code>examples/resonance.ax</code></a></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/axshow.jpg" alt="Formula workbench with limestone crag, twisted prism, dahlia, and ammonite" width="100%" />
      <br />
      <sub><b>Formula Workbench</b> — shaded render including <a href="examples/crag.ax"><code>examples/crag.ax</code></a> alongside procedural stone &amp; flora</sub>
    </td>
  </tr>
</table>

---

## Documentation

- **[Language Grammar Specification](docs/grammar.md)** — complete syntax, types, UFCS chaining, operators, control flow, edge-case semantics, symbolic autodiff, geometry steps, kernels, limits, and error dictionary.
- **[CLI & Quick Reference](docs/reference.md)** — command-line usage, module search paths, and portable bundling.
- **[Standard Library Reference](docs/stdlib.md)** — API guide for all 23 bundled `stdlib/` modules.
- **[Security Policy](SECURITY.md)** — vulnerability reporting and supply-chain verification.

---

## License & Disclaimer

Licensed under the [MIT License](LICENSE).

**No Warranty / No Liability**: This software is provided **"AS IS"**, without warranty of any kind, express or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose, and noninfringement. In no event shall the authors or copyright holders be liable for any claim, damages, or other liability arising from, out of, or in connection with the software or the use or other dealings in the software. Use at your own risk.
