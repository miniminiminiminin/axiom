<div align="center">

# Axiom (`.ax`)

**A deterministic formula language and standalone 3D geometry toolchain.**

Write math once in plain text — compile to CPU SIMD/JIT, symbolic automatic differentiation, watertight 3D meshes (`.glb` / `.obj`), and GPU shaders (CUDA, WGSL, HLSL, GLSL, Rust).

[![CI](https://github.com/miniminiminiminin/axiom/actions/workflows/ci.yml/badge.svg)](https://github.com/miniminiminiminin/axiom/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero Deps](https://img.shields.io/badge/ax--lang-0%20external%20deps-brightgreen.svg)](crates/ax-lang)
[![Targets](https://img.shields.io/badge/targets-CPU%20%7C%20AVX2%20%7C%20CUDA%20%7C%20WGSL%20%7C%20HLSL%20%7C%20GLSL%20%7C%20Rust-orange.svg)](#targets--codegen)

[Features](#why-ax) · [Gallery](#gallery) · [Quick Start](#quick-start) · [Language Tour](#language-tour) · [Benchmarks](#benchmarks) · [Architecture](#architecture) · [Docs](#documentation)

<br>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/anaconda.jpg" alt="Black anaconda in a rainforest pool defined purely by .ax formulas" width="100%" />
      <br />
      <sub><b>Black Anaconda</b> — coils, head shields, micro-scales, water beads, duckweed, and rainforest optics defined purely in <code>.ax</code> formulas</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/moonjar.jpg" alt="Porcelain kintsugi robot holding a dandelion defined by .ax formulas" width="100%" />
      <br />
      <sub><b>Kintsugi Moonjar</b> — procedural porcelain vessel, gold seams, brass joints, and dandelion pappus</sub>
    </td>
  </tr>
</table>

<sub><i>Gallery images were rendered from pure <code>.ax</code> formulas with zero sculpted meshes and zero scanned textures. This open-source repository delivers the standalone <code>.ax</code> language, interval-bounded SDF/mesh geometry core, portable <code>ax</code> CLI, and 23-module standard library so you can generate <code>.glb</code>/<code>.obj</code> meshes and GPU shaders for any engine (Blender, Unity, Unreal, Godot, wgpu, CUDA).</i></sub>

</div>

---

## Why AX?

- **Zero-dependency language core** — [`ax-lang`](crates/ax-lang) compiles with Rust `std` only (`0` third-party crates). Embed it anywhere without dependency bloat.
- **One formula, six backends** — evaluate deterministically on CPU (interpreter + x86-64 AVX2 JIT), or emit standalone **CUDA C++**, **WGSL**, **HLSL**, **GLSL**, and **AOT Rust**.
- **Built-in symbolic automatic differentiation** — differentiate formulas at compile time (`grad`, `hessian`, `jacobian`, partial derivatives) and use curvature directly inside geometry (like [`examples/resonance.ax`](examples/resonance.ax)).
- **Watertight 3D meshing from math** — interval-bounded signed-distance extraction with sharp-edge QEF (`solid`), parametric surfaces (`sheet`), warps, CSG booleans, scattering (`spread`), and instancing (`places`) exported directly to **glTF 2.0 (`.glb`)** and **Wavefront `.obj`**.
- **Tiny single-file CLI** — the stripped `ax` executable is **~3.8 MiB** with zero runtime dependencies (no Python, no LLVM, no external SDK required).
- **Self-contained distribution** — `ax pack` traces transitive `use` dependencies and bundles a multi-module project into one portable `.ax` file.

---

## Gallery

All geometry below is generated from concise `.ax` formulas — no external 3D models, no hand-painted textures.

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/resonance.jpg" alt="Fluted jade resonance vessel from examples/resonance.ax" width="100%" />
      <br />
      <sub><b>Resonance Vessel</b> — symbolic <code>hessian(wave, phase, rise)</code> fluting &amp; rolled rim (<a href="examples/resonance.ax"><code>examples/resonance.ax</code></a>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/axshow.jpg" alt="Formula workbench with fractured crag, twisted prism, dahlia, and ammonite" width="100%" />
      <br />
      <sub><b>Formula Workbench</b> — 28-line fractured limestone crag (<a href="examples/crag.ax"><code>examples/crag.ax</code></a>), twisted prism, Fibonacci dahlia &amp; ammonite</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/fern.jpg" alt="Macro pinnate fern frond" width="100%" />
      <br />
      <sub><b>Pinnate Fern</b> — 4.5 KB formula generating 36,640-triangle botanical geometry in 18 ms (<a href="examples/fern.ax"><code>examples/fern.ax</code></a>)</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/bird.jpg" alt="Superb bird-of-paradise on mossy bark" width="100%" />
      <br />
      <sub><b>Superb Bird-of-Paradise</b> — procedural iridescent breast-shield scales, plumage, and mossy bark</sub>
    </td>
  </tr>
</table>

---

## Quick Start

### Build from source

```bash
git clone https://github.com/miniminiminiminin/axiom.git
cd axiom
cargo build --release -p ax-cli
```

*(Prebuilt binaries for Windows, Linux, and macOS are published on [GitHub Releases](https://github.com/miniminiminiminin/axiom/releases) with SHA-256 checksums and SLSA provenance attestations.)*

### Run your first `.ax` formulas

```bash
# 1. Type-check the entire standard library and bundled examples
./target/release/ax check stdlib examples

# 2. Generate watertight 3D meshes (.glb or .obj, metres, Y-up)
./target/release/ax mesh examples/fern.ax --out fern.glb
./target/release/ax mesh examples/crag.ax struck=28 --fine 3 --out crag.glb
./target/release/ax mesh examples/impeller.ax --fine 2.5 --out impeller.glb

# 3. Evaluate formulas (including symbolic Hessians) and multi-tick simulations
./target/release/ax run examples/resonance.ax --func fluting --args 0,0
./target/release/ax run examples/spring_solve.ax --ticks 20 --buffer positions

# 4. Bundle a module + transitive `use` graph into one self-contained `.ax` file
./target/release/ax pack examples/crag.ax --out crag.standalone.ax
```

### Targets & Codegen

Compile any `.ax` function or module directly into GPU shaders or SIMD AOT Rust:

```bash
./target/release/ax compile examples/crag.ax      --target cuda --func body      --out crag.cuh
./target/release/ax compile stdlib/noise.ax       --target wgsl                  --out noise.wgsl
./target/release/ax compile examples/crag.ax      --target hlsl --func body --live --out crag.hlsl
./target/release/ax compile examples/fern.ax      --target glsl --func stemPoint --out stem.glsl
./target/release/ax compile examples/resonance.ax --target rust --func fluting   --out fluting.rs
```

---

## Language Tour

### 1. Watertight 3D SDF Geometry in 28 Lines ([`examples/crag.ax`](examples/crag.ax))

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

Override any `dial` directly from the command line:

```bash
ax mesh examples/crag.ax wide=320 struck=30 seed=7 --fine 3 --out crag_v7.glb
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

## Benchmarks

Measured on a standard desktop CPU with the stripped `ship` build (`ax.exe`):

| Workload | Source Size | Output | Build Time |
|---|---:|---|---:|
| `ax check stdlib examples` (29 modules) | 29 `.ax` files | Full type + IR + bounds check | **~150 ms** |
| `ax mesh examples/fern.ax --out fern.glb` | 4.5 KB | 36,640 triangles, 109,920 verts (closed `.glb`) | **18 ms** |
| `ax mesh examples/crag.ax --fine 4 --out crag.glb` | 1.1 KB | 90,770 triangles, 58,355 verts (watertight SDF `.glb`) | **2.1 s** |
| `ax run examples/spring_solve.ax --ticks 20` | 1.3 KB | 20 multi-tick state solver steps | **2.8 ms** |
| `ax pack examples/crag.ax` | 4 modules | 7.7 KB single-file standalone `.ax` | **13 ms** |
| Stripped `ax` binary (`--profile ship`) | — | Self-contained executable | **3.78 MiB** |
| `ax-lang` external crates | — | `std` only | **0** |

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
| [`ax-lang`](crates/ax-lang) | **0** (`std` only) | Grammar, `flow` IR, type checker, symbolic autodiff, interval/region bounds, CPU & AVX2 JIT runtime, CUDA / WGSL / HLSL / GLSL / AOT Rust codegen, module bundler |
| [`ax-space`](crates/ax-space) | `glam`, `rayon` | Interval-pruned signed-distance meshing with sharp-edge QEF |
| [`ax-geom`](crates/ax-geom) | `glam`, `rayon` | Evaluates `solid`, `sheet`, `warp`, `join`, `spread`, `mesh`, and `places` into welded meshes with `.obj` and `.glb` export |
| [`ax-cli`](crates/ax-cli) | `glam`, `rayon` | Portable standalone CLI (`check`, `run`, `mesh`, `compile`, `pack`, `info`) |

---

## Bundled Standard Library (`stdlib/`)

23 self-contained `.ax` modules ship with `ax`:

- **Noise & Patterns**: `noise`, `patterns`, `wave`, `automata`
- **Geometry & Curves**: `solids`, `shapes`, `ways`, `bends`, `joints`, `quaternion`, `plate`, `relief`
- **Geology & Flora**: `stone`, `fracture`, `petrology`, `geology`, `leaf`, `flora`
- **Solvers & Calculus**: `spring`, `sparse`, `fit`, `search`, `derivatives`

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
