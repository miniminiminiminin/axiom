# AX CLI & Quick Reference

**AX** (`.ax`) is a statically typed, deterministic formula language that compiles one source file to CPU SIMD/JIT evaluation, symbolic automatic differentiation, exact interval-bounded 3D mesh extraction (OBJ & glTF 2.0 `.glb`), and GPU/AOT code (CUDA C++, WGSL, HLSL, GLSL, Rust).

- Full language syntax, types, edge-case semantics, autodiff, and pipeline rules: [docs/grammar.md](docs/grammar.md)
- All 23 bundled standard library modules: [docs/stdlib.md](docs/stdlib.md)

## 1. Command-Line Interface

Place `ax.exe` (or `ax`) next to `stdlib/`. No Rust toolchain, Python runtime, or source checkout is required.

```bash
# Type-check one file or an entire folder
ax check examples/fern.ax
ax check stdlib/ examples/ --json

# Inspect dials, functions, meshes, and dependencies
ax info examples/crag.ax

# Generate 3D meshes (glTF 2.0 .glb or Wavefront .obj, metres, Y-up)
ax mesh examples/fern.ax --out fern.glb
ax mesh examples/crag.ax struck=28 --fine 3 --out crag.glb
ax mesh examples/impeller.ax blades=11 --fine 2 --prove --out impeller.obj

# Evaluate a function (including symbolic Hessians) or run a multi-tick simulation
ax run examples/resonance.ax --func fluting --args 0,0
ax run examples/spring_solve.ax --ticks 20 --buffer positions

# Compile formulas to GPU shaders or SIMD AOT Rust
ax compile examples/crag.ax --target cuda --func body --out crag.cuh
ax compile stdlib/noise.ax --target wgsl --out noise.wgsl
ax compile examples/crag.ax --target hlsl --func body --live --out crag.hlsl
ax compile examples/fern.ax --target glsl --func stemPoint --out stem.glsl
ax compile examples/resonance.ax --target rust --func fluting --out fluting.rs

# Bundle a module + all transitive `use` dependencies into one standalone `.ax` file
ax pack examples/crag.ax --out crag.standalone.ax
ax mesh crag.standalone.ax --out crag_packed.glb
```

### Subcommand Flags

| Command | Options |
|---|---|
| `ax check` | `<file.ax\|dir>... [--json] [-I DIR]` |
| `ax run` | `<file.ax> [--func NAME] [--args X,Y,...] [--ticks N] [--buffer NAME] [--json] [DIAL=V ...] [-I DIR]` |
| `ax mesh` | `<file.ax> [--mesh NAME] [--fine MM\|auto] [--within MM] [--crease DEG] [--prove] [--out FILE.glb\|FILE.obj] [DIAL=V ...] [-I DIR]` |
| `ax compile` | `<file.ax> --target <cuda\|wgsl\|hlsl\|glsl\|rust> [--func NAME] [--live] [--runtime CRATE] [--out FILE] [DIAL=V ...] [-I DIR]` |
| `ax pack` | `<file.ax> [--out FILE.ax\|-] [--lowered] [--json] [DIAL=V ...] [-I DIR]` |
| `ax info` | `<file.ax> [-I DIR]` |

### Module Resolution Order

When a file writes `use noise, solids`, `ax` searches for `<name>.ax` in order:
1. `-I DIR` / `--lib DIR` flags (repeatable)
2. The input `.ax` file's parent directory
3. Current working directory (`.` and `./stdlib`)
4. `AX_STDLIB` environment variable (OS path-list separated)
5. `<exe_dir>/stdlib` and `<exe_dir>/../stdlib`

## 2. Syntax Cheat-Sheet

```ax
module pebble
use solids, noise

const TAU = 6.2831853
dial radius = 40 in 10..200       // override on CLI: radius=55
dial bump = 4.5 in 0..20

func body(p vec3) float {
    base := ball(p, radius)
    return base + bump * fbm(p * 0.04)
}

mesh result = solid(body, -60, -60, -60, 60, 60, 60)
```

- **Coordinates**: millimetres (`mm`), right-handed, **+Y up**; SDFs are `< 0` inside. `.glb` and `.obj` exports automatically convert mm to metres (`* 0.001`).
- **Types**: `float`, `int`, `bool`, `uint`, `vec2..4`, `ivec2..4`, `mat2..4`, `quat`, `[N]T`, `[]T{...}`, `struct`, `enum`, generics `<T>` / `<N>`.
- **Control flow**: `:=`, `var x T`, `=`, `+=`, `if`/`else if`/`else`, `for k in 0..N`, `for k := 0; k < N; k++`, `while cond most N`, `match`, `break`, `continue`, `return`, receiver chaining `x.f(a).g()`.
- **Autodiff**: `derive g = grad(f, p)`, `hessian(f, x, y)`, `jacobian`, `jvp`, `vjp`, `laplacian`, `divergence` (+ `g_ok(...)` guard).
- **Geometry & sim**: `solid`, `sheet(..., round)`, `warp`, `join`, `places`, `spread`, `mesh(pts, tris)`, `buffer`, `dispatch`, `gather`, `state`.

For complete rules, edge cases, and compiler diagnostics, see [docs/grammar.md](docs/grammar.md).
