# AX Language Grammar Specification

This document specifies the complete syntax, type system, evaluation rules, symbolic automatic differentiation, geometry/simulation pipeline steps, execution limits, and compiler diagnostics of the **AX** (`.ax`) language.

For CLI commands and module search order, see [reference.md](reference.md). For standard library functions, see [stdlib.md](stdlib.md).

---

## 1. File Structure & Lexical Rules

- **Encoding**: Source code outside comments must be ASCII. Comments start with `//` and extend to the end of the line (there are no `/* ... */` block comments).
- **Statement termination**: One statement per line, or multiple statements on one line separated by `;`.
- **Declaration order**: Top-level declarations (`const`, `dial`, `struct`, `enum`, `func`, `derive`, `kernel`, `curve`) may appear in any order; a function may call one declared below it.
- **Step order**: Top-level pipeline steps (`buffer`, `dispatch`, `gather`, `state`, `mesh`, `places`) execute strictly **top-to-bottom** and may only reference bindings declared above them.
- **Line breaks**: Inside `( ... )` or `[ ... ]`, line breaks are allowed freely. Outside brackets:
  - Keep `} else {` on one line.
  - Wrap multiline binary expressions in `( ... )`.
  - A newline followed by a leading `.method(...)` or `.field` continues the expression on the previous line (receiver chaining).

### Identifiers, Keywords & Shadowing

- Valid identifiers match `[A-Za-z_][A-Za-z0-9_]*`.
- **Reserved keywords**: `module`, `use`, `const`, `dial`, `struct`, `enum`, `func`, `kernel`, `derive`, `curve`, `var`, `if`, `else`, `for`, `in`, `while`, `most`, `match`, `break`, `continue`, `return`, `true`, `false`, `mesh`, `places`, `buffer`, `dispatch`, `gather`, `state`, `over`, `Buffer`.
- **Reserved names for functions and dials**: Cannot collide with keywords, built-in type names (`float`, `int`, `bool`, `uint`, `vec2..4`, `ivec2..4`, `mat2..4`, `quat`), or unit suffixes (`mm`, `cm`, `m`, `deg`, `rad`, `s`, `ms`).
- **Namespace separation**: Inside a function, a local variable binding may shadow a `dial` or zero-arg function for variable reads (`r := 5` shadows `dial r`). Function calls `f(...)` and chained calls `x.f(...)` always resolve in the function/type namespace, never to local variables.

---

## 2. Top-Level Declarations

| Declaration | Syntax & Rules |
|---|---|
| Module name | `module NAME` (optional; defaults to filename stem) |
| Imports | `use a, b` — imports functions, structs, enums, constants, and dials from `a.ax` and `b.ax` (not their `mesh`/`buffer`/`dispatch` steps). When two modules declare the same name, qualify with `a.name`. |
| Compile-time constant | `const N = 12` — evaluated from literals and other constants; cannot read a `dial`. |
| Tunable dial | `dial r = 9 in 1..20 // note` — plain numeric literals only (1 to 4 comma-separated floats; 2..4 values create a `vec2..4` dial). Default must lie inside `LO..HI`. Trailing `whole` constrains the dial to integers. Dials are read-only in code and overridable at runtime (`r=14`). |
| Function | `func f(a, b vec3, r float) float { ... }` — `a, b` share the type following them. Must return on every control-flow path. No recursion and no function overloading. Zero-argument functions may be called as `f()` or read as `f`. |
| Generic function | `func blend<T>(a, b T, t float) T` (type generic) or `func avg<N>(xs [N]float) float` (array-length generic). |
| Struct | `struct Mode { freq, speed, weight float }` — fields may be scalars, vectors, matrices, enums, nested structs, and fixed arrays. |
| Enum | `enum Kind { Flat, Curved }` — read variants via `Kind.Flat`, convert from number via `Kind(n)` (clamped), convert to float via `float(k)`. |
| Smooth curve | `curve profile = (0, 0) -- (0.5, 1) -- (1, 0)` — or inline built-in `curve(x, x0,y0, x1,y1, ...)`, monotone cubic through rising `x` pairs, flat outside its ends. |
| Symbolic derivative | `derive g = grad(f, p)` — generates `g` and `g_ok` (see Section 8). |
| Data-parallel kernel | `kernel k(i uint, src Buffer<vec3>, dst Buffer<vec3>) { ... }` (see Section 10). |

---

## 3. Types, Literals, Arrays & Units

### Scalar, Vector & Matrix Types

- **Numeric literals**: `5`, `.5`, `1.5e2`, `2.` are valid numeric literals (no hex `0x...` or underscore separators `1_000`). A dotless integer literal stays `int` beside an `int` and promotes to `float` beside a `float`.
- **Scalars**:
  - `float` (IEEE-754 32-bit `f32`)
  - `int` (32-bit signed integer; `int(-7) / 2 == -4` floors toward $-\infty$; `int(-7) % 3 == 2`; division by `0` returns `0`)
  - `bool` (`true`, `false`)
  - `uint` (kernel thread index)
- **Type inference & zero-initialization**:
  - `x := 5` infers `float` (`x / 2 == 2.5`).
  - `var n int = 5` declares an `int` (`n / 2 == 2`).
  - `var acc float` zero-initializes `acc`. `var` always requires an explicit type (`var x = 5` is rejected).
  - Explicit casts: `float(k)`, `int(x)` (truncates toward `0`: `int(-2.7) == -2`).
- **Vectors**: `vec2`, `vec3`, `vec4`, `ivec2`, `ivec3`, `ivec4`, `quat` (4-float quaternion in buffers/kernels; `use quaternion` for helpers).
  - Broadcast and composition constructors: `vec3(2)`, `vec3(v.xy, 3)`, `vec4(a.xy, b.zw)`.
  - Swizzles `.xyzw` and `.rgba` in any combination; indexing `v[1]`; swizzle assignment `v.xy = ...`, `v.xz *= 2`.
- **Matrices**: `mat2`, `mat3`, `mat4`, **column-major**:
  - `mat2(1, 2, 3, 4)[0]` is column 0: `vec2(1, 2)`.
  - `M * v`, `v * M`, `M * M` perform matrix multiplication.
  - Access entries by column then component: `M[col].y` (not `M.x`).

### Structs & Fixed Arrays

- **Struct construction**:
  - Named fields: `Mode{freq: 2, weight: 0.5}` (omitted fields default to zero).
  - Positional fields: `Mode(2, 1.0, 0.5)` (all fields in declaration order).
  - Local mutation: `m.weight = 0.25` modifies the local copy.
- **Fixed arrays**:
  - Explicit length: `[3]float{1, 2, 3}`, `[4]vec3{}` (all zeros), nested `[2][3]float{...}`.
  - **Inferred outer length**: `[]vec3{vec3(0), vec3(1, 2, 3)}` infers `[2]vec3`; `[][2]float{[2]float{1, 2}, [2]float{}}` infers `[2][2]float`. Works inside both `func` and `kernel`.
  - Empty `[]float{}` is rejected (length cannot be inferred); function parameters require an explicit length (`[N]T`) or length generic (`func f<N>(a [N]T)`).
  - Constant out-of-bounds indices fail at compile time; dynamic indices clamp to `[0, N - 1]`.

### Physical Units

- Built-in unit suffixes: `mm` (`* 1`), `cm` (`* 10`), `m` (`* 1000`), `deg` (`* pi/180`), `rad` (`* 1`), `s` (`* 1`), `ms` (`* 0.001`).
- Units are statically checked: `5mm + 3` is rejected; `5mm * 2 + 3mm` is valid; `x / 1mm` strips length units.
- Spatial convention across `solid`, `sheet`, `places`, and `stdlib/`: **millimetres (mm), right-handed, +Y up**. Mesh exporters (`.glb`, `.obj`) convert mm to **metres** (`* 1e-3`).

---

## 4. First-Argument Method Chaining (UFCS)

`x.f(a, b)` desugars directly to `f(x, a, b)`. The receiver `x` is evaluated once and passed by value as the first argument.

```ax
tip := anchor
    .moveTip(vec3(1, 2, 3))
    .twice()[1]
    .moveTip(vec3(1))
    .tip.xy
```

- Works with user functions, generic functions, built-ins (`1.5.max(2.max(0))`), zero extra arguments (`h.length()`), field accesses, and array indexing.
- Functions take arguments by value; reassign (`h = h.scale(2)`) to keep updated state.
- Numeric literals separate cleanly from chained calls (`2.max(x)`, `1.5.clamp(0, 1)`) without breaking `2.`, `2.e3`, or ranges `0..4`.
- Ambiguous names across two imported modules are rejected (`p.body()` fails if two modules define `body`; write `mod_a.body(p)`).

---

## 5. Operators & Precedence

From highest (tightest) precedence to lowest:

| Level | Operators | Notes |
|---:|---|---|
| 1 | `a.b`, `a.f(...)`, `a[k]`, `f(x)` | Field access, chained call, indexing, call |
| 2 | `-a`, `+a`, `!a` | Unary negation, unary plus, boolean NOT |
| 3 | `*`, `/`, `%` | Left-associative. `%` is floored `mod` taking the divisor's sign (`-7.5 % 2 == 0.5`) |
| 4 | `+`, `-` | Scalar broadcasts to vector; mismatched widths (`vec3 + vec2`) are rejected |
| 5 | `<`, `>`, `<=`, `>=` | Scalars only; chained `a < b < c` is rejected |
| 6 | `==`, `!=` | Scalars, bools, structs, and enums compare structurally |
| 7 | `&&` | `bool` operands only |
| 8 | `\|\|` | `bool` operands only (`if x` where `x` is `float` is rejected; write `if x != 0`) |

There is no ternary `?:` (use `select(cond, a, b)`), no `^` exponent operator (use `pow(a, b)` or `x * x`), and no `++` outside C-style `for` headers.

---

## 6. Statements & Control Flow

```ax
x := 3                                            // declare local in current block
x = x + 1                                         // assign (+=, -=, *=, /=, %= supported)
if a > 0 { d = 1 } else if b { d = 2 } else { d = 3 }

for k := 0; k < 4; k++ { ... }                    // k is `float` (k/2 == 1.5 at k=3)
for k in 0..4 { ... }                             // k is `int` 0..3 (k/2 == 1 at k=3; use float(k)/2)
for k in 0..n most 64 { ... }                     // dynamic bound requires `most N`
while dist > 0.01 most 96 { ... }                 // `while` always requires `most N`

match kind {
    Kind.Flat { return 0 }
    Kind.Curved { return 1 }
}                                                 // exhaustive on enums, or add `else { ... }`
```

- Redeclaring `x := ...` while `x` is already in scope is rejected; use `=`. Sibling `if`/`else` blocks may declare separate locals of the same name.
- Unreachable statements after an unconditional `return` are rejected.
- `break` and `continue` work inside `for` and `while` loops.
- Maximum loop bound is **65,536** iterations. Empty ranges (`for k in 3..0`) run zero times. Reassigning the loop variable inside `for` does not alter iteration count.

---

## 7. Built-in Functions & Cross-Device Semantics

### Built-in Reference

- **Componentwise unary**: `abs`, `floor`, `ceil`, `round`, `fract`, `sign`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `saturate`
- **Multi-argument math**: `min(a, b)`, `max(a, b)` (2 arguments only), `pow(a, b)`, `atan2(y, x)`, `mod(a, b)`, `step(edge, x)`, `clamp(x, lo, hi)`, `mix(a, b, t)` (alias `lerp`), `smoothstep(lo, hi, x)`
- **Vectors & matrices**: `dot`, `cross`, `length`, `distance`, `normalize`, `reflect(v, n)`
- **Control & queries**: `select(cond, when_true, when_false)`, `isnan(x)`, `len(arr_or_sized_buf)`, `sum(arr)`
- **Deterministic random**:
  - `hash(a)` / `hash(a, b) -> float` in `[0, 1]` (PCG bit-identical across CPU, WGSL, HLSL, GLSL, and CUDA)
  - `dice(cell vec3, id float) -> vec3` in `[0, 1)^3` (pcg3d bit-identical across CPU and GPUs)
- **Inline smooth curve**: `curve(x, x0,y0, x1,y1, ...)`

### Guaranteed Cross-Device Edge-Case Contract

AX enforces consistent semantics across CPU, AVX2 JIT, WGSL, HLSL, GLSL, and CUDA:

| Operation | Guaranteed behavior at edges |
|---|---|
| `pow(a, b)` | `b == 0` yields `1` (even for `a == 0`); `a < 0` with integer `b` preserves sign; `a < 0` with non-integer `b` yields NaN |
| `atan2(0, 0)`, `asin`, `acos` | `atan2(0, 0) == 0`; `asin`/`acos` clamp inputs outside `[-1, 1]` (`acos(2) == 0`) |
| `fract(x)`, `mod(a, b)`, `round(x)` | `x - floor(x)`, `a - floor(a/b)*b`, `floor(x + 0.5)` (`round(2.5) == 3`, `round(-2.5) == -2`) |
| `min`, `max`, `clamp`, `saturate` | NaN-ignoring (returns the finite operand if one side is NaN); `clamp` applies upper bound last |
| `step(a, x)`, `smoothstep(a, b, x)` | `step(2, 2) == 1`; descending `smoothstep(1, 0, x)` is valid; `mix` extrapolates outside `[0, 1]` |
| `hash`, `dice` | `-0.0` normalizes to `+0.0`; identical bits on CPU and all GPU targets |
| `sin`, `cos` | Clamped to `[-1, 1]` on all targets |
| `1/0`, `0/0`, `sqrt(-1)`, `normalize(vec3(0))` | Produces NaN. In `sheet`, NaN fails with `(u, v)`; in `solid`, NaN reads as outside. Guard vectors with `v / max(length(v), 1e-6)` |

---

## 8. Symbolic Automatic Differentiation

`derive` differentiates AX functions symbolically at compile time, producing both the derivative function and a boolean domain-validity companion `<name>_ok`:

```ax
struct Mode { frequency, speed, weight float }

func wave(phase, rise float) float {
    modes := []Mode{Mode(1, 1, 1), Mode(2, 1.6, 0.105)}
    var value float
    for k in 0..2 {
        value += modes[k].weight * cos(modes[k].frequency * phase - modes[k].speed * rise)
    }
    return value
}

derive coupling = hessian(wave, phase, rise)

func fluting(phase, rise float) float {
    h := coupling(phase, rise)
    if coupling_ok(phase, rise) { return h[0].y }
    return 0
}
```

- **Operators**: `grad`, `jacobian`, `jvp`, `vjp`, `hessian`, `laplacian`, `divergence`.
- **Targets**: Function parameters (`p`, `p.x`) and dials (`dial.r`, `dial.radii.x`). Differentiated dials are not added to the generated parameter list.
- **Mixed partials**: `hessian(f, x, y)` or `hessian(f, p, dial.k)` expands vector arguments in order up to 4 independent scalar variables (`mat2`/`mat3`/`mat4` output).
- **Rules**: Structs, arrays, `var`, `for k in 0..N`, and local `+=` work in both the differentiated function and its callers. Do not mutate the differentiated parameter directly (`p.x = ...`); copy to a local `q := p` first.

---

## 9. Geometry & Simulation Pipeline Steps

Pipeline steps run in order; `ax mesh` exports `result` (or the last declared `mesh`, or `--mesh NAME`).

| Step | Contract |
|---|---|
| `mesh m = solid(f, X0,Y0,Z0, X1,Y1,Z1)` | Implicit SDF `f(p vec3) float` (mm, `< 0` inside) inside axis-aligned box `[X0..X1, Y0..Y1, Z0..Z1]`. Box corners may use dial expressions. Extracted with interval culling and sharp-edge QEF. |
| `mesh m = sheet(f, NU, NV [, round] [, each K])` | Parametric surface `f(u, v float) vec3` (or `f(k, u, v float) vec3` with `each`) for `u, v` in `[0, 1]`. `round` welds `u = 1` to `u = 0`. Single sheets export `(u, v)` texture coordinates. |
| `mesh m = warp(f, other)` | Deforms `other` via `f(p vec3) vec3` or `f(p, n vec3) vec3`, preserving UVs. |
| `mesh m = join(a, b, ...)` | Combines two or more meshes into one mesh. |
| `mesh m = mesh(points, triangles)` | Builds an indexed triangle mesh from `Buffer<vec3>` vertex positions and `Buffer<vec3>` 0-based triangle index triples. |
| `places p = at(f) [turned(f)] [size(f)] [kind(f)] over N` | Generates `N` placement transforms (`f(i float) -> vec3` for `at`/`turned` in degrees, `float` for `size`/`kind`). |
| `mesh m = spread(mesh, places)` | Instances `mesh` across every active spot in `places`. |
| `buffer b T = [v0, v1, ...]` / `= fill(v, N)` / `= other` | Declares a typed buffer (`float`, `vec2..4`, `quat`, or `struct`). |
| `dispatch k(args...) over N` | Runs kernel `k` for `i in 0..N` (or `over buf`, `m.vertices`, `m.triangles`). Output buffers must use a fresh name. |
| `gather g = sum(b)` / `running(b)` / `least(b)` / `most(b)` / `onto(vals, rows) over N` | Parallel reductions and scatter-add (`onto`). |
| `state b = next` | Copies/swaps `next` into `b` at the end of each simulation tick (`ax run --ticks N`). |

### Hybrid Sheets Inside Solids (`FUNC_on`)

Declare a companion function `func <solid_fn>_on(p vec3, <other_mesh> float) float` beside a `solid(<solid_fn>, ...)`. The mesher evaluates `<other_mesh>` first and passes its exact unsigned/signed distance into `<solid_fn>_on`, allowing drawn parametric sheets to be thickened, filleted, and boolean-joined inside an SDF (see `examples/impeller.ax`).

---

## 10. Kernels

```ax
kernel integrate(i uint, pos Buffer<vec3>, vel Buffer<vec3>, out Buffer<vec3>) {
    p := pos[i]
    v := vel[i]
    out[i] = p + v * 0.016
}
```

- First parameter is the row index (`uint` or `int`).
- **Write rule**: A kernel must assign `out[i]` on every control-flow path and may only write index `i` (never `out[i + 1]`). For cross-row accumulation, emit `(value, target_row)` buffers and reduce with `gather ... = onto(vals, rows) over N`.
- **Read rule**: May read any row index (out-of-range reads clamp to `[0, len - 1]`). A kernel cannot read a buffer that it writes.
- `len(buf)` is available on sized buffers (`Buffer<T, N>`).
- Structs, inferred array literals (`[]T{...}`), `if`/`match`, and loops work inside kernels.

---

## 11. Backends & Hard Limits

| Backend | Preserves Loops & Branches | First-Class `noise`/`cells` | Limits / Notes |
|---|---|---|---|
| **WGSL / HLSL** (`ax compile --target wgsl\|hlsl`) | Yes (`flow::shade`) | Yes (`ax_noise`, `ax_cells`) | Scalar/vector/matrix/enum signatures (`--live` emits uniform dial buffer) |
| **CUDA C++** (`ax compile --target cuda`) | Yes (`flow::cuda`) | Yes (`ax_noise`, `ax_cells`) | Emits self-contained `.cuh` `__device__` header with `AX_DIAL_*` enum; structs/arrays allowed internally, not in external signature |
| **GLSL** (`ax compile --target glsl`) | Flattened scalar / GLSL 430 compute | Yes | Pure functions emit scalar GLSL; kernels emit complete GLSL 430 compute shaders |
| **AOT Rust** (`ax compile --target rust`) | Flattened SIMD loops | Batched `cpu::noises` / `cpu::cellses` | Emits `<const N: usize>` batch + `_1` point wrappers (`::ax_lang` runtime, override via `--runtime`) |
| **CPU / AVX2 JIT & Geometry** (`ax run`, `ax mesh`) | Unrolled flat `Program` | Yes | Loop bound max **65,536**; fixed arrays flatten to **<= 4,096** scalar lanes; flat `Program` cap **131,072** ops; kernel flat cap **6,000** ops / **64** dynamic row reads; mesh cap **16M** vertices/triangles |

---

## 12. Compiler Error Dictionary

| Error message | Cause & fix |
|---|---|
| `reserved function name s` | Collides with a unit (`s`, `m`, `mm`), built-in type, or keyword. |
| `x already declared` | Use `=` instead of `:=` when `x` is already in scope. |
| `undeclared variable x` at `x = ...` | Declare with `:=` or `var x T`. Dials are read-only. |
| `cannot infer length from an empty list` | `[]float{}` has no elements; specify an explicit size (`[3]float{}`). |
| `expected N elements, got M` | Array literal length does not match `[N]T`. |
| `expression too deep` | Nesting/chaining depth exceeded 64; bind intermediate locals. |
| `reserved name else` / `expected expression, got ';'` | Keep `} else {` on one line and wrap multiline binary expressions in `( )`. |
| `expected bool, got float` | `if`, `while`, `&&`, and `\|\|` require `bool` (`if x != 0`). |
| `not all paths return a value` | Ensure every branch ends in `return`. |
| `nobody can say how often this loop goes round` | Add `most N` to dynamic `for ..` or `while` loops. |
| `no buffer raw.position by now` | A pipeline step references a mesh/buffer declared below it. |
| `duplicate binding b` | `dispatch` output buffers must be given a new name. |
