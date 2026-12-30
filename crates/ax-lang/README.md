# ax-lang

Zero-dependency Rust core for the **AX** (`.ax`) formula language (`std` only, 0 third-party crates).

## Capabilities

- **Frontend & Unified IR (`flow`)**: Lexer, parser, type checker, loop-preserving SSA-like IR (`Body`), constant folding and simplification (`ease`), and bit-exact lane semantics (`lanes`). Supports `const`, `dial`, `struct`, `enum`, type/length generics, `for in`, `while ... most N`, `match`, inferred fixed arrays `[]T{...}`, receiver method chaining (`x.f(a)`), and first-class `noise`/`cells`.
- **Execution**: Reference CPU evaluator (`cpu`), SIMD wide math (`wide`), bytecode tape and x86-64 AVX2 native JIT (`tape`, `native`), and stateful multi-tick pipeline runtime (`run::Module`).
- **Symbolic Automatic Differentiation & Fitting**: Exact `grad`, `jacobian`, `jvp`, `vjp`, `hessian`, `laplacian`, and `divergence` with domain guards (`*_ok`), plus gradient descent and nonlinear least-squares fitting (`diff`, `derive`, `descend`, `fit`).
- **Interval & Region Analysis**: Conservative interval arithmetic and region simplification (`interval`, `region`, `tiles`) enabling empty-box culling and sharp-edge extraction in `ax-space`.
- **Code Generation**: Loop-preserving WGSL and HLSL (`flow::shade`), standalone CUDA C++ `__device__` `.cuh` headers (`flow::cuda`), GLSL / HLSL compute shaders (`shader`, `dispatch`), and SIMD-friendly AOT Rust (`rust`).
- **Module Composition & Bundling**: Transitive `use` resolution, automatic cross-module symbol disambiguation (`names`), and single-file standalone bundling (`Source::bundle`).

See [docs/grammar.md](../../docs/grammar.md) for the complete language specification.
