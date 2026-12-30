//! The single-IR reader of `.ax` that keeps loops, branches, `noise` and `cells` (README.md beside this file): it knows the newer words, says everything that is wrong at once
//! and with its place, and emits loop-preserving HLSL, loop-preserving WGSL, and scalar `Program` registers from the same `Body`.
//!
//! ```text
//! text - read - check -> Body, typed scalars with loops, branches, Noise and Cells (ir, ease)
//!                          |- bridge  a Program of registers (JIT/diff/bounds/AOT), or the same in older words (module.rs `lend`)
//!                          |- cuda    loop-preserving standalone CUDA C++ (`__device__`) headers
//!                          `- shade   loop-preserving HLSL (DX12) and WGSL (WebGPU)
//! ```
//!
//! Every instruction is pure and defined for every input, so it may be worked out early or for nothing.
pub mod bridge;
pub mod check;
pub mod cuda;
pub mod ease;
pub mod ir;
pub mod lanes;
pub mod module;
pub mod read;
pub mod shade;
#[cfg(test)]
mod tests;

pub use ease::Ease;
pub use module::Module;
