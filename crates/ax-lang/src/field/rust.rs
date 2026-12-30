//! A function of .ax as Rust, for a game or web/mobile build compiled ahead of time (AOT): LLVM auto-vectorizes across N lanes on x86 AVX2, ARM NEON and WASM `+simd128` without
//! runtime code generation. The same sums in the same order, so the bits match the CPU interpreter and JIT tape, and `noise`/`cells` stay single batch calls (`cpu::noises`, `cpu::cellses`).
//!
//! Lines that LLVM can do for many places at once stand in one loop over the lanes. Transcendentals, `noise` and `cells` run across all `N` lanes between two such loops.
use super::{tape::trim, Binary, Op, Program, Unary};
use std::{collections::{HashMap, HashSet}, fmt::Write};

// Keep the exported batch name the same whether a single function or its module is emitted.
// Escape the prefix itself so that e.g. move and ax_fn_move stay distinct.
fn batch_name(name: &str) -> String {
    const RESERVED: &str = "as break const continue crate else enum extern false fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait true type unsafe use where while async await dyn abstract become box do final gen macro override priv try typeof unsized virtual yield _";
    if name.starts_with("ax_fn_") || RESERVED.split_ascii_whitespace().any(|word| word == name) {
        format!("ax_fn_{name}")
    } else {
        name.to_owned()
    }
}

fn called(op: &Op) -> bool {
    matches!(
        op,
        Op::Unary(Unary::Sin | Unary::Cos | Unary::Exp | Unary::Log | Unary::Atan, _)
            | Op::Binary(Binary::Pow | Binary::Atan2, ..)
            | Op::Noise(_)
            | Op::Cells(..)
    )
}

/// `pub fn NAME<const N: usize>(a: &[[f32; N]; TAKES]) -> [[f32; N]; GIVES]`. Dials stand where the program has them.
/// Keeps `Op::Noise` and `Op::Cells` as single batch calls (`cpu::noises`, deduplicated `cpu::cellses`) instead of expanding hundreds of scalar ops.
pub fn rust(name: &str, p: &Program) -> String {
    rust_with(name, p, "::ax_lang")
}

/// Same as [`rust`], letting the caller choose the runtime crate path (e.g. `"::ax_lang"` for standalone code).
pub fn rust_with(name: &str, p: &Program, runtime: &str) -> String {
    let name = batch_name(name);
    let p = trim(p);
    let (takes, gives) = (p.inputs.iter().map(|i| i.1).sum::<usize>(), p.outputs.len());
    // How many calls lie before a line: all of one number stand together. A call is at the end of its own.
    let mut stage = vec![0usize; p.ops.len()];
    for (i, op) in p.ops.iter().enumerate() {
        stage[i] = op.reads().map(|r| stage[r] + called(&p.ops[r]) as usize).max().unwrap_or(0);
    }
    // What is read past the loop it is made in has to be kept.
    let mut kept = vec![false; p.ops.len()];
    p.outputs.iter().for_each(|o| kept[*o] = true);
    for (i, op) in p.ops.iter().enumerate() {
        op.reads().for_each(|r| kept[r] |= stage[r] != stage[i] || called(op) || called(&p.ops[r]));
    }
    let constant = |r: usize| {
        if let Op::Const(v) | Op::Dial(_, v) = p.ops[r] {
            Some(format!("f32::from_bits(0x{:08x})", v.to_bits()))
        } else {
            None
        }
    };
    let at = |r: usize, here: usize| {
        constant(r).unwrap_or_else(|| {
            if let Op::Input(n) = p.ops[r] {
                format!("a[{n}][l]")
            } else if stage[r] == here && !called(&p.ops[r]) {
                format!("v{r}")
            } else {
                format!("k{r}[l]")
            }
        })
    };
    let mut out = format!("#[allow(clippy::all, unused_parens)]\npub fn {name}<const N: usize>(a: &[[f32; N]; {takes}]) -> [[f32; N]; {gives}] {{\n");
    let mut cells_done: HashMap<[usize; 3], usize> = HashMap::new();
    for s in 0..=stage.iter().copied().max().unwrap_or(0) {
        let mine = |i: &usize| stage[*i] == s && !called(&p.ops[*i]) && !matches!(p.ops[*i], Op::Const(_) | Op::Dial(..) | Op::Input(_));
        let lines: Vec<usize> = (0..p.ops.len()).filter(mine).collect();
        if !lines.is_empty() {
            for i in lines.iter().filter(|i| kept[**i]) {
                writeln!(out, "    let mut k{i} = [0f32; N];").unwrap();
            }
            out += "    for l in 0..N {\n";
            let mut dice_done: HashMap<[usize; 4], usize> = HashMap::new();
            for i in lines {
                let v = |r: usize| at(r, s);
                let said = match p.ops[i] {
                    Op::Unary(f, x) => {
                        let x = v(x);
                        match f {
                            Unary::Neg => format!("-({x})"),
                            Unary::Abs => format!("({x}).abs()"),
                            Unary::Floor => format!("({x}).floor()"),
                            Unary::Ceil => format!("({x}).ceil()"),
                            Unary::Fract => format!("(({x}) - ({x}).floor())"),
                            Unary::Sqrt => format!("({x}).sqrt()"),
                            Unary::Sin | Unary::Cos | Unary::Exp | Unary::Log | Unary::Atan => unreachable!("handled in staged wide calls"),
                        }
                    }
                    Op::Binary(f, x, y) => {
                        use Binary::*;
                        let (x, y) = (v(x), v(y));
                        match f {
                            Add => format!("({x}) + ({y})"),
                            Sub => format!("({x}) - ({y})"),
                            Mul => format!("({x}) * ({y})"),
                            Div => format!("({x}) / ({y})"),
                            // Match `flow::lanes` NaN and -0.0/+0.0 contract across x86, ARM NEON and WASM `+simd128`.
                            Min => format!("{{ let (ax, ay) = ({x}, {y}); if ay < ax || ax.is_nan() {{ ay }} else {{ ax }} }}"),
                            Max => format!("{{ let (ax, ay) = ({x}, {y}); if ay > ax || ax.is_nan() {{ ay }} else {{ ax }} }}"),
                            Hash => format!("{runtime}::cpu::hash({x}, {y})"),
                            Lt | Le | Gt | Ge | Eq | Ne => format!(
                                "if ({x}) {} ({y}) {{ 1. }} else {{ 0. }}",
                                match f {
                                    Lt => "<",
                                    Le => "<=",
                                    Gt => ">",
                                    Ge => ">=",
                                    Eq => "==",
                                    Ne => "!=",
                                    _ => unreachable!(),
                                }
                            ),
                            Pow | Atan2 => unreachable!("handled in staged wide calls"),
                        }
                    }
                    Op::Select(c, x, y) => format!("if {} != 0. {{ {} }} else {{ {} }}", v(c), v(x), v(y)),
                    Op::Dice(k, of) => {
                        let first = *dice_done.entry(of).or_insert_with(|| {
                            writeln!(out, "        let d{i} = {runtime}::cpu::dice([{}, {}, {}], {});", v(of[0]), v(of[1]), v(of[2]), v(of[3])).unwrap();
                            i
                        });
                        format!("d{first}[{k}]")
                    }
                    _ => unreachable!("handled in staged calls or no line"),
                };
                writeln!(out, "        let v{i}: f32 = {said};").unwrap();
                if kept[i] {
                    writeln!(out, "        k{i}[l] = v{i};").unwrap();
                }
            }
            out += "    }\n";
        }
        for i in (0..p.ops.len()).filter(|i| stage[*i] == s && called(&p.ops[*i])) {
            let v = |r: usize| {
                constant(r).map(|c| format!("[{c}; N]")).unwrap_or_else(|| {
                    if let Op::Input(n) = p.ops[r] {
                        format!("a[{n}]")
                    } else {
                        format!("k{r}")
                    }
                })
            };
            match p.ops[i] {
                Op::Unary(f, x) => {
                    let f = format!("{f:?}").to_lowercase();
                    writeln!(out, "    let k{i}: [f32; N] = {runtime}::wide::{f}({});", v(x)).unwrap();
                }
                Op::Binary(f, x, y) => {
                    let f = format!("{f:?}").to_lowercase();
                    writeln!(out, "    let k{i}: [f32; N] = {runtime}::wide::{f}({}, {});", v(x), v(y)).unwrap();
                }
                Op::Noise([x, y, z]) => {
                    writeln!(out, "    let k{i}: [f32; N] = {runtime}::cpu::noises([{}, {}, {}]);", v(x), v(y), v(z)).unwrap();
                }
                Op::Cells(lane, of) => {
                    let first = *cells_done.entry(of).or_insert_with(|| {
                        writeln!(out, "    let c{i}: [[f32; N]; 3] = {runtime}::cpu::cellses([{}, {}, {}]);", v(of[0]), v(of[1]), v(of[2])).unwrap();
                        i
                    });
                    writeln!(out, "    let k{i}: [f32; N] = c{first}[{lane}];").unwrap();
                }
                _ => unreachable!("not called"),
            }
        }
    }
    let given: Vec<String> = p
        .outputs
        .iter()
        .map(|o| {
            constant(*o).map(|c| format!("[{c}; N]")).unwrap_or_else(|| {
                if let Op::Input(n) = p.ops[*o] {
                    format!("a[{n}]")
                } else {
                    format!("k{o}")
                }
            })
        })
        .collect();
    out + &format!("    [{}]\n}}\n", given.join(", "))
}

/// Emit a complete, compile-ready AOT Rust module for one or more compiled `.ax` functions (batch `<const N: usize>` + single-point `_1` wrappers).
/// Target-agnostic: compiles to x86-64 AVX2, ARM64 NEON, or WebAssembly `+simd128` via standard `rustc`/LLVM.
pub fn module_rust(module: &str, funcs: &[(&str, &Program)]) -> String {
    module_rust_with(module, funcs, "::ax_lang")
}

/// Same as [`module_rust`], letting the caller choose the runtime crate path (e.g. `"::ax_lang"` for standalone code).
pub fn module_rust_with(module: &str, funcs: &[(&str, &Program)], runtime: &str) -> String {
    let mut out = format!(
        "//! Ahead-of-time compiled `.ax` module `{module}` (runtime: `{runtime}`).\n\
         //! Call `<name>::<8>(&lanes)` for SIMD batches (AVX2 / NEON / WASM `+simd128`) or `<name>_1(&args)` for single points.\n\n"
    );
    let mut taken: HashSet<_> = funcs.iter().map(|(name, _)| batch_name(name)).collect();
    for (name, prog) in funcs {
        let takes: usize = prog.inputs.iter().map(|i| i.1).sum();
        let gives = prog.outputs.len();
        out += &rust_with(name, prog, runtime);
        let batch = batch_name(name);
        let mut point = format!("{batch}_1");
        while !taken.insert(point.clone()) {
            point.push('_');
        }
        if batch != *name || point != format!("{name}_1") {
            writeln!(out, "// .ax {name} -> {batch} (batch), {point} (point)").unwrap();
        }
        writeln!(
            out,
            "#[inline]\npub fn {point}(a: &[f32; {takes}]) -> [f32; {gives}] {{\n    self::{batch}::<1>(&a.map(|v| [v])).map(|v| v[0])\n}}\n"
        )
        .unwrap();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::flow::Module;

    #[test]
    fn rust_keywords_and_point_wrappers_cannot_hide_batch_functions() {
        let m = Module::plain("func move(x float) float { return x*2 }").unwrap();
        let p = m.program("move").unwrap();
        let names = ["move", "ax_fn_move", "a", "a_1", "a_1_", "self", "gen"];
        let code = module_rust("names", &names.map(|name| (name, &p)));
        let exports: HashSet<_> = code.lines().filter_map(|line| line.strip_prefix("pub fn "))
            .map(|s| s.split(['<', '(']).next().unwrap()).collect();
        assert_eq!(exports.len(), names.len() * 2, "{code}");
        for name in ["ax_fn_move", "ax_fn_ax_fn_move", "a", "a_1", "a_1_", "ax_fn_self", "ax_fn_gen"] {
            assert!(exports.contains(name) && code.contains(&format!("self::{name}::<1>")), "{code}");
        }
        assert!(exports.contains("a_1__"), "{code}");
    }

    #[test]
    fn aot_rust_keeps_noise_and_deduplicated_cells_compact() {
        let noise_ax = include_str!("../../../../stdlib/noise.ax").replacen("module noise", "", 1);
        let src = format!(
            "{noise_ax}\n\
             func sample(p vec3) vec3 {{\n\
                 n := noise(p * 0.5)\n\
                 c := cells(p * 0.25)\n\
                 return vec3(n + c.x, c.y - c.x, c.z)\n\
             }}"
        );
        let m = Module::plain(&src).unwrap();
        let prog = m.program("sample").unwrap();
        let code = module_rust("demo", &[("sample", &prog)]);
        assert_eq!(code.matches("::ax_lang::cpu::noises(").count(), 1, "{code}");
        assert_eq!(code.matches("::ax_lang::cpu::cellses(").count(), 1, "cells should be called once:\n{code}");
        assert!(code.contains("pub fn sample<const N: usize>(a: &[[f32; N]; 3]) -> [[f32; N]; 3]"), "{code}");
        assert!(code.contains("pub fn sample_1(a: &[f32; 3]) -> [f32; 3]"), "{code}");
        assert!(code.lines().count() < 60, "expected compact AOT output without 1000-op noise expansion, got {} lines:\n{code}", code.lines().count());
    }

    #[test]
    fn aot_rust_emits_portable_nan_safe_min_and_max() {
        let m = Module::plain("func bounds(a, b float) vec2 { return vec2(min(a, b), max(a, b)) }").unwrap();
        let prog = m.program("bounds").unwrap();
        let code = rust("bounds", &prog);
        assert!(code.contains("if ay < ax || ax.is_nan()") && code.contains("if ay > ax || ax.is_nan()"), "{code}");
        assert!(!code.contains(".min(") && !code.contains(".max("), "{code}");
    }
}
