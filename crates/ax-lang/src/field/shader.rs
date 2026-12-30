//! Tell a scalar register program to a card, line by line, in GLSL, HLSL or WGSL. What cards do otherwise at the edges is told by the words of edge.rs.
use super::{thrift, edge::{counted, number, product, rooted, words, Tongue::{self, Glsl, Hlsl, Wgsl}, Word}, Binary, Op, Program, Unary};
use std::{collections::HashMap, fmt::Write};

/// What stands behind a branch has to be worth this many sums.
const BRANCH: u32 = 60;

/// The caller supplies the stage, version, uniform bindings and invocation of ax_field.
pub fn glsl(p: &Program) -> String { told(p, Glsl, false) }

/// Arguments and vector component order are identical to GLSL and CPU evaluation.
pub fn hlsl(p: &Program) -> String { told(p, Hlsl, false) }

/// The same, but dials are read from `float4 ax_dials[]`, wherever they stand now.
pub fn hlsl_live(p: &Program) -> String { told(p, Hlsl, true) }

/// A program without a head: the functions it asks for, its lines, and the names of what it gives.
pub struct Listing { pub words: String, pub lines: String, pub gives: Vec<String> }

/// ax_over can change the quotient only when both operands are integers.
/// Keep its precise division even when the integer check is unreachable.
fn narrow_quotients(p: &Program, counted: &mut [bool], precise: &mut [bool]) {
    use super::source::tiles::interval::{self, On::Card, Range};
    use Binary::{Add, Div, Mul, Sub};

    let Some(last) = p.ops.iter().zip(counted.iter()).rposition(|(op, &asked)| asked && matches!(op, Op::Binary(Div, ..))) else { return };
    let fractional = |r: Range| r.is_some_and(|[lo, hi]| lo.ceil() > hi.floor());
    let mut bounds: Vec<Range> = Vec::with_capacity(last + 1);
    for (i, &op) in p.ops[..=last].iter().enumerate() {
        let r = match op {
            // span includes zero if the card could flush a subnormal.
            Op::Const(v) => interval::span(v, v),
            Op::Dice(..) => Some([0., 1.]),
            Op::Binary(f @ (Add | Sub | Mul), a, b) => bounds[a].zip(bounds[b])
                .and_then(|(x, y)| interval::binary(f, x, y, a == b, Card)),
            Op::Binary(Div, a, b) if counted[i] && (fractional(bounds[a]) || fractional(bounds[b])) => {
                counted[i] = false;
                precise[i] = true;
                None
            }
            // Even a dial with a fractional default can be set to an integer.
            _ => None,
        };
        bounds.push(r);
    }
}

/// Only what an output asks for, register `n` as `ax_vn`. `input`: how the n-th number it takes is read there; `dial`: how a dial is, or the number it stands at.
/// What only one side of a choice asks for stands behind a branch, once it is worth more than a card loses by taking one.
pub fn listing(p: &Program, t: Tongue, input: &dyn Fn(usize) -> String, dial: &dyn Fn(u16, f32) -> String) -> Listing { listing_at(p, t, input, dial, BRANCH) }
/// `least`: how many sums a row has to be worth to stand behind a branch.
pub fn listing_at(p: &Program, t: Tongue, input: &dyn Fn(usize) -> String, dial: &dyn Fn(u16, f32) -> String, least: u32) -> Listing {
    let lazy = thrift::lazy(p, least);
    let p = &lazy.program;
    // Exclusive last read. Zero is dead. A value read by a later guard
    // or returned from the function must survive the closing brace too.
    let mut last = vec![0; p.ops.len()];
    for &o in &p.outputs { last[o] = p.ops.len() + 1 }
    for i in (0..p.ops.len()).rev() {
        if last[i] == 0 { continue }
        for r in p.ops[i].reads().chain(lazy.waits[i].iter().map(|g| g.0)) {
            if last[r] == 0 { last[r] = i + 1 }
        }
    }
    // A dead branch's condition need not be declared. Visit only rows with a live body, once in order.
    let mut rows = thrift::rows(&lazy.waits).into_iter().filter(|r| last[r.clone()].iter().any(|&k| k != 0)).peekable();
    let (mut counted, mut rooted) = (counted(p), rooted(p));
    if t == Hlsl { narrow_quotients(p, &mut counted, &mut rooted) }
    let (set, three) = match t { Wgsl => ("let", "vec3<f32>"), Hlsl => ("float", "float3"), Glsl => ("float", "vec3") };
    let vec = if t == Wgsl { "let" } else { three };
    let mut out = String::with_capacity(64 + p.ops.len() * 34);
    let mut used: Vec<Word> = vec![];
    // The three numbers of a cell, and of a throw, come at once.
    let mut thrown: HashMap<(bool, [usize; 4]), usize> = HashMap::new();
    let mut close = None;
    for (i, op) in p.ops.iter().enumerate() {
        if close == Some(i) { out += "    }\n"; close = None }
        if let Some(r) = rows.next_if(|r| r.start == i) {
            let end = r.end;
            close = Some(end);
            for k in r.filter(|k| last[*k] > end) { writeln!(out, "{}", if t == Wgsl { format!("    var ax_v{k}: f32 = 0.0;") } else { format!("    {}{set} ax_v{k} = 0.0;", if rooted[k] { "precise " } else { "" }) }).unwrap() }
            let when: Vec<String> = lazy.waits[i].iter().map(|(c, want)| format!("ax_v{c} {} 0.0", if *want { "!=" } else { "==" })).collect();
            writeln!(out, "    {}if ({}) {{", if t == Hlsl { "[branch] " } else { "" }, when.join(" && ")).unwrap();
        }
        if last[i] == 0 { continue }
        let mut word = |w: Word| { if !used.contains(&w) { used.push(w) } w.name() };
        let v = |r: usize| format!("ax_v{r}");
        let said = match *op {
            Op::Input(k) => input(k),
            Op::Const(x) => number(t, x),
            Op::Dial(k, x) => dial(k, x),
            Op::Unary(f, a) => {
                use Unary::*;
                let a = v(a);
                match f {
                    Neg => format!("-({a})"), Abs => format!("abs({a})"), Floor => format!("floor({a})"), Ceil => format!("ceil({a})"), Fract => format!("{a} - floor({a})"), Sqrt => format!("sqrt({a})"),
                    Sin => format!("clamp(sin({a}), -1.0, 1.0)"), Cos => format!("clamp(cos({a}), -1.0, 1.0)"), Exp => format!("exp({a})"), Log => format!("log({a})"), Atan => format!("atan({a})"),
                }
            }
            Op::Binary(f, a, b) => {
                use Binary::*;
                let power = if let (Pow, Op::Const(by)) = (f, p.ops[b]) { product(&v(a), by) } else { None };
                let (a, b) = (v(a), v(b));
                match f {
                    Add => format!("{a} + {b}"), Sub => format!("{a} - {b}"), Mul => format!("{a} * {b}"),
                    Div if counted[i] => format!("{}({a}, {b})", word(Word::Over)),
                    Div => format!("{a} / {b}"),
                    Min => format!("min({a}, {b})"), Max => format!("max({a}, {b})"),
                    Pow => power.unwrap_or_else(|| format!("{}({a}, {b})", word(Word::Pow))),
                    Atan2 => format!("{}({a}, {b})", word(Word::Atan2)),
                    Hash => format!("{}({a}, {b})", word(Word::Hash)),
                    Lt | Le | Gt | Ge | Eq | Ne => {
                        let sign = match f { Lt => "<", Le => "<=", Gt => ">", Ge => ">=", Eq => "==", _ => "!=" };
                        if t == Wgsl { format!("select(0.0, 1.0, {a} {sign} {b})") } else { format!("({a} {sign} {b}) ? 1.0 : 0.0") }
                    }
                }
            }
            Op::Select(c, yes, no) if t == Wgsl => format!("select(ax_v{no}, ax_v{yes}, ax_v{c} != 0.0)"),
            Op::Select(c, yes, no) => format!("(ax_v{c} != 0.0) ? ax_v{yes} : ax_v{no}"),
            Op::Noise([x, y, z]) => format!("{}(ax_v{x}, ax_v{y}, ax_v{z})", word(Word::Noise)),
            Op::Dice(k, [x, y, z, own]) => {
                let first = *thrown.entry((true, [x, y, z, own])).or_insert_with(|| { writeln!(out, "    {vec} ax_c{i} = {}({three}(ax_v{x}, ax_v{y}, ax_v{z}), ax_v{own});", word(Word::Dice)).unwrap(); i });
                format!("ax_c{first}.{}", ["x", "y", "z"][k as usize])
            }
            Op::Cells(k, [x, y, z]) => {
                let first = *thrown.entry((false, [x, y, z, 0])).or_insert_with(|| { writeln!(out, "    {vec} ax_c{i} = {}(ax_v{x}, ax_v{y}, ax_v{z});", word(Word::Cells)).unwrap(); i });
                format!("ax_c{first}.{}", ["x", "y", "z"][k as usize])
            }
        };
        // It carries back to all that goes into the number, and WGSL has no such word.
        let same = if rooted[i] && t != Wgsl { "precise " } else { "" };
        if close.is_some_and(|end| last[i] > end) { writeln!(out, "    ax_v{i} = {said};").unwrap() } else { writeln!(out, "    {same}{set} ax_v{i} = {said};").unwrap() }
    }
    if close.is_some() { out += "    }\n" }
    Listing { words: words(t, |w| used.contains(&w)), lines: out, gives: p.outputs.iter().map(|o| format!("ax_v{o}")).collect() }
}

/// `ax_field` with its head. Local register numbers only: a variable that is renamed keeps the driver's source cache hot.
fn told(p: &Program, t: Tongue, live: bool) -> String {
    let hlsl = t == Hlsl;
    let ty = |n: usize| match (n, hlsl) {
        (9, false) => "mat3", (9, true) => "float3x3",
        (16, false) => "mat4", (16, true) => "float4x4",
        (_, true) => ["", "float", "float2", "float3", "float4"][n],
        (_, false) => ["", "float", "vec2", "vec3", "vec4"][n],
    };
    let mut components = vec![];
    for (i, (_, n)) in p.inputs.iter().enumerate() { for k in 0..*n { components.push((i, *n, k)) } }
    let input = |k: usize| {
        let (arg, width, k) = components[k];
        if width > 4 {
            // IR and GLSL address columns first. HLSL indexes and constructs by rows.
            let n = if width == 9 { 3 } else { 4 };
            let (col, row) = (k / n, k % n);
            if hlsl { format!("ax_i{arg}[{row}][{col}]") } else { format!("ax_i{arg}[{col}][{row}]") }
        } else { format!("ax_i{arg}{}", if width == 1 { "" } else { [".x", ".y", ".z", ".w"][k] }) }
    };
    let l = listing(p, t, &input, &|k, x| if live { format!("ax_dials[{}][{}]", k / 4, k % 4) } else { number(t, x) });
    let head: Vec<String> = p.inputs.iter().enumerate().map(|(i, (_, n))| format!("{} ax_i{i}", ty(*n))).collect();
    let many = p.outputs.len();
    let result = ty(many);
    let gives: Vec<&str> = (0..many).map(|i| {
        let n = match many { 9 => 3, 16 => 4, _ => 1 };
        l.gives[if hlsl && many > 4 { i % n * n + i / n } else { i }].as_str()
    }).collect();
    let gives = if many > 1 { format!("{result}({})", gives.join(", ")) } else { gives.concat() };
    format!("{}{result} ax_field({}) {{\n{}    return {gives};\n}}\n", l.words, head.join(", "), l.lines)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::cpu::Machine;

    #[test]
    fn a_divisor_between_integers_keeps_the_precise_quotient_without_the_integer_fix() {
        use Binary::{Add, Div, Mul, Sub};
        // tissue.parted asks pull for a division by middle(dice) and by its complement.
        let p = Program {
            inputs: vec![("x".into(), 1)],
            ops: vec![Op::Input(0), Op::Const(0.5), Op::Const(0.2), Op::Const(2.), Op::Const(1.),
                      Op::Dice(0, [0, 0, 0, 4]), Op::Binary(Sub, 5, 1), Op::Binary(Mul, 2, 6),
                      Op::Binary(Mul, 7, 3), Op::Binary(Add, 1, 8), Op::Binary(Sub, 4, 9),
                      Op::Binary(Div, 0, 9), Op::Binary(Div, 0, 10), Op::Binary(Div, 9, 0),
                      Op::Unary(Unary::Floor, 11), Op::Unary(Unary::Floor, 12), Op::Unary(Unary::Floor, 13)],
            outputs: vec![14, 15, 16],
        };
        for t in [Hlsl, Glsl, Wgsl] {
            let l = listing(&p, t, &|_| "x".into(), &|_, _| unreachable!());
            if t == Hlsl {
                assert!(!l.words.contains("ax_over"));
                assert_eq!(l.lines.lines().filter(|s| s.contains("precise float") && s.contains(" / ")).count(), 3);
            } else {
                assert_eq!(l.lines.matches("ax_over(").count(), 3);
            }
        }
    }

    #[test]
    fn a_quotient_leaving_a_guard_keeps_precision_on_its_outer_declaration() {
        let p = Program {
            inputs: vec![("v".into(), 2)],
            ops: vec![Op::Input(0), Op::Input(1), Op::Const(-0.75), Op::Binary(Binary::Div, 1, 2),
                      Op::Select(0, 3, 1), Op::Unary(Unary::Floor, 4)],
            outputs: vec![5],
        };
        let l = listing_at(&p, Hlsl, &|i| format!("x{i}"), &|_, _| unreachable!(), 1);
        let (before, guarded) = l.lines.split_once("[branch]").unwrap();
        assert!(before.contains("precise float ax_v3 = 0.0;"));
        assert!(guarded.contains("ax_v3 = ax_v1 / ax_v2;"));
    }

    #[test]
    fn retain_integer_fix_when_the_range_can_touch_an_integer() {
        use Binary::{Add, Div};
        for divisor in [Op::Const(41.), Op::Const(-0.), Op::Const(f32::from_bits(1)), Op::Const(f32::INFINITY),
                        Op::Const(f32::NAN), Op::Dial(0, 0.5), Op::Dice(0, [0; 4]), Op::Binary(Add, 1, 2)] {
            // The sum rounds to one, even though the real result is larger.
            let p = Program {
                inputs: vec![("x".into(), 1)],
                ops: vec![Op::Input(0), Op::Const(1.), Op::Const(f32::EPSILON * 0.25), divisor,
                          Op::Binary(Div, 0, 3), Op::Unary(Unary::Floor, 4)],
                outputs: vec![5],
            };
            assert!(hlsl_live(&p).contains(" = ax_over("), "{divisor:?}");
        }
    }

    #[test]
    fn only_the_value_leaving_a_guard_needs_a_zero_initializer() {
        let p = Program {
            inputs: vec![("v".into(), 3)],
            ops: vec![Op::Input(0), Op::Input(1), Op::Input(2), Op::Noise([0, 1, 2]),
                      Op::Unary(Unary::Abs, 3), Op::Select(0, 4, 1)],
            outputs: vec![5],
        };
        for t in [Hlsl, Glsl, Wgsl] {
            let l = listing(&p, t, &|i| format!("x{i}"), &|_, x| number(t, x));
            assert_eq!(l.lines.matches(" = 0.0;").count(), 1, "{}", l.lines);
            let body = l.lines.split_once('{').unwrap().1.split_once('}').unwrap().0;
            assert!(body.lines().any(|s| s.contains("ax_noise(") && s.contains(if t == Wgsl { "let ax_v" } else { "float ax_v" })));
        }
    }

    #[test]
    fn unused_choices_emit_neither_their_branch_nor_a_reference_to_a_dead_condition() {
        let mut p = Program {
            inputs: vec![("p".into(), 3)],
            ops: vec![Op::Input(0), Op::Input(1), Op::Input(2), Op::Const(0.),
                      Op::Binary(Binary::Gt, 0, 3), Op::Noise([0, 1, 2]), Op::Select(4, 5, 3)],
            outputs: vec![1],
        };
        for (out, live) in [(1, false), (6, true)] {
            p.outputs[0] = out;
            for t in [Hlsl, Glsl, Wgsl] {
                let l = listing(&p, t, &|i| format!("x{i}"), &|_, x| number(t, x));
                assert_eq!(l.lines.contains("if ("), live, "{}", l.lines);
                assert_eq!(l.lines.contains("ax_noise("), live, "{}", l.lines);
                assert_eq!(l.lines.matches('{').count(), l.lines.matches('}').count());
            }
        }
    }

    #[test]
    fn vector_components_and_predicates_have_the_cpu_layout_in_both_dialects() {
        let mut p = Program {
            inputs: vec![("uniform".into(), 3), ("float".into(), 1)],
            ops: vec![
                Op::Input(0), Op::Input(2), Op::Input(3), Op::Unary(Unary::Fract, 0),
                Op::Binary(Binary::Atan2, 1, 2), Op::Const(0.5),
                Op::Binary(Binary::Ge, 3, 5), Op::Select(6, 3, 4),
            ], outputs: vec![7, 4],
        };
        let mut machine = Machine::default();
        let v = machine.eval(&p, &[-0.25, 1., 2., 2.]).unwrap();
        assert_eq!(v[0], 0.75);
        assert!((v[1] - std::f32::consts::FRAC_PI_4).abs() < 1e-6);
        let g = glsl(&p);
        let h = hlsl(&p);
        for code in [&g, &h] {
            assert!(code.contains("ax_v1 = ax_i0.z;"));
            assert!(code.contains("ax_v2 = ax_i1;"));
            assert!(code.contains("ax_v3 = ax_v0 - floor(ax_v0);") && code.contains("ax_v4 = ax_atan2(ax_v1, ax_v2);"));
            assert!(code.contains("(ax_v3 >= ax_v5) ? 1.0 : 0.0;"));
            assert!(code.contains("(ax_v6 != 0.0) ? ax_v3 : ax_v4;"));
        }
        assert!(g.contains("vec2 ax_field(vec3 ax_i0, float ax_i1)"));
        assert!(g.contains("return vec2(ax_v7, ax_v4);"));
        assert!(h.contains("float2 ax_field(float3 ax_i0, float ax_i1)"));
        assert!(h.contains("return float2(ax_v7, ax_v4);"));
        p.inputs[0].0 = "world".to_string();
        assert_eq!(glsl(&p), g);
        assert_eq!(hlsl(&p), h);
    }

    #[test]
    fn internal_matrix_functions_translate_column_order_to_hlsl_rows() {
        let p = Program {
            inputs: vec![("m".into(), 9)],
            ops: (0..9).map(Op::Input).collect(),
            outputs: (0..9).collect(),
        };
        let g = glsl(&p);
        let h = hlsl(&p);
        assert!(g.contains("ax_v1 = ax_i0[0][1];") && g.contains("return mat3(ax_v0, ax_v1, ax_v2,"));
        assert!(h.contains("ax_v1 = ax_i0[1][0];") && h.contains("return float3x3(ax_v0, ax_v3, ax_v6,"));
    }

    #[test]
    fn a_cell_is_asked_once_for_its_three_numbers_and_the_unasked_are_left_out() {
        let p = Program { inputs: vec![("p".into(), 3)], ops: vec![Op::Input(0), Op::Input(1), Op::Input(2), Op::Cells(0, [0, 1, 2]), Op::Cells(1, [0, 1, 2]), Op::Noise([0, 1, 2]), Op::Unary(Unary::Exp, 0)], outputs: vec![4, 3, 5] };
        let h = hlsl(&p);
        assert_eq!((h.matches("= ax_cells(").count(), h.matches("= ax_noise(").count(), h.matches("exp(").count()), (1, 1, 0), "{h}");
        assert!(h.find("float ax_hash(").unwrap() < h.find("float ax_noise(").unwrap());
    }
}
