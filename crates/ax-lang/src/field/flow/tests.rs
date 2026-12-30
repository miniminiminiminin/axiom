//! What the newer reader makes of a text held against the older compiler and against the same by hand. Bits, not nearly.
use super::{
    bridge,
    ir::{Bin, Kind},
    lanes,
    module::Module,
    shade,
};
use crate::field::{
    cpu::Machine,
    run,
    source::Source,
};
use std::collections::HashMap;

#[test]
fn receiver_calls_compose_fields_lists_and_generic_functions() {
    let m = Module::plain(r#"
struct Lock { tip vec3 }
func moveTip(h Lock, delta vec3) Lock { h.tip += delta
    return h }
func twice<T>(a T) [2]T { return []T{a,a} }
func literal() float { return 1.5.max(2.max(0)) }
func delta(x float) vec2 {
    a := Lock{tip:vec3(x,0,4)}
    b := a.moveTip(vec3(1,2,3))
          .twice()[1]
          .moveTip(vec3(1))
          .tip.xy
    return b-a.tip.xy
}"#).unwrap();
    let mut cpu = Machine::default();
    assert_eq!(cpu.eval(&m.program("delta").unwrap(), &[8.]).unwrap(), &[2.,3.]);
    assert_eq!(cpu.eval(&m.program("literal").unwrap(), &[]).unwrap(), &[2.]);
    assert!(Module::plain("func bad(x float) float { return x.min() }").is_err());
}

#[test]
fn list_literals_infer_a_fixed_outer_dimension() {
    let source = r#"
func last<N>(p [N]vec3) vec3 { return p[len(p)-1] }
func tip(x float) vec3 {
    return last([]vec3{
        vec3(0), vec3(0,1,0),
        vec3(x,2,3),
    })
}
func one() float { return [][2]float{[2]float{1,2}, [2]float{}}[0][1] }
"#;
    let m = Module::plain(source).unwrap();
    let mut cpu = Machine::default();
    assert_eq!(cpu.eval(&m.program("tip").unwrap(), &[4.]).unwrap(), &[4.,2.,3.]);
    assert_eq!(cpu.eval(&m.program("one").unwrap(), &[]).unwrap(), &[2.]);
    assert!(Module::plain("func f() float { return len([]float{}) }").unwrap_err().contains("empty list"));
    assert!(Module::plain("func f() float { return []float{vec3(2)}[0] }").is_err());
    assert!(Module::plain("func f() float { return [2]float{1}[0] }").is_err());
}

#[test]
fn inferred_and_inline_list_literals_work_inside_kernels() {
    let text = r#"
buffer seed = fill(0, 3)
kernel pick(i uint, src Buffer<float>, dst Buffer<float>) {
    w := []float{10, 20, 30}
    dst[i] = w[i] + []float{1, 2, 3}[i] + src[i]
}
dispatch pick(seed, out) over 3
"#;
    let mut m = run::Module::read(text).unwrap();
    m.run(run::Part::All).unwrap();
    assert_eq!(m.get("out"), [11., 22., 33.]);
}

fn bits(v: &[f32]) -> Vec<u32> {
    // What is no number is that whichever of its many ways it is written.
    v.iter().map(|v| if v.is_nan() { f32::NAN.to_bits() } else { v.to_bits() }).collect()
}
/// Numbers that go to all edges: signs, nothing, halves, large ones.
fn some(n: usize, seed: f32) -> Vec<f32> {
    const EDGE: [f32; 12] = [0., -0., 1., -1., 0.5, -0.5, 2., 1e-7, -3.25, 100., 4096., -7.];
    (0..n).map(|i| if i % 5 == 0 { EDGE[(i / 5 + seed as usize) % 12] } else { (lanes::dice([i as f32, seed, 3.], 1.)[0] - 0.5) * 40. }).collect()
}
fn home() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().into()
}
fn shelf(name: &str) -> Option<String> {
    ["stdlib", "examples"].iter().find_map(|d| std::fs::read_to_string(home().join(d).join(format!("{name}.ax"))).ok())
}
fn library() -> Vec<String> {
    let mut all: Vec<String> = ["stdlib", "examples"]
        .iter()
        .flat_map(|d| std::fs::read_dir(home().join(d)).into_iter().flatten().flatten())
        .map(|f| f.path())
        .filter(|p| p.extension().is_some_and(|e| e == "ax"))
        .filter_map(|p| Some(p.file_stem()?.to_str()?.to_string()))
        .collect();
    all.sort();
    all
}

#[test]
fn joint_angles_stay_inside_their_quoted_argument() {
    let text = r#"node body = beast(file="dragon")
node rig = skeleton(body=body)
node move = motion(rig=rig, fn=perform, bend="stride.knee=10;stride.elbow=30;stride.wrist=-25");
func perform(t float) vec4 { v := t + 1; return vec4(v, t, 0, 0) }"#;
    let m = Module::plain(text).unwrap();
    assert!(m.functions.contains_key("perform"));
    let graph = crate::field::graph::Plan::parse(text).unwrap();
    let node = graph.nodes.iter().find(|n| n.name == "move").unwrap();
    assert_eq!(node.args["bend"], crate::field::graph::Value::Text("stride.knee=10;stride.elbow=30;stride.wrist=-25".into()));
    for end in ["", "\nfunc f() float { return 1 }", "\r\n"] {
        let text = format!("node a = beast(file=\"open{end}");
        let bad = super::read::words(&text).unwrap_err();
        assert_eq!(bad.at, super::read::Spot { line: 1, column: 21 });
        assert!(bad.says.contains("unterminated"));
    }
}

#[test]
fn every_function_of_the_library_says_what_it_always_said() {
    let (mut functions, mut rows) = (0, 0);
    for name in library() {
        let s = Source::gather(&name, &shelf, &[]).unwrap_or_else(|e| panic!("{name}: {e}"));
        let m = Module::of(&s).unwrap_or_else(|e| panic!("{name}:\n{e}"));
        // The older compiler reads what is left of the text, also of a module in newer words.
        let (text, _) = crate::field::pipeline::split(&s.text).unwrap();
        let Ok(k) = crate::field::kernel::Module::parse(&text) else { continue };
        let plan = crate::field::graph::Plan::parse(&k.source).unwrap();
        let Some(first) = crate::field::first_entry(&plan.source) else { continue };
        let mut old = crate::field::Compiler::default();
        old.update(&plan.source, first).unwrap_or_else(|e| panic!("{name}: {e}"));
        for (f, new) in &m.functions {
            let Some(p) = old.function(f) else { continue };
            // A truth is 1 or 0 there, and these places are not.
            if new.params.iter().flat_map(|p| m.types.kinds(&p.1)).any(|k| k == Kind::Bool) {
                continue;
            }
            let takes: usize = new.params.iter().map(|p| m.types.lanes(&p.1)).sum();
            let written = bridge::program(new, &m.types, &|k| m.numbers[k as usize]).unwrap_or_else(|e| panic!("{name}.{e}"));
            for seed in 0..12 {
                let args = some(takes, seed as f32);
                let want = Machine::<1>::default().eval(p, &args).unwrap().to_vec();
                assert_eq!(bits(Machine::<1>::default().eval(&written, &args).unwrap()), bits(&want), "{name}.{f}, written out, at {args:?}");
                rows += 1;
            }
            functions += 1;
        }
    }
    assert!(functions > 100, "{functions} functions at {rows} places");
}

const NEWER: &str = "
const N = 6
const HALF = N/2
enum Way { Left, Right, Up }
struct Inner { k int, on bool }
struct Thing { at vec3, own Inner, list [3]float, way Way }

func twice<T>(x T) T { return x + x }
func total<N>(a [N]float) float { s := 0.0; for v in 0..N { s += a[v] }; return s }
func made(i int) Thing {
    t := Thing{at: vec3(i, 2*i, 0.5), own: Inner{k: i - 3, on: i % 2 == 1}, way: Way(i % 3)}
    for j in 0..3 { t.list[j] = i*10 + j }
    t.list[i % 3] = -1
    t.at.xz = vec2(t.at.z, t.at.x)
    return t
}
func first(x float) int {
    n := 0
    while x > 1 most 40 { x = x*0.5; n = n + 1; if n == 9 { break } }
    return int(n)
}
func early(x float) float {
    for i in 0..8 {
        if x < i { return i*1.5 }
        if i == 5 { continue }
        x -= 0.25
    }
    return -x
}
func which(w Way, x float) float {
    match w {
        Left { return x }
        Right, Up { x = x*2 }
    }
    return x + 1
}
func answer(x float) vec4 {
    t := made(int(abs(x)) % 7)
    return vec4(total(t.list) + which(t.way, x), float(first(x)) + early(x), dot(twice(t.at), vec3(1, 2, 3)), select(t.own.on, t.own.k, HALF))
}
";

#[test]
fn newer_words_mean_what_they_say() {
    // The same by hand.
    fn answer(x: f32) -> [f32; 4] {
        let i = (x.abs() as i32).rem_euclid(7);
        let mut list = [0, 1, 2].map(|j| (i * 10 + j) as f32);
        list[(i % 3) as usize] = -1.;
        let at = [0.5, 2. * i as f32, i as f32];
        let which = |w: i32, x: f32| if w == 0 { x } else { x * 2. + 1. };
        let mut n = 0;
        let mut y = x;
        while y > 1. && n < 40 { y *= 0.5; n += 1; if n == 9 { break } }
        let mut z = x;
        let mut early = None;
        for k in 0..8 {
            if z < k as f32 { early = Some(k as f32 * 1.5); break }
            if k == 5 { continue }
            z -= 0.25;
        }
        let e = early.unwrap_or(-z);
        let total = ((0. + list[0]) + list[1]) + list[2];
        [total + which(i % 3, x), n as f32 + e, ((at[0] + at[0]) + (at[1] + at[1]) * 2.) + (at[2] + at[2]) * 3., if i % 2 == 1 { (i - 3) as f32 } else { 3. }]
    }
    let m = Module::plain(NEWER).unwrap();
    let written = m.program("answer").unwrap();
    let xs: Vec<f32> = some(64, 5.);
    for x in &xs {
        assert_eq!(bits(Machine::<1>::default().eval(&written, &[*x]).unwrap()), bits(&answer(*x)), "at {x}");
    }
    // The older hosts are given the same in their own words.
    let s = Source::plain(NEWER).unwrap();
    assert!(s.rich.is_some() && !s.text.contains("while"));
    let old = run::Module::of(&s, &HashMap::new(), None).unwrap();
    for x in &xs {
        assert_eq!(bits(&old.ask("answer", &[*x]).unwrap()), bits(&answer(*x)), "in older words at {x}");
    }
}

#[test]
fn whole_numbers_round_down_and_never_break() {
    for a in [-7, -6, -1, 0, 1, 5, 6, i32::MAX, i32::MIN] {
        for b in [-3, -1, 0, 1, 2, 3, i32::MIN] {
            let (q, r) = (lanes::idiv(a, b), lanes::irem(a, b));
            if b == 0 {
                assert_eq!((q, r), (0, 0));
            } else if (a, b) != (i32::MIN, -1) {
                assert_eq!(q as i64, (a as i64).div_euclid(b as i64) - ((b < 0 && (a as i64).rem_euclid(b as i64) != 0) as i64), "{a}/{b}");
                assert_eq!(q as i64 * b as i64 + r as i64, a as i64, "{a}%{b}");
                assert!(r == 0 || (r < 0) == (b < 0), "{a}%{b} = {r}");
            }
        }
    }
}

#[test]
fn folded_whole_expressions_and_bounds_agree_with_the_lanes() {
    use super::ir::{Builder, Op, Un, Val};
    // Evaluate the instructions actually left in the graph, including any
    // multiply and subtraction that replaced a remainder.
    fn eval(b: &Builder, v: Val, args: [u32; 2]) -> u32 {
        let at = |v| [eval(b, v, args)];
        match b.op(v) {
            Op::Arg(k) => args[k as usize],
            Op::I(i) => i as u32,
            Op::B(t) => t as u32,
            Op::Un(f, a) => lanes::un(f, &at(a))[0],
            Op::Bin(f, a, c) => lanes::bin(f, &at(a), &at(c))[0],
            op => panic!("{op:?}"),
        }
    }
    let mut seed = 17u32;
    let mut draw = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as i32
    };
    let ends = [i32::MIN, i32::MIN + 1, -46341, -8, -5, -1, 0, 1, 4, 11, 46340, i32::MAX];
    for n in 0..4096 {
        let (x, y) = if n < ends.len().pow(2) {
            (ends[n / ends.len()], ends[n % ends.len()])
        } else {
            (draw(), draw() % 129)
        };
        let interval = |i: i32, radius| [i.saturating_sub(radius) as i64, i.saturating_add(radius) as i64];
        let [l, h] = interval(x, (n % 17) as i32);
        let [p, q] = interval(y, (n % 5) as i32);
        let mut b = Builder::new();
        let a = b.leaf(Op::Arg(0), Kind::I32);
        let z = b.leaf(Op::Arg(1), Kind::I32);
        b.within(a, l, h);
        b.within(z, p, q);
        let abs = b.un(Un::IAbs, a);
        let neg = b.un(Un::INeg, a);
        let square = b.bin(Bin::IMul, abs, abs);
        let ops = [Bin::IDiv, Bin::IRem, Bin::IEq, Bin::INe, Bin::ILt, Bin::ILe, Bin::IMin, Bin::IMax];
        let made = ops.map(|f| b.bin(f, a, z));
        for i in [l as i32, x, h as i32] {
            for j in [p as i32, y, q as i32] {
                let check = |v, expected| {
                    let got = eval(&b, v, [i as u32, j as u32]) as i32;
                    assert_eq!(got, expected, "{:?} at {i}, {j}", b.op(v));
                    if b.kind(v) == Kind::I32 {
                        let [lo, hi] = b.range(v);
                        assert!((lo..=hi).contains(&(got as i64)), "{got} outside {lo}..={hi}");
                    }
                };
                check(abs, i.wrapping_abs());
                check(neg, i.wrapping_neg());
                check(square, i.wrapping_mul(i));
                for (f, v) in ops.into_iter().zip(made) {
                    check(v, lanes::bin(f, &[i as u32], &[j as u32])[0] as i32);
                }
            }
        }
    }
}

#[test]
fn one_quotient_interval_removes_division_on_both_targets() {
    let m = Module::plain("const D = 4\nfunc bounded(x float) vec4 {\n k := clamp(int(x), -8, -5)\n return vec4(k / D, k % D, abs(k), select(k == D, 1, 0))\n}").unwrap();
    let wgsl = shade::function(&m.functions["bounded"], &m.types, "bounded", &|_| unreachable!()).unwrap();
    assert!(!wgsl.contains("ax_idiv") && !wgsl.contains("ax_irem"), "{wgsl}");
    let p = m.program("bounded").unwrap();
    assert!(!p.ops.iter().any(|op| matches!(op, crate::field::Op::Binary(crate::field::Binary::Div, _, _))));
    for x in [-9., -8., -7.25, -6., -5., -1., -0., 0., f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        let k = (x as i32).clamp(-8, -5);
        assert_eq!(Machine::<1>::default().eval(&p, &[x]).unwrap(), [-2., (k + 8) as f32, -k as f32, 0.]);
    }
}

#[test]
fn nan_at_a_loop_bound_can_put_zero_back_in_the_range() {
    let m = Module::plain("const D = 4\nfunc count(x float) float {\n s := 0.0\n for i in (max(x, 2) * 0 + 3)..D { if i == 0 { s += 1 } }\n return s\n}").unwrap();
    let p = m.program("count").unwrap();
    for x in [0., 4., f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
        assert_eq!(Machine::<1>::default().eval(&p, &[x]).unwrap(), [(x == f32::INFINITY) as u8 as f32], "{x}");
    }
}

#[test]
fn what_is_wrong_is_told_with_its_place_and_what_would_help() {
    let wrong = |body: &str| Module::plain(body).unwrap_err();
    for (text, place, says) in [
        ("const N = 3\nfunc f(x float) float { return hieght }\nfunc height() float { return N }", "module.ax:2:", "did you mean `height`"),
        ("enum W { A, B }\nfunc f(w W) float { match w { A { return 1 } }\n return 2 }", "module.ax:2:", "says nothing about B"),
        ("func f(n int) float { x := 0.0; for i in 0..n { x += i }; return x }", "module.ax:1:", "most 64"),
        ("func f(x float) float { while x > 1 { x = x/2 }; return x }", "module.ax:1:", "how often at `most`"),
        ("struct S { a int }\nfunc f(x float) S { return S{a: x} }", "module.ax:2:", "a float is no int by itself"),
        ("func f(x float) int { return 1\n x = 2 }", "module.ax:2:", "unreachable"),
        ("func f(x float) int { if x > 0 { break }\n return 1 }", "module.ax:1:", "stands in no loop"),
        ("const A = 1\nfunc f(a [4]float) float { return a[4] }", "module.ax:2:", "outside [0,4)"),
        ("enum W { A }\nkernel k(i int, to Buffer<float>) { if i > 3 { to[i] = 1 } }", "module.ax:2:", "on some ways"),
        ("enum W { A }\nkernel k(i int, to Buffer<float>) { to[i+1] = 1 }", "module.ax:2:", "scatter"),
        ("struct S { s S2 }\nstruct S2 { s S }\nconst A = 1", "module.ax:1:", "holds itself"),
        ("enum W { A }\nfunc f(x mm) mm { return x + 1 }", "module.ax:2:", "unit mismatch"),
        ("const N = N + 1\nfunc f() float { return N }", "module.ax:1:", "made of itself"),
    ] {
        let e = wrong(text);
        assert!(e.lines().any(|l| l.starts_with(place)) && e.contains(says), "{text}\n->\n{e}");
    }
    // All of them at once, none twice, however many call it.
    let e = wrong("const N = 1\nfunc a(x float) float { return gone }\nfunc b(x float) float { return a(x) + a(x) }\nfunc c(x float) float { return also }");
    assert_eq!(e.lines().filter(|l| l.starts_with("module.ax")).count(), 2, "{e}");
}

#[test]
fn loops_that_begin_or_end_at_a_float_nobody_knows() {
    let m = Module::plain("const A = 1\nfunc f(x float) vec2 {\n s := 0.0\n for i in max(x, 0)..8 most 9 { s += i % 3 }\n t := 0.0\n for i in min(x, 5)..10 most 40 { t += 1 }\n return vec2(s, t)\n}").unwrap();
    let p = m.program("f").unwrap();
    for x in [-3f32, 0., 2.5, 6., 20.] {
        let s: i32 = (x.max(0.).floor() as i32..8).map(|i| i % 3).sum();
        let t = (x.min(5.).floor() as i32..10).count() as f32;
        assert_eq!(Machine::<1>::default().eval(&p, &[x]).unwrap(), [s as f32, t], "{x}");
    }
    // The nearer of 0 and -0 is the same one on every machine.
    for (f, x, y, want) in [(Bin::Max, -0., 0., -0f32), (Bin::Max, 0., -0., 0.), (Bin::Min, 0., -0., 0.), (Bin::Max, f32::NAN, 1., 1.), (Bin::Min, 1., f32::NAN, 1.)] {
        assert_eq!(lanes::bin::<1>(f, &[f32::to_bits(x)], &[f32::to_bits(y)])[0], want.to_bits(), "{f:?} {x} {y}");
        assert_eq!(lanes::bin::<16>(f, &[f32::to_bits(x); 16], &[f32::to_bits(y); 16]), [want.to_bits(); 16]);
    }
}

#[test]
fn whoever_has_left_does_not_do_the_rest() {
    let m = Module::plain("enum Way { Left, Right }\nstruct P { at, vel vec2 }\nfunc f(x float) float { if x > 1 { return 1 } else if x > 0 { return 2 }\n return 3 }\nfunc g(w Way) float { match w { Left { return 1 } Right { return 2 } } }\nfunc h(x float) float { return g(select(x > 0, Way.Left, Way.Right)) }\nfunc p(x float) vec2 {\n s := P{at: vec2(x, 0), vel: vec2(1, 2)}\n for i in 0..4 { s.at += s.vel }\n return s.at\n}\nfunc pick<T>(a, b T) T { return b }\nfunc q(x float) float { best := int(x)\n best = pick(0, best)\n return best }").unwrap();
    let ask = |f: &str, x: f32| Machine::<1>::default().eval(&m.program(f).unwrap(), &[x]).unwrap().to_vec();
    for (x, want) in [(2., 1.), (0.5, 2.), (-1., 3.)] {
        assert_eq!(ask("f", x), [want], "{x}");
    }
    assert_eq!((ask("h", 1.), ask("h", -1.)), (vec![1.], vec![2.]));
    assert_eq!((ask("p", 3.), ask("q", 2.)), (vec![7., 8.], vec![2.]));
}

#[test]
fn a_kernel_may_return_out_of_a_loop_and_go_round_a_hundred_times() {
    let text = "const N = 4\nbuffer a = [0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]\nkernel first(i int, a Buffer<float>, to Buffer<float>) {\n for j in 0..4 { if a[i*4 + j] > 0 { to[i] = j\n return } }\n to[i] = -1\n}\nkernel long(i int, a Buffer<float>, to Buffer<float>) { s := 0.0\n for j in 0..100 { s += a[j % 16] }\n to[i] = s + i }\ndispatch first(a, found) over N\ndispatch long(a, sums) over N\n";
    let mut m = run::Module::read(text).unwrap();
    m.run(run::Part::All).unwrap();
    assert_eq!(m.get("found"), [-1., 2., -1., -1.]);
    // 6 and 7 of every 16, a hundred of them.
    assert_eq!(m.get("sums"), [12., 13., 14., 15.]);
    let half = "const N = 4\nkernel k(i int, a Buffer<float>, to Buffer<float>) { for j in 0..3 { if a[j] > 1 { to[i] = a[j] } } }";
    assert!(Module::plain(half).unwrap_err().contains("on some ways"));
}

/// Loops stay loops for a browser, a cell is thrown by the same words as everywhere, and a dial is left for whoever puts the function in.
#[test]
fn a_function_for_browsers_is_short_and_asks_only_for_what_it_uses() {
    let s = Source::plain("dial wide = 3\nfunc f(p vec3, own float) vec2 {\n s := 0\n for i := 0; i < 27; i++ { d := dice(floor(p) + i, own)\n if d.x > 0.5 { s = s + d.y*wide } }\n return vec2(s, atan2(p.y, p.x)) }").unwrap();
    let t = shade::alone(&s, "f", "ax_field").unwrap();
    assert!(t.contains("fn ax_field(a0: vec3<f32>, a1: f32) -> vec2<f32> {") && t.contains("ax_dial_0") && t.contains("for (var"), "{t}");
    assert_eq!((t.matches("fn ax_dice(").count(), t.matches("fn ax_atan2(").count(), t.matches("fn ax_pow(").count()), (1, 1, 0), "{t}");
    assert_eq!(t.matches("ax_dice(vec3<f32>(").count(), 1, "dice should be called once per block:\n{t}");
    assert!(t.lines().count() < 60, "{t}");
    assert!(shade::alone(&s, "g", "ax_field").is_err());
}

/// Newer words (`const`, `struct`, `for in`, `+=`, `continue`) plus `noise`/`cells` compile from ONE `Body` to compact, loop-preserving HLSL AND WGSL AND scalar `Program` with zero 25x blowup.
#[test]
fn single_ir_keeps_loops_noise_and_cells_in_both_hlsl_and_wgsl() {
    let noise_ax = include_str!("../../../../../stdlib/noise.ax").replacen("module noise", "", 1);
    let src = format!(
        "{noise_ax}\n\
         const OCTAVES = 6\n\
         dial gain = 0.5\n\
         struct Sample {{ v float, edge float }}\n\
         func rich_pattern(p vec3) vec2 {{\n\
             s := Sample{{v: 0.0, edge: 0.0}}\n\
             amp := 1.0\n\
             q := p\n\
             for i in 0..OCTAVES {{\n\
                 if i == 3 {{ continue }}\n\
                 s.v += noise(q) * amp\n\
                 c := cells(q * 0.5)\n\
                 s.edge += (c.y - c.x) * amp + c.z * 0.1\n\
                 q = q * 2.0 + 3.1\n\
                 amp *= gain\n\
             }}\n\
             return vec2(s.v, s.edge)\n\
         }}"
    );
    let s = Source::plain(&src).unwrap();
    let m = Module::of(&s).unwrap();
    let hlsl = shade::among_hlsl(&m, "rich_pattern", "ax_field", true).unwrap();
    let wgsl = shade::among(&m, "rich_pattern", "ax_field").unwrap();
    // Both backends keep the loop, emit single ax_noise / deduplicated ax_cells calls, and stay tiny (< 80 lines, not thousands).
    assert!(hlsl.contains("[loop] for (uint ") && hlsl.contains("ax_noise(") && hlsl.contains("ax_cells(") && hlsl.contains("ax_dials[0][0]"), "{hlsl}");
    assert!(wgsl.contains("for (var ") && wgsl.contains("ax_noise(") && wgsl.contains("ax_cells(") && wgsl.contains("ax_dial_0"), "{wgsl}");
    assert_eq!(hlsl.matches("= ax_cells(").count(), 1, "cells should be deduplicated in HLSL:\n{hlsl}");
    assert_eq!(wgsl.matches("= ax_cells(").count(), 1, "cells should be deduplicated in WGSL:\n{wgsl}");
    assert!(hlsl.lines().count() < 100 && wgsl.lines().count() < 100, "hlsl={} wgsl={}", hlsl.lines().count(), wgsl.lines().count());
    // Scalar Program keeps Op::Noise and Op::Cells instead of expanding 300/700 ops, and agrees bit-for-bit with the older compiler.
    let prog = m.program("rich_pattern").unwrap();
    assert!(prog.ops.iter().any(|op| matches!(op, crate::field::Op::Noise(_))), "expected Op::Noise in Program");
    assert!(prog.ops.iter().any(|op| matches!(op, crate::field::Op::Cells(..))), "expected Op::Cells in Program");
    let old = run::Module::of(&s, &HashMap::new(), None).unwrap();
    for seed in 0..16 {
        let args = some(3, seed as f32 + 11.);
        assert_eq!(
            bits(Machine::<1>::default().eval(&prog, &args).unwrap()),
            bits(&old.ask("rich_pattern", &args).unwrap()),
            "mismatch at {args:?}"
        );
    }
}

#[test]
fn hlsl_loop_carries_under_sqrt_keep_precise_qualifier() {
    let src = "func f(a, b float) float {\n acc := a * a - b * b\n for i in 0..30 {\n  acc = acc + sqrt(acc) * 0.01 - b * b * 0.001 + a * a * 0.001\n }\n return sqrt(acc)\n}\n";
    let m = Module::plain(src).unwrap();
    let hlsl = shade::among_hlsl(&m, "f", "ax_field", false).unwrap();
    assert!(hlsl.contains("precise float v") && hlsl.contains("precise float t"), "expected precise on loop carry and step temp:\n{hlsl}");
}

#[test]
fn lend_does_not_confuse_custom_noise_or_cells_functions_with_canonical_grain() {
    // Custom `noise` and `cells` in older words alongside a newer-word caller (`for in`) must keep their custom semantics, not fold to canonical `noise.ax`.
    let src = "\
func noise(p vec3) float { return p.x * 3.0 + p.y }
func cells(p vec3) vec3 { return p * 2.0 }
func custom_caller(p vec3) float {
    acc := 0.0
    for i in 0..3 {
        c := cells(p + float(i))
        acc += noise(c)
    }
    return acc
}
";
    let s = Source::plain(src).unwrap();
    let m = Module::of(&s).unwrap();
    let prog = m.program("custom_caller").unwrap();
    assert!(!prog.ops.iter().any(|op| matches!(op, crate::field::Op::Noise(_) | crate::field::Op::Cells(..))), "custom functions must not fold to canonical grain");
    let old = run::Module::of(&s, &HashMap::new(), None).unwrap();
    let p = [1.5f32, -2.0, 0.5];
    assert_eq!(bits(Machine::<1>::default().eval(&prog, &p).unwrap()), bits(&old.ask("custom_caller", &p).unwrap()));
}

#[test]
fn cross_variable_hessian_matches_analytical_second_partials() {
    let src = "\
module cross_h
dial k = 2.0
func f2(x float) float { return x*x*k + 3.0*x*k*k }
func f3(p vec2, z float) float { return p.x*p.x*p.y + p.y*z*z + 5.0*p.x*z }
derive H2 = hessian(f2, x, dial.k)
derive H3 = hessian(f3, p, z)
";
    let s = Source::plain(src).unwrap();
    assert!(s.faults().is_empty(), "{:?}", s.faults());
    let m = Module::of(&s).unwrap();
    let old = run::Module::of(&s, &HashMap::new(), None).unwrap();

    // f2(x) = k*x^2 + 3*k^2*x at x=4, k=2:
    // f_xx = 2k = 4, f_xk = 2x + 6k = 20, f_kk = 6x = 24.
    let h2 = Machine::<1>::default().eval(&m.program("H2").unwrap(), &[4.0]).unwrap().to_vec();
    assert_eq!(h2, vec![4.0, 20.0, 20.0, 24.0]);
    assert_eq!(old.ask("H2", &[4.0]).unwrap(), vec![4.0, 20.0, 20.0, 24.0]);
    assert_eq!(old.ask("H2_ok", &[4.0]).unwrap(), vec![1.0]);

    // f3((x, y), z) = x^2*y + y*z^2 + 5*x*z at p=(2, 3), z=4:
    // [f_xx=6, f_yx=4, f_zx=5, f_xy=4, f_yy=0, f_zy=8, f_xz=5, f_yz=8, f_zz=6].
    let want3 = vec![6.0, 4.0, 5.0, 4.0, 0.0, 8.0, 5.0, 8.0, 6.0];
    let h3 = Machine::<1>::default().eval(&m.program("H3").unwrap(), &[2.0, 3.0, 4.0]).unwrap().to_vec();
    assert_eq!(h3, want3);
    assert_eq!(old.ask("H3", &[2.0, 3.0, 4.0]).unwrap(), want3);

    // Reject duplicate variables, numeric seeds, and >4 total Hessian scalar components.
    assert!(Source::plain("func f(p vec2) float { return p.x*p.y }\nderive H = hessian(f, p, p.x)").is_err());
    assert!(Source::plain("func f(p vec2) float { return p.x*p.y }\nderive H = hessian(f, p, 1.0)").is_err());
    assert!(Source::plain("func f(a vec3, b vec2) float { return a.x*b.x }\nderive H = hessian(f, a, b)").is_err());
}

#[test]
fn derivative_calls_ignore_swizzles_locals_and_loop_counters() {
    let src = "\
func f(p vec2) float {
    var g float = p.x*p.x*p.y
    for i in 0..1 { g += float(i) }
    return g
}
derive x = grad(f,p.x)
derive g = grad(f,p.y)
derive i = hessian(f,p)
func next(p vec2) float { var a float = g(p); return a+x(p) }
func inspect(p vec2) float { return next(p)+i(p)[0].y }
";
    let s = Source::plain(src).unwrap();
    let m = Module::of(&s).unwrap();
    let old = run::Module::of(&s, &HashMap::new(), None).unwrap();
    // At (3,4), the two slopes are 24 and 9, and the mixed partial is 6.
    assert_eq!(Machine::<1>::default().eval(&m.program("inspect").unwrap(), &[3., 4.]).unwrap(), &[39.]);
    assert_eq!(old.ask("inspect", &[3., 4.]).unwrap(), [39.]);
}

#[test]
fn bare_nullary_derivatives_still_delay_transitive_callers() {
    let src = "\
dial gain = 2
func f() float { return gain*gain }
derive g = grad(f,dial.gain)
func plus() float { var out float = g; return out+1 }
func look(x float) float { var a float = plus; return a+x }
";
    let s = Source::plain(src).unwrap();
    let old = run::Module::of(&s, &HashMap::new(), None).unwrap();
    assert_eq!(old.ask("look", &[3.]).unwrap(), [8.]);
}

#[test]
fn derivative_inputs_stay_unchanged_before_lowering() {
    for (function, request, changed) in [
        ("f(x float) float { x += 1; return x*x }", "grad(f,x)", "x"),
        ("f(x,y float) float { for j in 0..2 { if x>0 { y += 1 } }; return x*x*y }", "hessian(f,x,y)", "y"),
        ("f(p vec2) float { p.x = p.y; return p.x*p.y }", "grad(f,p)", "p"),
        ("f(p vec2) float { p[0] *= 2; return p.x*p.y }", "grad(f,p.x)", "p"),
    ] {
        let err = Source::plain(&format!("func {function}\nderive g = {request}")).unwrap_err();
        assert!(err.contains(&format!("module.ax:2: `{changed}` is assigned locally")), "{err}");
    }
    let s = Source::plain("func f(x,y float) float { y += 1; return x*y }\nderive g = grad(f,x)").unwrap();
    let old = run::Module::of(&s, &HashMap::new(), None).unwrap();
    assert_eq!(old.ask("g", &[3., 4.]).unwrap(), [5.]);
}

#[test]
fn newer_words_can_both_be_differentiated_and_call_derivatives() {
    let src = "\
const STEPS = 4
dial gain = 0.5
struct Pair { a, b float }

func energy(x, y float) float {
    var acc float = 0.0
    p := Pair{a: x, b: y}
    for k in 0..STEPS {
        w := float(k + 1)
        acc += w * (p.a * p.a * p.b + gain * p.b * p.b)
    }
    return acc
}

derive gx = grad(energy, x)
derive hxy = hessian(energy, x, y)

func inspect(x, y float) vec3 {
    var sum_gx float = 0.0
    for i in 0..2 {
        sum_gx += gx(x + float(i), y)
    }
    m := hxy(x, y)
    cross := m[0].y
    ok := select(hxy_ok(x, y), 1.0, 0.0)
    return vec3(sum_gx, cross, ok)
}
";
    let s = Source::plain(src).unwrap();
    assert!(s.faults().is_empty() && s.refused.is_empty(), "faults={:?} refused={:?}", s.faults(), s.refused);
    let m = Module::of(&s).unwrap();
    let old = run::Module::of(&s, &HashMap::new(), None).unwrap();

    // sum_{k=1..4} k = 10, so energy(x, y) = 10 * (x^2 * y + 0.5 * y^2).
    // gx(x, y) = 20 * x * y; d²energy/(dx dy) = 20 * x.
    // At (x=3, y=2): sum_gx = gx(3,2) + gx(4,2) = 120 + 160 = 280; cross = 20 * 3 = 60; ok = 1.
    let got_flow = Machine::<1>::default().eval(&m.program("inspect").unwrap(), &[3.0, 2.0]).unwrap().to_vec();
    let got_old = old.ask("inspect", &[3.0, 2.0]).unwrap();
    for got in [&got_flow, &got_old] {
        assert!((got[0] - 280.0).abs() < 1e-4, "{got:?}");
        assert!((got[1] - 60.0).abs() < 1e-4, "{got:?}");
        assert_eq!(got[2], 1.0);
    }
}


#[test]
fn cuda_emitter_preserves_loops_noise_cells_and_dials_for_stdlib() {
    use super::cuda;

    let check_balanced = |label: &str, code: &str| {
        assert!(code.contains("#pragma once"), "{label}: missing #pragma once");
        assert_eq!(code.matches('{').count(), code.matches('}').count(), "{label}: unbalanced braces");
        assert_eq!(code.matches('(').count(), code.matches(')').count(), "{label}: unbalanced parens");
    };

    // 1. geology.ax (`stratified_chip` using `noise`, `stone`, `petrology`, `fracture`).
    let geo_src = Source::gather("geology", &shelf, &[]).unwrap();
    let (n_chip, chip_cuh) = cuda::emit_module("geology", &geo_src, Some("stratified_chip")).unwrap();
    assert_eq!(n_chip, 1);
    check_balanced("geology.stratified_chip", &chip_cuh);
    assert!(chip_cuh.contains("= ax_noise(") || chip_cuh.contains("= ax_cells("), "{chip_cuh}");

    // 2. Verify `ax_cells` scoped deduplication when reading .x, .y, .z together.
    let noise_ax = include_str!("../../../../../stdlib/noise.ax").replacen("module noise", "", 1);
    let cells_src = Source::plain(&format!(
        "{noise_ax}\nfunc cell_probe(p vec3) vec3 {{ c := cells(p * 0.5); return vec3(c.x + noise(p), c.y - c.x, c.z) }}\n"
    ))
    .unwrap();
    let cells_cuh = cuda::alone(&cells_src, "cell_probe").unwrap();
    check_balanced("cell_probe", &cells_cuh);
    assert_eq!(cells_cuh.matches("= ax_cells(").count(), 1, "ax_cells should be deduplicated:\n{cells_cuh}");

    // 3. automata.ax (`dermal_furrows` and whole-module `automata`).
    let auto_src = Source::gather("automata", &shelf, &[]).unwrap();
    let (n_furrows, furrows_cuh) = cuda::emit_module("automata", &auto_src, Some("dermal_furrows")).unwrap();
    assert_eq!(n_furrows, 1);
    check_balanced("automata.dermal_furrows", &furrows_cuh);
    assert!(
        furrows_cuh.contains("static __device__ __forceinline__ float dermal_furrows(float x, float seen, float lap, float t, float grow, float pull, const float* ax_dials = nullptr)"),
        "{furrows_cuh}"
    );
    assert!(
        furrows_cuh.contains("AX_DIAL_DT = 0,")
            && furrows_cuh.contains("AX_DIAL_SHARP = 6,")
            && furrows_cuh.contains("constexpr float AX_DEFAULT_DIALS["),
        "missing exact automata dial defaults:\n{furrows_cuh}"
    );
}
