//! Validate edits, type errors, scalar and vector evaluation, and bounded lowering.
use super::{cpu::Machine, Compiler, Stats};

fn eval(c: &Compiler, args: &[f32]) -> Vec<f32> {
    Machine::<1>::default().eval(c.program().unwrap(), args).unwrap().to_vec()
}

fn math_shelf(name: &str) -> Option<String> {
    match name {
        "quaternion" => Some(include_str!("../../../../stdlib/quaternion.ax").into()),
        "sparse" => Some(include_str!("../../../../stdlib/sparse.ax").into()),
        _ => None,
    }
}

#[test]
fn quaternion_composition_short_arc_and_degenerate_inputs() {
    let c = super::source::Source::gather("quaternion", &math_shelf, &[]).unwrap().library().unwrap();
    let call = |name, args: &[f32]| {
        Machine::<1>::default().eval(c.function(name).unwrap(), args).unwrap().to_vec()
    };
    let close = |v: &[f32], w: &[f32]| {
        assert_eq!(v.len(), w.len());
        for (&a, &b) in v.iter().zip(w) { assert!((a-b).abs() < 2e-5, "{v:?} vs {w:?}") }
    };
    let identity = call("qidentity", &[]);
    close(&identity, &[0., 0., 0., 1.]);
    close(&call("qunit", &[0.; 4]), &identity);
    close(&call("qaxis", &[0., 0., 0., 1.]), &identity);
    close(&call("qunit", &[0., 0., 0., f32::MAX]), &identity);
    let quarter = std::f32::consts::FRAC_PI_2;
    let z = call("qaxis", &[0., 0., 5., quarter]);
    let x = call("qaxis", &[2., 0., 0., quarter]);
    let xz = call("qmul", &[&x[..], &z].concat());
    close(&call("qrotate", &[&xz[..], &[1., 0., 0.]].concat()), &[0., 0., 1.]);
    let inv = call("qconj", &z);
    close(&call("qmul", &[&z[..], &inv].concat()), &identity);
    let minus: Vec<_> = z.iter().map(|v| -v).collect();
    close(&call("qslerp", &[&z[..], &minus, &[0.5]].concat()), &z);
    let half = call("qslerp", &[&identity[..], &z, &[0.5]].concat());
    let a = std::f32::consts::FRAC_1_SQRT_2;
    close(&call("qrotate", &[&half[..], &[1., 0., 0.]].concat()), &[a, a, 0.]);
}

#[test]
fn quaternion_alias_crosses_flow_and_packed_buffers() {
    let m = super::flow::Module::plain("func copy_q(q quat) vec4 { return quat(q.xyz, q.w) }").unwrap();
    let p = m.program("copy_q").unwrap();
    let v = [1., 2., 3., 4.];
    assert_eq!(Machine::<1>::default().eval(&p, &v).unwrap(), &v);
    let mut m = super::run::Module::read("buffer a quat = [1, 2, 3, 4]
kernel copy_q(i uint, src Buffer<vec4>, dst Buffer<quat>) { dst[i] = src[i] }
dispatch copy_q(a, b) over a
kernel unpack_q(i uint, src Buffer<quat>, dst Buffer<vec4>) { dst[i] = src[i] }
dispatch unpack_q(b, c) over b").unwrap();
    m.run(super::run::Part::All).unwrap();
    assert_eq!(m.get("c"), &v);
}

#[test]
fn sparse_chain_converges_with_both_cpu_evaluators() {
    let src = super::source::Source::compose("spring_solve", include_str!("../../../../examples/spring_solve.ax"), &math_shelf, &[]).unwrap();
    for plainly in [true, false] {
        let mut m = super::run::Module::of(&src, &Default::default(), None).unwrap();
        m.plainly = plainly;
        for _ in 0..32 { m.tick().unwrap() }
        let positions = m.now("positions");
        assert_eq!(positions.len(), 9);
        for (i, p) in positions.chunks_exact(3).enumerate() {
            assert!(p[0].abs() < 1e-5 && (p[1] - (i+1) as f32).abs() < 1e-5 && p[2].abs() < 1e-5);
        }
        m.show().unwrap();
        assert_eq!(m.get("valid_diagonal"), &[1.]);
        assert!(m.get("worst")[0] < 1e-5);
    }
}

#[test]
fn sparse_scalar_reduces_duplicates_and_flags_missing_diagonals() {
    let src = super::source::Source::compose("small", "use sparse
buffer a vec3 = [0, 0, 3, 0, 0, -1, 0, 1, 4, 1, 0, 1]
buffer x = [2, 3, 9]
buffer rhs = [20, 1, 0]
buffer weight = [0.5]
dispatch spmv(a, x, terms, ids) over a
gather product = onto(terms, ids) over x
dispatch spdiag(a, values) over a
gather d = onto(values, ids) over x
dispatch spjacobi(x, product, rhs, d, weight, next, residual, ok) over x", &math_shelf, &[]).unwrap();
    let mut m = super::run::Module::of(&src, &Default::default(), None).unwrap();
    m.run(super::run::Part::All).unwrap();
    assert_eq!(m.get("product"), &[16., 2., 0.]);
    assert_eq!(m.get("d"), &[2., 0., 0.]);
    assert_eq!(m.get("next"), &[3., 3., 9.]);
    assert_eq!(m.get("residual"), &[4., 1., 0.]);
    assert_eq!(m.get("ok"), &[1., 0., 0.]);
}

#[test]
fn staggered_rows_reuse_a_curved_boundary_with_separate_scales() {
    let mut c = Compiler::default();
    let src = "// A value at the border of a scale.\n\
        func edge(x float) float {return x*x}\n\
        func pattern(p vec2, pitch float) float {
            q := p/pitch
            d := fract(q.x + .5*floor(q.y)) - .5
            return fract(q.y + edge(d))
        }
        func muzzle(p vec3) float { return pattern(p.xy, 2) }
        func ribs(p vec3) float { return pattern(p.xy, 4) }
        func fire(t float) float { return sin(t) }";
    assert_eq!(c.update(src, "muzzle").unwrap(), Stats { parsed: 5, compiled: 5, reused: 0 });
    assert_eq!(eval(&c, &[0., 2., 0.]), vec![0.]);
    assert_eq!(eval(&c, &[0., 0., 0.]), vec![0.25]);
    assert_eq!(c.update(src, "ribs").unwrap(), Stats { parsed: 0, compiled: 0, reused: 5 });
    assert_eq!(eval(&c, &[0., 2., 0.]), vec![0.75]);
    let changed = src.replace("x*x", "abs(x)");
    assert_eq!(c.update(&changed, "muzzle").unwrap(), Stats { parsed: 1, compiled: 4, reused: 1 });
    assert_eq!(c.changed(), ["edge", "muzzle", "pattern", "ribs"]);
    assert_eq!(c.dependents("edge"), ["muzzle", "pattern", "ribs"]);
    assert_eq!(eval(&c, &[0., 0., 0.]), vec![0.5]);
    assert!(c.update(&changed.replace("abs(x)", "abs("), "muzzle").is_err());
    assert!(c.update(&changed.replace("abs(x)", "abs(unknown)"), "muzzle").is_err());
    assert_eq!(eval(&c, &[0., 0., 0.]), vec![0.5]);
    assert!(c.update(&changed.replacen("edge(x", "gone(x", 1), "ribs").is_err());
    assert!(c.function("edge").is_some());
}

#[test]
fn dimensions_and_control_flow() {
    let mut c = Compiler::default();
    c.update(
        "func run(distance mm, t s) mm {
        speed := distance / t
        result := 0mm
        for i := 0; i < 3; i++ {
            stepSize := (i + 1) * 1s
            result = result + speed*stepSize
        }
        if distance > .3m { result = result + 3mm }
        return result
    }",
        "run",
    )
    .unwrap();
    assert_eq!(eval(&c, &[500., 2.]), vec![1503.]);
    assert_eq!(eval(&c, &[200., 1.]), vec![1200.]);
    assert!(c.update("func run() mm {return 1mm+1s}", "run").unwrap_err().contains("unit"));
    assert_eq!(eval(&c, &[200., 1.]), vec![1200.]);
    c.update("func test(a float) float { if a>=0 {return sqrt(a)} else {return -a} }", "test").unwrap();
    assert_eq!(eval(&c, &[-4.]), vec![4.]);
    assert_eq!(eval(&c, &[4.]), vec![2.]);
}

#[test]
fn matrices_and_vector_builtins_lower_to_scalar_registers() {
    let mut c = Compiler::default();
    c.update(
        "func f(p vec2) vec4 {
        m := mat2(1,2,3,4)
        n := mat2(2)*m
        return vec4(n*p,p*n)
    }",
        "f",
    )
    .unwrap();
    assert_eq!(eval(&c, &[2., 3.]), vec![22., 32., 16., 36.]);
    c.update(
        "func f(p vec3) vec4 {
        a := cross(p,vec3(0,1,0))
        return vec4(a,length(p))
    }",
        "f",
    )
    .unwrap();
    assert_eq!(eval(&c, &[3., 0., 4.]), vec![-4., 0., 3., 5.]);
}

#[test]
fn malformed_or_unbounded_functions_cannot_replace_a_live_program() {
    let mut c = Compiler::default();
    c.update("func f() float {return 42}", "f").unwrap();
    for s in [
        "func f(a vec2) float {return a.z}",
        "func f(a vec2) float {return a}",
        "func f(x float) float {if x {return 1} else {return 0}}",
        "func f() float {return 1e300}",
        "func f() float {return g()} func g() float {return f()}",
        "func f() float {for i := 0; i < 4097; i++ {} ;return 1}",
        "func f() float {for i := 0; i < 64; i++ {for j := 0; j < 64; j++ {for k := 0; k < 64; k++ {}}};return 1}",
        "func f() float {return 🔥}",
        "func f(x float) float { x := 4; return x }",
    ] {
        assert!(c.update(s, "f").is_err(), "{s}");
        assert_eq!(eval(&c, &[]), vec![42.]);
    }
}

#[test]
fn early_returns_and_inactive_loops_are_checked() {
    let mut c = Compiler::default();
    let src = "func clampRange(x, lo, hi float) float {
        if x < lo { return lo }
        if x > hi { return hi }
        return x
    }";
    c.update(src, "clampRange").unwrap();
    for (x, result) in [(-3., -1.), (0., 0.), (9., 1.)] {
        assert_eq!(eval(&c, &[x, -1., 1.]), vec![result]);
    }
    let src = "func dead(x float) float { for i := 0; i < 0; i++ { x = x + 3mm }; return x }";
    assert!(c.update(src, "dead").is_err());
    c.update(&src.replace("3mm", "3"), "dead").unwrap();
    assert_eq!(eval(&c, &[3.]), vec![3.]);
}

#[test]
fn syntax_and_type_errors_point_to_original_source_lines() {
    let mut c = Compiler::default();
    let source = "module dragon
        // crown

        func boundary(x float) float {
            return sample(x,
                absent(x))
        }
        func sample(x, y float) float { return y }";
    for (replacement, expected) in [
        ("absent(x)", "line 6: boundary: no function absent"),
        ("unknown", "line 6: boundary: unknown variable unknown"),
        ("x + 1mm", "line 6: boundary: unit mismatch"),
        ("#", "line 6: boundary: expected expression"),
        ("🔥", "line 6: boundary: non-ASCII token"),
        ("vec2(x).z", "line 6: boundary: component .z out of range"),
        ("vec2(x)", "line 5: boundary: type mismatch"),
    ] {
        let src = source.replace("absent(x)", replacement);
        let err = super::ops::analyze(&src).unwrap_err();
        assert!(err.starts_with(expected), "{replacement} -> {err}");
    }
    let src = "func edge(x float) float {return x}\nfunc boundary(x float) float {\n return edge(x)\n}";
    c.update(src, "boundary").unwrap();
    let shifted = src.replace("func edge(x float) float {return x}", "\n\nfunc edge(x vec2) float {return x.y}");
    let err = c.update(&shifted, "boundary").unwrap_err();
    assert!(err.starts_with("line 5: boundary: type mismatch"), "{err}");
    assert_eq!(eval(&c, &[7.]), [7.]);
}

#[test]
fn synthetic_functions_report_the_kernel_without_an_invented_line() {
    let module = super::kernel::Module::parse("kernel wave_front(i uint, dst Buffer<float>) { dst[i] = missing(i) }").unwrap();
    let err = Compiler::default().update(&module.source, &module.kernels[0].stores[0].function).unwrap_err();
    assert_eq!(err, "kernel wave_front: no function missing");
}

mod modules {
    use super::super::{dispatch, kernel::Module as Kernels, pipeline, run::{Module, Part}, source::Source};
    use std::collections::HashMap;

    fn shelf(name: &str) -> Option<String> {
        Some(match name {
            "petal" => "module petal\nuse bent // how it bows\ndial long = 40 in 10..200 // mm\ndial wide = 12\nfunc blade(k, u, v float) vec3 { return vec3((u - .5)*wide + k*100, bow(v), v*long) }\nmesh one = sheet(flat, 4, 2)\nfunc flat(u, v float) vec3 { return blade(0, u, v) }\nmesh all = sheet(blade, 4, 2, each petals)\ndial petals = 3\n",
            "bent" => "module bent\ndial high = 5\nfunc bow(v float) float {\n    return high*v*v\n}\nmesh gone = sheet(none, 2, 2)\n",
            "wrong" => "module wrong\nuse half\nfunc f(x float) float { return x }\n",
            "half" => "module half\n\nfunc g(x float) float { return nothing }\n",
            _ => return None,
        }.into())
    }
    fn made(given: &[(&str, f32)]) -> Result<Module, String> {
        let given: Vec<(String, Vec<f32>)> = given.iter().map(|(k, v)| (k.to_string(), vec![*v])).collect();
        let mut m = Module::of(&Source::gather("petal", &shelf, &given)?, &HashMap::new(), None)?;
        m.run(Part::All)?;
        Ok(m)
    }

    #[test]
    fn dials_reach_functions_counts_and_files_that_are_used() {
        let m = made(&[]).unwrap();
        assert_eq!(m.meshes, ["one", "all"]);
        assert_eq!(m.shape("one").unwrap()[0].len(), 5 * 3 * 3);
        assert_eq!(m.shape("all").unwrap()[0].len(), 3 * 5 * 3 * 3);
        assert_eq!(m.shape("all").unwrap()[1].len(), 3 * 4 * 2 * 2 * 3);
        // The far right corner: half as wide, bowed by `high`, `long` away.
        assert_eq!(m.shape("one").unwrap()[0][42..], [6., 5., 40.]);
        let m = made(&[("high", 9.), ("petals", 5.), ("long", 80.)]).unwrap();
        assert_eq!(m.shape("one").unwrap()[0][42..], [6., 9., 80.]);
        assert_eq!(m.shape("all").unwrap()[0].len(), 5 * 5 * 3 * 3);
        assert!(made(&[("long", 500.)]).err().unwrap().contains("10 to 200"));
        assert!(made(&[("tall", 1.)]).err().unwrap().contains("there are long, wide, petals, high"));
    }

    #[test]
    fn a_fault_is_told_by_its_own_file_and_line() {
        let e = Module::of(&Source::gather("wrong", &shelf, &[]).unwrap(), &HashMap::new(), None).err().unwrap();
        assert!(e.starts_with("half.ax:3:") && e.lines().next().unwrap().contains("nothing"), "{e}");
        let plain = |t: &str| Source::plain(t).and_then(|s| Module::of(&s, &HashMap::new(), None)).err().unwrap();
        assert!(plain("module a\n\nmesh x = sheet(f, 3, 3)\nfunc f(p vec3) vec3 { return p }").starts_with("module.ax:3: a sheet asks"));
        assert!(plain("module a\nuse b").contains("module.ax:2: no module b.ax"));
    }

    /// A row that is worked out from what another buffer holds, on the processor by both ways and as text for both kinds of card.
    #[test]
    fn a_kernel_reads_whichever_row_it_works_out() {
        let text = "buffer at = [10, 20, 30, 40]\nbuffer who = [3, 1, -7, 99, 0]\nkernel pick(i uint, at Buffer<float>, who Buffer<float>, to Buffer<vec2>) {\n k := who[i]\n to[i] = vec2(at[k], at[who[i + 1]*0.5 + 1])\n}\ndispatch pick(at, who, got) over who\n";
        let want = [40., 20., 20., 10., 10., 40., 40., 20., 10., 20.];
        for plainly in [false, true] {
            let mut m = Module::read(text).unwrap();
            m.plainly = plainly;
            m.run(Part::All).unwrap();
            assert_eq!(m.get("got"), want, "{plainly}");
        }
        let m = Module::read(text).unwrap();
        let k = Kernels::parse(&pipeline::split(text).unwrap().0).unwrap().kernels.remove(0);
        for (code, word) in [(dispatch::hlsl(m.compiler(), &k).unwrap(), "float ax_row0("), (dispatch::glsl(m.compiler(), &k).unwrap(), "uint(max(ax_row0(float(i), x0), 0.0))")] { assert!(code.contains(word), "{code}") }
    }

    #[test]
    fn chance_is_the_same_everywhere_and_even() {
        use super::super::cpu::hash;
        assert_eq!(hash(0., 1.), hash(-0., 1.));
        assert_ne!(hash(1., 2.), hash(2., 1.));
        let v: Vec<f32> = (0..4096).map(|i| hash(i as f32, 7.)).collect();
        assert!(v.iter().all(|v| (0. ..1.).contains(v)));
        assert!((v.iter().sum::<f32>() / 4096. - 0.5).abs() < 0.02);
        for q in 0..8 { let n = v.iter().filter(|v| (**v * 8.) as i32 == q).count(); assert!((430..600).contains(&n), "{q}: {n}") }
    }

    #[test]
    fn places_and_copies_and_filled_buffers() {
        let text = "module row\ndial many = 4\nfunc stand(i float) vec3 { return vec3(i*100, 0, 0) }\nfunc face(i float) vec3 { return vec3(0, 90, 0) }\nfunc tall(i float) float { return select(i == 1, 0, 2) }\nplaces posts = at(stand) turned(face) size(tall) over many\nfunc leaf(u, v float) vec3 { return vec3(u, 0, v) }\nmesh one = sheet(leaf, 1, 1)\nmesh all = spread(one, posts)\nmesh three = join(one, one, one)\nbuffer p vec3 = fill(1.5, many + 2)\n";
        let mut m = Module::read(text).unwrap();
        m.run(Part::All).unwrap();
        assert_eq!(m.get("posts")[24..32], [300., 0., 0., 0., 90., 0., 2., -1.]);
        // One of the four has no size and is not there.
        let [at, faces] = m.shape("all").unwrap();
        assert_eq!((at.len(), faces.len()), (3 * 4 * 3, 3 * 2 * 3));
        assert_eq!(faces.iter().cloned().fold(0., f32::max), 11.);
        // (1, 0, 0) turned a quarter about y looks along -z.
        assert!((at[6] - 0.).abs() < 1e-5 && (at[8] + 2.).abs() < 1e-5, "{at:?}");
        assert_eq!(m.shape("three").unwrap()[0].len(), 36);
        assert_eq!(m.get("p"), [1.5; 18]);
    }

    #[test]
    fn a_turned_dial_leaves_the_cards_program_as_it_is() {
        let shelf = |n: &str| (n == "a").then(|| "module a\ndial r = 2\ndial low = -3\ndial c = 1, 2, 3\nfunc far(p vec3) float { return length(p - c)*2*r + low }\n".to_string());
        let at = |r: f32| Module::of(&Source::gather("a", &shelf, &[("r".into(), vec![r])]).unwrap(), &HashMap::new(), None).unwrap().point("far", &[3], 1).unwrap();
        let (a, b) = (at(2.), at(5.));
        assert_eq!(a.at::<1>(&[1., 2., 4.]), [1.]);
        assert_eq!(b.at::<1>(&[1., 2., 4.]), [7.]);
        assert_eq!(b.wide(&[[1.; 16], [2.; 16], [4.; 16]]), [7.; 16]);
        let ((ta, da), (tb, db)) = (a.for_card(), b.for_card());
        assert_eq!(ta, tb);
        assert_eq!((da[0], db[0], db[1], db[4]), (2., 5., -3., 3.));
        assert!(ta.contains("ax_dials[0][0]") && ta.contains("ax_dials[0][1]"));
    }

    #[test]
    fn all_faults_are_told_at_once_and_none_twice() {
        let s = Source::plain("module a\nfunc one(x float) float { return x + gone }\nfunc two(x float) float { return x +* 2 }\nfunc three(x float) float { return two(x) }\nfunc four(x vec3) float { return x }\nkernel k(i uint, to Buffer<float>) { to[i+1] = 2 }\nmesh m = mesh(a, b)\n").unwrap();
        let all = s.faults();
        let at = |k: &str| all.iter().filter(|e| e.starts_with(k)).count();
        assert_eq!((at("module.ax:2:"), at("module.ax:3:"), at("module.ax:4:"), at("module.ax:5:"), at("module.ax:6:")), (1, 1, 0, 1, 1), "{all:#?}");
        assert!(Source::plain("module a\nfunc f(x float) float { return acos(cos(x)) + asin(x) }").unwrap().faults().is_empty());
    }

    #[test]
    fn many_rows_come_together() {
        let text = "buffer v vec2 = [1,10, 2,20, 3,30, 4,40]\nbuffer to = [2, 0, 2, 9]\ngather all = sum(v)\ngather so = running(v)\ngather lo = least(v)\ngather hi = most(v)\ngather heap = onto(v, to) over 3\nkernel share(i uint, v Buffer<vec2>, all [1]vec2, out Buffer<vec2>) { out[i] = v[i]/all[0] }\ndispatch share(v, all, part) over v\n";
        let mut m = Module::read(text).unwrap();
        m.run(Part::All).unwrap();
        assert_eq!(m.get("all"), [10., 100.]);
        assert_eq!(m.get("so"), [1., 10., 3., 30., 6., 60., 10., 100.]);
        assert_eq!((m.get("lo"), m.get("hi")), (&[1., 10.][..], &[4., 40.][..]));
        // What belongs to no row there is goes nowhere.
        assert_eq!(m.get("heap"), [2., 20., 0., 0., 4., 40.]);
        assert_eq!(m.get("part")[6..], [0.4, 0.4]);
        assert!(Module::read(&text.replace("least(v)", "least(v, to)")).is_err());
        assert!(Module::read(&text.replace("onto(v, to) over 3", "onto(v, v) over 3")).is_err());
    }
}

/// the GPU VM, on the processor: what the numbers of a `Wire` mean.
fn ran(w: &super::tape::Wire, given: &[f32]) -> Vec<f32> {
    use super::{Binary, Unary};
    const ONE: [Unary; 11] = [Unary::Neg, Unary::Abs, Unary::Floor, Unary::Ceil, Unary::Fract, Unary::Sqrt, Unary::Sin, Unary::Cos, Unary::Exp, Unary::Log, Unary::Atan];
    const TWO: [Binary; 15] = [Binary::Add, Binary::Sub, Binary::Mul, Binary::Div, Binary::Pow, Binary::Min, Binary::Max, Binary::Atan2, Binary::Hash, Binary::Lt, Binary::Le, Binary::Gt, Binary::Ge, Binary::Eq, Binary::Ne];
    let mut r = vec![0f32; super::tape::Wire::REGISTERS];
    for w in &w.code {
        let (a, b, c, d) = (r[(w[1] & 127) as usize], r[(w[1] >> 16 & 127) as usize], r[(w[2] & 127) as usize], r[(w[2] >> 16 & 127) as usize]);
        r[(w[0] >> 8) as usize] = match w[0] & 255 {
            0 => f32::from_bits(w[3]),
            1 => given[w[3] as usize],
            2 => if a != 0. { b } else { c },
            3 => super::cpu::diced(w[3] as u8, [[a], [b], [c], [d]])[0],
            4 => super::cpu::noise([a, b, c]),
            5 => super::cpu::cells([a, b, c])[(w[3] & 3) as usize],
            k @ 8..=18 => super::cpu::unary::<1>(ONE[k as usize - 8], [a])[0],
            k => super::cpu::binary::<1>(TWO[k as usize - 32], [a], [b])[0],
        };
    }
    w.gives.iter().map(|k| r[*k as usize]).collect()
}

/// A state may begin as what a formula makes: the same numbers written into it by hand go the same way.
#[test]
fn a_state_may_begin_as_a_buffer() {
    let text = "kernel lay(i uint, from Buffer<float>, to Buffer<float>) { to[i] = from[i]*3 + i }\nkernel go(i uint, was Buffer<float>, next Buffer<float>) { next[i] = was[i] + 1 }\nbuffer base = [1, 2, 3]\ndispatch lay(base, laid) over base\nbuffer s = laid\ndispatch go(s, then) over s\nstate s = then\n";
    let mut m = super::run::Module::read(text).unwrap();
    assert_eq!(m.get("s"), [3., 7., 11.]);
    m.tick().unwrap();
    m.tick().unwrap();
    assert_eq!(m.now("s"), [5., 9., 13.]);
    assert!(super::run::Module::read(&text.replace("buffer s = laid", "buffer s = lade")).is_err());
}

/// One program on the card runs any formula out of its list: the list says what the processor reckons, to the bit, also after a dial was turned.
#[test]
fn a_formula_told_as_a_list_comes_to_the_same() {
    let text = |bent: f32| format!("dial bent = {bent} in 0..9\nfunc wild(p vec3) vec2 {{\n s := 0.0\n for i := 0; i < 5; i++ {{ s = s + hash(floor(p.x) + i, p.y)*sin(p.z*bent + i) }}\n if s > 0.4 {{ s = pow(abs(s), 1.5) }}\n return vec2(max(s, atan2(p.y, p.x))/3, fract(p.z) - sqrt(abs(p.x)))\n}}\n");
    let mut lists = vec![];
    for bent in [0.7, 2.5] {
        let m = super::run::Module::read(&text(bent)).unwrap();
        let point = m.point("wild", &[3], 2).unwrap();
        let w = point.wire().unwrap();
        let mut given = vec![0f32; 68];
        let (_, dials) = point.for_card();
        given[3..3 + dials.len()].copy_from_slice(&dials);
        for k in 0..200 {
            let p = [k as f32 * 0.37 - 30., 11. - k as f32 * 0.113, k as f32 * 0.071 + 0.01];
            given[..3].copy_from_slice(&p);
            assert_eq!(ran(&w, &given).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), point.at::<2>(&p).map(f32::to_bits), "at {p:?}, bent {bent}");
        }
        assert!(w.registers <= 32, "{} registers", w.registers);
        lists.push(w);
    }
    assert_eq!(lists[0], lists[1], "a dial is no part of the list");
}
