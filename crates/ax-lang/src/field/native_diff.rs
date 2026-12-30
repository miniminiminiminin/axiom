//! Compare generated and mutated .ax formulas against the untrimmed Machine at f32 boundaries.
use super::{sixteen, tests::TEST_WIDTH, Lane, LANES};
use crate::field::{cpu::Machine, tape::Point, Compiler};

const SEED: u32 = 0x5eed_a712;
const PAIRS: usize = 16;
const BLOCKS: usize = 8;
type Columns = [Lane; 4];

fn mxcsr() -> u32 {
    let mut bits = 0u32;
    // SAFETY: SSE is baseline on x86-64 and the destination holds four bytes.
    unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &mut bits, options(nostack, preserves_flags)) }
    bits
}

fn set_mxcsr(bits: u32) {
    // SAFETY: only the saved value or the architectural default is loaded.
    unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &bits, options(nostack, preserves_flags)) }
}

struct Restore {
    csr: u32,
    width: Option<bool>,
}

impl Drop for Restore {
    fn drop(&mut self) {
        TEST_WIDTH.set(self.width);
        set_mxcsr(self.csr);
    }
}

fn next(seed: &mut u32) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed
}

fn samples() -> [Columns; BLOCKS] {
    let edge: Lane = [
        0., -0., f32::from_bits(1), f32::from_bits(0x8000_0001),
        f32::from_bits(0x007f_ffff), f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 1.,
        -1., 0.5, f32::MAX, f32::MIN, f32::INFINITY, f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_0123), f32::from_bits(0xffc0_4567),
    ];
    let mut seed = SEED;
    let mut inputs: [Columns; BLOCKS] = std::array::from_fn(|b| std::array::from_fn(|c|
        std::array::from_fn(|i| match b {
            0..=2 => edge[(i + b * c) % LANES],
            3..=4 => f32::from_bits(next(&mut seed)),
            _ => (next(&mut seed) as i32) as f32 / 134217728.,
        })
    ));
    // (1 + 2^-23) * (1 - 2^-23) rounds to one. Contracting the add gives -2^-46.
    for (i, (x, y, z)) in [
        (f32::from_bits(0x3f80_0001), f32::from_bits(0x3f7f_fffe), -1.),
        (f32::MIN_POSITIVE, 0.5, 0.),
        (f32::from_bits(1), 1., 0.),
    ].into_iter().enumerate() {
        inputs[0][0][i] = x;
        inputs[0][1][i] = y;
        inputs[0][2][i] = z;
        inputs[0][3][i] = -y;
    }
    // Signaling NaNs beside the quiet payloads above, including one as a hash operand.
    inputs[3][0][0] = f32::from_bits(0x7f80_0021);
    inputs[3][1][0] = f32::from_bits(0xff80_0042);
    inputs
}

fn formulas() -> Vec<String> {
    let mut list = vec![String::from("func f(x, y, z, w float) vec4 {
        return vec4(x*y+z, x*w-z, hash(x,y), hash(x*(-1),w))
    }\n")];
    let mut seed = SEED;
    let terms = ["x", "y", "-z", "abs(w)", "floor(x)", "fract(y)", "sqrt(abs(z))", "w"];
    for i in 0..PAIRS {
        let [a, b, c] = std::array::from_fn(|_| terms[next(&mut seed) as usize % terms.len()]);
        let op = ["+", "-", "*", "/"][i % 4];
        let cmp = ["<", ">=", "==", "!="][i / 4];
        // Mutate a shared subexpression while keeping the graph and inputs fixed.
        for sign in ["+", "-"] {
            list.push(format!("func f(x, y, z, w float) vec4 {{
                u := ({a}) {op} ({b})
                v := u * ({c}) {sign} w
                return vec4(v, select(x {cmp} y, v, u), u, hash(-x,abs(z)))
            }}\n"));
        }
    }
    list
}

#[derive(Default)]
struct Counts {
    compared: usize,
    nan: usize,
    nan_bits_differ: usize,
}

impl Counts {
    fn check<const M: usize>(&mut self, point: &Point, path: &str, source: &str,
        input: &[Columns; BLOCKS], reference: &[Columns; BLOCKS]) {
        let mut batch = [[[-77.; LANES]; M]; BLOCKS];
        point.blocks(input, &mut batch);
        for (b, args) in input.iter().enumerate() {
            let single = point.wides::<M>(args);
            for (call, result) in [("blocks", &batch[b]), ("wides", &single)] {
                for (c, column) in result.iter().enumerate() {
                    for (i, &got) in column.iter().enumerate() {
                        let want = reference[b][c][i];
                        self.compared += 1;
                        // A hash of a NaN is finite and must still match bit for bit.
                        if want.is_nan() && got.is_nan() {
                            self.nan += 1;
                            self.nan_bits_differ += usize::from(want.to_bits() != got.to_bits());
                        } else {
                            assert_eq!(got.to_bits(), want.to_bits(),
                                "seed={SEED:#x} {path}.{call}::<{M}> block={b} lane={i} output={c} \
                                 args={:08x?} got={got:?} want={want:?}\n{source}",
                                args.map(|v| v[i].to_bits()));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn complementing_a_choice_preserves_signed_zero_and_the_hash_of_nan() {
    use crate::field::{Op, Program, Binary};
    let restore = Restore { csr: mxcsr(), width: TEST_WIDTH.replace(None) };
    set_mxcsr(0x1f80);
    let mut machine = Machine::<LANES>::default();
    let p = Program { inputs: vec![("x".into(), 2)], outputs: vec![7, 8],
        ops: vec![Op::Input(0), Op::Input(1), Op::Const(0.), Op::Const(1.),
            Op::Binary(Binary::Lt, 0, 2), Op::Select(4, 3, 2), Op::Binary(Binary::Ne, 5, 2),
            Op::Select(6, 1, 0), Op::Binary(Binary::Hash, 7, 3)] };
    let mut q = p.clone();
    q.ops[6] = Op::Binary(Binary::Eq, 5, 2);
    q.ops[7] = Op::Select(6, 0, 1);
    for program in [&p, &q] {
        let point = Point::of(program).unwrap();
        for [x, y, ..] in samples() {
            let expected = machine.run(&p, &[x, y]).unwrap();
            for (i, lane) in point.wides::<2>(&[x, y]).iter().enumerate() {
                assert_eq!(lane.map(f32::to_bits), expected[i].map(f32::to_bits));
            }
        }
    }
    drop(restore);
}

#[test]
fn seeded_formulas_and_mutations_match_machine_without_contraction() {
    let saved = mxcsr();
    let restore = Restore { csr: saved, width: TEST_WIDTH.replace(None) };
    // Mask exceptions, round to nearest, clear sticky flags, FTZ and DAZ on this thread only.
    set_mxcsr(0x1f80);
    assert_eq!(mxcsr(), 0x1f80);
    let input = samples();
    let sources = formulas();
    let mut machine = Machine::<LANES>::default();
    let mut compiler = Compiler::default();
    let mut paths = vec![("plain", None, Counts::default())];
    if std::arch::is_x86_feature_detected!("avx2") {
        paths.push(("avx2", Some(false), Counts::default()));
        if sixteen() { paths.push(("avx512", Some(true), Counts::default())) }
    }
    for (n, source) in sources.iter().enumerate() {
        compiler.update(source, "f").unwrap_or_else(|e| panic!("{e}\n{source}"));
        let program = compiler.program().unwrap();
        let reference: [Columns; BLOCKS] = std::array::from_fn(|b|
            machine.run(program, &input[b]).unwrap().try_into().unwrap());
        crate::field::tape::check_stages(program, |stage, p| {
            for (b, args) in input.iter().enumerate() {
                let got = machine.run(p, args).unwrap();
                assert_eq!(got.len(), reference[b].len(), "{stage}");
                for (i, (&x, &y)) in got.iter().flatten().zip(reference[b].iter().flatten()).enumerate() {
                    assert!(x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan(),
                        "seed={SEED:#x} {stage} block={b} value={i}: {x:?} != {y:?}\n{source}");
                }
            }
        });
        assert!(reference.iter().all(|out| out[3].iter().all(|v| v.is_finite())));
        if n == 0 {
            assert_eq!(reference[0][0][0].to_bits(), 0, "contracted multiply-add");
            assert_eq!(reference[0][1][0].to_bits(), 0, "contracted multiply-subtract");
            assert_eq!(reference[0][0][1].to_bits(), 0x0040_0000, "FTZ");
            assert_eq!(reference[0][0][2].to_bits(), 1, "DAZ");
        }
        for (path, width, counts) in &mut paths {
            let point = if width.is_some() {
                TEST_WIDTH.set(*width);
                let point = Point::of(program).unwrap();
                assert_eq!(TEST_WIDTH.get(), None);
                assert!(point.is_native(), "{path} fell back\n{source}");
                point
            } else {
                Point::plain(program).unwrap()
            };
            counts.check::<1>(&point, path, source, &input, &reference);
            counts.check::<2>(&point, path, source, &input, &reference);
            counts.check::<3>(&point, path, source, &input, &reference);
            counts.check::<4>(&point, path, source, &input, &reference);
        }
    }
    drop(restore);
    assert_eq!(mxcsr(), saved);
    let cases = sources.len() * BLOCKS * LANES;
    for (path, _, counts) in paths {
        assert_eq!(counts.compared, cases * 2 * (1 + 2 + 3 + 4));
        assert!(counts.nan > 0);
        eprintln!("{path} seed={SEED:#x} formulas={} cases={cases} compared={} nan={} nan_bits_differ={}",
            sources.len(), counts.compared, counts.nan, counts.nan_bits_differ);
    }
}
