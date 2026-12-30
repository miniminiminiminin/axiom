//! Run the field registers at one point or a batch of points, with a single dispatch per instruction.
use super::{wide, Binary, Op, Program, Unary};

/// Each register holds one component across N samples. Keep one machine per worker.
/// N = 1 accepts a plain slice. N = 4 or 8 lets LLVM vectorize arithmetic across samples.
#[derive(Default)]
pub struct Machine<const N: usize = 1> {
    registers: Vec<[f32; N]>,
    results: Vec<[f32; N]>,
}

impl Machine<1> {
    /// Inputs in declaration order. A vector takes as many slots as it has components.
    pub fn eval(&mut self, program: &Program, inputs: &[f32]) -> Result<&[f32], String> {
        self.run(program, inputs.as_chunks::<1>().0).map(|v| v.as_flattened())
    }
}

impl<const N: usize> Machine<N> {
    /// Supply one column of N values per scalar argument slot. Broadcast a parameter with [value; N].
    /// Neither the decoded instructions nor the workspace depend on the parameter values.
    pub fn run(&mut self, program: &Program, inputs: &[[f32; N]]) -> Result<&[[f32; N]], String> {
        let need: usize = program.inputs.iter().map(|(_, n)| *n).sum();
        if inputs.len() != need {
            return Err(format!("expected {need} input components, got {}", inputs.len()))
        }
        if self.registers.len() < program.ops.len() {
            self.registers.resize(program.ops.len(), [0.; N]);
        }
        // The three numbers of a cell are found at once. Registers are written once, so the same three read later are the same place.
        let mut cell: Option<([usize; 3], [[f32; N]; 3])> = None;
        for (i, &op) in program.ops.iter().enumerate() {
            let read = |r: usize| self.registers[..i].get(r).copied().ok_or_else(|| format!("invalid register {r} at {i}"));
            self.registers[i] = match op {
                Op::Input(k) => *inputs.get(k).ok_or_else(|| format!("invalid input {k} at {i}"))?,
                Op::Const(value) | Op::Dial(_, value) => [value; N],
                Op::Unary(f, a) => unary(f, read(a)?),
                Op::Binary(f, a, b) => binary(f, read(a)?, read(b)?),
                Op::Select(c, yes, no) => {
                    let (c, yes, no) = (read(c)?, read(yes)?, read(no)?);
                    std::array::from_fn(|k| if c[k] != 0. { yes[k] } else { no[k] })
                }
                Op::Dice(k, _) if k >= 3 => return Err(format!("invalid dice component {k} at {i}")),
                Op::Dice(k, [x, y, z, own]) => diced(k, [read(x)?, read(y)?, read(z)?, read(own)?]),
                Op::Noise([x, y, z]) => noises([read(x)?, read(y)?, read(z)?]),
                Op::Cells(k, _) if k >= 3 => return Err(format!("invalid cell component {k} at {i}")),
                Op::Cells(k, of) => match cell {
                    Some((was, v)) if was == of => v[k as usize],
                    _ => {
                        let v = cellses([read(of[0])?, read(of[1])?, read(of[2])?]);
                        cell = Some((of, v));
                        v[k as usize]
                    }
                },
            }
        }
        self.results.clear();
        for &r in &program.outputs {
            let value = self.registers[..program.ops.len()].get(r).ok_or_else(|| format!("invalid output {r}"))?;
            self.results.push(*value);
        }
        Ok(&self.results)
    }
}

/// PCG's output step (Jarzynski and Olano 2020), also used for a literal seed at compile time.
#[inline(always)]
pub(super) fn mixed(v: u32) -> u32 {
    let s = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    (w >> 22) ^ w
}
/// shader.rs says the same in both dialects. -0 counts as 0.
#[inline(always)]
pub fn hash(a: f32, b: f32) -> f32 {
    let bits = |v: f32| if v == 0. { 0 } else { v.to_bits() };
    (mixed(bits(a).wrapping_add(mixed(bits(b)))) >> 8) as f32 * (1. / 16777216.)
}

/// the 3D cell `chance`, with what stands in a formula: three numbers of 0..1 for a cell of whole numbers and whose chance it is. shader.rs says it to cards.
#[inline(always)]
pub fn dice(at: [f32; 3], own: f32) -> [f32; 3] {
    let own = own as u32;
    let mut v: [u32; 3] = std::array::from_fn(|i| (at[i] as i32 as u32).wrapping_add(own.wrapping_mul([7919, 104729, 1299709][i])).wrapping_mul(1664525).wrapping_add(1013904223));
    // Jarzynski and Olano 2020, pcg3d.
    let mix = |[x, y, z]: [u32; 3]| { let x = x.wrapping_add(y.wrapping_mul(z)); let y = y.wrapping_add(z.wrapping_mul(x)); [x, y, z.wrapping_add(x.wrapping_mul(y))] };
    v = mix(mix(v).map(|v| v ^ (v >> 16)));
    v.map(|v| (v >> 8) as f32 * (1. / 16777216.))
}
#[inline(always)]
pub(super) fn diced<const N: usize>(k: u8, [x, y, z, own]: [[f32; N]; 4]) -> [f32; N] { std::array::from_fn(|i| dice([x[i], y[i], z[i]], own[i])[k as usize]) }

#[inline(always)]
fn fract(v: f32) -> f32 { v - v.floor() }
/// noise.ax `noise` at `N` places at once: its steps in its order, so the same bits (grain.rs holds the two against each other).
#[inline(always)]
pub fn noises<const N: usize>([x, y, z]: [[f32; N]; 3]) -> [f32; N] {
    let lean = |x: f32, y: f32, z: f32, a: f32, b: f32, c: f32| {
        let h = hash(hash(x, y), z);
        a * (fract(h * 61.) * 2. - 1.) + b * (fract(h * 1021.) * 2. - 1.) + c * (h * 2. - 1.)
    };
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let ease = |t: f32| t * t * t * (t * (t * 6. - 15.) + 10.);
    std::array::from_fn(|l| {
        let (i, j, k) = (x[l].floor(), y[l].floor(), z[l].floor());
        let (a, b, c) = (x[l] - i, y[l] - j, z[l] - k);
        let (u, v, w) = (ease(a), ease(b), ease(c));
        let pair = |j: f32, k: f32, b: f32, c: f32| mix(lean(i, j, k, a, b, c), lean(i + 1., j, k, a - 1., b, c), u);
        mix(mix(pair(j, k, b, c), pair(j + 1., k, b - 1., c), v), mix(pair(j, k + 1., b, c - 1.), pair(j + 1., k + 1., b - 1., c - 1.), v), w) * 1.4
    })
}
/// noise.ax `cells` at `N` places at once, the same way.
#[inline(always)]
#[allow(clippy::needless_range_loop)]
pub fn cellses<const N: usize>([x, y, z]: [[f32; N]; 3]) -> [[f32; N]; 3] {
    let (mut first, mut second, mut drew) = ([9f32; N], [9f32; N], [0f32; N]);
    for i in 0..27 {
        let (a, b, c) = ((i % 3 - 1) as f32, (i / 3 % 3 - 1) as f32, (i / 9 - 1) as f32);
        for l in 0..N {
            let (i, j, k) = (x[l].floor() + a, y[l].floor() + b, z[l].floor() + c);
            let h = hash(hash(i, j), k);
            let (p, q, r) = (x[l] - (i + 0.5 + 0.8 * (fract(h * 61.) - 0.5)), y[l] - (j + 0.5 + 0.8 * (fract(h * 1021.) - 0.5)), z[l] - (k + 0.5 + 0.8 * (h - 0.5)));
            let d = (p * p + q * q + r * r).sqrt();
            let near = d < first[l];
            second[l] = if near { first[l] } else { second[l].min(d) };
            drew[l] = if near { h } else { drew[l] };
            first[l] = if near { d } else { first[l] };
        }
    }
    // Somebody was nearer than 9, or nobody drew.
    let own = std::array::from_fn(|l| if first[l] < 9. { hash(drew[l], 5.) } else { 0. });
    [first, second, own]
}
pub fn noise(p: [f32; 3]) -> f32 { noises(p.map(|v| [v]))[0] }
pub fn cells(p: [f32; 3]) -> [f32; 3] { cellses(p.map(|v| [v])).map(|v| v[0]) }

#[inline(always)]
pub(super) fn unary<const N: usize>(f: Unary, a: [f32; N]) -> [f32; N] {
    use Unary::*;
    match f {
        Neg => a.map(|x| -x),
        Abs => a.map(f32::abs),
        Floor => a.map(f32::floor),
        Ceil => a.map(f32::ceil),
        // Shader fract/frac is positive for negative nonintegral coordinates.
        Fract => a.map(|x| x - x.floor()),
        Sqrt => a.map(f32::sqrt),
        Sin => wide::sin(a),
        Cos => wide::cos(a),
        Exp => wide::exp(a),
        Log => wide::log(a),
        Atan => wide::atan(a),
    }
}

#[inline(always)]
pub(super) fn binary<const N: usize>(f: Binary, a: [f32; N], b: [f32; N]) -> [f32; N] {
    use std::array::from_fn;
    use Binary::*;
    let bit = |x: bool| x as u8 as f32;
    match f {
        Add => from_fn(|i| a[i] + b[i]),
        Sub => from_fn(|i| a[i] - b[i]),
        Mul => from_fn(|i| a[i] * b[i]),
        Div => from_fn(|i| a[i] / b[i]),
        Pow => wide::pow(a, b),
        // Deterministic NaN and signed-zero tie-breaking (return `b` if `a` is NaN, else `b` if strictly smaller/larger, else `a`).
        Min => from_fn(|i| if a[i].is_nan() || b[i] < a[i] { b[i] } else { a[i] }),
        Max => from_fn(|i| if a[i].is_nan() || b[i] > a[i] { b[i] } else { a[i] }),
        Atan2 => wide::atan2(a, b),
        Hash => from_fn(|i| hash(a[i], b[i])),
        Lt => from_fn(|i| bit(a[i] < b[i])),
        Le => from_fn(|i| bit(a[i] <= b[i])),
        Gt => from_fn(|i| bit(a[i] > b[i])),
        Ge => from_fn(|i| bit(a[i] >= b[i])),
        Eq => from_fn(|i| bit(a[i] == b[i])),
        Ne => from_fn(|i| bit(a[i] != b[i])),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staggered_rows_cross_zero_and_change_pitch_without_reallocating() {
        let p = Program {
            inputs: vec![("p".into(), 2), ("pitch".into(), 1)],
            ops: vec![
                Op::Input(0), Op::Input(1), Op::Input(2),
                Op::Binary(Binary::Div, 0, 2), Op::Binary(Binary::Div, 1, 2),
                Op::Unary(Unary::Floor, 4), Op::Const(0.5),
                Op::Binary(Binary::Mul, 5, 6), Op::Binary(Binary::Add, 3, 7),
                Op::Unary(Unary::Fract, 8), Op::Binary(Binary::Lt, 9, 6),
                Op::Select(10, 5, 9),
            ], outputs: vec![9, 11],
        };
        let mut m = Machine::<4>::default();
        let (xs, ys) = ([-1., 1., -3., 7.], [-1., 1., 5., 9.]);
        assert_eq!(m.run(&p, &[xs, ys, [4.; 4]]).unwrap(), &[[0.25, 0.25, 0.75, 0.75], [-1., 0., 0.75, 0.75]]);
        let addr = m.registers.as_ptr();
        let values = m.run(&p, &[xs, ys, [2.; 4]]).unwrap();
        let mut single = Machine::default();
        for i in 0..4 {
            let expected = single.eval(&p, &[xs[i], ys[i], 2.]).unwrap();
            assert_eq!([values[0][i], values[1][i]], expected);
        }
        assert_eq!(addr, m.registers.as_ptr());
        assert!(single.eval(&p, &[0., 1.]).is_err());
    }

    /// Numbers the shader's `chance` gave, of 2 to the 24th.
    #[test]
    fn dice_fall_as_they_do_in_the_shader() {
        for (at, own, is) in [([0., 0., 0.], 0., [10203095, 11069578, 4134216]), ([1., -2., 3.], 704., [4053282, 11561566, 10011782]), ([-5., 40., 1023.], 3840050., [4656571, 15901532, 4263728])] {
            assert_eq!(dice(at, own).map(|v| (v * 16777216.) as u32), is);
        }
    }

    #[test]
    fn a_shorter_program_cannot_reuse_an_old_register() {
        let mut m = Machine::default();
        let mut p = Program { inputs: vec![], ops: vec![Op::Const(1.), Op::Const(2.)], outputs: vec![1] };
        assert_eq!(m.eval(&p, &[]).unwrap(), &[2.]);
        p.ops.pop();
        assert!(m.eval(&p, &[]).is_err());
        p.ops[0] = Op::Unary(Unary::Sin, 0);
        assert!(m.eval(&p, &[]).is_err());
    }
}
