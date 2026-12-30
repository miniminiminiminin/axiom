//! One formula made ready to be asked about whole boxes of space: what it can come to there, how steep it can be, which of its branches matter and what in it is one
//! number throughout, and the shorter formula that is left. That one says the same to the bit anywhere in its box, and nothing about any place outside it.
//! That a formula may be shortened by the box it is asked in is Keeter's idea (2020). What is proved here, and how, is our own: chance drawn for a whole cell becomes
//! a number, a thing said again and again keeps to its step, a length is no steeper than its parts, and what cannot be proved stays as it was.
use super::interval::{self, On, Range};
use crate::field::{
    cpu,
    tape::{self, LANES},
    Binary, Op, Program, Unary,
};
use std::collections::HashMap;

pub type V = [f32; 3];
type Res<T> = Result<T, String>;

/// What stands for a result that is no number: far outside, as the maker of solids has it.
pub const FAR: f32 = 1e6;

/// One instruction. It reads only what stands before it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ins {
    Input(u32),
    Const(f32),
    One(Unary, u32),
    Two(Binary, u32, u32),
    Pick(u32, u32, u32),
    Dice(u8, [u32; 4]),
    Noise([u32; 3]),
    Cells(u8, [u32; 3]),
}
impl Ins {
    fn reads(self) -> [Option<u32>; 4] {
        match self {
            Ins::Input(_) | Ins::Const(_) => [None; 4],
            Ins::One(_, a) => [Some(a), None, None, None],
            Ins::Two(_, a, b) => [Some(a), Some(b), None, None],
            Ins::Pick(c, a, b) => [Some(c), Some(a), Some(b), None],
            Ins::Dice(_, of) => of.map(Some),
            Ins::Noise([x, y, z]) | Ins::Cells(_, [x, y, z]) => [Some(x), Some(y), Some(z), None],
        }
    }
}

/// What an instruction is part of, which says more than the instruction does.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fact {
    Plain,
    /// The length of the registers `norms[from..to]`.
    Length(u32, u32),
    /// `of - every*floor(of/every + from)`.
    Folded { of: u32, every: f32, from: f32 },
    /// The increasing quintic x³(6x² - 15x + 10) and the affine blend a + (b-a)t.
    Fade(u32),
    Blend(u32, u32, u32),
    /// Two bodies run into each other: `min(a, b) - share*k*h^power` with `h = max(k - |a - b|, 0)/k`. It only ever rises with a and with b and falls with k (`melted`).
    /// `turned`: b stands with the other sign; `open`: the register of `max(k - |a - b|, 0)`; `least`: the lesser of the two is still asked for, and not a alone.
    Melted { a: u32, b: u32, turned: bool, open: u32, k: u32, share: f32, power: u8, least: bool },
    /// A choice that takes the lesser, or the larger, of two registers.
    Least,
    Most,
}

/// A formula of a place, `func f(p vec3) float`, with its dials where they stand.
#[derive(Clone, Debug)]
pub struct Ready {
    code: Vec<Ins>,
    facts: Vec<Fact>,
    norms: Vec<u32>,
    /// Whether somebody further on can tell -0 from 0 here.
    signed: Vec<bool>,
    out: u32,
    /// Numbers it is told besides its place.
    beside: usize,
}

/// How steep a formula is in a box. Its true number is never further than `off` from what the machine comes to, and changes from place to place by no more than `lean`
/// says, along each axis from the least to the most. No `lean`: it may jump there, or nothing is known.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Slope {
    pub range: Range,
    pub lean: Option<[[f32; 2]; 3]>,
    pub off: f32,
}

impl Slope {
    /// The most the machine's number can change on the way to a place at most `half` away along each axis, inside the box.
    pub fn reach(&self, half: V) -> Option<f32> {
        let lean = self.lean?;
        let sum: f64 = (0..3).map(|k| lean[k][0].abs().max(lean[k][1].abs()) as f64 * half[k] as f64).sum();
        let all = (sum + 2. * self.off as f64) as f32;
        all.is_finite().then(|| all.next_up())
    }
    /// What it can come to within `half` of a place where it comes to `mid`.
    pub fn about(&self, mid: f32, half: V) -> Range {
        match (self.reach(half), self.range) {
            (Some(r), Some(range)) if mid.is_finite() => interval::meet(interval::outwards([mid as f64 - r as f64, mid as f64 + r as f64]), range),
            (Some(r), None) if mid.is_finite() => interval::outwards([mid as f64 - r as f64, mid as f64 + r as f64]),
            _ => self.range,
        }
    }
    /// An axis along which it only rises or only falls. Then no line along it meets the skin twice, and between two places nothing can hide.
    pub fn one_way(&self) -> Option<usize> {
        let lean = self.lean?;
        (0..3).filter(|k| lean[*k][0] > 0. || lean[*k][1] < 0.).max_by(|a, b| {
            let least = |k: usize| lean[k][0].abs().min(lean[k][1].abs());
            least(*a).total_cmp(&least(*b))
        })
    }
    /// The most it changes over a mm.
    pub fn steepest(&self) -> Option<f32> {
        let lean = self.lean?;
        Some(lean.iter().map(|[a, b]| a.abs().max(b.abs()).powi(2)).sum::<f32>().sqrt())
    }
}

/// Room to reckon in, one for each thread, taken up again for every box.
#[derive(Default)]
pub struct Work {
    range: Vec<Range>,
    fixed: Vec<bool>,
    take: Vec<u32>,
    /// First live register for each exact constant after this box has been proved.
    constants: HashMap<u32, usize>,
    lean: Vec<Lean>,
    need: Vec<bool>,
    to: Vec<u32>,
    one: Vec<f32>,
    /// What the numbers a formula is told besides its place can come to in the box it is asked about next, and how far off each may be; for one place both ends are that
    /// number. Each of them changes by no more than a mm over a mm. Whoever asks a formula that takes any says it here first.
    pub more: Vec<[f32; 3]>,
    /// The same for each of the boxes that are asked about together (`Ready::bounds`).
    pub mores: Vec<[[f32; 3]; EIGHT]>,
    eight: Vec<Eight>,
    smooth: Vec<bool>,
    /// Instructions whose range was worked out since it was made; of boxes asked about together an instruction counts once.
    pub asked: u64,
}

/// Boxes that are bounded together: the halves of one, which have one formula between them.
pub const EIGHT: usize = 8;
type L = [f32; EIGHT];
/// What one instruction comes to in each of them. Where nothing is known both ends are no number. A bit for each box: it is one number there; the first, or the other, of the two
/// it chooses between is taken there.
#[derive(Clone, Copy)]
struct Eight {
    low: L,
    high: L,
    fixed: u8,
    first: u8,
    other: u8,
}
#[inline(always)]
fn bits(is: impl Fn(usize) -> bool) -> u8 {
    let mut b = 0;
    for l in 0..EIGHT { b |= (is(l) as u8) << l }
    b
}
impl Eight {
    /// `interval::span` for each of them.
    #[inline(always)]
    fn span(low: L, high: L) -> Eight {
        use std::array::from_fn;
        let good: [bool; EIGHT] = from_fn(|l| (low[l].abs() < f32::INFINITY) & (high[l].abs() < f32::INFINITY) & (low[l] <= high[l]));
        Eight {
            low: from_fn(|l| if !good[l] { f32::NAN } else if (low[l] > 0.) & (low[l] < f32::MIN_POSITIVE) { 0. } else { low[l] }),
            high: from_fn(|l| if !good[l] { f32::NAN } else if (high[l] < 0.) & (high[l] > -f32::MIN_POSITIVE) { 0. } else { high[l] }),
            fixed: 0,
            first: 0,
            other: 0,
        }
    }
    fn of(ranges: [Range; EIGHT]) -> Eight {
        Eight { low: ranges.map(|r| r.map_or(f32::NAN, |r| r[0])), high: ranges.map(|r| r.map_or(f32::NAN, |r| r[1])), fixed: 0, first: 0, other: 0 }
    }
    #[inline(always)]
    fn range(&self, l: usize) -> Range {
        if self.low[l].is_nan() { None } else { Some([self.low[l], self.high[l]]) }
    }
    /// Which of them are one number.
    #[inline(always)]
    fn one(&self) -> u8 {
        bits(|l| self.low[l] == self.high[l])
    }
    #[inline(always)]
    fn nothing(&self) -> u8 {
        bits(|l| (self.low[l] == 0.) & (self.high[l] == 0.))
    }
    /// Where `which` says so, the other one's ends.
    #[inline(always)]
    fn take(&mut self, which: u8, o: &Eight) {
        for l in 0..EIGHT { if which >> l & 1 == 1 { (self.low[l], self.high[l]) = (o.low[l], o.high[l]) } }
    }
    #[inline(always)]
    fn meet(&mut self, l: usize, b: [f32; 2]) {
        if let Some([p, q]) = interval::meet(self.range(l), b) { (self.low[l], self.high[l]) = (p, q) }
    }
}

impl Ready {
    /// Of what the compiler gave. Err: it takes something else than one place, or a word that is not known here, and has to be reckoned as it is.
    pub fn of(p: &Program) -> Res<Ready> {
        Ready::with(p, 0)
    }
    /// Of a formula that is told so many numbers besides its place, each of them how far something is.
    pub fn with(p: &Program, beside: usize) -> Res<Ready> {
        if beside == 0 { super::check(p)? } else {
            let need = 3 + beside;
            if p.inputs.iter().try_fold(0usize, |n, (_, w)| n.checked_add(*w)) != Some(need) || p.outputs.len() != 1 { return Err(format!("it takes a place and {beside} numbers and gives one")) }
            cpu::Machine::<1>::default().eval(p, &vec![0.; need])?;
        }
        let p = tape::trim(p);
        let to = |r: usize| r as u32;
        let code = p
            .ops
            .iter()
            .map(|op| {
                #[allow(unreachable_patterns)] // A word that comes later has to be proved before it is shortened.
                Ok(match *op {
                    Op::Input(k) => Ins::Input(to(k)),
                    Op::Const(v) | Op::Dial(_, v) => Ins::Const(v),
                    Op::Unary(f, a) => Ins::One(f, to(a)),
                    Op::Binary(f, a, b) => Ins::Two(f, to(a), to(b)),
                    Op::Select(c, a, b) => Ins::Pick(to(c), to(a), to(b)),
                    Op::Dice(k, of) => Ins::Dice(k, of.map(to)),
                    Op::Noise(of) => Ins::Noise(of.map(to)),
                    Op::Cells(k, of) if k < 3 => Ins::Cells(k, of.map(to)),
                    _ => return Err(format!("{op:?} is not known to those who prove")),
                })
            })
            .collect::<Res<Vec<Ins>>>()?;
        Ok(Ready::made(code, p.outputs[0] as u32, beside))
    }
    fn made(code: Vec<Ins>, out: u32, beside: usize) -> Ready {
        let (facts, norms) = facts(&code);
        let signed = signed(&code);
        Ready { code, facts, norms, signed, out, beside }
    }
    /// Instructions left.
    pub fn len(&self) -> usize {
        self.code.len()
    }
    pub fn is_empty(&self) -> bool {
        self.code.is_empty()
    }
    /// What is left in the language's own instructions, for whoever makes other code of them (shader.rs, a list for a card). It says the same as before only in its box.
    pub fn program(&self) -> Program {
        let ops = self.code.iter().map(|i| match *i {
            Ins::Input(k) => Op::Input(k as usize),
            Ins::Const(v) => Op::Const(v),
            Ins::One(f, a) => Op::Unary(f, a as usize),
            Ins::Two(f, a, b) => Op::Binary(f, a as usize, b as usize),
            Ins::Pick(c, a, b) => Op::Select(c as usize, a as usize, b as usize),
            Ins::Dice(k, of) => Op::Dice(k, of.map(|a| a as usize)),
            Ins::Noise(of) => Op::Noise(of.map(|a| a as usize)),
            Ins::Cells(k, of) => Op::Cells(k, of.map(|a| a as usize)),
        });
        let inputs = std::iter::once(("p".to_string(), 3)).chain((0..self.beside).map(|k| (format!("beside{k}"), 1))).collect();
        Program { ops: ops.collect(), outputs: vec![self.out as usize], inputs }
    }
    /// Whether it reads its input `k`: 0 to 2 are the place, from 3 on what it is told besides.
    pub fn reads(&self, k: usize) -> bool {
        self.code.iter().any(|i| *i == Ins::Input(k as u32))
    }
    /// The number it is everywhere, if it reads no place at all.
    pub fn constant(&self) -> Option<f32> {
        match self.code[self.out as usize] {
            Ins::Const(v) => Some(v),
            _ => None,
        }
    }

    /// Two formulas with one print are one formula, dials and all: what came of the one in a box is what comes of the other.
    pub fn print(&self) -> [u64; 2] {
        let mix = |h: u64, v: u64| {
            let x = (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            (x ^ (x >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (x >> 32)
        };
        let mut h = [0x243F_6A88_85A3_08D3u64, 0x1319_8A2E_0370_7344u64];
        let mut put = |v: u64| h = [mix(h[0], v), mix(h[1], v.rotate_left(23) ^ 0xA409_3822_299F_31D0)];
        for i in &self.code {
            match *i {
                Ins::Input(k) => put(1 | (k as u64) << 8),
                Ins::Const(v) => put(2 | (v.to_bits() as u64) << 8),
                Ins::One(f, a) => put(3 | (f as u64) << 8 | (a as u64) << 32),
                Ins::Two(f, a, b) => { put(4 | (f as u64) << 8 | (a as u64) << 32); put(b as u64) }
                Ins::Pick(c, a, b) => { put(5 | (c as u64) << 32); put((a as u64) << 32 | b as u64) }
                Ins::Dice(k, [x, y, z, own]) => { put(6 | (k as u64) << 8 | (x as u64) << 32); put((y as u64) << 32 | z as u64); put(own as u64) }
                Ins::Noise([x, y, z]) => { put(7 | (x as u64) << 32); put((y as u64) << 32 | z as u64) }
                Ins::Cells(k, [x, y, z]) => { put(8 | (k as u64) << 8 | (x as u64) << 32); put((y as u64) << 32 | z as u64) }
            }
        }
        put(self.out as u64);
        h
    }

    /// At one place, as the machine comes to it.
    pub fn at(&self, p: V, w: &mut Work) -> f32 {
        w.one.clear();
        for i in &self.code {
            let r = &w.one;
            let v = match *i {
                Ins::Input(k) => if k < 3 { p[k as usize] } else { w.more[k as usize - 3][0] },
                Ins::Const(v) => v,
                Ins::One(f, a) => cpu::unary::<1>(f, [r[a as usize]])[0],
                Ins::Two(f, a, b) => cpu::binary::<1>(f, [r[a as usize]], [r[b as usize]])[0],
                Ins::Pick(c, a, b) => if r[c as usize] != 0. { r[a as usize] } else { r[b as usize] },
                Ins::Dice(k, of) => cpu::diced::<1>(k, of.map(|a| [r[a as usize]]))[0],
                Ins::Noise(of) => cpu::noise(of.map(|a| r[a as usize])),
                Ins::Cells(k, of) => cpu::cells(of.map(|a| r[a as usize]))[k as usize],
            };
            w.one.push(v);
        }
        let v = w.one[self.out as usize];
        if v.is_finite() { v } else { FAR }
    }

    /// Everything it can come to in the closed box. What it learns on the way about its branches stays in `w` for `shorten`.
    pub fn bound(&self, low: V, high: V, on: On, w: &mut Work) -> Range {
        let n = self.code.len();
        w.asked += n as u64;
        w.range.clear();
        w.fixed.clear();
        w.take.clear();
        let one = |r: Range| r.is_some_and(|[a, b]| a == b);
        for i in 0..n {
            let (mut fixed, mut take) = (false, i as u32);
            let range = match self.code[i] {
                Ins::Input(k) => if k < 3 { interval::span(low[k as usize], high[k as usize]) } else { let [a, b, _] = w.more[k as usize - 3]; interval::span(a, b) },
                Ins::Const(v) => {
                    fixed = true;
                    interval::span(v, v)
                }
                Ins::One(f, a) => {
                    let r = w.range[a as usize].and_then(|x| interval::unary(f, x, on));
                    fixed = one(r) && (w.fixed[a as usize] || matches!(f, Unary::Floor | Unary::Ceil)) && self.told(i, r);
                    r
                }
                Ins::Two(f, a, b) => {
                    let (x, y) = (w.range[a as usize], w.range[b as usize]);
                    let mut r = x.zip(y).and_then(|(x, y)| interval::binary(f, x, y, a == b, on));
                    match f {
                        Binary::Add | Binary::Sub => {
                            // Offsets such as cell + vec3(1, 0, 0) leave two coordinates alone.
                            // Keep a possible change of zero sign or a card's flush of a tiny value.
                            let unchanged = |k: u32, range: Range| range.is_some_and(|[lo, hi]| {
                                lo >= f32::MIN_POSITIVE || hi <= -f32::MIN_POSITIVE ||
                                    (!self.signed[i] && i as u32 != self.out &&
                                        (on == On::Processor || matches!(self.code[k as usize], Ins::One(Unary::Floor | Unary::Ceil, _))))
                            });
                            if y == Some([0., 0.]) && unchanged(a, x) {
                                take = a;
                                r = x;
                            } else if f == Binary::Add && x == Some([0., 0.]) && unchanged(b, y) {
                                take = b;
                                r = y;
                            } else if f == Binary::Sub {
                                if let Fact::Folded { of, every, from } = self.facts[i] {
                                    if let Some([p, q]) = w.range[of as usize] { r = interval::meet(r, interval::folded(p.abs().max(q.abs()), every, from)) }
                                }
                            }
                        }
                        Binary::Min | Binary::Max => if let (Some(x), Some(y)) = (x, y) {
                            // Which of the two is taken, wherever one asks.
                            if x[1] < y[0] || y[1] < x[0] { take = if (x[1] < y[0]) == (f == Binary::Min) { a } else { b } }
                        },
                        _ => (),
                    }
                    // Repeated reads are of one number. Keep the ordinary bound too, in
                    // particular when an intermediate might overflow or leave the reals.
                    let at = |j: u32| w.range[j as usize];
                    let tighter = match self.facts[i] {
                        Fact::Fade(t) => at(t).and_then(|t| faded(t, on)),
                        Fact::Blend(a, b, t) => at(a).zip(at(b)).zip(at(t)).and_then(|((a, b), t)| blended(a, b, t, on)),
                        fact @ Fact::Melted { .. } => melted(fact, at, on),
                        _ => None,
                    };
                    if let Some(bounds) = tighter { r = interval::meet(r, bounds) }
                    let decided = matches!(f, Binary::Hash | Binary::Lt | Binary::Le | Binary::Gt | Binary::Ge | Binary::Eq | Binary::Ne);
                    fixed = one(r) && (decided || w.fixed[a as usize] && w.fixed[b as usize] && self.told(i, r));
                    r
                }
                Ins::Dice(k, of) => {
                    let r = interval::dice(k, of.map(|a| w.range[a as usize]));
                    fixed = one(r);
                    r
                }
                Ins::Noise(of) => {
                    let r = interval::noise(of.map(|a| w.range[a as usize]), on);
                    fixed = one(r) && self.told(i, r);
                    r
                }
                Ins::Cells(k, of) => {
                    let r = interval::cells(k, of.map(|a| w.range[a as usize]), on);
                    fixed = one(r) && self.told(i, r);
                    r
                }
                Ins::Pick(c, a, b) => {
                    let known = match w.range[c as usize] {
                        Some([p, q]) if p == 0. && q == 0. => Some(b),
                        Some([p, q]) if p > 0. || q < 0. => Some(a),
                        _ => None,
                    };
                    if let Some(k) = known {
                        take = k;
                        w.range[k as usize]
                    } else {
                        w.range[a as usize].zip(w.range[b as usize]).and_then(|(x, y)| match self.facts[i] {
                            Fact::Least => interval::span(x[0].min(y[0]), x[1].min(y[1])),
                            Fact::Most => interval::span(x[0].max(y[0]), x[1].max(y[1])),
                            _ => interval::span(x[0].min(y[0]), x[1].max(y[1])),
                        })
                    }
                }
            };
            w.range.push(range);
            w.fixed.push(fixed);
            w.take.push(take);
        }
        w.range[self.out as usize]
    }
    /// Whether a number that is one all over the box may stand for the instruction: a nothing may not where its sign is asked for.
    fn told(&self, i: usize, r: Range) -> bool {
        r.is_some_and(|[a, _]| a != 0.) || !self.signed[i]
    }

    /// `bound` for eight boxes at once, number for number the same, in little more than the time of one. `Work::mores` says beforehand what it is told besides.
    pub fn bounds(&self, low: &[V; EIGHT], high: &[V; EIGHT], on: On, w: &mut Work) -> [Range; EIGHT] {
        w.asked += self.code.len() as u64;
        best_bounds(self, low, high, on, w);
        let out = &w.eight[self.out as usize];
        std::array::from_fn(|l| out.range(l))
    }
    /// What `bounds` learned of box `l`, laid out as `bound` would have left it for `shorten` and `leans`.
    pub fn choose(&self, l: usize, w: &mut Work) {
        let Work { range, fixed, take, eight, .. } = w;
        debug_assert_eq!(eight.len(), self.code.len());
        range.clear();
        fixed.clear();
        take.clear();
        for (i, (e, ins)) in eight.iter().zip(&self.code).enumerate() {
            let (a, b) = match *ins { Ins::Two(_, a, b) | Ins::Pick(_, a, b) => (a, b), _ => (i as u32, i as u32) };
            range.push(e.range(l));
            fixed.push(e.fixed >> l & 1 == 1);
            take.push(if e.first >> l & 1 == 1 { a } else if e.other >> l & 1 == 1 { b } else { i as u32 });
        }
    }
    /// Whether `slope` can come to a slope in the box `bound` was last asked for. It takes as long as four of these, and all for nothing where anything in it leaps.
    pub fn leans(&self, w: &mut Work) -> bool {
        let Work { range, fixed, take, smooth, .. } = w;
        smooth.clear();
        for (i, ins) in self.code.iter().enumerate() {
            let of = |r: u32| smooth[r as usize];
            let ends = |r: u32| range[r as usize];
            let single = || range[i].is_some_and(|[a, b]| a == b);
            let off_nothing = |r: u32| ends(r).is_some_and(|[a, b]| a > 0. || b < 0.);
            let is = if fixed[i] { true } else if take[i] != i as u32 { of(take[i]) } else {
                match *ins {
                    Ins::Input(_) | Ins::Const(_) => true,
                    Ins::One(Unary::Floor | Unary::Ceil, _) => single(),
                    Ins::One(Unary::Fract, a) => of(a) && ends(a).is_some_and(|[p, q]| p.floor() == q.floor()),
                    Ins::One(Unary::Sqrt, a) => match self.facts[i] {
                        Fact::Length(from, to) => self.norms[from as usize..to as usize].iter().all(|r| of(*r)),
                        _ => of(a) && ends(a).is_some_and(|[p, _]| p > 0.),
                    },
                    Ins::One(Unary::Log, a) => of(a) && ends(a).is_some_and(|[p, _]| p > 0.),
                    Ins::One(_, a) => of(a),
                    Ins::Two(Binary::Hash | Binary::Lt | Binary::Le | Binary::Gt | Binary::Ge | Binary::Eq | Binary::Ne, ..) => single(),
                    Ins::Two(Binary::Div, a, b) => of(a) && of(b) && off_nothing(b),
                    Ins::Two(Binary::Pow, a, b) => of(a) && ends(a).is_some_and(|[p, _]| p >= 0.) && ends(b).is_some_and(|[p, q]| p == q),
                    Ins::Two(Binary::Atan2, a, b) => of(a) && of(b) && (off_nothing(a) || ends(b).is_some_and(|[p, _]| p > 0.)),
                    Ins::Two(_, a, b) => of(a) && of(b),
                    Ins::Dice(..) => single(),
                    Ins::Noise(p) => p.into_iter().all(of),
                    Ins::Cells(k, p) => single() || k < 2 && p.into_iter().all(of) && one_cell(p.map(ends)),
                    Ins::Pick(_, a, b) => matches!(self.facts[i], Fact::Least | Fact::Most) && of(a) && of(b),
                }
            };
            smooth.push(is);
        }
        smooth[self.out as usize]
    }

    /// What is left of it in the box `bound` was last asked for, or None if that saves less than `least` instructions.
    pub fn shorten(&self, w: &mut Work, least: usize) -> Option<Ready> {
        let n = self.code.len();
        debug_assert_eq!(w.range.len(), n);
        w.need.clear();
        w.need.resize(n, false);
        w.need[self.out as usize] = true;
        w.constants.clear();
        // Preserve the bits of literal -0, subnormals and non-finite values even when a range
        // cannot represent them. Traverse backwards so each key ends at its earliest use.
        let constant = |i: usize| match self.code[i] {
            Ins::Const(v) => v,
            _ => w.range[i].expect("a fixed instruction has a single value")[0],
        };
        let mut kept = 0;
        for i in (0..n).rev() {
            if !w.need[i] {
                continue;
            }
            if w.fixed[i] {
                kept += usize::from(w.constants.insert(constant(i).to_bits(), i).is_none());
            } else if w.take[i] != i as u32 {
                w.need[w.take[i] as usize] = true;
            } else {
                kept += 1;
                self.code[i].reads().into_iter().flatten().for_each(|r| w.need[r as usize] = true);
            }
        }
        if n - kept < least.max(1) {
            return None;
        }
        let mut code = Vec::with_capacity(kept);
        w.to.clear();
        w.to.resize(n, 0);
        for i in 0..n {
            if !w.need[i] {
                continue;
            }
            if !w.fixed[i] && w.take[i] != i as u32 {
                w.to[i] = w.to[w.take[i] as usize];
                continue;
            }
            let at = |r: u32| w.to[r as usize];
            let next = match self.code[i] {
                _ if w.fixed[i] => {
                    let v = constant(i);
                    let first = w.constants[&v.to_bits()];
                    if first != i {
                        w.to[i] = w.to[first];
                        continue;
                    }
                    Ins::Const(v)
                }
                Ins::Const(_) => unreachable!("literal constants are always fixed"),
                Ins::Input(k) => Ins::Input(k),
                Ins::One(f, a) => Ins::One(f, at(a)),
                Ins::Two(f, a, b) => Ins::Two(f, at(a), at(b)),
                Ins::Pick(c, a, b) => Ins::Pick(at(c), at(a), at(b)),
                Ins::Dice(k, of) => Ins::Dice(k, of.map(at)),
                Ins::Noise(of) => Ins::Noise(of.map(at)),
                Ins::Cells(k, of) => Ins::Cells(k, of.map(at)),
            };
            w.to[i] = code.len() as u32;
            code.push(next);
        }
        let out = w.to[self.out as usize];
        Some(Ready::made(code, out, self.beside))
    }

    /// What it can come to in the closed box and how steep it is there.
    pub fn slope(&self, low: V, high: V, on: On, w: &mut Work) -> Slope {
        w.asked += 4 * self.code.len() as u64;
        let mut all = std::mem::take(&mut w.lean);
        all.clear();
        for i in 0..self.code.len() {
            let next = match self.code[i] {
                Ins::Input(k) if k >= 3 => { let [a, b, off] = w.more[k as usize - 3]; Lean::smooth([a as f64, b as f64], off as f64, [[-1., 1.]; 3]) }
                Ins::Input(k) => {
                    let mut d = NONE;
                    d[k as usize] = [1., 1.];
                    Lean::smooth([low[k as usize] as f64, high[k as usize] as f64], 0., d)
                }
                Ins::Const(v) => Lean::number(v),
                Ins::One(f, a) => match self.facts[i] {
                    Fact::Length(from, to) => Lean::length(&all, &self.norms[from as usize..to as usize], on),
                    _ => all[a as usize].one(f, on),
                },
                Ins::Two(f, a, b) => {
                    let mut r = all[a as usize].two(f, &all[b as usize], a == b, on);
                    if let (State::Jumps, Fact::Folded { of, every, from }) = (r.state, self.facts[i]) {
                        let of = all[of as usize].m;
                        let lim = interval::folded(of[0].abs().max(of[1].abs()) as f32, every, from);
                        let (p, q) = (r.v[0].max(lim[0] as f64), r.v[1].min(lim[1] as f64));
                        if p <= q { r = Lean::jumps([p, q]) }
                    }
                    r
                }
                // Within one cell it is a number, and from cell to cell it leaps.
                Ins::Dice(k, of) => match interval::dice(k, of.map(|a| all[a as usize].wide())) {
                    Some([a, b]) if a == b => Lean::number(a),
                    r => Lean::leap(r),
                },
                // It leaps nowhere, and rises along each of its own axes by no more than it can.
                Ins::Noise(p) => {
                    let p = p.map(|a| all[a as usize]);
                    match interval::noise(p.map(|p| p.wide()), on) {
                        Some([a, b]) if a == b => Lean::number(a),
                        Some([a, b]) if p.iter().all(|p| p.state == State::Smooth) => Lean::carried(&p, [a as f64, b as f64], 2e-5, interval::NOISE_STEEP),
                        r => Lean::leap(r),
                    }
                }
                Ins::Cells(k, p) => {
                    let p = p.map(|a| all[a as usize]);
                    match interval::cells(k, p.map(|p| p.wide()), on) {
                        Some([a, b]) if a == b => Lean::number(a),
                        Some([a, b]) if k < 2 && p.iter().all(|p| p.state == State::Smooth) && one_cell(p.map(|p| p.wide())) => Lean::carried(&p, [a as f64, b as f64], 1e-5, 1.),
                        r => Lean::leap(r),
                    }
                }
                Ins::Pick(c, a, b) => {
                    let (x, y) = (&all[a as usize], &all[b as usize]);
                    let c = all[c as usize].m;
                    if x.state == State::Lost || y.state == State::Lost || c[0].is_nan() {
                        // One side may still be the only one there is.
                        if c == [0., 0.] { *y } else if c[0] > 0. || c[1] < 0. { *x } else { Lean::LOST }
                    } else if c == [0., 0.] {
                        *y
                    } else if c[0] > 0. || c[1] < 0. {
                        *x
                    } else {
                        match self.facts[i] {
                            Fact::Least => x.either(y, true),
                            Fact::Most => x.either(y, false),
                            _ => { Lean::jumps(hull(x.m, y.m)) }
                        }
                    }
                }
            };
            all.push(next.sound());
        }
        let last = all[self.out as usize];
        w.lean = all;
        if last.state == State::Lost {
            return Slope::default();
        }
        let lean = (last.state == State::Smooth).then(|| last.d.map(|d| interval::outwards(d)));
        let lean = match lean { Some([Some(x), Some(y), Some(z)]) => Some([x, y, z]), _ => None };
        let off = interval::outwards([0., last.off]).map(|r| r[1]);
        Slope { range: interval::outwards(last.m), lean: if off.is_some() { lean } else { None }, off: off.unwrap_or(0.) }
    }
}

/// `Fact::Fade`: its derivative 30t²(1-t)² is never less than nothing. Seven roundings on the expanded terms cost less than eight units of their absolute sum.
fn faded([lo, hi]: [f32; 2], on: On) -> Range {
    let x = lo.abs().max(hi.abs()) as f64;
    if x > 2. { return None }
    let fade = |v: f64| v*v*v*(v*(6.*v - 15.) + 10.);
    let pad = 8. * on.unit() * (-fade(-x)).max(1.);
    interval::outwards([fade(lo as f64) - pad, fade(hi as f64) + pad])
}
/// `Fact::Blend`. Beyond 0 to 1 the two ends may move apart by the full span.
fn blended([l, h]: [f32; 2], [p, q]: [f32; 2], [s, e]: [f32; 2], on: On) -> Range {
    let (lo, hi) = (l.min(p) as f64, h.max(q) as f64);
    let extra = 0f64.max(-(s as f64)).max(e as f64 - 1.);
    let scale = lo.abs().max(hi.abs()) + (hi - lo) * (1. + extra);
    let pad = 4. * (on.unit() * scale + f32::MIN_POSITIVE as f64 * (1. + extra));
    interval::outwards([lo - extra * (hi - lo) - pad, hi + extra * (hi - lo) + pad])
}
/// `Fact::Melted`. With h = 1 - |a - b|/k its slope along the lesser of a and b is 1 - power*share*h^(power-1) and along the other power*share*h^(power-1): neither is ever less
/// than nothing where power*share is at most 1, and a wider k only takes more away. So the least it comes to is where a and b are least and k is widest, and the most where they
/// are most and k is narrowest. Told as a sum of parts that know nothing of each other it lost share*k at every join, and round a head made of thirty nothing was ever proved empty.
/// Each step of the machine is off by a unit of what it holds, no more than |a| + |b| + 2k; the steps before the power count power times, and power*share is at most 1.
fn melted(fact: Fact, at: impl Fn(u32) -> Range, on: On) -> Range {
    let Fact::Melted { a, b, turned, open, k, share, power, least } = fact else { return None };
    let ([p, q], [r, s], [from, _], [thin, wide]) = (at(a)?, at(b)?, at(open)?, at(k)?);
    let [r, s] = if turned { [-s, -r] } else { [r, s] };
    // Where nothing holds h above nothing any more, or k may be nothing, this is another formula.
    if from < 0. || thin <= 0. { return None }
    let is = |a: f32, b: f32, k: f32| {
        let (a, b, k) = (a as f64, b as f64, k as f64);
        a.min(b) - share as f64 * k * (1. - (a - b).abs() / k).max(0.).powi(power as i32)
    };
    let most = p.abs().max(q.abs()).max(r.abs().max(s.abs())) as f64 + wide as f64;
    let pad = 64. * (on.unit() * most + f32::MIN_POSITIVE as f64 * (1. + wide as f64));
    let [low, high] = interval::outwards([is(p, r, wide) - pad, is(q, s, thin) + pad])?;
    // Of a alone it is known that it is no less than the lesser of the two, and no more only where a is that one throughout.
    Some([low, if least || q <= r { high } else { f32::INFINITY }])
}
fn one_cell(at: [Range; 3]) -> bool {
    let [Some(x), Some(y), Some(z)] = at else { return false };
    interval::cell([x, y, z]).is_some()
}

fn best_bounds(r: &Ready, low: &[V; EIGHT], high: &[V; EIGHT], on: On, w: &mut Work) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: it was just asked for.
        return unsafe { bounds_wide(r, low, high, on, w) };
    }
    bounds_of(r, low, high, on, w)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn bounds_wide(r: &Ready, low: &[V; EIGHT], high: &[V; EIGHT], on: On, w: &mut Work) {
    bounds_of(r, low, high, on, w)
}
/// Every rule here is that of `Ready::bound`, written so that a processor does eight at once wherever that is worth it; the rest is asked one by one.
#[inline(always)]
fn bounds_of(r: &Ready, low: &[V; EIGHT], high: &[V; EIGHT], on: On, w: &mut Work) {
    use std::array::from_fn;
    use Binary::*;
    use Unary::*;
    let Work { eight, mores, .. } = w;
    eight.clear();
    eight.reserve(r.code.len());
    let quick = on == On::Processor;
    for (i, ins) in r.code.iter().enumerate() {
        // Where the sign of a nothing is asked for, a nothing is not told as a number.
        let tells = |e: &Eight| if r.signed[i] { bits(|l| e.low[l] != 0.) } else { u8::MAX };
        let e = match *ins {
            Ins::Input(k) if k < 3 => Eight::span(from_fn(|l| low[l][k as usize]), from_fn(|l| high[l][k as usize])),
            Ins::Input(k) => { let m = &mores[k as usize - 3]; Eight::span(from_fn(|l| m[l][0]), from_fn(|l| m[l][1])) }
            Ins::Const(v) => Eight { fixed: u8::MAX, ..Eight::span([v; EIGHT], [v; EIGHT]) },
            Ins::One(f, a) => {
                let x = &eight[a as usize];
                let mut e = match f {
                    Neg => Eight::span(from_fn(|l| -x.high[l]), from_fn(|l| -x.low[l])),
                    Abs => Eight::span(
                        from_fn(|l| if (x.low[l] <= 0.) & (x.high[l] >= 0.) { 0. } else { x.low[l].abs().min(x.high[l].abs()) }),
                        from_fn(|l| x.low[l].abs().max(x.high[l].abs())),
                    ),
                    Floor => Eight::span(from_fn(|l| x.low[l].floor()), from_fn(|l| x.high[l].floor())),
                    Ceil => Eight::span(from_fn(|l| x.low[l].ceil()), from_fn(|l| x.high[l].ceil())),
                    Sqrt if quick => Eight::span(from_fn(|l| if x.low[l] >= 0. { x.low[l].sqrt() } else { f32::NAN }), from_fn(|l| x.high[l].sqrt())),
                    Fract if quick => {
                        let k: L = from_fn(|l| x.low[l].floor());
                        let same: [bool; EIGHT] = from_fn(|l| k[l] == x.high[l].floor());
                        Eight::span(
                            from_fn(|l| if same[l] { (x.low[l] - k[l]).clamp(0., 1.) } else if x.low[l].is_nan() { f32::NAN } else { 0. }),
                            from_fn(|l| if same[l] { (x.high[l] - k[l]).clamp(0., 1.) } else if x.low[l].is_nan() { f32::NAN } else { 1. }),
                        )
                    }
                    _ => Eight::of(from_fn(|l| x.range(l).and_then(|v| interval::unary(f, v, on)))),
                };
                let known = if matches!(f, Floor | Ceil) { u8::MAX } else { x.fixed };
                e.fixed = e.one() & known & tells(&e);
                e
            }
            Ins::Two(f, a, b) => {
                let (x, y) = (&eight[a as usize], &eight[b as usize]);
                // The lesser and the larger pass over what is no number: where either is lost, so is what comes of them.
                let alive: [bool; EIGHT] = from_fn(|l| !(x.low[l].is_nan() | y.low[l].is_nan()));
                let kept = |v: L| -> L { from_fn(|l| if alive[l] { v[l] } else { f32::NAN }) };
                let mut e = match f {
                    Add if quick => Eight::span(from_fn(|l| x.low[l] + y.low[l]), from_fn(|l| x.high[l] + y.high[l])),
                    Sub if quick && a == b => { let v = from_fn(|l| if x.low[l].is_nan() { f32::NAN } else { 0. }); Eight::span(v, v) }
                    Sub if quick => Eight::span(from_fn(|l| x.low[l] - y.high[l]), from_fn(|l| x.high[l] - y.low[l])),
                    Mul if quick && a == b => {
                        let (p, q): (L, L) = (from_fn(|l| x.low[l] * x.low[l]), from_fn(|l| x.high[l] * x.high[l]));
                        Eight::span(from_fn(|l| if (x.low[l] <= 0.) & (x.high[l] >= 0.) { 0. } else { p[l].min(q[l]) }), from_fn(|l| p[l].max(q[l])))
                    }
                    Mul if quick => {
                        let v: [L; 4] = [from_fn(|l| x.low[l] * y.low[l]), from_fn(|l| x.low[l] * y.high[l]), from_fn(|l| x.high[l] * y.low[l]), from_fn(|l| x.high[l] * y.high[l])];
                        Eight::span(from_fn(|l| v[0][l].min(v[1][l]).min(v[2][l].min(v[3][l]))), from_fn(|l| v[0][l].max(v[1][l]).max(v[2][l].max(v[3][l]))))
                    }
                    Div if quick => {
                        let v: [L; 4] = [from_fn(|l| x.low[l] / y.low[l]), from_fn(|l| x.low[l] / y.high[l]), from_fn(|l| x.high[l] / y.low[l]), from_fn(|l| x.high[l] / y.high[l])];
                        let good: [bool; EIGHT] = from_fn(|l| (y.low[l] > 0.) | (y.high[l] < 0.));
                        Eight::span(from_fn(|l| if good[l] { v[0][l].min(v[1][l]).min(v[2][l].min(v[3][l])) } else { f32::NAN }), from_fn(|l| v[0][l].max(v[1][l]).max(v[2][l].max(v[3][l]))))
                    }
                    Min => Eight::span(kept(from_fn(|l| x.low[l].min(y.low[l]))), kept(from_fn(|l| x.high[l].min(y.high[l])))),
                    Max => Eight::span(kept(from_fn(|l| x.low[l].max(y.low[l]))), kept(from_fn(|l| x.high[l].max(y.high[l])))),
                    // Of two numbers it is one draw, on every machine the same, and of anything else any.
                    Hash => {
                        let drawn: L = from_fn(|l| cpu::hash(x.low[l], y.low[l]));
                        let one: [bool; EIGHT] = from_fn(|l| (x.low[l] == x.high[l]) & (y.low[l] == y.high[l]));
                        Eight::span(kept(from_fn(|l| if one[l] { drawn[l] } else { 0. })), kept(from_fn(|l| if one[l] { drawn[l] } else { 1. })))
                    }
                    _ => Eight::of(from_fn(|l| x.range(l).zip(y.range(l)).and_then(|(p, q)| interval::binary(f, p, q, a == b, on)))),
                };
                match f {
                    Add | Sub => {
                        // See `bound`: what a nothing is added to stays as it is, unless somebody could tell which nothing it was.
                        let stays = |k: u32, e: &Eight| {
                            if !r.signed[i] && i as u32 != r.out && (quick || matches!(r.code[k as usize], Ins::One(Floor | Ceil, _))) { return bits(|l| !e.low[l].is_nan()) }
                            bits(|l| (e.low[l] >= f32::MIN_POSITIVE) | (e.high[l] <= -f32::MIN_POSITIVE))
                        };
                        e.first = y.nothing() & stays(a, x);
                        e.other = if f == Add { x.nothing() & stays(b, y) & !e.first } else { 0 };
                        let (first, other) = (e.first, e.other);
                        e.take(first, x);
                        e.take(other, y);
                        if let (Sub, Fact::Folded { of, every, from }) = (f, r.facts[i]) {
                            for l in (0..EIGHT).filter(|l| first >> l & 1 == 0) {
                                if let Some([p, q]) = eight[of as usize].range(l) { e.meet(l, interval::folded(p.abs().max(q.abs()), every, from)) }
                            }
                        }
                    }
                    Min | Max => {
                        let (less, more) = (bits(|l| x.high[l] < y.low[l]), bits(|l| y.high[l] < x.low[l]));
                        (e.first, e.other) = if f == Min { (less, more) } else { (more, less) };
                    }
                    _ => (),
                }
                match r.facts[i] {
                    Fact::Fade(t) => for l in 0..EIGHT { if let Some(b) = eight[t as usize].range(l).and_then(|t| faded(t, on)) { e.meet(l, b) } },
                    Fact::Blend(p, q, t) => for l in 0..EIGHT {
                        let at = |r: u32| eight[r as usize].range(l);
                        if let Some(b) = at(p).zip(at(q)).zip(at(t)).and_then(|((p, q), t)| blended(p, q, t, on)) { e.meet(l, b) }
                    },
                    fact @ Fact::Melted { .. } => for l in 0..EIGHT { if let Some(b) = melted(fact, |r: u32| eight[r as usize].range(l), on) { e.meet(l, b) } },
                    _ => (),
                }
                let known = if matches!(f, Hash | Lt | Le | Gt | Ge | Eq | Ne) { u8::MAX } else { x.fixed & y.fixed & tells(&e) };
                e.fixed = e.one() & known;
                e
            }
            Ins::Dice(k, of) => { let mut e = Eight::of(from_fn(|l| interval::dice(k, of.map(|a| eight[a as usize].range(l))))); e.fixed = e.one(); e }
            Ins::Noise(of) => { let mut e = Eight::of(from_fn(|l| interval::noise(of.map(|a| eight[a as usize].range(l)), on))); e.fixed = e.one() & tells(&e); e }
            Ins::Cells(k, of) => { let mut e = Eight::of(from_fn(|l| interval::cells(k, of.map(|a| eight[a as usize].range(l)), on))); e.fixed = e.one() & tells(&e); e }
            Ins::Pick(c, a, b) => {
                let (c, x, y) = (&eight[c as usize], &eight[a as usize], &eight[b as usize]);
                let alive: [bool; EIGHT] = from_fn(|l| !(x.low[l].is_nan() | y.low[l].is_nan()));
                let kept = |v: L| -> L { from_fn(|l| if alive[l] { v[l] } else { f32::NAN }) };
                let (least, most) = (matches!(r.facts[i], Fact::Least), matches!(r.facts[i], Fact::Most));
                let mut e = Eight::span(
                    kept(if most { from_fn(|l| x.low[l].max(y.low[l])) } else { from_fn(|l| x.low[l].min(y.low[l])) }),
                    kept(if least { from_fn(|l| x.high[l].min(y.high[l])) } else { from_fn(|l| x.high[l].max(y.high[l])) }),
                );
                (e.first, e.other) = (bits(|l| (c.low[l] > 0.) | (c.high[l] < 0.)), c.nothing());
                let (first, other) = (e.first, e.other);
                e.take(first, x);
                e.take(other, y);
                e
            }
        };
        eight.push(e);
    }
}

/// See `Fact`.
fn facts(code: &[Ins]) -> (Vec<Fact>, Vec<u32>) {
    let mut norms = vec![];
    let get = |r: u32| code[r as usize];
    let number = |r: u32| if let Ins::Const(v) = get(r) { Some(v) } else { None };
    // trim orders both factors and both summands by register number.
    let pair = |r: u32, op: Binary| match get(r) {
        Ins::Two(f, a, b) if f == op => Some([(a, b), (b, a)]),
        _ => None,
    };
    let fade = |cube, rest| {
        let [(x, square), _] = pair(cube, Binary::Mul)?;
        if get(square) != Ins::Two(Binary::Mul, x, x) { return None }
        let (r, _) = pair(rest, Binary::Add)?.into_iter().find(|&(_, c)| number(c) == Some(10.))?;
        let (k, _) = pair(r, Binary::Mul)?.into_iter().find(|&(_, a)| a == x)?;
        let Ins::Two(Binary::Sub, m, n) = get(k) else { return None };
        (number(n) == Some(15.) && pair(m, Binary::Mul)?.into_iter().any(|(a, b)| a == x && number(b) == Some(6.))).then_some(Fact::Fade(x))
    };
    let blend = |a, part| {
        pair(part, Binary::Mul)?.into_iter().find_map(|(d, t)| match get(d) {
            Ins::Two(Binary::Sub, b, x) if a == x => Some(Fact::Blend(a, b, t)),
            _ => None,
        })
    };
    // max(k - |d|, 0)/k: the register of the larger, k and d. By a power of two the quotient is a product; where the larger was decided for a box, only what it took is left.
    let hump = |r: u32| -> Option<(u32, u32, u32)> {
        let (open, by, times) = match get(r) {
            Ins::Two(Binary::Div, m, c) => (m, c, false),
            Ins::Two(Binary::Mul, m, c) if number(c).is_some() => (m, c, true),
            Ins::Two(Binary::Mul, c, m) if number(c).is_some() => (m, c, true),
            _ => return None,
        };
        let rest = match get(open) {
            Ins::Two(Binary::Max, s, z) if number(z) == Some(0.) => s,
            Ins::Two(Binary::Max, z, s) if number(z) == Some(0.) => s,
            _ => open,
        };
        let Ins::Two(Binary::Sub, k, far) = get(rest) else { return None };
        let Ins::One(Unary::Abs, d) = get(far) else { return None };
        let same = if times { number(k).is_some_and(|k| number(by) == Some(1. / k)) } else { by == k || number(k).is_some() && number(by) == number(k) };
        same.then_some((open, k, d))
    };
    // What x is parted from in |d|, and whether that stands with the other sign: x - y is told as x + z where y is -z, and as z - w where both are turned.
    let across = |d: u32, x: u32| -> Option<(u32, bool)> {
        let Ins::Two(f @ (Binary::Sub | Binary::Add), p, q) = get(d) else { return None };
        let other = |x: u32| if p == x { Some(q) } else if q == x { Some(p) } else { None };
        if let Some(y) = other(x) { return Some((y, f == Binary::Add)) }
        let Ins::One(Unary::Neg, z) = get(x) else { return None };
        other(z).map(|y| (y, f == Binary::Sub))
    };
    // base - drop, where drop is a product of numbers, of one hump as often as may be, and of its k where that is no number.
    let melting = |base: u32, drop: u32| -> Option<Fact> {
        if !matches!(get(drop), Ins::Two(Binary::Mul | Binary::Div, ..)) { return None }
        let (mut open, mut many, mut left) = ([drop; 20], 1usize, 16);
        let (mut share, mut power) = (1f64, 0u8);
        let (mut found, mut once): (Option<(u32, u32, u32)>, Option<u32>) = (None, None);
        while many > 0 {
            many -= 1;
            left -= 1;
            if left == 0 { return None }
            let r = open[many];
            if let Some(v) = number(r) { share *= v as f64; continue }
            if let Some(h) = hump(r) {
                if found.is_some_and(|f| f != h) { return None }
                found = Some(h);
                power += 1;
                continue;
            }
            match get(r) {
                Ins::Two(Binary::Mul, a, b) => { open[many] = a; open[many + 1] = b; many += 2 }
                Ins::Two(Binary::Div, a, b) if number(b).is_some_and(|v| v != 0.) => { share /= number(b)? as f64; open[many] = a; many += 1 }
                _ if once.is_none() => once = Some(r),
                _ => return None,
            }
        }
        let (hold, k, d) = found?;
        let share = match (number(k), once) {
            (Some(v), None) if v > 0. => share / v as f64,
            (None, Some(o)) if o == k => share,
            _ => return None,
        };
        if !(share > 0. && power as f64 * share <= 1.) { return None }
        let fact = |a, b, turned, least| Fact::Melted { a, b, turned, open: hold, k, share: share as f32, power, least };
        if let Ins::Two(Binary::Min, x, y) = get(base) {
            if across(d, x).is_some_and(|(o, turned)| if turned { get(y) == Ins::One(Unary::Neg, o) } else { o == y }) { return Some(fact(x, y, false, true)) }
        }
        across(d, base).map(|(o, turned)| fact(base, o, turned, false))
    };
    // floor(of/every + from), of what and from where
    let floored = |r: u32, every: Option<f32>| -> Option<(u32, f32)> {
        let Ins::One(Unary::Floor, q) = get(r) else { return None };
        let part = |q: u32| match every {
            None => Some(q),
            Some(e) => match get(q) { Ins::Two(Binary::Div, x, d) if number(d).is_some_and(|d| d == e) => Some(x), _ => None },
        };
        match get(q) {
            Ins::Two(Binary::Add, a, b) => match (number(a), number(b)) {
                (Some(h), None) => part(b).map(|x| (x, h)),
                (None, Some(h)) => part(a).map(|x| (x, h)),
                _ => None,
            },
            Ins::Two(Binary::Sub, a, b) => number(b).and_then(|h| part(a).map(|x| (x, -h))),
            _ => part(q).map(|x| (x, 0.)),
        }
    };
    let all = (0..code.len())
        .map(|i| match code[i] {
            Ins::One(Unary::Sqrt, a) => {
                let (from, mut open, mut left) = (norms.len(), vec![a], 24);
                while let Some(r) = open.pop() {
                    left -= 1;
                    match get(r) {
                        _ if left == 0 => { norms.truncate(from); break }
                        Ins::Two(Binary::Add, a, b) => open.extend([b, a]),
                        Ins::Two(Binary::Mul, a, b) if a == b => norms.push(a),
                        Ins::Const(0.) => (),
                        _ => { norms.truncate(from); break }
                    }
                }
                // What broke off above left something open or found a part that is no square.
                if norms.len() == from || !open.is_empty() { norms.truncate(from); Fact::Plain } else { Fact::Length(from as u32, norms.len() as u32) }
            }
            Ins::Two(Binary::Mul, x, y) => fade(x, y).or_else(|| fade(y, x)).unwrap_or(Fact::Plain),
            Ins::Two(Binary::Add, x, y) => blend(x, y).or_else(|| blend(y, x)).unwrap_or(Fact::Plain),
            Ins::Two(Binary::Sub, x, y) if get(y) == Ins::One(Unary::Floor, x) => Fact::Folded { of: x, every: 1., from: 0. },
            Ins::Two(Binary::Sub, x, y) => {
                let found = match get(y) {
                    Ins::Two(Binary::Mul, a, b) => match (number(a), number(b)) {
                        (Some(e), None) if e != 0. => floored(b, Some(e)).map(|(of, h)| (of, e, h)),
                        (None, Some(e)) if e != 0. => floored(a, Some(e)).map(|(of, h)| (of, e, h)),
                        _ => None,
                    },
                    _ => floored(y, None).map(|(of, h)| (of, 1., h)),
                };
                match found { Some((of, every, from)) if of == x => Fact::Folded { of, every, from }, _ => melting(x, y).unwrap_or(Fact::Plain) }
            }
            Ins::Pick(c, x, y) => match get(c) {
                Ins::Two(Binary::Lt | Binary::Le, a, b) if (a, b) == (x, y) => Fact::Least,
                Ins::Two(Binary::Lt | Binary::Le, a, b) if (a, b) == (y, x) => Fact::Most,
                Ins::Two(Binary::Gt | Binary::Ge, a, b) if (a, b) == (x, y) => Fact::Most,
                Ins::Two(Binary::Gt | Binary::Ge, a, b) if (a, b) == (y, x) => Fact::Least,
                _ => Fact::Plain,
            },
            _ => Fact::Plain,
        })
        .collect();
    (all, norms)
}

/// From who can tell the sign of a nothing back to all it may have come from.
fn signed(code: &[Ins]) -> Vec<bool> {
    use Binary::*;
    use Unary::*;
    let mut all = vec![false; code.len()];
    for i in (0..code.len()).rev() {
        let on = all[i];
        match code[i] {
            Ins::Two(Atan2, a, b) => { all[a as usize] = true; all[b as usize] = true }
            Ins::Two(Div, a, b) => {
                if !matches!(code[b as usize], Ins::Const(v) if v != 0.) { all[b as usize] = true }
                all[a as usize] |= on;
            }
            Ins::Two(Pow, a, _) => all[a as usize] = true,
            Ins::Two(Add | Sub | Mul | Min | Max, a, b) if on => { all[a as usize] = true; all[b as usize] = true }
            Ins::One(Neg | Floor | Ceil | Fract | Sqrt | Sin | Atan, a) if on => all[a as usize] = true,
            Ins::Pick(_, a, b) if on => { all[a as usize] = true; all[b as usize] = true }
            Ins::Noise(of) | Ins::Cells(_, of) if on => of.iter().for_each(|a| all[*a as usize] = true),
            _ => (),
        }
    }
    all
}

type Ends = [f64; 2];
const NONE: [Ends; 3] = [[0.; 2]; 3];
#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    /// It may be no number.
    Lost,
    /// `v` holds whatever the machine comes to, and from place to place it may leap.
    Jumps,
    /// `v` holds the true number, the machine is never further than `off` from it, and `d` holds every slope it has, both sides of an edge included.
    Smooth,
}
#[derive(Clone, Copy, Debug)]
struct Lean {
    v: Ends,
    /// What the machine can come to: `v` and `off` round it, or less where the machine cannot go so far, as below nothing for a square.
    m: Ends,
    off: f64,
    d: [Ends; 3],
    state: State,
}

fn hull(a: Ends, b: Ends) -> Ends {
    [a[0].min(b[0]), a[1].max(b[1])]
}
fn add(a: Ends, b: Ends) -> Ends {
    [a[0] + b[0], a[1] + b[1]]
}
fn times(a: Ends, b: Ends) -> Ends {
    if a == [0., 0.] || b == [0., 0.] {
        return [0., 0.];
    }
    let v = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]];
    [v.into_iter().fold(f64::INFINITY, f64::min), v.into_iter().fold(f64::NEG_INFINITY, f64::max)]
}
fn less(a: Ends) -> Ends {
    [-a[1], -a[0]]
}
fn most(a: Ends) -> f64 {
    a[0].abs().max(a[1].abs())
}
fn square(a: Ends) -> Ends {
    let (p, q) = (a[0] * a[0], a[1] * a[1]);
    [if a[0] <= 0. && a[1] >= 0. { 0. } else { p.min(q) }, p.max(q)]
}
/// One over a range that keeps off nothing.
fn over(a: Ends) -> Ends {
    [1. / a[1], 1. / a[0]]
}

impl Lean {
    const LOST: Lean = Lean { v: [f64::NAN; 2], m: [f64::NAN; 2], off: 0., d: NONE, state: State::Lost };

    fn smooth(v: Ends, off: f64, d: [Ends; 3]) -> Lean {
        Lean { v, m: [v[0] - off, v[1] + off], off, d, state: State::Smooth }
    }
    fn jumps(v: Ends) -> Lean {
        Lean { v, m: v, off: 0., d: NONE, state: State::Jumps }
    }
    fn number(v: f32) -> Lean {
        if v.is_finite() { Lean::smooth([v as f64; 2], 0., NONE) } else { Lean::LOST }
    }
    fn leap(r: Range) -> Lean {
        r.map_or(Lean::LOST, |[a, b]| Lean::jumps([a as f64, b as f64]))
    }
    /// The machine never goes below this.
    fn least(mut self, least: f64) -> Lean {
        self.m[0] = self.m[0].max(least);
        self
    }
    /// The one number it is, the same bits everywhere in the box.
    fn single(&self) -> Option<f32> {
        (self.state == State::Smooth && self.off == 0. && self.v[0] == self.v[1] && self.d == NONE).then_some(self.v[0] as f32)
    }
    /// Of a function of a place that rises by no more than `steep` along each of its three axes: what each of them does, that many times.
    fn carried(p: &[Lean; 3], v: Ends, off: f64, steep: f64) -> Lean {
        let d = std::array::from_fn(|k| p.iter().map(|p| times(p.d[k], [-steep, steep])).fold([0., 0.], add));
        Lean::smooth(v, off + p.iter().map(|p| p.off).sum::<f64>() * steep, d)
    }
    /// A slope that ran away is none.
    fn sound(self) -> Lean {
        if self.state == State::Lost || !self.m[0].is_finite() || !self.m[1].is_finite() || self.m[0] < -3e38 || self.m[1] > 3e38 {
            return Lean::LOST;
        }
        if self.state == State::Smooth && !self.d.iter().flatten().all(|v| v.is_finite()) {
            return Lean::jumps(self.m);
        }
        self
    }
    /// The machine's range as registers have it, for whatever has no slope to tell.
    fn wide(&self) -> Range {
        interval::outwards(self.m)
    }

    fn one(&self, f: Unary, on: On) -> Lean {
        use Unary::*;
        if self.state == State::Lost {
            return Lean::LOST;
        }
        let natural = || Lean::leap(self.wide().and_then(|r| interval::unary(f, r, on)));
        if let Some(v) = self.single() {
            if on == On::Processor || matches!(f, Neg | Abs | Floor | Ceil) { return Lean::number(cpu::unary::<1>(f, [v])[0]) }
        }
        let (v, m) = (self.v, self.m);
        if matches!(f, Floor | Ceil | Fract) {
            let step = |x: f64| if f == Ceil { x.ceil() } else { x.floor() };
            if step(m[0]) != step(m[1]) {
                return natural();
            }
            let k = step(m[0]);
            if f != Fract {
                return Lean::smooth([k, k], 0., NONE);
            }
            let off = self.off + on.unit();
            return if self.state == State::Smooth { Lean::smooth([v[0] - k, v[1] - k], off, self.d).least(0.) } else { Lean::jumps([(m[0] - k - off).max(0.), m[1] - k + off]) };
        }
        if self.state != State::Smooth {
            return natural();
        }
        let [share, more] = on.library(f);
        // What it comes to, its slope over all the machine may have read, and what it is off by itself.
        let (value, lean, own) = match f {
            Neg => (less(v), [-1., -1.], [0., 0.]),
            Abs => {
                let side = if m[0] > 0. { [1., 1.] } else if m[1] < 0. { [-1., -1.] } else { [-1., 1.] };
                (if v[0] <= 0. && v[1] >= 0. { [0., most(v)] } else { [v[0].abs().min(v[1].abs()), most(v)] }, side, [0., 0.])
            }
            Sqrt if m[0] > 0. => ([v[0].sqrt(), v[1].sqrt()], [0.5 / m[1].sqrt(), 0.5 / m[0].sqrt()], [on.unit(), on.least().sqrt()]),
            Sin => (interval::wave(v[0], v[1], 0.25), interval::wave(m[0], m[1], 0.), [share, more.max(3e-7)]),
            Cos => (interval::wave(v[0], v[1], 0.), less(interval::wave(m[0], m[1], 0.25)), [share, more.max(3e-7)]),
            Exp => ([v[0].exp(), v[1].exp()], [m[0].exp(), m[1].exp()], [share + if on == On::Card { most(m) * 2.4e-7 } else { 0. }, more]),
            Log if m[0] > 0. => ([v[0].ln(), v[1].ln()], over(m), [share, more]),
            Atan => {
                let s = square(m);
                ([v[0].atan(), v[1].atan()], [1. / (1. + s[1]), 1. / (1. + s[0])], [share, more])
            }
            _ => return natural(),
        };
        if matches!(f, Sin | Cos) && on == On::Card && most(m) > 314. {
            return natural();
        }
        let off = self.off * most(lean) + most(value) * own[0] + own[1];
        let mut r = Lean::smooth(value, off, self.d.map(|d| times(d, lean)));
        // (interval.rs: no program of ours gives a wave beyond 1.)
        if matches!(f, Sin | Cos) { r.m = [r.m[0].max(-1.), r.m[1].min(1.)] }
        if matches!(f, Abs | Sqrt | Exp) { r.least(0.) } else { r }
    }

    /// The lesser of two, or the larger, where neither always wins.
    fn either(&self, o: &Lean, least: bool) -> Lean {
        let pick = |a: Ends, b: Ends| if least { [a[0].min(b[0]), a[1].min(b[1])] } else { [a[0].max(b[0]), a[1].max(b[1])] };
        if self.state == State::Smooth && o.state == State::Smooth {
            let d = std::array::from_fn(|k| hull(self.d[k], o.d[k]));
            return Lean { v: pick(self.v, o.v), m: pick(self.m, o.m), off: self.off.max(o.off), d, state: State::Smooth };
        }
        Lean::jumps(pick(self.m, o.m))
    }

    fn two(&self, f: Binary, o: &Lean, same: bool, on: On) -> Lean {
        use Binary::*;
        if self.state == State::Lost || o.state == State::Lost {
            return Lean::LOST;
        }
        let natural = || Lean::leap(self.wide().zip(o.wide()).and_then(|(a, b)| interval::binary(f, a, b, same, on)));
        if let (Some(a), Some(b)) = (self.single(), o.single()) {
            // Known to the bit, wherever the machine comes to those very bits.
            if let Some([p, q]) = interval::binary(f, [a, a], [b, b], same, on) { if p == q { return Lean::number(p) } }
        }
        let (a, b) = (self.m, o.m);
        match f {
            Min | Max => {
                if a[1] < b[0] || b[1] < a[0] { return if (a[1] < b[0]) == (f == Min) { *self } else { *o } }
                return self.either(o, f == Min);
            }
            Hash | Lt | Le | Gt | Ge | Eq | Ne => {
                let r = natural();
                // One answer for the whole box is a number like any other.
                return if r.state == State::Jumps && r.v[0] == r.v[1] { Lean::number(r.v[0] as f32) } else { r };
            }
            _ => (),
        }
        if self.state != State::Smooth || o.state != State::Smooth {
            return natural();
        }
        let (x, y) = (self.v, o.v);
        // What the step itself is off: a share of the number the machine has there, which is off already by what came in.
        let own = |v: Ends, came: f64| on.unit() * (most(v) + came) + on.least();
        let each = |g: &dyn Fn(usize) -> Ends| -> [Ends; 3] { std::array::from_fn(g) };
        let (v, off, d) = match f {
            Add => { let (v, came) = (add(x, y), self.off + o.off); (v, came + own(v, came), each(&|k| add(self.d[k], o.d[k]))) }
            Sub if same => return Lean::number(0.),
            Sub => { let (v, came) = (add(x, less(y)), self.off + o.off); (v, came + own(v, came), each(&|k| add(self.d[k], less(o.d[k])))) }
            Mul => {
                let v = if same { square(x) } else { times(x, y) };
                let came = most(x) * o.off + most(y) * self.off + self.off * o.off;
                (v, came + own(v, came) + 1e-44, if same { each(&|k| times([2. * x[0], 2. * x[1]], self.d[k])) } else { each(&|k| add(times(self.d[k], y), times(x, o.d[k]))) })
            }
            Div if b[0] > 0. || b[1] < 0. => {
                let (v, by) = (times(x, over(y)), over(b));
                let came = (self.off + most(v) * o.off) * most(by);
                (v, came + own(v, came) + 1e-44, each(&|k| times(add(self.d[k], less(times(v, o.d[k]))), over(y))))
            }
            Pow if a[0] >= 0. && o.d == NONE && o.off == 0. && y[0] == y[1] && (a[0] > 0. || y[0] >= 1.) => {
                let Some([p, q]) = self.wide().and_then(|r| interval::binary(Pow, r, [y[0] as f32; 2], false, on)) else { return Lean::LOST };
                let ends = |e: f64| { let (s, t) = (a[0].powf(e), a[1].powf(e)); [s.min(t), s.max(t)] };
                let lean = times([y[0], y[0]], if y[0] == 1. { [1., 1.] } else { ends(y[0] - 1.) });
                let own = if on == On::Card { 1e-5 * (1. + y[0].abs() * 16.) } else { 4.8e-7 };
                let v = [p as f64, q as f64];
                (v, self.off * most(lean) + own * most(v) + 1e-37, each(&|k| times(self.d[k], lean)))
            }
            Atan2 if !(a[0] <= 0. && a[1] >= 0. && b[0] <= 0.) => {
                // The way to (x, y): x is `o`.
                let Some([p, q]) = self.wide().zip(o.wide()).and_then(|(r, s)| interval::binary(Atan2, r, s, false, on)) else { return Lean::LOST };
                let (s, t) = (square(a), square(b));
                let far = over([s[0] + t[0], s[1] + t[1]]);
                let [share, more] = on.library(Unary::Atan);
                let off = (most(b) * self.off + most(a) * o.off) * far[1] + share * 3.2 + more;
                ([p as f64, q as f64], off, each(&|k| times(add(times(b, self.d[k]), less(times(a, o.d[k]))), far)))
            }
            _ => return natural(),
        };
        let r = Lean::smooth(v, off, d);
        if f == Mul && same || f == Pow { r.least(0.) } else { r }
    }

    /// How long the parts are together: no steeper than all of them, also where it is nothing and its square root has no slope of its own.
    fn length(all: &[Lean], parts: &[u32], on: On) -> Lean {
        let parts: Vec<&Lean> = parts.iter().map(|r| &all[*r as usize]).collect();
        if parts.iter().any(|p| p.state == State::Lost) {
            return Lean::LOST;
        }
        let smooth = parts.iter().all(|p| p.state == State::Smooth);
        let of = |p: &Lean| if smooth { p.v } else { p.m };
        let sum = parts.iter().map(|p| square(of(p))).fold([0., 0.], add);
        let v = [sum[0].sqrt(), sum[1].sqrt()];
        let came = if smooth { parts.iter().map(|p| p.off * p.off).sum::<f64>().sqrt() } else { 0. };
        // Squares of almost nothing are nothing to a register, and what a card takes for nothing may be more: the root of that for each part.
        let own = (parts.len() + 2) as f64 * on.unit() * (v[1] + came) + (1e-19 + on.least().sqrt()) * (parts.len() as f64 + 1.).sqrt();
        if !smooth {
            return Lean::jumps([(v[0] - own).max(0.), v[1] + own]);
        }
        // How much of the whole each part can be: no part is longer than the whole.
        let share = |p: &Lean| -> Ends {
            if v[0] > 0. {
                let s = times(p.v, over(v));
                [s[0].clamp(-1., 1.), s[1].clamp(-1., 1.)]
            } else {
                [if p.v[0] >= 0. { 0. } else { -1. }, if p.v[1] <= 0. { 0. } else { 1. }]
            }
        };
        let d = std::array::from_fn(|k| {
            let sum = parts.iter().map(|p| times(share(p), p.d[k])).fold([0., 0.], add);
            let most = parts.iter().map(|p| most(p.d[k]).powi(2)).sum::<f64>().sqrt() * (1. + 1e-12);
            [sum[0].max(-most), sum[1].min(most)]
        });
        Lean::smooth(v, came + own, d).least(0.)
    }
}

#[derive(Clone, Copy, Debug)]
enum Do {
    One(Unary, u16),
    Two(Binary, u16, u16),
    Pick(u16, u16, u16),
    Dice(u8, [u16; 4]),
    Noise([u16; 3]),
    Cells(u8, [u16; 3]),
}

/// A formula laid out for a processor: many places at once, registers taken up again, and what is one number everywhere put there once and not for every sixteen.
#[derive(Clone, Debug)]
pub struct Code {
    steps: Vec<(u16, Do)>,
    held: Vec<(u16, f32)>,
    given: Vec<(u16, u8)>,
    out: u16,
    registers: usize,
}
/// The registers themselves, one set for each thread.
#[derive(Default)]
pub struct Registers {
    flat: Vec<[f32; LANES]>,
    lean: Vec<[[f32; LANES]; 4]>,
    /// What a formula is told besides its place: for each such number a column, one for every place that is asked next; and the same with its slopes.
    pub more: Vec<Vec<f32>>,
    pub leans: Vec<Vec<[f32; 4]>>,
}

impl Code {
    pub fn of(r: &Ready) -> Res<Code> {
        let n = r.code.len();
        let mut last = vec![0u32; n];
        for (i, op) in r.code.iter().enumerate() {
            op.reads().into_iter().flatten().for_each(|a| last[a as usize] = i as u32);
        }
        last[r.out as usize] = u32::MAX;
        let mut registers = 0usize;
        let mut new = || -> Res<u16> {
            registers += 1;
            u16::try_from(registers - 1).map_err(|_| "too many numbers at once".to_string())
        };
        let (mut at, mut held, mut given, mut steps) = (vec![0u16; n], vec![], vec![], Vec::with_capacity(n));
        let mut known: HashMap<u32, u16> = HashMap::new();
        for (i, op) in r.code.iter().enumerate() {
            match *op {
                Ins::Const(v) => at[i] = match known.get(&v.to_bits()) {
                    Some(k) => *k,
                    None => {
                        let k = new()?;
                        known.insert(v.to_bits(), k);
                        held.push((k, v));
                        k
                    }
                },
                Ins::Input(k) => {
                    at[i] = new()?;
                    given.push((at[i], k as u8));
                }
                _ => (),
            }
        }
        let mut free: Vec<u16> = vec![];
        for (i, op) in r.code.iter().enumerate() {
            let g = |r: u32| at[r as usize];
            let does = match *op {
                Ins::Input(_) | Ins::Const(_) => continue,
                Ins::One(f, a) => Do::One(f, g(a)),
                Ins::Two(f, a, b) => Do::Two(f, g(a), g(b)),
                Ins::Pick(c, a, b) => Do::Pick(g(c), g(a), g(b)),
                Ins::Dice(k, of) => Do::Dice(k, of.map(g)),
                Ins::Noise(of) => Do::Noise(of.map(g)),
                Ins::Cells(k, of) => Do::Cells(k, of.map(g)),
            };
            // Whoever reads for the last time gives the register back, and the result may lie there: all is read before anything is written.
            let reads = op.reads();
            for (k, a) in reads.iter().enumerate() {
                let Some(a) = *a else { continue };
                if last[a as usize] == i as u32 && !matches!(r.code[a as usize], Ins::Const(_)) && !reads[..k].contains(&Some(a)) { free.push(at[a as usize]) }
            }
            at[i] = match free.pop() { Some(k) => k, None => new()? };
            steps.push((at[i], does));
        }
        Ok(Code { out: at[r.out as usize], steps, held, given, registers })
    }
    /// Steps it goes through for every sixteen places.
    pub fn len(&self) -> usize {
        self.steps.len()
    }
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
    /// How far it is at many places. What comes to no number is far outside.
    pub fn many(&self, at: &[V], out: &mut [f32], r: &mut Registers) {
        assert_eq!(at.len(), out.len());
        let Registers { flat: r, more, .. } = r;
        if r.len() < self.registers { r.resize(self.registers, [0.; LANES]) }
        for (k, v) in &self.held { r[*k as usize] = [*v; LANES] }
        for (c, (p, out)) in at.chunks(LANES).zip(out.chunks_mut(LANES)).enumerate() {
            for (k, axis) in &self.given {
                let (axis, last) = (*axis as usize, p.len() - 1);
                r[*k as usize] = if axis < 3 { std::array::from_fn(|l| p[l.min(last)][axis]) } else { let m = &more[axis - 3][c * LANES..]; std::array::from_fn(|l| m[l.min(last)]) };
            }
            go(&self.steps, r);
            for (o, v) in out.iter_mut().zip(&r[self.out as usize]) { *o = if v.is_finite() { *v } else { FAR } }
        }
    }
    /// The same with the way it rises there: the number, then its slope along x, y and z. On an edge it is the slope of the side that is taken.
    pub fn slopes(&self, at: &[V], out: &mut [[f32; 4]], r: &mut Registers) {
        assert_eq!(at.len(), out.len());
        let Registers { lean: r, leans, .. } = r;
        if r.len() < self.registers { r.resize(self.registers, [[0.; LANES]; 4]) }
        for (k, v) in &self.held { r[*k as usize] = [[*v; LANES], [0.; LANES], [0.; LANES], [0.; LANES]] }
        for (c, (p, out)) in at.chunks(LANES).zip(out.chunks_mut(LANES)).enumerate() {
            for (k, axis) in &self.given {
                let (axis, last) = (*axis as usize, p.len() - 1);
                let mut v = [[0.; LANES]; 4];
                if axis < 3 {
                    v[0] = std::array::from_fn(|l| p[l.min(last)][axis]);
                    v[axis + 1] = [1.; LANES];
                } else {
                    let m = &leans[axis - 3][c * LANES..];
                    v = std::array::from_fn(|j| std::array::from_fn(|l| m[l.min(last)][j]));
                }
                r[*k as usize] = v;
            }
            lean(&self.steps, r);
            let v = &r[self.out as usize];
            for (l, o) in out.iter_mut().enumerate() {
                *o = std::array::from_fn(|k| v[k][l]);
                if !o[0].is_finite() { *o = [FAR, 0., 0., 0.] }
            }
        }
    }
}

#[inline(always)]
fn steps(code: &[(u16, Do)], r: &mut [[f32; LANES]]) {
    for (to, does) in code {
        r[*to as usize] = match *does {
            Do::One(f, a) => cpu::unary(f, r[a as usize]),
            Do::Two(f, a, b) => cpu::binary(f, r[a as usize], r[b as usize]),
            Do::Dice(k, of) => cpu::diced(k, of.map(|a| r[a as usize])),
            Do::Noise(of) => cpu::noises(of.map(|a| r[a as usize])),
            Do::Cells(k, of) => cpu::cellses(of.map(|a| r[a as usize]))[k as usize],
            Do::Pick(c, a, b) => {
                let (c, a, b) = (&r[c as usize], &r[a as usize], &r[b as usize]);
                std::array::from_fn(|l| if c[l] != 0. { a[l] } else { b[l] })
            }
        };
    }
}
/// The widest registers this processor has. Nothing is fused, so the numbers are the same to the bit (as in tape.rs).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn steps_wide(code: &[(u16, Do)], r: &mut [[f32; LANES]]) {
    steps(code, r)
}
fn go(code: &[(u16, Do)], r: &mut [[f32; LANES]]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: it was just asked for.
        return unsafe { steps_wide(code, r) };
    }
    steps(code, r)
}

type Dual = [[f32; LANES]; 4];
#[inline(always)]
fn chain(v: [f32; LANES], a: &Dual, by: impl Fn(usize) -> f32) -> Dual {
    let (mut out, by): (Dual, [f32; LANES]) = ([v; 4], std::array::from_fn(by));
    for k in 1..4 {
        // A slope of nothing stays nothing, whatever the other factor ran away to.
        out[k] = std::array::from_fn(|l| if a[k][l] == 0. { 0. } else { a[k][l] * by[l] });
    }
    out
}
#[inline(always)]
fn both(v: [f32; LANES], a: &Dual, b: &Dual, p: impl Fn(usize) -> f32, q: impl Fn(usize) -> f32) -> Dual {
    let (s, t) = (chain(v, a, p), chain(v, b, q));
    let mut out = [v; 4];
    for k in 1..4 {
        out[k] = std::array::from_fn(|l| s[k][l] + t[k][l]);
    }
    out
}
/// Of a function of three numbers: its value, how it rises with each, and how each of those rises.
#[inline(always)]
fn after(v: [f32; LANES], by: &[[f32; LANES]; 3], of: [&Dual; 3]) -> Dual {
    std::array::from_fn(|k| if k == 0 { v } else { std::array::from_fn(|l| by[0][l] * of[0][k][l] + by[1][l] * of[1][k][l] + by[2][l] * of[2][k][l]) })
}
/// How `noise` rises along x, y and z: what every corner of the cell adds is its share of the place, that goes with all three, times how far its own way goes there.
#[inline(always)]
fn noise_slopes(p: &[[f32; LANES]; 3]) -> [[f32; LANES]; 3] {
    use std::array::from_fn;
    type W = [f32; LANES];
    let cell: [W; 3] = from_fn(|k| from_fn(|l| p[k][l].floor()));
    let d: [W; 3] = from_fn(|k| from_fn(|l| p[k][l] - cell[k][l]));
    let fade: [W; 3] = from_fn(|k| from_fn(|l| { let t = d[k][l]; t * t * t * (t * (t * 6. - 15.) + 10.) }));
    let turn: [W; 3] = from_fn(|k| from_fn(|l| { let t = d[k][l]; 30. * t * t * (t - 1.) * (t - 1.) }));
    let mut out = [[0.; LANES]; 3];
    for i in 0..8 {
        let o = [i & 1, i >> 1 & 1, i >> 2].map(|b| b as f32);
        let h: W = from_fn(|l| cpu::hash(cpu::hash(cell[0][l] + o[0], cell[1][l] + o[1]), cell[2][l] + o[2]));
        let way: [W; 3] = [from_fn(|l| { let v = h[l] * 61.; (v - v.floor()) * 2. - 1. }), from_fn(|l| { let v = h[l] * 1021.; (v - v.floor()) * 2. - 1. }), from_fn(|l| h[l] * 2. - 1.)];
        let lean: W = from_fn(|l| way[0][l] * (d[0][l] - o[0]) + way[1][l] * (d[1][l] - o[1]) + way[2][l] * (d[2][l] - o[2]));
        let share: [W; 3] = from_fn(|k| if o[k] > 0. { fade[k] } else { from_fn(|l| 1. - fade[k][l]) });
        for k in 0..3 {
            let (a, b, side) = ((k + 1) % 3, (k + 2) % 3, o[k] * 2. - 1.);
            for l in 0..LANES { out[k][l] += 1.4 * share[a][l] * share[b][l] * (share[k][l] * way[k][l] + side * turn[k][l] * lean[l]) }
        }
    }
    out
}
/// How the distance to the nearest seed (0) or the next (1) rises: straight away from it.
#[inline(always)]
fn cell_slopes(k: u8, p: &[[f32; LANES]; 3]) -> [[f32; LANES]; 3] {
    use std::array::from_fn;
    type W = [f32; LANES];
    if k > 1 { return [[0.; LANES]; 3] }
    let cell: [W; 3] = from_fn(|k| from_fn(|l| p[k][l].floor()));
    let mut near = [([9f32; LANES], [[0f32; LANES]; 3]); 2];
    for i in 0..27 {
        let o: [W; 3] = [from_fn(|l| cell[0][l] + (i % 3) as f32 - 1.), from_fn(|l| cell[1][l] + (i / 3 % 3) as f32 - 1.), from_fn(|l| cell[2][l] + (i / 9) as f32 - 1.)];
        let h: W = from_fn(|l| cpu::hash(cpu::hash(o[0][l], o[1][l]), o[2][l]));
        let seed: [W; 3] = [from_fn(|l| { let v = h[l] * 61.; v - v.floor() }), from_fn(|l| { let v = h[l] * 1021.; v - v.floor() }), h];
        let way: [W; 3] = from_fn(|k| from_fn(|l| p[k][l] - (o[k][l] + 0.5 + 0.8 * (seed[k][l] - 0.5))));
        let far: W = from_fn(|l| (way[0][l] * way[0][l] + way[1][l] * way[1][l] + way[2][l] * way[2][l]).sqrt());
        for l in 0..LANES {
            let (first, next) = (far[l] < near[0].0[l], far[l] < near[1].0[l]);
            if first { near[1].0[l] = near[0].0[l]; for k in 0..3 { near[1].1[k][l] = near[0].1[k][l] } }
            let to = if first { 0 } else { 1 };
            if first | next { near[to].0[l] = far[l]; for k in 0..3 { near[to].1[k][l] = way[k][l] } }
        }
    }
    let (far, way) = &near[k as usize];
    from_fn(|k| from_fn(|l| if far[l] > 0. { way[k][l] / far[l] } else { 0. }))
}
#[inline(always)]
fn lean_steps(code: &[(u16, Do)], r: &mut [Dual]) {
    use Binary::*;
    use Unary::*;
    for (to, does) in code {
        r[*to as usize] = match *does {
            Do::One(f, a) => {
                let a = &r[a as usize];
                let (x, v) = (a[0], cpu::unary(f, a[0]));
                match f {
                    Neg => chain(v, a, |_| -1.),
                    Abs => chain(v, a, |l| (x[l] > 0.) as u8 as f32 - (x[l] < 0.) as u8 as f32),
                    Floor | Ceil => chain(v, a, |_| 0.),
                    Fract => chain(v, a, |_| 1.),
                    Sqrt => chain(v, a, |l| if v[l] > 0. { 0.5 / v[l] } else { 0. }),
                    Sin => { let c = cpu::unary(Cos, x); chain(v, a, |l| c[l]) }
                    Cos => { let s = cpu::unary(Sin, x); chain(v, a, |l| -s[l]) }
                    Exp => chain(v, a, |l| v[l]),
                    Log => chain(v, a, |l| 1. / x[l]),
                    Atan => chain(v, a, |l| 1. / (1. + x[l] * x[l])),
                }
            }
            Do::Two(f, a, b) => {
                let (a, b) = (&r[a as usize], &r[b as usize]);
                let (x, y, v) = (a[0], b[0], cpu::binary(f, a[0], b[0]));
                match f {
                    Add => both(v, a, b, |_| 1., |_| 1.),
                    Sub => both(v, a, b, |_| 1., |_| -1.),
                    Mul => both(v, a, b, |l| y[l], |l| x[l]),
                    Div => both(v, a, b, |l| 1. / y[l], |l| -v[l] / y[l]),
                    Min => both(v, a, b, |l| (x[l] <= y[l]) as u8 as f32, |l| (x[l] > y[l]) as u8 as f32),
                    Max => both(v, a, b, |l| (x[l] >= y[l]) as u8 as f32, |l| (x[l] < y[l]) as u8 as f32),
                    Pow => both(v, a, b, |l| y[l] * x[l].powf(y[l] - 1.), |l| if x[l] > 0. { v[l] * x[l].ln() } else { 0. }),
                    Atan2 => both(v, a, b, |l| y[l] / (x[l] * x[l] + y[l] * y[l]), |l| -x[l] / (x[l] * x[l] + y[l] * y[l])),
                    Hash | Lt | Le | Gt | Ge | Eq | Ne => [v, [0.; LANES], [0.; LANES], [0.; LANES]],
                }
            }
            Do::Dice(k, of) => [cpu::diced(k, of.map(|a| r[a as usize][0])), [0.; LANES], [0.; LANES], [0.; LANES]],
            Do::Noise(of) => { let p = of.map(|a| r[a as usize][0]); after(cpu::noises(p), &noise_slopes(&p), of.map(|a| &r[a as usize])) }
            Do::Cells(k, of) => { let p = of.map(|a| r[a as usize][0]); after(cpu::cellses(p)[k as usize], &cell_slopes(k, &p), of.map(|a| &r[a as usize])) }
            Do::Pick(c, a, b) => {
                let (c, a, b) = (&r[c as usize][0], &r[a as usize], &r[b as usize]);
                std::array::from_fn(|k| std::array::from_fn(|l| if c[l] != 0. { a[k][l] } else { b[k][l] }))
            }
        };
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn lean_wide(code: &[(u16, Do)], r: &mut [Dual]) {
    lean_steps(code, r)
}
fn lean(code: &[(u16, Do)], r: &mut [Dual]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: it was just asked for.
        return unsafe { lean_wide(code, r) };
    }
    lean_steps(code, r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{
        source::{diff, Source},
        tape::Point,
        Compiler,
    };

    fn field(text: &str) -> Program {
        let mut c = Compiler::default();
        c.update(text, "surface").unwrap_or_else(|e| panic!("{e}\n{text}"));
        c.program().unwrap().clone()
    }
    fn formula(body: &str) -> Program {
        field(&format!("func surface(p vec3) float {{ return {body} }}"))
    }
    struct Dice(u64);
    impl Dice {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u32 << 24) as f32
        }
        fn within(&mut self, low: V, high: V) -> V {
            std::array::from_fn(|k| match (self.next() * 10.) as u32 { 0 => low[k], 1 => high[k], _ => (low[k] + (high[k] - low[k]) * self.next()).clamp(low[k], high[k]) })
        }
        fn boxed(&mut self, wide: f32) -> (V, V) {
            let size = wide * (0.02 + self.next().powi(3));
            let low: V = std::array::from_fn(|_| (self.next() - 0.5) * 2. * wide);
            (low, low.map(|v| v + size))
        }
    }
    /// Every kind of thing a shape is made of: roots at nothing, edges, chance by cells, steps, turns, choices, loops.
    fn shapes() -> Vec<(&'static str, Program)> {
        let noisy = "
func chance3(p vec3) float { return hash(hash(p.x, p.y), p.z) }
func leaning(c, d vec3) float { h := chance3(c)
 return dot(d, vec3(fract(h*61), fract(h*1021), h)*2 - 1) }
func noise(p vec3) float {
 c := floor(p)
 d := p - c
 t := d*d*d*(d*(d*6 - 15) + 10)
 a := mix(leaning(c, d), leaning(c + vec3(1,0,0), d - vec3(1,0,0)), t.x)
 b := mix(leaning(c + vec3(0,1,0), d - vec3(0,1,0)), leaning(c + vec3(1,1,0), d - vec3(1,1,0)), t.x)
 e := mix(leaning(c + vec3(0,0,1), d - vec3(0,0,1)), leaning(c + vec3(1,0,1), d - vec3(1,0,1)), t.x)
 f := mix(leaning(c + vec3(0,1,1), d - vec3(0,1,1)), leaning(c + vec3(1,1,1), d - vec3(1,1,1)), t.x)
 return mix(mix(a, b, t.y), mix(e, f, t.y), t.z)*1.4 }";
        vec![
            ("ball", formula("length(p) - 5")),
            ("block", formula("length(max(abs(p) - vec3(3, 4, 2), 0)) + min(max(abs(p.x) - 3, max(abs(p.y) - 4, abs(p.z) - 2)), 0)")),
            ("melted", formula("min(length(p) - 4, length(p - vec3(3, 1, 0)) - 3) - pow(max(2 - abs(length(p) - 4 - length(p - vec3(3, 1, 0)) + 3), 0)/2, 2)*0.5")),
            // As solids.ax and a head write it: two joined, one cut out of them, over a width that is no number; and what both have, over a power of two.
            ("fused", field("func fused(a, b, k float) float { h := max(k - abs(a - b), 0)/k\n return min(a, b) - h*h*h*k/6 }\nfunc surface(p vec3) float { return -fused(-fused(length(p) - 4, length(p - vec3(3, 1, 0)) - 3, 3), p.y - 2, 1.5 + abs(p.x)*0.1) }")),
            ("shared", field("func melted(a, b, melt float) float { h := max(melt - abs(a - b), 0)/max(melt, 0.000001)\n return min(a, b) - h*h*melt/4 }\nfunc surface(p vec3) float { return -melted(-(length(p) - 5), -(p.x + p.y - 1), 4) }")),
            ("again", formula("length(p - 3*floor(p/3 + 0.5)) - 0.8")),
            ("around", formula("length(vec3(length(p.xz)*cos(atan2(p.z, p.x) - 1.0471976*floor(atan2(p.z, p.x)/1.0471976 + 0.5)) - 4, p.y, length(p.xz)*sin(atan2(p.z, p.x) - 1.0471976*floor(atan2(p.z, p.x)/1.0471976 + 0.5)))) - 1")),
            ("wrung", formula("max(abs(cos(p.y*0.3)*p.x + sin(p.y*0.3)*p.z) - 2, max(abs(cos(p.y*0.3)*p.z - sin(p.y*0.3)*p.x) - 1, abs(p.y) - 6))")),
            ("wave", formula("sin(p.x)*cos(p.y) + sin(p.y)*cos(p.z) + sin(p.z)*cos(p.x)")),
            ("steps", formula("p.y - floor(p.x) - 0.5*ceil(p.z)")),
            ("choice", formula("select(p.x > 1, p.y - 2, length(p) - 3)")),
            ("lesser", formula("select(p.x < p.y, p.x, p.y) + select(p.y > p.z, p.y, p.z)")),
            ("bell", formula("exp(-dot(p, p)*0.05) - 0.4 + log(2 + abs(p.x))*0.01 + atan(p.y)*0.1")),
            ("thin", formula("abs(length(p) - 5) - 0.003")),
            ("quotient", formula("p.x/(1 + p.y*p.y) - 0.5/p.z")),
            ("rough", crate::field::grain::spelled(&field(&format!("{noisy}\nfunc surface(p vec3) float {{ return length(p) - 5 + noise(p/1.7) + 0.4*noise(p*1.3 + 9) }}")))),
            (
                "cells",
                crate::field::grain::spelled(&field(&format!("{noisy}\nfunc surface(q vec3) float {{\n p := q/2\n c := floor(p)\n first := 9\n second := 9\n for i := 0; i < 27; i++ {{\n  o := c + vec3(mod(i,3) - 1, mod(floor(i/3),3) - 1, floor(i/9) - 1)\n  h := chance3(o)\n  d := distance(p, o + 0.5 + 0.8*(vec3(fract(h*61), fract(h*1021), h) - 0.5))\n  if d < first {{\n   second = first\n   first = d\n  }} else {{ second = min(second, d) }}\n }}\n return second - first - 0.1 }}"))),
            ),
            // The same two as words of the machine.
            ("noises", { let mut p = field("func surface(p vec3) float { return length(p) - 5 + (p.x + p.y + p.z)*0 }"); let out = p.outputs[0]; let [x, y, z] = inputs(&p); p.ops.push(Op::Noise([x, y, z])); let n = p.ops.len(); p.ops.push(Op::Binary(Binary::Add, out, n - 1)); p.outputs = vec![n]; p }),
            ("seeds", { let mut p = field("func surface(p vec3) float { return (p.x + p.y + p.z)*0 - 0.3 }"); let out = p.outputs[0]; let of = inputs(&p); let n = p.ops.len(); p.ops.extend([Op::Cells(0, of), Op::Cells(1, of), Op::Cells(2, of), Op::Binary(Binary::Mul, n, n + 2), Op::Binary(Binary::Min, n + 1, n + 3), Op::Binary(Binary::Add, out, n + 4)]); p.outputs = vec![n + 5]; p }),
            ("dice", formula("length(p - (floor(p/3) + 0.2 + 0.6*dice(floor(p/3), 7))*3) - 0.7")),
        ]
    }

    fn inputs(p: &Program) -> [usize; 3] {
        std::array::from_fn(|k| p.ops.iter().position(|op| *op == Op::Input(k)).expect("it reads its place"))
    }

    #[test]
    fn an_interpolated_field_keeps_its_range_across_many_cells() {
        let p = field("func surface(p vec3) float {
            u := p.x + 7
            t := u - floor(u)
            return mix(p.y, p.z, t*t*t*(t*(t*6 - 15) + 10))
        }");
        let r = Ready::of(&p).unwrap();
        let other = Ready::of(&formula("mix(p.y, p.z, p.x)")).unwrap();
        for on in [On::Processor, On::Card] {
            let mut w = Work::default();
            let [a, b] = r.bound([-20., -2., 1.], [20., 1., 3.], on, &mut w).unwrap();
            assert!(a <= -2. && b >= 3. && a > -2.01 && b < 3.01, "{on:?} [{a}, {b}]");
            // A blend with weights outside the unit interval must still extrapolate.
            let [a, b] = other.bound([-1., -2., 3.], [2., -2., 3.], on, &mut w).unwrap();
            assert!(a <= -7. && b >= 8.);
        }
    }

    /// A head of thirty parts run into each other was looked into everywhere in its box, for each join took a little off what was known of the two before it.
    #[test]
    fn a_chain_of_joins_is_no_vaguer_than_its_parts() {
        let joins = "func fused(a, b, k float) float { h := max(k - abs(a - b), 0)/k\n return min(a, b) - h*h*h*k/6 }\nfunc melted(a, b, k float) float { h := max(k - abs(a - b), 0)/max(k, 0.000001)\n return min(a, b) - h*h*k/4 }\n";
        let (low, high) = ([-1., 59., -1.], [1., 61., 1.]);
        for join in ["fused(D, B, 24)", "melted(D, B, 16)", "-fused(-D, -B, 24)", "-melted(-D, -B, 18)", "fused(B, D, 20 + abs(p.x))"] {
            let mut text = format!("{joins}func surface(p vec3) float {{\n d0 := length(p) - 2\n");
            for k in 1..9 { text += &format!(" b{k} := length(p - vec3({}, 0, 0)) - 2\n d{k} := {}\n", 3 * k, join.replace('D', &format!("d{}", k - 1)).replace('B', &format!("b{k}"))) }
            let r = Ready::of(&field(&(text + " return d8 }"))).unwrap();
            assert_eq!(r.facts.iter().filter(|f| matches!(f, Fact::Melted { least: true, .. })).count(), 8, "{join}");
            let (mut w, mut dice) = (Work::default(), Dice(53));
            for on in [On::Processor, On::Card] {
                let [a, b] = r.bound(low, high, on, &mut w).unwrap();
                let short = r.shorten(&mut w, 1).unwrap_or_else(|| r.clone());
                let [c, d] = short.bound(low, high, on, &mut w).unwrap();
                for _ in 0..200 {
                    let v = r.at(dice.within(low, high), &mut w);
                    assert!((a..=b).contains(&v) && (c..=d).contains(&v), "{join} on {on:?}: {v} in {a}..{b}, {c}..{d}");
                    assert!(v - a < 7. && b - v < 7., "{join} on {on:?}: {v} in {a}..{b}");
                }
            }
        }
    }

    #[test]
    fn a_draw_is_constant_only_in_its_proved_cell() {
        let p = formula("dice(floor(p), 7).z");
        let ready = Ready::of(&p).unwrap();
        let mut work = Work::default();
        let (low, high) = ([-2.8, 1.1, 0.1], [-2.2, 1.9, 0.9]);
        let expected = cpu::dice([-3., 1., 0.], 7.)[2];
        let exact = Some([expected, expected]);
        for on in [On::Processor, On::Card] {
            assert_eq!(ready.bound(low, high, on, &mut work), exact);
            let short = ready.shorten(&mut work, 1).unwrap();
            assert_eq!(short.len(), 1);
            assert_eq!(short.at(high, &mut work).to_bits(), expected.to_bits());
            assert_eq!(ready.slope(low, high, on, &mut work).lean, Some([[0.; 2]; 3]));
            let across = [-2., 1.9, 0.9];
            assert_eq!(ready.bound(low, across, on, &mut work), Some([0., 1.]));
            assert!(ready.slope(low, across, on, &mut work).lean.is_none());
        }
    }

    #[test]
    fn whatever_it_comes_to_in_a_box_was_told_before() {
        let (mut w, mut dice) = (Work::default(), Dice(7));
        for (name, p) in shapes() {
            let r = Ready::of(&p).unwrap();
            for on in [On::Processor, On::Card] {
                for _ in 0..300 {
                    let (low, high) = dice.boxed(12.);
                    let bound = r.bound(low, high, on, &mut w);
                    let slope = r.slope(low, high, on, &mut w);
                    let mid: V = std::array::from_fn(|k| (low[k] + (high[k] - low[k]) / 2.).clamp(low[k], high[k]));
                    let half: V = std::array::from_fn(|k| ((high[k] as f64 - mid[k] as f64).max(mid[k] as f64 - low[k] as f64) as f32).next_up());
                    let about = slope.about(r.at(mid, &mut w), half);
                    for _ in 0..24 {
                        let q = dice.within(low, high);
                        let v = r.at(q, &mut w);
                        for (who, range) in [("bound", bound), ("slope", slope.range), ("about", about)] {
                            if let Some([lo, hi]) = range { assert!((lo..=hi).contains(&v), "{name}, {who}, {on:?}: {v} at {q:?} is not in {lo}..{hi} ({low:?} {high:?})") }
                        }
                    }
                }
            }
        }
    }

    /// Eight boxes asked about together are told what each of them is told by itself, and so is what is left of the formula there.
    #[test]
    fn eight_boxes_together_are_eight_boxes() {
        let (mut w, mut dice) = (Work::default(), Dice(43));
        for (name, p) in shapes() {
            let r = Ready::of(&p).unwrap();
            for turn in 0..120 {
                let on = if turn % 3 == 0 { On::Card } else { On::Processor };
                // The halves of one box, as they are asked, and now and then boxes from anywhere.
                let (low, high) = dice.boxed(9.);
                let all: [(V, V); EIGHT] = std::array::from_fn(|c| if turn % 5 == 4 { dice.boxed(9.) } else {
                    let mid: V = std::array::from_fn(|k| low[k] + (high[k] - low[k]) * 0.5);
                    (std::array::from_fn(|k| if c >> k & 1 == 1 { mid[k] } else { low[k] }), std::array::from_fn(|k| if c >> k & 1 == 1 { high[k] } else { mid[k] }))
                });
                let together = r.bounds(&all.map(|b| b.0), &all.map(|b| b.1), on, &mut w);
                let left: Vec<_> = (0..EIGHT).map(|l| { r.choose(l, &mut w); (r.leans(&mut w), r.shorten(&mut w, 1).map(|s| s.print())) }).collect();
                for (l, (low, high)) in all.into_iter().enumerate() {
                    let bound = r.bound(low, high, on, &mut w);
                    assert_eq!(together[l], bound, "{name} on {on:?} from {low:?} to {high:?}");
                    assert_eq!(left[l], (r.leans(&mut w), r.shorten(&mut w, 1).map(|s| s.print())), "{name} on {on:?} from {low:?} to {high:?}");
                }
            }
        }
    }

    /// Where `slope` comes to a slope, `leans` never said that it would not.
    #[test]
    fn nobody_is_told_that_it_leaps_where_it_rises() {
        let (mut w, mut dice) = (Work::default(), Dice(47));
        let (mut spared, mut missed, mut all) = (0, 0, 0);
        for (_, p) in shapes() {
            let r = Ready::of(&p).unwrap();
            for _ in 0..200 {
                let (low, high) = dice.boxed(9.);
                r.bound(low, high, On::Processor, &mut w);
                let leans = r.leans(&mut w);
                let lean = r.slope(low, high, On::Processor, &mut w).lean;
                // (The two do not round alike: what ends right at a border may be told either way, and costs a slope and nothing else.)
                (spared, missed, all) = (spared + !leans as usize, missed + (!leans && lean.is_some()) as usize, all + 1);
            }
        }
        assert!(spared * 10 > all && missed * 300 <= all, "{spared} spared and {missed} missed of {all}");
    }

    /// The shorter formula is the same formula to the bit, and so is the laid out one, whoever has more places to ask for than one.
    #[test]
    fn cell_offsets_reuse_coordinates_and_constants_but_keep_a_visible_zero_sign() {
        let mut w = Work::default();
        for on in [On::Processor, On::Card] {
            let ready = Ready::of(&formula("hash(floor(p.x) + 0, floor(p.y) + 0) + p.z")).unwrap();
            ready.bound([-2.; 3], [2.; 3], on, &mut w);
            let short = ready.shorten(&mut w, 2).unwrap();
            for x in [-1.5, -0., 0., 1.5] {
                let p = [x, -x, 0.25];
                assert_eq!(short.at(p, &mut w).to_bits(), ready.at(p, &mut w).to_bits());
            }
            let ready = Ready::of(&formula("floor(p.x)*p.z + floor(p.y)*p.z")).unwrap();
            ready.bound([3.1, 3.4, 0.], [3.6, 3.9, 2.], on, &mut w);
            let short = ready.shorten(&mut w, 3).unwrap();
            assert_eq!(short.code.iter().filter(|op| matches!(op, Ins::Const(_))).count(), 1);
            assert_eq!(short.at([3.5, 3.5, 1.], &mut w), 6.);
            let ready = Ready::of(&formula("atan2(floor(p.x) + 0, -1)")).unwrap();
            ready.bound([-1.; 3], [1.; 3], on, &mut w);
            let short = ready.shorten(&mut w, 1).unwrap_or_else(|| ready.clone());
            let p = [-0., 0., 0.];
            assert_eq!(short.at(p, &mut w).to_bits(), ready.at(p, &mut w).to_bits());
        }
    }

    #[test]
    fn what_is_left_says_the_same_to_the_bit() {
        let (mut w, mut regs, mut dice) = (Work::default(), Registers::default(), Dice(19));
        for (name, p) in shapes() {
            let (r, plain) = (Ready::of(&p).unwrap(), Point::of(&p).unwrap());
            let (mut saved, mut all) = (0, 0);
            for turn in 0..400 {
                let (low, high) = dice.boxed(9.);
                let on = if turn % 2 == 0 { On::Processor } else { On::Card };
                r.bound(low, high, on, &mut w);
                let short = r.shorten(&mut w, 1).unwrap_or_else(|| r.clone());
                // Once more, from what is left, in a smaller box.
                let mid = dice.within(low, high);
                let corner: V = std::array::from_fn(|k| low[k].max(mid[k] - (high[k] - low[k]) * 0.2));
                short.bound(corner, mid, on, &mut w);
                let shorter = short.shorten(&mut w, 1).unwrap_or_else(|| short.clone());
                assert!(shorter.len() <= short.len() && short.len() <= r.len());
                (saved, all) = (saved + r.len() - shorter.len(), all + r.len());
                for (of, low, high) in [(&short, low, high), (&shorter, corner, mid)] {
                    let code = Code::of(of).unwrap();
                    let places: Vec<V> = (0..37).map(|_| dice.within(low, high)).collect();
                    let mut out = vec![0.; places.len()];
                    code.many(&places, &mut out, &mut regs);
                    let mut leaning = vec![[0.; 4]; places.len()];
                    code.slopes(&places, &mut leaning, &mut regs);
                    for ((q, v), s) in places.iter().zip(&out).zip(&leaning) {
                        let is = plain.at::<1>(q)[0];
                        let is = if is.is_finite() { is } else { FAR };
                        assert_eq!(v.to_bits() << 1, is.to_bits() << 1, "{name} at {q:?}: {v}, not {is}");
                        assert_eq!(s[0].to_bits() << 1, is.to_bits() << 1);
                        assert_eq!(of.at(*q, &mut w).to_bits() << 1, is.to_bits() << 1);
                    }
                }
            }
            println!("{name}: {} instructions, {:.0} in a hundred gone", r.len(), 100. * saved as f64 / all as f64);
            if ["block", "rough", "cells", "choice"].contains(&name) { assert!(saved * 8 > all, "{name} never got shorter") }
        }
    }

    /// Where the language's own derivative says it is valid, the slope reckoned alongside is that derivative, and it lies in what was told for the box.
    #[test]
    fn its_slope_is_the_derivative_the_language_gives() {
        let (mut w, mut regs, mut dice) = (Work::default(), Registers::default(), Dice(23));
        for (name, p) in shapes() {
            let r = Ready::of(&p).unwrap();
            let code = Code::of(&r).unwrap();
            let Ok(g) = diff::grad(&crate::field::grain::spelled(&p), 0, &[diff::Var::Input(0), diff::Var::Input(1), diff::Var::Input(2)]) else { panic!("{name} has no derivative") };
            let mut machine = cpu::Machine::<1>::default();
            let mut held = 0;
            for _ in 0..200 {
                let (low, high) = dice.boxed(6.);
                let slope = r.slope(low, high, On::Processor, &mut w);
                let places: Vec<V> = (0..9).map(|_| dice.within(low, high)).collect();
                let mut out = vec![[0.; 4]; places.len()];
                code.slopes(&places, &mut out, &mut regs);
                for (q, o) in places.iter().zip(&out) {
                    let v = machine.eval(&g, q).unwrap();
                    if v[4] != 1. || !v[0].is_finite() { continue }
                    held += 1;
                    for k in 0..3 {
                        assert!((v[1 + k] - o[1 + k]).abs() <= 1e-4 + 2e-4 * v[1 + k].abs().max(o[1 + k].abs()), "{name} at {q:?} along {k}: {} and {}", v[1 + k], o[1 + k]);
                        if let Some(l) = slope.lean { let more = 1e-3 + 1e-3 * o[1 + k].abs(); assert!(o[1 + k] >= l[k][0] - more && o[1 + k] <= l[k][1] + more, "{name} at {q:?} along {k}: {} not in {:?}", o[1 + k], l[k]) }
                    }
                }
            }
            assert!(held > 300, "{name}: only {held} places had a derivative");
        }
    }

    #[test]
    fn a_length_at_nothing_and_an_edge_have_slopes_that_hold() {
        let mut w = Work::default();
        let slope = |text: &str, low: V, high: V, w: &mut Work| Ready::of(&formula(text)).unwrap().slope(low, high, On::Processor, w);
        // Round its middle a ball is as steep as anywhere: one mm in a mm along each axis, and never lost.
        let s = slope("length(p) - 5", [-1.; 3], [1.; 3], &mut w).lean.unwrap();
        assert!(s.iter().all(|r| (-1.0001..=-0.9999).contains(&r[0]) && (0.9999..=1.0001).contains(&r[1])));
        // Deep inside a block nothing of its outer length is left.
        let s = slope("length(max(abs(p) - vec3(9, 9, 9), 0)) + p.x", [1.; 3], [2.; 3], &mut w).lean.unwrap();
        assert_eq!(s, [[1., 1.], [0., 0.], [0., 0.]]);
        // On one side of a ball the way out is known, and the skin is one sheet.
        let s = slope("length(p) - 5", [3., -1., -1.], [6., 1., 1.], &mut w);
        assert_eq!(s.one_way(), Some(0));
        assert!(s.steepest().unwrap() < 1.5);
        // Over the edge of a cell chance leaps.
        assert!(slope("hash(floor(p.x)) + p.y", [0.5, 0., 0.], [1.5, 1., 1.], &mut w).lean.is_none());
        assert!(slope("hash(floor(p.x)) + p.y", [0.5, 0., 0.], [0.75, 1., 1.], &mut w).lean.is_some());
        // A choice between two that is the lesser of them does not.
        assert!(slope("select(p.x < p.y, p.x, p.y)", [-1.; 3], [1.; 3], &mut w).lean.is_some());
        assert!(slope("select(p.x < p.y, p.y, p.z)", [-1.; 3], [1.; 3], &mut w).lean.is_none());
    }

    #[test]
    fn what_is_left_goes_back_into_the_language() {
        let (mut w, mut dice) = (Work::default(), Dice(31));
        for (name, p) in shapes() {
            let (r, plain) = (Ready::of(&p).unwrap(), Point::of(&p).unwrap());
            for _ in 0..20 {
                let (low, high) = dice.boxed(5.);
                r.bound(low, high, On::Card, &mut w);
                let left = r.shorten(&mut w, 1).unwrap_or_else(|| r.clone()).program();
                assert!(crate::field::shader::hlsl(&left).contains("ax_field(float3 ax_i0)"));
                let mut machine = cpu::Machine::<1>::default();
                for _ in 0..8 {
                    let q = dice.within(low, high);
                    let (a, b) = (machine.eval(&left, &q).unwrap()[0], plain.at::<1>(&q)[0]);
                    assert!(a.to_bits() << 1 == b.to_bits() << 1 || a.is_nan() && b.is_nan(), "{name} at {q:?}: {a}, not {b}");
                }
            }
        }
    }

    #[test]
    fn one_print_is_one_formula() {
        let (a, b) = (Ready::of(&formula("min(p.x - 1, p.y)")).unwrap(), Ready::of(&formula("min(p.x - 2, p.y)")).unwrap());
        assert_ne!(a.print(), b.print());
        let mut w = Work::default();
        // Where the side that was changed never wins, nothing has changed.
        let left = |r: &Ready, w: &mut Work| { r.bound([5., -1., 0.], [6., 0., 1.], On::Processor, w); r.shorten(w, 1).unwrap().print() };
        assert_eq!(left(&a, &mut w), left(&b, &mut w));
        // A dial that is turned is another formula, wherever it is read.
        let text = |k: f32| Source::plain(&format!("dial wide = {k} in 0..9\nfunc surface(p vec3) float {{ return max(length(p) - 5, p.y - wide) }}")).unwrap();
        let turned = |k: f32| Ready::of(&diff::compile(&text(k), "surface").unwrap()).unwrap();
        let (a, b) = (turned(1.), turned(2.));
        assert_ne!(a.print(), b.print());
        let below = |r: &Ready, w: &mut Work| { r.bound([4., -2., -1.], [6., -1.5, 1.], On::Processor, w); r.shorten(w, 1).unwrap().print() };
        assert_eq!(below(&a, &mut w), below(&b, &mut w));
    }

    #[test]
    fn a_nothing_whose_sign_is_asked_for_is_never_told_as_a_number() {
        // atan2(-0, -1) and atan2(0, -1) are half a turn to either side.
        let p = formula("atan2(p.y*floor(p.x), 0 - 1 - p.z*p.z)");
        let r = Ready::of(&p).unwrap();
        let plain = Point::of(&p).unwrap();
        let mut w = Work::default();
        r.bound([0.1, -1., 0.], [0.9, 1., 1.], On::Processor, &mut w);
        let short = r.shorten(&mut w, 1).unwrap_or_else(|| r.clone());
        for y in [-1., 1.] { assert_eq!(short.at([0.5, y, 0.5], &mut w).to_bits(), plain.at::<1>(&[0.5, y, 0.5])[0].to_bits()) }
    }
}
