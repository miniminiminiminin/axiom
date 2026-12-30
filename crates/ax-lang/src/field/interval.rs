//! What one instruction can come to when each number it reads is only known to lie between two others. Every rule holds for what the machine really reckons, rounding
//! included, and not for the number a mathematician would write down. Where nothing can be said the answer is None, and whoever asks has to reckon the formula itself.
use crate::field::{cpu, Binary, Unary};

/// Both ends belong to it. None: nothing is known, it may even be no number.
pub type Range = Option<[f32; 2]>;

/// Who reckons the formula. The processor rounds every single step to the nearest number and fuses none, so a step whose reads are known is known to the bit. A card may
/// round otherwise, fuse two steps into one and flush what is almost nothing to nothing: its ranges are wider, by our own allowance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum On {
    #[default]
    Processor,
    Card,
}

impl On {
    /// The most a sum, a product, a quotient or a root is off, as a share of itself.
    pub fn unit(self) -> f64 {
        match self {
            On::Processor => f64::EPSILON * 268_435_456. * 1.001, // 2^-24
            On::Card => f64::EPSILON * 1_073_741_824.,            // 2^-22
        }
    }
    /// What a step may lose beside its share: a card may take what is almost nothing for nothing. The processor loses nothing that way in a sum, and no more than its last digit
    /// in a product.
    pub fn least(self) -> f64 {
        match self {
            On::Processor => 0.,
            On::Card => f32::MIN_POSITIVE as f64,
        }
    }
    /// How far off the functions out of a library are: a share of the result and an amount beside it.
    /// (The C library says one unit in the last place for the processor. Direct3D asks of a sine no more than .0008.)
    pub fn library(self, f: Unary) -> [f64; 2] {
        match (self, f) {
            (On::Processor, _) => [4.8e-7, 1e-9],
            (On::Card, Unary::Sin | Unary::Cos | Unary::Atan) => [0., 1e-3],
            (On::Card, _) => [4e-6, 2e-6],
        }
    }
}

/// Two ends as a range. What could be flushed to nothing reaches down to nothing.
pub fn span(lo: f32, hi: f32) -> Range {
    if !lo.is_finite() || !hi.is_finite() || lo > hi {
        return None;
    }
    Some([if lo.is_subnormal() { lo.min(0.) } else { lo }, if hi.is_subnormal() { hi.max(0.) } else { hi }])
}

/// Ends of a sum, product, quotient or root. Rounding keeps the order of numbers, so on the processor the rounded ends are the ends of all rounded results.
fn rounded(lo: f32, hi: f32, on: On) -> Range {
    match on {
        On::Processor => span(lo, hi),
        On::Card => {
            // However a card rounds, what cannot be less than nothing never is: a power of it stays a number.
            let much = On::Card.unit() as f32;
            let (p, q) = (lo - lo.abs() * much - f32::MIN_POSITIVE, hi + hi.abs() * much + f32::MIN_POSITIVE);
            span(if lo >= 0. { p.max(0.) } else { p }, if hi <= 0. { q.min(0.) } else { q })
        }
    }
}
fn library(lo: f32, hi: f32, [share, more]: [f64; 2]) -> Range {
    let (share, more) = (share as f32, more as f32);
    span(lo - lo.abs() * share - more, hi + hi.abs() * share + more)
}

/// The most and the least a wave reaches between two places of its argument. `quarter`: where it is at its top, in whole turns: 0 for a cosine, .25 for a sine.
pub fn wave(a: f64, b: f64, quarter: f64) -> [f64; 2] {
    let turn = std::f64::consts::TAU;
    if b - a >= turn || a.abs().max(b.abs()) > 1e6 {
        return [-1., 1.];
    }
    let (x, y) = (a / turn - quarter, b / turn - quarter);
    // A top lies wherever x is whole, a bottom half way between.
    let through = |shift: f64| (x - shift - 1e-9).ceil() <= y - shift + 1e-9;
    let (u, v) = ((x * turn).cos(), (y * turn).cos());
    [if through(0.5) { -1. } else { u.min(v) }, if through(0.) { 1. } else { u.max(v) }]
}

/// The same bits from everybody: the card's own rounding cannot be seen in it.
fn plain(f: Binary, a: f32, b: f32, v: f32) -> bool {
    let (x, y) = (a as f64, if f == Binary::Sub { -(b as f64) } else { b as f64 });
    let whole = match f {
        // Of two that are far apart even this sum is rounded. Then what is taken from it again is not what was put in.
        Binary::Add | Binary::Sub if (x + y) - x != y || (x + y) - y != x => return false,
        Binary::Add | Binary::Sub => x + y,
        Binary::Mul => x * y,
        Binary::Div | Binary::Pow | Binary::Atan2 => return false,
        _ => return true,
    };
    v as f64 == whole && !v.is_subnormal()
}

pub fn unary(f: Unary, [a, b]: [f32; 2], on: On) -> Range {
    use Unary::*;
    let steady = matches!(f, Neg | Abs | Floor | Ceil);
    if a == b && a != 0. && (steady || on == On::Processor) {
        let v = cpu::unary::<1>(f, [a])[0];
        return span(v, v);
    }
    match f {
        Neg => span(-b, -a),
        Abs => span(if a <= 0. && b >= 0. { 0. } else { a.abs().min(b.abs()) }, a.abs().max(b.abs())),
        Floor => span(a.floor(), b.floor()),
        Ceil => span(a.ceil(), b.ceil()),
        Fract => {
            let k = a.floor();
            if k != b.floor() {
                return Some([0., 1.]);
            }
            rounded(a - k, b - k, on).map(|[p, q]| [p.clamp(0., 1.), q.clamp(0., 1.)])
        }
        Sqrt if a >= 0. => rounded(a.sqrt(), b.sqrt(), on).map(|[p, q]| [p.max(0.), q]),
        Sin | Cos => {
            // Direct3D asks for no better than .001, and every program we write holds a wave to 1 itself.
            let more = on.library(f)[1].max(3e-7) as f32;
            if on == On::Card && a.abs().max(b.abs()) > 314. {
                return Some([-1., 1.]);
            }
            let [lo, hi] = wave(a as f64, b as f64, if f == Sin { 0.25 } else { 0. });
            span((lo as f32 - more).max(-1.), (hi as f32 + more).min(1.))
        }
        Exp => {
            // The card takes it out of a power of two, whose argument was rounded before.
            let [share, more] = on.library(f);
            let share = if on == On::Card { share + a.abs().max(b.abs()) as f64 * 2.4e-7 } else { share };
            library(a.exp(), b.exp(), [share, more]).map(|[p, q]| [p.max(0.), q])
        }
        Log if a > 0. => library(a.ln(), b.ln(), on.library(f)),
        Atan => library(a.atan(), b.atan(), on.library(f)),
        _ => None,
    }
}

fn truth(yes: bool, no: bool) -> Range {
    Some(if yes { [1., 1.] } else if no { [0., 0.] } else { [0., 1.] })
}

/// `same`: both numbers come out of one register, so they are equal wherever they are.
pub fn binary(f: Binary, [a, b]: [f32; 2], [c, d]: [f32; 2], same: bool, on: On) -> Range {
    use Binary::*;
    if a == b && c == d {
        // Which sign a zero has is not seen in a range, and these three see it.
        let blind = matches!(f, Atan2 | Div | Pow) && (a == 0. || c == 0.);
        let v = cpu::binary::<1>(f, [a], [c])[0];
        if !blind && (on == On::Processor || plain(f, a, c, v)) {
            return span(v, v);
        }
    }
    match f {
        Add => rounded(a + c, b + d, on),
        Sub if same => Some([0., 0.]),
        Sub => rounded(a - d, b - c, on),
        Mul if same => {
            let (p, q) = (a * a, b * b);
            rounded(if a <= 0. && b >= 0. { 0. } else { p.min(q) }, p.max(q), on).map(|[p, q]| [p.max(0.), q])
        }
        Mul => {
            let v = [a * c, a * d, b * c, b * d];
            rounded(v.into_iter().fold(f32::INFINITY, f32::min), v.into_iter().fold(f32::NEG_INFINITY, f32::max), on)
        }
        Div if c > 0. || d < 0. => {
            let v = [a / c, a / d, b / c, b / d];
            rounded(v.into_iter().fold(f32::INFINITY, f32::min), v.into_iter().fold(f32::NEG_INFINITY, f32::max), on)
        }
        Pow => power([a, b], [c, d], on),
        Atan2 => angle([a, b], [c, d], on),
        Min => span(a.min(c), b.min(d)),
        Max => span(a.max(c), b.max(d)),
        Hash => Some([0., 1.]),
        Lt => truth(!same && b < c, same || a >= d),
        Le => truth(same || b <= c, a > d),
        Gt => truth(!same && a > d, same || b <= c),
        Ge => truth(same || a >= d, b < c),
        Eq => truth(same || a == d && b == c, b < c || a > d),
        Ne => truth(b < c || a > d, same || a == d && b == c),
        Div => None,
    }
}

/// A fixed cell and owner give a single draw. Across cells we can bound the result but cannot interpolate it.
pub fn dice(k: u8, of: [Range; 4]) -> Range {
    if k >= 3 {
        return None;
    }
    let one = of.map(|r| r.and_then(|[a, b]| (a == b).then_some(a)));
    let [Some(x), Some(y), Some(z), Some(own)] = one else { return Some([0., 1.]) };
    // Out-of-range float-to-integer casts need not agree across targets.
    if [x, y, z].iter().any(|&v| !(i32::MIN as f32..i32::MAX as f32).contains(&v)) || !(0.0..u32::MAX as f32).contains(&own) {
        return Some([0., 1.]);
    }
    let v = cpu::dice([x, y, z], own)[k as usize];
    Some([v, v])
}

/// The most `noise` comes to either way, and the most it changes along one axis over its unit, whatever its corners drew: at the middle of a cell with every draw at its end.
pub const NOISE: f32 = 2.101;
pub const NOISE_STEEP: f64 = 6.48;
/// What it is off at most by all it rounds on the way.
const NOISE_OFF: f64 = 2e-5;
/// Gradient noise at a place (cpu.rs `noise`). Within one cell the draws of its corners are known, and between them it goes the straight way at every step; over more cells
/// only that it never comes to more than it can. It leaps nowhere.
pub fn noise(at: [Range; 3], on: On) -> Range {
    let [Some(x), Some(y), Some(z)] = at else { return None };
    let at = [x, y, z];
    if on == On::Processor && at.iter().all(|[a, b]| a == b) {
        let v = cpu::noise(at.map(|r| r[0]));
        return span(v, v);
    }
    let Some(cell) = cell(at) else { return Some([-NOISE, NOISE]) };
    let d: [[f64; 2]; 3] = std::array::from_fn(|k| at[k].map(|v| v as f64 - cell[k] as f64));
    let fade = |t: f64| t * t * t * (t * (t * 6. - 15.) + 10.);
    let mut corners = [[0f64; 2]; 8];
    for (i, to) in corners.iter_mut().enumerate() {
        let o = [i & 1, i >> 1 & 1, i >> 2].map(|b| b as f32);
        let h = cpu::hash(cpu::hash(cell[0] + o[0], cell[1] + o[1]), cell[2] + o[2]);
        let fract = |v: f32| v - v.floor();
        let way = [fract(h * 61.), fract(h * 1021.), h].map(|v| (v * 2. - 1.) as f64);
        for k in 0..3 {
            let (p, q) = (way[k] * (d[k][0] - o[k] as f64), way[k] * (d[k][1] - o[k] as f64));
            *to = [to[0] + p.min(q), to[1] + p.max(q)];
        }
    }
    // Between two of them by so much: for every share both ends only rise with both, and with the share they go one way.
    for (k, d) in d.iter().enumerate() {
        let share = [fade(d[0].clamp(0., 1.)), fade(d[1].clamp(0., 1.))];
        for i in 0..4 >> k {
            let (a, b) = (corners[2 * i], corners[2 * i + 1]);
            let at = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            let (p, q) = (at(share[0]), at(share[1]));
            corners[i] = [p[0].min(q[0]), p[1].max(q[1])];
        }
    }
    meet(outwards([corners[0][0] * 1.4 - NOISE_OFF, corners[0][1] * 1.4 + NOISE_OFF]), [-NOISE, NOISE])
}
/// The one cell of whole numbers all of a box lies in, if it is one.
pub fn cell(at: [[f32; 2]; 3]) -> Option<[f32; 3]> {
    let c = at.map(|r| r[0].floor());
    // Beyond this a corner beside it would be rounded to another.
    at.iter().zip(c).all(|(r, c)| r[1].floor() == c && c.abs() < 8e6).then_some(c)
}
/// Cells round strewn seeds (cpu.rs `cells`): how far the nearest is (0), the next (1), and what the nearest drew (2). Within one cell it is asked about the same seeds
/// everywhere, and no distance changes faster than the place does. Before rounding, the seed in this cell is within .9 of a diagonal,
/// and the one across the nearest face within sqrt(1.4² + .9² + .9²).
pub fn cells(k: u8, at: [Range; 3], on: On) -> Range {
    let [Some(x), Some(y), Some(z)] = at else { return None };
    let at = [x, y, z];
    if on == On::Processor && at.iter().all(|[a, b]| a == b) {
        let v = cpu::cells(at.map(|r| r[0]))[k.min(2) as usize];
        return span(v, v);
    }
    // At large coordinates even adding half a cell rounds. Allow three additions on
    // each axis (neighbour, centre, jitter) and sqrt(3) for their combined error.
    // Neither stored distance can exceed the initial 9, even if the seeds coincide.
    let scale = at.into_iter().flatten().map(f32::abs).fold(0., f32::max) as f64;
    let pad = 6. * (scale + 4.) * on.unit();
    let cap = if k < 2 { ([1.56, 1.9][k as usize] + pad).min(9.) as f32 } else { 1. };
    let whole = Some([0., cap]);
    if cell(at).is_none() { return whole }
    let mid = at.map(|[a, b]| a + (b - a) * 0.5);
    // The midpoint below is on the processor. A card may have rounded its seeds differently.
    let rounding = if on == On::Card { 2. * pad } else { 0. };
    let far = at.iter().zip(mid).map(|([a, b], m)| ((m - a).max(b - m) as f64).powi(2)).sum::<f64>().sqrt() + 1e-5 + rounding;
    let is = cpu::cells(mid);
    let about = |v: f32| meet(outwards([(v as f64 - far).max(0.), v as f64 + far]), [0., cap]);
    match k {
        0 | 1 => about(is[k as usize]),
        // As long as no other can have come nearer, it is the same seed.
        _ if (is[1] - is[0]) as f64 > 2. * far => span(is[2], is[2]),
        _ => whole,
    }
}

fn power([a, b]: [f32; 2], [c, d]: [f32; 2], on: On) -> Range {
    let ends = |v: &[f32]| (v.iter().copied().fold(f32::INFINITY, f32::min), v.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    if a > 0. || a == 0. && c > 0. {
        // For one of the two held still it only rises or only falls in the other, so its ends are at the corners.
        let (lo, hi) = ends(&[a.powf(c), a.powf(d), b.powf(c), b.powf(d)]);
        let share = match on {
            On::Processor => 4.8e-7,
            On::Card => 1e-5 * (1. + c.abs().max(d.abs()) as f64 * 16.),
        };
        return library(lo, hi, [share, 1e-37]).map(|[p, q]| [p.max(0.), q]);
    }
    // Below nothing a card has no power at all. The processor has the whole ones.
    if on == On::Card || c != d || c.fract() != 0. || c.abs() > 64. {
        return None;
    }
    if c == 0. {
        return Some([1., 1.]);
    }
    let crosses = a <= 0. && b >= 0.;
    if c < 0. && crosses {
        return None;
    }
    let (lo, hi) = ends(&[a.powf(c), b.powf(c)]);
    let even = (c as i32) % 2 == 0;
    library(if even && crosses { 0. } else { lo }, hi, [4.8e-7, 1e-37]).map(|[p, q]| [if even { p.max(0.) } else { p }, q])
}

/// atan2(y, x).
fn angle([a, b]: [f32; 2], [c, d]: [f32; 2], on: On) -> Range {
    let slack = on.library(Unary::Atan);
    if a <= 0. && b >= 0. && c <= 0. {
        // Round the middle, or over the cut on its left, it takes any way. What a card says of the middle itself is its own affair.
        return if on == On::Card && d >= 0. { None } else { library(-std::f32::consts::PI, std::f32::consts::PI, slack) };
    }
    let v = [a.atan2(c), a.atan2(d), b.atan2(c), b.atan2(d)];
    library(v.into_iter().fold(f32::INFINITY, f32::min), v.into_iter().fold(f32::NEG_INFINITY, f32::max), slack)
}

/// `x - every*floor(x/every + from)` with |x| up to `far`: something said again and again. Between two whole steps it runs from one end of these to the other, and
/// rounding can carry it over an end by no more than a few of the last digits of x.
pub fn folded(far: f32, every: f32, from: f32) -> [f32; 2] {
    let (p, q) = (-every * from, every * (1. - from));
    let more = 1.2e-6 * (far + every.abs() * (1. + from.abs()));
    [p.min(q) - more, p.max(q) + more]
}

/// What two things known of one number say together.
pub fn meet(a: Range, b: [f32; 2]) -> Range {
    a.map(|[lo, hi]| {
        let (p, q) = (lo.max(b[0]), hi.min(b[1]));
        if p <= q { [p, q] } else { [lo, hi] }
    })
}

/// Outwards to numbers a register can hold.
pub fn outwards([lo, hi]: [f64; 2]) -> Range {
    let (p, q) = (lo as f32, hi as f32);
    span(if p as f64 > lo { p.next_down() } else { p }, if (q as f64) < hi { q.next_up() } else { q })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: [Unary; 11] = [Unary::Neg, Unary::Abs, Unary::Floor, Unary::Ceil, Unary::Fract, Unary::Sqrt, Unary::Sin, Unary::Cos, Unary::Exp, Unary::Log, Unary::Atan];
    const TWO: [Binary; 15] = [
        Binary::Add, Binary::Sub, Binary::Mul, Binary::Div, Binary::Pow, Binary::Min, Binary::Max, Binary::Atan2, Binary::Hash, Binary::Lt, Binary::Le, Binary::Gt, Binary::Ge, Binary::Eq, Binary::Ne,
    ];
    /// Numbers that go wrong first: whole ones, both zeros, the middle of a step, tiny ones and large ones.
    const ENDS: [f32; 19] = [-900., -7.5, -std::f32::consts::PI, -2., -1., -0.75, -1e-3, -1e-30, -0., 0., 1e-30, 1e-3, 0.5, 1., 1.5, 2., 3., 41.25, 900.];

    /// A run of numbers that is the same every time.
    struct Dice(u64);
    impl Dice {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 40) as f32 / (1u32 << 24) as f32
        }
        fn within(&mut self, [a, b]: [f32; 2]) -> f32 {
            match (self.next() * 8.) as u32 {
                0 => a,
                1 => b,
                _ => (a + (b - a) * self.next()).clamp(a, b),
            }
        }
    }
    fn boxes() -> Vec<[f32; 2]> {
        let mut all = vec![];
        for (i, a) in ENDS.iter().enumerate() { for b in &ENDS[i..] { all.push([*a, *b]) } }
        all
    }

    #[test]
    fn every_result_lies_in_the_range_that_was_told() {
        let mut dice = Dice(3);
        for on in [On::Processor, On::Card] {
            for f in ONE {
                for r in boxes() {
                    let Some([lo, hi]) = unary(f, r, on) else { continue };
                    for _ in 0..24 {
                        let x = dice.within(r);
                        let v = cpu::unary::<1>(f, [x])[0];
                        assert!((lo..=hi).contains(&v), "{f:?} of {x} in {r:?} is {v}, not {lo}..{hi} on {on:?}");
                    }
                }
            }
            for f in TWO {
                for r in boxes() {
                    for s in boxes() {
                        let Some([lo, hi]) = binary(f, r, s, false, on) else { continue };
                        for _ in 0..4 {
                            let (x, y) = (dice.within(r), dice.within(s));
                            let v = cpu::binary::<1>(f, [x], [y])[0];
                            assert!((lo..=hi).contains(&v), "{x} {f:?} {y} in {r:?} {s:?} is {v}, not {lo}..{hi} on {on:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_number_and_itself_know_more_than_two_numbers() {
        let mut dice = Dice(11);
        for on in [On::Processor, On::Card] {
            for f in TWO {
                for r in boxes() {
                    let Some([lo, hi]) = binary(f, r, r, true, on) else { continue };
                    for _ in 0..24 {
                        let x = dice.within(r);
                        let v = cpu::binary::<1>(f, [x], [x])[0];
                        assert!((lo..=hi).contains(&v), "{x} {f:?} itself in {r:?} is {v}, not {lo}..{hi} on {on:?}");
                    }
                }
            }
        }
        assert_eq!(binary(Binary::Mul, [-2., 3.], [-2., 3.], true, On::Processor), Some([0., 9.]));
        assert_eq!(binary(Binary::Mul, [-2., 3.], [-2., 3.], false, On::Processor), Some([-6., 9.]));
        assert_eq!(binary(Binary::Sub, [-2., 3.], [-2., 3.], true, On::Card), Some([0., 0.]));
    }

    #[test]
    fn a_noise_and_a_cell_lie_in_what_was_told_of_their_box() {
        let mut dice = Dice(17);
        let (mut known, mut all) = (0, 0);
        for turn in 0..6000 {
            let wide = [0.02, 0.2, 0.7, 3.][turn % 4];
            let low: [f32; 3] = std::array::from_fn(|_| (dice.next() - 0.5) * 60.);
            let at = low.map(|v| [v, v + wide * dice.next()]);
            for on in [On::Processor, On::Card] {
                let ranges = [noise(at.map(Some), on), cells(0, at.map(Some), on), cells(1, at.map(Some), on), cells(2, at.map(Some), on)].map(|r| r.expect("it always has one"));
                for _ in 0..12 {
                    let p = at.map(|r| dice.within(r));
                    let c = cpu::cells(p);
                    for (v, [lo, hi]) in [cpu::noise(p), c[0], c[1], c[2]].into_iter().zip(ranges) { assert!((lo..=hi).contains(&v), "{v} at {p:?} in {at:?} is not in {lo}..{hi}") }
                }
                (known, all) = (known + (ranges[0][1] - ranges[0][0] < 1.) as i32, all + 1);
            }
        }
        assert!(known * 3 > all, "{known} of {all} boxes are told more closely than anywhere");
        // The most it can come to is out of reach of any draw, and it is never far from it that a place was seen.
        let most = (0..200_000).map(|_| cpu::noise(std::array::from_fn(|_| (dice.next() - 0.5) * 900.)).abs()).fold(0., f32::max);
        assert!(most > 0.9 && most < NOISE, "{most}");
    }

    #[test]
    fn cell_bounds_cover_rounded_seeds_even_when_half_a_cell_is_lost() {
        let odd = 8_388_611f32;
        assert_eq!(cpu::cells([odd; 3])[0], 3f32.sqrt());
        assert_eq!(cpu::cells([odd + 1.; 3])[0], 0.);
        for size in [0.25, 32., 8_192., 65_536., 4_194_304., odd, 16_777_216., 1e16] {
            for x in [size, -size] {
                let high = (x + 1.).max(x.next_up());
                for at in [[[x, high]; 3], [[x, high], [0., 0.25], [-0.25, 0.]]] {
                    for on in [On::Processor, On::Card] {
                        for k in 0..3 {
                            let [a, b] = cells(k, at.map(Some), on).unwrap();
                            for i in 0usize..8 {
                                let p = std::array::from_fn(|j| at[j][(i >> j) & 1]);
                                let v = cpu::cells(p)[k as usize];
                                assert!((a..=b).contains(&v), "{k} at {p:?} gives {v} outside {a}..{b} on {on:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_card_never_takes_less_than_nothing_for_what_is_none_of_it() {
        // One less a wave at its top, and then a power of it: with a wave of 1.001 it would be no number.
        let wave = unary(Unary::Sin, [0., 40.], On::Card).unwrap();
        assert_eq!(wave, [-1., 1.]);
        let rest = binary(Binary::Sub, [1., 1.], unary(Unary::Abs, wave, On::Card).unwrap(), false, On::Card).unwrap();
        assert!(rest[0] == 0. && binary(Binary::Pow, rest, [1.7, 1.7], false, On::Card).is_some(), "{rest:?}");
        assert!(binary(Binary::Div, [0., 3.], [2., 5.], false, On::Card).unwrap()[0] == 0.);
    }

    #[test]
    fn what_is_known_to_the_bit_stays_so() {
        // Whole numbers added are the same whole number everywhere, so chance drawn for a cell is one number for the whole cell.
        for on in [On::Processor, On::Card] {
            let cell = unary(Unary::Floor, [3.1, 3.9], on).unwrap();
            assert_eq!(cell, [3., 3.]);
            let next = binary(Binary::Add, cell, [1., 1.], false, on).unwrap();
            assert_eq!(next, [4., 4.]);
            let v = cpu::hash(4., 7.);
            assert_eq!(binary(Binary::Hash, next, [7., 7.], false, on), Some([v, v]));
        }
        // What is lost of the smaller of two may be lost otherwise there.
        assert!(binary(Binary::Add, [1e30, 1e30], [1., 1.], false, On::Card).is_none_or(|[lo, hi]| lo < hi));
        // A third is no number a register holds: the card may come to its neighbour.
        let [lo, hi] = binary(Binary::Mul, [0.1, 0.1], [3., 3.], false, On::Card).unwrap();
        assert!(lo < hi);
    }

    #[test]
    fn a_thing_said_again_and_again_stays_within_its_step() {
        let mut dice = Dice(5);
        for every in [0.75f32, 13., -4.5] {
            for from in [0f32, 0.5, 0.25] {
                for _ in 0..20_000 {
                    let x = (dice.next() - 0.5) * 6000.;
                    let v = x - every * (x / every + from).floor();
                    let [lo, hi] = folded(3000., every, from);
                    assert!((lo..=hi).contains(&v), "{x} every {every} from {from}: {v} not in {lo}..{hi}");
                }
            }
        }
    }
}
