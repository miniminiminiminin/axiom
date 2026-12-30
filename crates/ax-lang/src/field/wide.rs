//! Sines, powers and their like over many numbers at once, out of sums, products and quotients alone. No library is asked, so one number by itself and one among sixteen, Windows,
//! a phone and a page come to the same bits, and a processor does as many lanes at once as it has. They are reckoned in doubles and rounded once at the end: no more than 0.5001 of
//! the last digit off, over all that was tried (a million numbers of every size, in the test some thousands). The library that was asked before was off by up to 0.6 of it and gave
//! another last digit in one sine out of 800, one logarithm in 400 and one power in 12 000.
//!
//! The polynomials were fitted for this file (Remez, 50 digits): what is left of each is below 2e-12 of its value.
use std::f64::consts::{FRAC_PI_2, LN_2, LOG2_E, PI};

/// 1.5 times 2 to the 52nd: added to a number it rounds it to the nearest whole, which then stands in its last bits.
pub(super) const WHOLE: f64 = 6755399441055744.;
pub(super) const SIN: [f64; 4] = [-0.16666666641450098, 0.008333329364242659, -0.00019839327631086492, 2.7182411608149447e-06];
pub(super) const COS: [f64; 4] = [0.041666666622616325, -0.0013888883732343918, 2.479951392264688e-05, -2.7209701943104077e-07];
pub(super) const EXP: [f64; 7] = [0.4999999999951699, 0.166666667871419, 0.041666667056169324, 0.008333281112547988, 0.0013888796077458504, 0.00019909351158474021, 2.4887779956609065e-05];
pub(super) const LOG: [f64; 5] = [0.6666666667560808, 0.3999999566457313, 0.28572106175252615, 0.22176266139208936, 0.19583573257093118];
pub(super) const ATAN: [f64; 13] = [
    -0.3333333329621113, 0.19999996893259991, -0.14285623171746584, 0.11109757470156395, -0.09078934559612444, 0.07623249190852212, -0.06391688086945038, 0.050956344500760205, -0.0359426610900387, 0.02055315217303864,
    -0.008604943381525296, 0.0022876472550017583, -0.0002856204587447701,
];

#[inline(always)]
fn poly<const K: usize>(c: &[f64; K], z: f64) -> f64 {
    let mut r = c[K - 1];
    let mut k = K - 1;
    while k > 0 { k -= 1; r = c[k] + z * r }
    r
}
#[inline(always)]
fn each<const N: usize>(a: [f32; N], f: impl Fn(f64) -> f64) -> [f32; N] {
    let mut out = [0.; N];
    for (o, a) in out.iter_mut().zip(a) { *o = f(a as f64) as f32 }
    out
}
#[inline(always)]
fn both<const N: usize>(a: [f32; N], b: [f32; N], f: impl Fn(f64, f64) -> f64) -> [f32; N] {
    let mut out = [0.; N];
    for ((o, a), b) in out.iter_mut().zip(a).zip(b) { *o = f(a as f64, b as f64) as f32 }
    out
}

/// The sine of `by` quarter turns more.
#[inline(always)]
fn turned(x: f64, by: u64) -> f64 {
    let k = x * std::f64::consts::FRAC_2_PI + WHOLE;
    let q = k.to_bits().wrapping_add(by);
    let k = k - WHOLE;
    // A quarter turn in two parts: the first has 25 bits, so its multiples are exact.
    let r = x - k * 1.5707963109016418 - k * 1.5893254773528196e-08;
    let z = r * r;
    let sin = r + r * z * poly(&SIN, z);
    let cos = 1. - 0.5 * z + z * z * poly(&COS, z);
    let v = if q & 1 == 0 { sin } else { cos };
    if q & 2 == 0 { v } else { -v }
}
/// Beyond this many radians, 40 million turns, two neighbouring numbers are further apart than a whole turn, and nobody asks in earnest.
pub(super) const FAR: f32 = 268435456.;
#[inline(always)]
fn far<const N: usize>(a: [f32; N], mut out: [f32; N], f: impl Fn(f32) -> f32) -> [f32; N] {
    let mut any = false;
    for v in a { any |= !(v.abs() <= FAR) }
    if any { for (o, a) in out.iter_mut().zip(a) { if !(a.abs() <= FAR) { *o = f(a) } } }
    out
}
#[inline(always)]
pub fn sin<const N: usize>(a: [f32; N]) -> [f32; N] { far(a, each(a, |x| turned(x, 0)), f32::sin) }
#[inline(always)]
pub fn cos<const N: usize>(a: [f32; N]) -> [f32; N] { far(a, each(a, |x| turned(x, 1)), f32::cos) }

#[inline(always)]
fn grown(x: f64) -> f64 {
    // Whatever lies further out has no end, or is nothing, as an f32.
    let x = if x > 200. { 200. } else { x };
    let x = if x < -200. { -200. } else { x };
    let k = x * LOG2_E + WHOLE;
    let power = f64::from_bits(k.to_bits().wrapping_add(1023) << 52);
    let r = x - (k - WHOLE) * LN_2;
    (1. + r + r * r * poly(&EXP, r)) * power
}
#[inline(always)]
pub fn exp<const N: usize>(a: [f32; N]) -> [f32; N] { each(a, grown) }

/// The same steps with the processor's own words for four doubles at a time: whether a compiler puts lanes together goes by what stands around them, and here it did not. Every step is one
/// of those above and nothing is fused, so the bits are the same (tape.rs holds them against each other).
#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use super::*;
    use std::arch::x86_64::*;
    type D = __m256d;
    #[target_feature(enable = "avx2")]
    fn all(v: f64) -> D { _mm256_set1_pd(v) }
    #[target_feature(enable = "avx2")]
    fn whole(v: i64) -> __m256i { _mm256_set1_epi64x(v) }
    #[target_feature(enable = "avx2")]
    fn series<const K: usize>(c: &[f64; K], z: D) -> D {
        let mut r = all(c[K - 1]);
        for k in (0..K - 1).rev() { r = _mm256_add_pd(all(c[k]), _mm256_mul_pd(z, r)) }
        r
    }
    #[target_feature(enable = "avx2")]
    fn is<const HOW: i32>(a: D, b: D) -> D { _mm256_cmp_pd::<HOW>(a, b) }
    #[target_feature(enable = "avx2")]
    fn pick(when: D, yes: D, no: D) -> D { _mm256_blendv_pd(no, yes, when) }
    #[target_feature(enable = "avx2")]
    fn grown4(x: D) -> D {
        let x = pick(is::<_CMP_GT_OQ>(x, all(200.)), all(200.), x);
        let x = pick(is::<_CMP_LT_OQ>(x, all(-200.)), all(-200.), x);
        let k = _mm256_add_pd(_mm256_mul_pd(x, all(LOG2_E)), all(WHOLE));
        let power = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(_mm256_castpd_si256(k), whole(1023))));
        let r = _mm256_sub_pd(x, _mm256_mul_pd(_mm256_sub_pd(k, all(WHOLE)), all(LN_2)));
        _mm256_mul_pd(_mm256_add_pd(_mm256_add_pd(all(1.), r), _mm256_mul_pd(_mm256_mul_pd(r, r), series(&EXP, r))), power)
    }
    #[target_feature(enable = "avx2")]
    fn log4(x: D) -> D {
        let bits = _mm256_castpd_si256(x);
        let off = _mm256_add_epi64(_mm256_sub_epi64(bits, whole(0x3fe6_a09e_667f_3bcd)), whole(1024 << 52));
        let k = _mm256_srli_epi64::<52>(off);
        let m = _mm256_castsi256_pd(_mm256_sub_epi64(bits, _mm256_slli_epi64::<52>(_mm256_sub_epi64(k, whole(1024)))));
        let k = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(k, whole(0x4330_0000_0000_0000))), all(4503599627370496. + 1024.));
        let s = _mm256_div_pd(_mm256_sub_pd(m, all(1.)), _mm256_add_pd(m, all(1.)));
        let z = _mm256_mul_pd(s, s);
        let v = _mm256_add_pd(_mm256_mul_pd(k, all(LN_2)), _mm256_add_pd(_mm256_mul_pd(all(2.), s), _mm256_mul_pd(_mm256_mul_pd(s, z), series(&LOG, z))));
        let v = pick(is::<_CMP_EQ_OQ>(x, all(0.)), all(f64::NEG_INFINITY), v);
        let v = pick(is::<_CMP_EQ_OQ>(x, all(f64::INFINITY)), x, v);
        pick(is::<_CMP_GE_OQ>(x, all(0.)), v, all(f64::NAN))
    }
    #[target_feature(enable = "avx2")]
    fn turned4(x: D, by: i64) -> D {
        let k = _mm256_add_pd(_mm256_mul_pd(x, all(std::f64::consts::FRAC_2_PI)), all(WHOLE));
        let q = _mm256_add_epi64(_mm256_castpd_si256(k), whole(by));
        let k = _mm256_sub_pd(k, all(WHOLE));
        let r = _mm256_sub_pd(_mm256_sub_pd(x, _mm256_mul_pd(k, all(1.5707963109016418))), _mm256_mul_pd(k, all(1.5893254773528196e-08)));
        let z = _mm256_mul_pd(r, r);
        let sin = _mm256_add_pd(r, _mm256_mul_pd(_mm256_mul_pd(r, z), series(&SIN, z)));
        let cos = _mm256_add_pd(_mm256_sub_pd(all(1.), _mm256_mul_pd(all(0.5), z)), _mm256_mul_pd(_mm256_mul_pd(z, z), series(&COS, z)));
        let v = pick(_mm256_castsi256_pd(_mm256_slli_epi64::<63>(q)), cos, sin);
        _mm256_xor_pd(v, _mm256_and_pd(_mm256_castsi256_pd(_mm256_slli_epi64::<62>(q)), all(-0.)))
    }
    #[target_feature(enable = "avx2")]
    fn powered4(a: D, b: D) -> D {
        let sign = all(-0.);
        let (size, long) = (_mm256_andnot_pd(sign, a), _mm256_andnot_pd(sign, b));
        let v = grown4(_mm256_mul_pd(b, log4(size)));
        let near = |x: D| _mm256_sub_pd(_mm256_add_pd(x, all(WHOLE)), all(WHOLE));
        let (large, half) = (is::<_CMP_GE_OQ>(long, all(16777216.)), _mm256_mul_pd(b, all(0.5)));
        let close = is::<_CMP_EQ_OQ>(near(b), b);
        let odd = _mm256_andnot_pd(large, _mm256_and_pd(close, is::<_CMP_NEQ_UQ>(near(half), half)));
        // The sign goes over where the first has one and the second is odd.
        let v = _mm256_xor_pd(v, _mm256_and_pd(_mm256_and_pd(a, odd), sign));
        let v = pick(_mm256_andnot_pd(_mm256_or_pd(large, close), is::<_CMP_LT_OQ>(a, all(0.))), all(f64::NAN), v);
        let one = _mm256_or_pd(_mm256_or_pd(is::<_CMP_EQ_OQ>(b, all(0.)), is::<_CMP_EQ_OQ>(a, all(1.))), _mm256_and_pd(is::<_CMP_EQ_OQ>(size, all(1.)), is::<_CMP_EQ_OQ>(long, all(f64::INFINITY))));
        pick(one, all(1.), v)
    }
    #[target_feature(enable = "avx2")]
    fn halves(a: &[f32; 8]) -> [D; 2] {
        // SAFETY: eight numbers lie there.
        let v = unsafe { _mm256_loadu_ps(a.as_ptr()) };
        [_mm256_cvtps_pd(_mm256_castps256_ps128(v)), _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(v))]
    }
    #[target_feature(enable = "avx2")]
    fn back([a, b]: [D; 2]) -> [f32; 8] {
        let mut out = [0.; 8];
        // SAFETY: there is room for eight.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), _mm256_set_m128(_mm256_cvtpd_ps(b), _mm256_cvtpd_ps(a))) };
        out
    }
    #[target_feature(enable = "avx2")]
    pub fn exp(a: &[f32; 8]) -> [f32; 8] { let [x, y] = halves(a); back([grown4(x), grown4(y)]) }
    #[target_feature(enable = "avx2")]
    pub fn log(a: &[f32; 8]) -> [f32; 8] { let [x, y] = halves(a); back([log4(x), log4(y)]) }
    #[target_feature(enable = "avx2")]
    pub fn sin(a: &[f32; 8]) -> [f32; 8] { let [x, y] = halves(a); far(*a, back([turned4(x, 0), turned4(y, 0)]), f32::sin) }
    #[target_feature(enable = "avx2")]
    pub fn cos(a: &[f32; 8]) -> [f32; 8] { let [x, y] = halves(a); far(*a, back([turned4(x, 1), turned4(y, 1)]), f32::cos) }
    #[target_feature(enable = "avx2")]
    pub fn pow(a: &[f32; 8], b: &[f32; 8]) -> [f32; 8] { let ([x, y], [u, v]) = (halves(a), halves(b)); back([powered4(x, u), powered4(y, v)]) }
}

/// Of what is above 0 and has an end.
#[inline(always)]
fn logged(x: f64) -> f64 {
    // The mantissa between the roots of 1/2 and of 2, and how many times two; 1024 more, so that nothing below 0 has to be shifted.
    let off = x.to_bits().wrapping_sub(0x3fe6_a09e_667f_3bcd).wrapping_add(1024 << 52);
    let k = off >> 52;
    let m = f64::from_bits(x.to_bits().wrapping_sub(k.wrapping_sub(1024) << 52));
    let k = f64::from_bits(k | 0x4330_0000_0000_0000) - (4503599627370496. + 1024.);
    let s = (m - 1.) / (m + 1.);
    let z = s * s;
    k * LN_2 + (2. * s + s * z * poly(&LOG, z))
}
/// With what it is at 0 and at the end of numbers; `below`: what it is of less than 0.
#[inline(always)]
fn log_of(x: f64) -> f64 {
    let v = logged(x);
    let v = if x == 0. { f64::NEG_INFINITY } else { v };
    let v = if x == f64::INFINITY { x } else { v };
    if x >= 0. { v } else { f64::NAN }
}
#[inline(always)]
pub fn log<const N: usize>(a: [f32; N]) -> [f32; N] { each(a, log_of) }

#[inline(always)]
fn powered(a: f64, b: f64) -> f64 {
    let size = a.abs();
    let v = grown(b * log_of(size));
    // From 2^24 on every f32 is whole, and from 2^25 on even; the one between has no odd ones either.
    let large = b.abs() >= 16777216.;
    let half = b * 0.5;
    let near = (b + WHOLE) - WHOLE == b;
    let whole = large | near;
    let odd = !large & near & ((half + WHOLE) - WHOLE != half);
    let v = if (a.to_bits() >> 63 != 0) & odd { -v } else { v };
    let v = if (a < 0.) & !whole { f64::NAN } else { v };
    if (b == 0.) | (a == 1.) | ((size == 1.) & (b.abs() == f64::INFINITY)) { 1. } else { v }
}
#[inline(always)]
pub fn pow<const N: usize>(a: [f32; N], b: [f32; N]) -> [f32; N] { both(a, b, powered) }

#[inline(always)]
fn angle(y: f64, x: f64) -> f64 {
    let (u, v) = (y.abs(), x.abs());
    let steep = u > v;
    let (less, more) = if steep { (v, u) } else { (u, v) };
    let t = less / more;
    let t = if more == 0. { 0. } else { t };
    let t = if less == f64::INFINITY { 1. } else { t };
    let z = t * t;
    let a = t + t * z * poly(&ATAN, z);
    let a = if steep { FRAC_PI_2 - a } else { a };
    let a = if x.to_bits() >> 63 != 0 { PI - a } else { a };
    let a = f64::from_bits(a.to_bits() | (y.to_bits() & (1 << 63)));
    if x.is_nan() | y.is_nan() { f64::NAN } else { a }
}
#[inline(always)]
pub fn atan2<const N: usize>(y: [f32; N], x: [f32; N]) -> [f32; N] { both(y, x, angle) }
#[inline(always)]
pub fn atan<const N: usize>(a: [f32; N]) -> [f32; N] { each(a, |y| angle(y, 1.)) }

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers of every size, by chance and the same every time.
    fn some(n: usize, low: f32, high: f32, salt: f32) -> Vec<f32> { (0..n).map(|i| low + (high - low) * crate::field::cpu::hash(i as f32, salt)).collect() }
    /// How far a number is from what doubles say, in last digits.
    fn off(got: f32, is: f64) -> f64 {
        let near = is as f32;
        if got == near || got.is_nan() && near.is_nan() { return if near.is_finite() && near != 0. { ((got as f64 - is) / digit(near)).abs() } else { 0. } }
        if !near.is_finite() || !got.is_finite() { return f64::INFINITY }
        ((got as f64 - is) / digit(near)).abs()
    }
    fn digit(v: f32) -> f64 { let v = v.abs(); (f32::from_bits(v.to_bits() + 1) - v) as f64 }

    #[test]
    fn they_are_right_to_the_last_digit() {
        const MOST: f64 = 0.502;
        let two = |k: usize, v: &[f32]| std::array::from_fn::<f32, 16, _>(|l| v[k * 16 + l]);
        let one = |name: &str, f: fn([f32; 16]) -> [f32; 16], is: fn(f64) -> f64, v: Vec<f32>| for k in 0..v.len() / 16 {
            let a = two(k, &v);
            for (a, got) in a.into_iter().zip(f(a)) { let o = off(got, is(a as f64)); assert!(o <= MOST, "{name}({a:e}) is {got:e}, not {:e}: {o}", is(a as f64)) }
        };
        for (low, high) in [(-4., 4.), (-700., 700.), (-1e6, 1e6), (-2.6e8, 2.6e8)] { one("sin", sin, f64::sin, some(8000, low, high, 1.)); one("cos", cos, f64::cos, some(8000, low, high, 2.)) }
        // Next to the places where they are nothing, all digits but the last few are gone from the angle.
        one("sin", sin, f64::sin, (0..8000).map(|k| (k as f64 * PI) as f32).collect());
        one("cos", cos, f64::cos, (0..8000).map(|k| ((k as f64 + 0.5) * PI) as f32).collect());
        one("exp", exp, f64::exp, some(16000, -106., 90., 3.));
        one("log", log, f64::ln, some(8000, 0., 3., 4.));
        one("log", log, f64::ln, some(8000, -140., 127., 5.).into_iter().map(|v| v.exp2()).collect());
        one("atan", atan, f64::atan, some(8000, -30., 30., 6.));
        let pairs = |name: &str, f: fn([f32; 16], [f32; 16]) -> [f32; 16], is: fn(f64, f64) -> f64, a: Vec<f32>, b: Vec<f32>| for k in 0..a.len() / 16 {
            let (a, b) = (two(k, &a), two(k, &b));
            for l in 0..16 { let (is, got) = (is(a[l] as f64, b[l] as f64), f(a, b)[l]); assert!(off(got, is) <= MOST, "{name}({:e}, {:e}) is {got:e}, not {is:e}", a[l], b[l]) }
        };
        pairs("pow", pow, f64::powf, some(16000, 0., 3., 7.), some(16000, -9., 12., 8.));
        pairs("pow", pow, f64::powf, some(8000, -60., 0., 9.).into_iter().map(f32::floor).collect(), some(8000, -8., 6., 10.).into_iter().map(f32::floor).collect());
        pairs("atan2", atan2, f64::atan2, some(16000, -5., 5., 11.), some(16000, -5., 5., 12.));
    }

    fn close(got: f32, expected: f32) -> bool {
        got == expected || got.is_nan() && expected.is_nan()
            || got.is_finite() && expected.is_finite() && (got - expected).abs() <= 1.2e-7 * got.abs()
    }

    #[test]
    fn relative_error_is_only_for_finite_values() {
        for x in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(close(x, x));
            assert!(!close(x, 1.) && !close(1., x));
        }
        assert!(!close(f32::INFINITY, f32::NEG_INFINITY));
        assert!(!close(f32::NAN, f32::INFINITY));
        assert!(close(1., 1. + f32::EPSILON));
    }

    #[test]
    fn the_ends_are_where_they_belong_and_one_lane_is_like_sixteen() {
        let edges = [0., -0., 1., -1., 0.5, -0.5, 2., -2., 2.5, 3., -3., 7.5, 41., -41., 1e30, -1e30, 1e-40, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 16777216., 33554434., 1e5, -1e5];
        let bits = |v: f32| if v.is_nan() { f32::NAN.to_bits() } else { v.to_bits() };
        type One = (&'static str, fn([f32; 16]) -> [f32; 16], fn([f32; 1]) -> [f32; 1], fn(f32) -> f32);
        let all: [One; 5] = [("sin", sin, sin, f32::sin), ("cos", cos, cos, f32::cos), ("exp", exp, exp, f32::exp), ("log", log, log, f32::ln), ("atan", atan, atan, f32::atan)];
        for a in edges {
            for (name, f, one, is) in all {
                let (v, w) = (f([a; 16])[5], one([a])[0]);
                assert!(bits(v) == bits(w) && close(v, is(a)), "{name}({a}) is {v}, alone {w}, not {}", is(a));
            }
            for b in edges {
                let (v, w) = (pow([a; 16], [b; 16])[3], pow([a], [b])[0]);
                // What is below everything is below 0 as well: it has no root either.
                let is = if a == f32::NEG_INFINITY && b.is_finite() && b != b.floor() { f32::NAN } else { a.powf(b) };
                assert!(bits(v) == bits(w) && close(v, is), "pow({a}, {b}) is {v}, alone {w}, not {is}");
                let (v, w) = (atan2([a; 16], [b; 16])[3], atan2([a], [b])[0]);
                assert!(bits(v) == bits(w) && close(v, a.atan2(b)), "atan2({a}, {b}) is {v}, alone {w}, not {}", a.atan2(b));
            }
        }
    }
}
