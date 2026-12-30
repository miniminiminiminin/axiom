//! Sixteen-point trigonometry for the AVX-512 tape, using wide.rs's double-precision polynomials and rounding order.
use super::{Binary, Do, Lane, Unary};
use crate::field::wide::{ATAN, COS, FAR, SIN, WHOLE};
use std::{arch::x86_64::*, f64::consts::{FRAC_2_PI, FRAC_PI_2, PI}};

type One = unsafe extern "win64" fn(*mut Lane, *const Lane);
type Two = unsafe extern "win64" fn(*mut Lane, *const Lane, *const Lane);

/// Only the sixteen-wide emitter may call the returned address.
pub(super) fn target(does: &Do) -> Option<(u64, u16, Option<u16>)> {
    let one = |f: One, a| Some((f as usize as u64, a, None));
    match *does {
        Do::One(Unary::Sin, a) => one(turn::<false>, a),
        Do::One(Unary::Cos, a) => one(turn::<true>, a),
        Do::One(Unary::Atan, a) => one(atan, a),
        Do::Two(Binary::Atan2, y, x) => Some((atan2 as Two as usize as u64, y, Some(x))),
        _ => None,
    }
}

type D = __m512d;

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn halves(x: __m512) -> [D; 2] {
    [_mm512_cvtps_pd(_mm512_castps512_ps256(x)), _mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(x))]
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn join(lo: D, hi: D) -> __m512 {
    _mm512_insertf32x8::<1>(_mm512_castps256_ps512(_mm512_cvtpd_ps(lo)), _mm512_cvtpd_ps(hi))
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn poly<const N: usize>(coefficients: &[f64; N], z: D) -> D {
    let mut v = _mm512_set1_pd(coefficients[N - 1]);
    for i in (0..N - 1).rev() {
        v = _mm512_add_pd(_mm512_set1_pd(coefficients[i]), _mm512_mul_pd(z, v));
    }
    v
}

/// The two low bits of the rounded number of quarter turns select the polynomial and sign.
#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn turned<const COSINE: bool>(x: D) -> D {
    let k = _mm512_add_pd(_mm512_mul_pd(x, _mm512_set1_pd(FRAC_2_PI)), _mm512_set1_pd(WHOLE));
    let mut q = _mm512_castpd_si512(k);
    if COSINE { q = _mm512_add_epi64(q, _mm512_set1_epi64(1)) }
    let k = _mm512_sub_pd(k, _mm512_set1_pd(WHOLE));
    let r = _mm512_sub_pd(x, _mm512_mul_pd(k, _mm512_set1_pd(1.5707963109016418)));
    let r = _mm512_sub_pd(r, _mm512_mul_pd(k, _mm512_set1_pd(1.5893254773528196e-08)));
    let z = _mm512_mul_pd(r, r);
    let sin = _mm512_add_pd(r, _mm512_mul_pd(_mm512_mul_pd(r, z), poly(&SIN, z)));
    let base = _mm512_sub_pd(_mm512_set1_pd(1.), _mm512_mul_pd(_mm512_set1_pd(0.5), z));
    let cos = _mm512_add_pd(base, _mm512_mul_pd(_mm512_mul_pd(z, z), poly(&COS, z)));
    let v = _mm512_mask_blend_pd(_mm512_test_epi64_mask(q, _mm512_set1_epi64(1)), sin, cos);
    let sign = _mm512_and_pd(_mm512_castsi512_pd(_mm512_slli_epi64::<62>(q)), _mm512_set1_pd(-0.));
    _mm512_xor_pd(v, sign)
}

/// Leave the common path free of scalar library calls, even for mixed inputs.
#[cold]
#[inline(never)]
fn distant<const COSINE: bool>(input: Lane, out: &mut Lane, mut mask: u16) {
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        out[i] = if COSINE { input[i].cos() } else { input[i].sin() };
        mask &= mask - 1;
    }
}

#[target_feature(enable = "avx512f,avx512dq")]
unsafe extern "win64" fn turn<const COSINE: bool>(out: *mut Lane, a: *const Lane) {
    // SAFETY: the emitter passes complete 16-float slots. Take both halves before reusing a slot.
    let x = unsafe { _mm512_loadu_ps(a.cast()) };
    let [lo, hi] = halves(x);
    let result = join(turned::<COSINE>(lo), turned::<COSINE>(hi));
    let size = _mm512_andnot_ps(_mm512_set1_ps(-0.), x);
    let far = _mm512_cmp_ps_mask::<_CMP_NLE_UQ>(size, _mm512_set1_ps(FAR));
    // SAFETY: copy exceptional inputs before the store, since a and out can be identical.
    unsafe {
        if far == 0 {
            _mm512_storeu_ps(out.cast(), result);
        } else {
            let original = *a;
            _mm512_storeu_ps(out.cast(), result);
            distant::<COSINE>(original, &mut *out, far);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn angle(y: D, x: D) -> D {
    let sign = _mm512_set1_pd(-0.);
    let u = _mm512_andnot_pd(sign, y);
    let v = _mm512_andnot_pd(sign, x);
    let steep = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(u, v);
    let less = _mm512_min_pd(u, v);
    let more = _mm512_max_pd(u, v);
    let nonzero = _mm512_cmp_pd_mask::<_CMP_NEQ_UQ>(more, _mm512_setzero_pd());
    let infinite = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(less, _mm512_set1_pd(f64::INFINITY));
    let t = _mm512_maskz_div_pd(nonzero & !infinite, less, more);
    let t = _mm512_mask_mov_pd(t, infinite, _mm512_set1_pd(1.));
    let z = _mm512_mul_pd(t, t);
    let a = _mm512_add_pd(t, _mm512_mul_pd(_mm512_mul_pd(t, z), poly(&ATAN, z)));
    let a = _mm512_mask_sub_pd(a, steep, _mm512_set1_pd(FRAC_PI_2), a);
    // The sign bits of both zeroes matter at the branch cut.
    let left = _mm512_movepi64_mask(_mm512_castpd_si512(x));
    let a = _mm512_mask_sub_pd(a, left, _mm512_set1_pd(PI), a);
    let a = _mm512_or_pd(a, _mm512_and_pd(y, sign));
    _mm512_mask_mov_pd(a, _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(x, y), _mm512_set1_pd(f64::NAN))
}

#[target_feature(enable = "avx512f,avx512dq")]
unsafe extern "win64" fn atan(out: *mut Lane, y: *const Lane) {
    // SAFETY: the emitter passes complete slots and the input is read before the store.
    let [a, b] = halves(unsafe { _mm512_loadu_ps(y.cast()) });
    let one = _mm512_set1_pd(1.);
    unsafe { _mm512_storeu_ps(out.cast(), join(angle(a, one), angle(b, one))) }
}

#[target_feature(enable = "avx512f,avx512dq")]
unsafe extern "win64" fn atan2(out: *mut Lane, y: *const Lane, x: *const Lane) {
    // SAFETY: the emitter passes complete slots. Either input can be the output.
    unsafe {
        let [a, b] = halves(_mm512_loadu_ps(y.cast()));
        let [c, d] = halves(_mm512_loadu_ps(x.cast()));
        _mm512_storeu_ps(out.cast(), join(angle(a, c), angle(b, d)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::sixteen;
    use crate::field::wide;

    fn same(expected: Lane, got: Lane) {
        for (a, b) in expected.into_iter().zip(got) {
            assert!(a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(), "{a:?} != {b:?}");
        }
    }

    #[test]
    fn both_halves_match_wide_at_quadrants_cutoffs_and_overlapping_slots() {
        if !sixteen() { return }
        let edge: Lane = [0., -0., 1., -1., f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(1),
            FAR, -FAR, f32::from_bits(FAR.to_bits() + 1), -f32::MAX, f32::MIN_POSITIVE, -0.75, 2.5, -3.];
        for i in 0..96 {
            let y: Lane = if i < 16 { edge } else {
                std::array::from_fn(|l| ((16 * i + l) as f32 - 896.) * std::f32::consts::FRAC_PI_4)
            };
            let x: Lane = std::array::from_fn(|l| edge[(l + i) % 16]);
            for (op, expected) in [(Unary::Sin, wide::sin(y)), (Unary::Cos, wide::cos(y)), (Unary::Atan, wide::atan(y))] {
                let (address, a, b) = target(&Do::One(op, 7)).unwrap();
                assert_eq!((a, b), (7, None));
                let mut got = y;
                let slot = &raw mut got;
                // SAFETY: feature check above, target returns a unary Win64 entry for this op.
                unsafe { std::mem::transmute::<u64, One>(address)(slot, slot) }
                same(expected, got);
            }
            let (address, a, b) = target(&Do::Two(Binary::Atan2, 5, 8)).unwrap();
            assert_eq!((a, b), (5, Some(8)));
            let mut got = x;
            let slot = &raw mut got;
            // SAFETY: feature check above, target returns a binary Win64 entry for atan2.
            unsafe { std::mem::transmute::<u64, Two>(address)(slot, &y, slot) }
            same(wide::atan2(y, x), got);
        }
    }
}
