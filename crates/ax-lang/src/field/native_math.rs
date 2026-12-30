//! EVEX lowering of wide.rs log, exp and pow. Keep two sets of eight doubles in the register allocator.
use super::{At::{self, Reg}, Do, Maker, Unary, NOWHERE};
use crate::field::wide::{COS, EXP, FAR, LOG, SIN, WHOLE};
use std::f64::consts::{LN_2, LOG2_E};

// EVEX.W=1, mandatory 66 prefix. The normal encoder supplies L'L=10.
const PD: u8 = 0x81;
const ADD: u8 = 0x58;
const SUB: u8 = 0x5c;
const MUL: u8 = 0x59;

impl Maker<'_> {
    /// The common path keeps the neighbouring operations in registers. Only
    /// vectors with a non-finite or very distant angle call the full reducer.
    pub(super) fn angles(&mut self, a: u16, outputs: [(u16, Unary); 2]) -> (usize, usize, Vec<u8>) {
        let input = self.reg(a);
        let [r, k, q, z, t, sin, cos, side] = std::array::from_fn(|_| self.free());
        let mut results = [[0; 2]; 2];
        let count = if outputs[1].0 == NOWHERE { 1 } else { 2 };
        for result in &mut results[..count] { *result = [self.free(), self.free()] }
        let abs = self.constant(0x7fff_ffff);
        let far = self.constant(FAR.to_bits());
        self.vex(0, 1, 0x54, t, input, At::Const(abs));
        self.compare(1, t, At::Const(far), 6);
        self.out.extend([0xc5, 0xf8, 0x98, 0xc9, 0x0f, 0x85, 0, 0, 0, 0]);
        let to = self.out.len();
        let [scale, whole, hi, lo, half, one, bit, sign] = [
            std::f64::consts::FRAC_2_PI, WHOLE, 1.5707963109016418, 1.5893254773528196e-08,
            0.5, 1., f64::from_bits(1), -0.,
        ].map(|v| self.double(v));
        for h in 0..2 {
            self.half(r, input, h == 1);
            self.pd(MUL, k, r, scale);
            self.pd(ADD, k, k, whole);
            self.pd(SUB, t, k, whole);
            self.pd(MUL, z, t, hi);
            self.pd(SUB, r, r, Reg(z));
            self.pd(MUL, t, t, lo);
            self.pd(SUB, r, r, Reg(t));
            self.pd(MUL, z, r, Reg(r));
            self.polynomial(sin, z, &SIN);
            self.pd(MUL, t, r, Reg(z));
            self.pd(MUL, sin, sin, Reg(t));
            self.pd(ADD, sin, r, Reg(sin));
            self.polynomial(cos, z, &COS);
            self.pd(MUL, t, z, Reg(z));
            self.pd(MUL, cos, cos, Reg(t));
            self.pd(MUL, t, z, half);
            self.pd(0x10, r, 0, one);
            self.pd(SUB, r, r, Reg(t));
            self.pd(ADD, cos, r, Reg(cos));
            for j in 0..count {
                let quarter = if outputs[j].1 == Unary::Cos { self.pd(0xd4, q, k, bit); q } else { k };
                self.vex(PD, 2, 0x27, 1, quarter, bit); // vptestmq
                self.encode(PD, 2, 0x65, side, sin, Reg(cos), 1);
                self.pd(0x73, 6, t, Reg(quarter)); self.out.push(62);
                self.pd(0x54, t, t, sign);
                self.pd(0x57, t, side, Reg(t));
                self.pd(0x5a, results[j][h], 0, Reg(t));
            }
        }
        for [low, high] in &results[..count] {
            self.vex(1, 3, 0x1a, *low, *low, Reg(*high)); self.out.push(1);
        }
        let back = self.out.len();
        // Build the exceptional path after the hot body. Save precisely the
        // live values that the ABI allows the callee to destroy. Inputs may
        // overlap the last output, never the first of two.
        let mut kept = vec![];
        for y in 0..32u8 {
            if let Some(r) = self.holds[y as usize] {
                if !outputs.iter().any(|o| o.0 == r) && self.next(r).is_some() {
                    if self.dirty[y as usize] || self.fixed[r as usize].is_some() {
                        self.vex(0, 1, 0x11, y, 0, At::Frame(r));
                    }
                    kept.push((y, r));
                }
            }
        }
        self.vex(0, 1, 0x11, input, 0, At::Frame(a));
        for &(out, op) in &outputs[..count] {
            let who = super::trig::target(&Do::One(op, a)).unwrap().0;
            self.out.extend([0x48, 0x8d, 0x8b]);
            self.out.extend((out as u32 * 64).to_le_bytes());
            self.out.extend([0x48, 0x8d, 0x93]);
            self.out.extend((a as u32 * 64).to_le_bytes());
            self.out.extend([0x48, 0xb8]);
            self.out.extend(who.to_le_bytes());
            self.out.extend([0xff, 0xd0]);
        }
        for (y, r) in kept { self.vex(0, 1, 0x10, y, 0, At::Frame(r)) }
        for i in 0..count {
            let dest = results[i][0];
            self.vex(0, 1, 0x10, dest, 0, At::Frame(outputs[i].0));
            self.made(outputs[i].0, dest);
        }
        (to, back, self.out.split_off(back))
    }
    fn double(&mut self, v: f64) -> At {
        let bits = v.to_bits();
        let pool = &mut self.consts;
        At::Const(*self.known.entry(bits).or_insert_with(|| {
            let halves = [f32::from_bits(bits as u32), f32::from_bits((bits >> 32) as u32)];
            pool.push(std::array::from_fn(|i| halves[i & 1]));
            pool.len() - 1
        }))
    }
    fn pd(&mut self, op: u8, y: u8, a: u8, b: At) { self.vex(PD, 1, op, y, a, b) }
    fn half(&mut self, y: u8, a: u8, high: bool) {
        if high {
            self.vex(1, 3, 0x1b, a, 0, Reg(y)); // vextractf32x8
            self.out.push(1);
        }
        self.vex(0, 1, 0x5a, y, 0, Reg(if high { y } else { a })); // vcvtps2pd
    }
    // Match the Horner evaluation order and each of its separate roundings.
    fn polynomial(&mut self, p: u8, x: u8, terms: &[f64]) {
        let (&last, rest) = terms.split_last().unwrap();
        let top = self.double(last);
        self.pd(MUL, p, x, top);
        for (i, &v) in rest.iter().enumerate().rev() {
            let c = self.double(v);
            self.pd(ADD, p, p, c);
            if i > 0 { self.pd(MUL, p, x, Reg(p)) }
        }
    }
    fn grow(&mut self, x: u8, [k, p, t, _]: [u8; 4]) {
        let [lo, hi, log2, whole, ln2, one] = [-200., 200., LOG2_E, WHOLE, LN_2, 1.].map(|v| self.double(v));
        // MINPD/MAXPD return their second argument on unordered inputs.
        self.pd(0x10, t, 0, hi);
        self.pd(0x5d, x, t, Reg(x));
        self.pd(0x10, t, 0, lo);
        self.pd(0x5f, x, t, Reg(x));
        self.pd(MUL, k, x, log2);
        self.pd(ADD, k, k, whole);
        self.pd(SUB, k, k, whole);
        self.pd(MUL, t, k, ln2);
        self.pd(SUB, x, x, Reg(t));
        self.polynomial(p, x, &EXP);
        self.pd(MUL, t, x, Reg(x));
        self.pd(MUL, p, p, Reg(t));
        self.pd(ADD, t, x, one);
        self.pd(ADD, x, t, Reg(p));
        // VSCALEFPD multiplies by an integral power of two. Here |k| <= 289.
        self.vex(PD, 2, 0x2c, x, x, Reg(k));
    }
    fn logarithm(&mut self, x: u8, [k, t, z, p]: [u8; 4], magnitude: bool, positive: bool) {
        let [one, ln2, zero, inf, minus_inf] = [1., LN_2, 0., f64::INFINITY, f64::NEG_INFINITY].map(|v| self.double(v));
        let cut = self.double(f64::from_bits((1024u64 << 52) - 0x3fe6_a09e_667f_3bcd));
        let bias = self.double(f64::from_bits(1024));
        // A subnormal float is already a normal double. Use exactly the same
        // bit cut as logged(), including values on both sides of sqrt(1/2).
        self.pd(0xd4, k, x, cut);
        self.pd(0x73, 2, k, Reg(k)); self.out.push(52);
        self.pd(0xfb, k, k, bias);
        self.pd(0x73, 6, t, Reg(k)); self.out.push(52);
        self.pd(0xfb, t, x, Reg(t));
        self.vex(0x82, 1, 0xe6, k, 0, Reg(k)); // vcvtqq2pd
        self.pd(MUL, k, k, ln2);
        self.pd(SUB, z, t, one);
        self.pd(ADD, t, t, one);
        self.pd(0x5e, t, z, Reg(t));
        self.pd(MUL, z, t, Reg(t));
        self.polynomial(p, z, &LOG);
        self.pd(MUL, z, z, Reg(t));
        self.pd(MUL, p, z, Reg(p));
        self.pd(ADD, t, t, Reg(t));
        self.pd(ADD, p, t, Reg(p));
        self.pd(ADD, k, k, Reg(p));
        if !positive {
            self.pd(0xc2, 1, x, zero); self.out.push(0);
            self.encode(PD, 1, 0x10, k, 0, minus_inf, 1);
            let nan = self.double(f64::NAN);
            self.pd(0xc2, 1, x, zero); self.out.push(if magnitude { 3 } else { 9 });
            self.encode(PD, 1, 0x10, k, 0, nan, 1);
        }
        self.pd(0xc2, 1, x, inf); self.out.push(0);
        self.encode(PD, 1, 0x10, k, 0, inf, 1);
        self.pd(0x10, x, 0, Reg(k));
    }
    pub(super) fn transcendental(&mut self, out: u16, a: u16, exponent: Option<u16>, log: bool, positive: bool) {
        let input = self.reg(a);
        // A fixed finite nonintegral exponent needs neither the zero test
        // nor the odd-integer sign correction. Convert it to f64 once, with
        // the exact same value as both runtime half-vector conversions.
        let fraction = exponent.and_then(|b| self.fixed[b as usize])
            .map(|(n, _)| self.consts[n][0]).filter(|v| v.is_finite() && v.fract() != 0.);
        let multiplier = fraction.map(|v| self.double(v as f64));
        let power = exponent.filter(|_| fraction.is_none()).map(|b| self.reg(b));
        let [low, x, k, t, z, p] = std::array::from_fn(|_| self.free());
        let high = x; // The last conversion consumes x before replacing its low half.
        let zero = At::Const(self.constant(0));
        let one = At::Const(self.constant(1f32.to_bits()));
        let abs = At::Const(self.constant(0x7fff_ffff));
        let magnitude = if exponent.is_some() && !positive {
            let m = self.free();
            self.vex(0, 1, 0x54, m, input, abs);
            m
        } else { input };
        // With a uniform zero exponent even NaNs give one. All temporary
        // registers have already been reserved, so no spill is skipped.
        let jump = if let Some(b) = power.filter(|_| exponent.is_some_and(|r| self.fixed[r as usize].is_none())) {
            self.vex(0, 1, 0x10, low, 0, one);
            self.compare(1, b, zero, 4);
            self.out.extend([0xc5, 0xf8, 0x98, 0xc9, 0x0f, 0x84, 0, 0, 0, 0]);
            Some(self.out.len())
        } else { None };
        for dest in [low, high] {
            self.half(x, magnitude, dest == high);
            if log { self.logarithm(x, [k, t, z, p], exponent.is_some(), positive) }
            if let Some(c) = multiplier {
                self.pd(MUL, x, x, c);
            } else if let Some(b) = power {
                self.half(k, b, dest == high);
                self.pd(MUL, x, x, Reg(k));
            }
            if !log || exponent.is_some() { self.grow(x, [k, t, z, p]) }
            self.pd(0x5a, dest, 0, Reg(x)); // vcvtpd2ps
        }
        self.vex(1, 3, 0x1a, low, low, Reg(high)); self.out.push(1);
        if fraction.is_some() && !positive {
            // Both signs of zero use the magnitude. Strictly negative bases
            // get the same canonical NaN as the general fractional path.
            self.compare(1, input, zero, 0x11);
            let nan = At::Const(self.constant(f32::NAN.to_bits()));
            self.encode(0, 1, 0x10, low, 0, nan, 1);
        } else if let Some(b) = power.filter(|_| !positive) {
            // Every f32 outside the signed conversion range is even if integral.
            // Invalid CVTTPS2DQ returns 0x80000000, also even.
            self.vex(1, 3, 0x08, t, 0, Reg(b)); self.out.push(8);
            self.compare(1, t, Reg(b), 0);
            self.encode(2, 1, 0x5b, z, 0, Reg(b), 0x81);
            self.vex(1, 1, 0x72, 6, z, Reg(z)); self.out.push(31);
            self.vex(0, 1, 0x54, z, z, Reg(input));
            self.vex(0, 1, 0x57, low, low, Reg(z));
            self.compare(1, t, Reg(b), 4);
            self.encode(0, 1, 0xc2, 1, input, zero, 1); self.out.push(0x11);
            let nan = At::Const(self.constant(f32::NAN.to_bits()));
            self.encode(0, 1, 0x10, low, 0, nan, 1);
            let inf = At::Const(self.constant(f32::INFINITY.to_bits()));
            self.vex(0, 1, 0x54, z, b, abs);
            self.compare(1, z, inf, 0);
            self.encode(0, 1, 0xc2, 1, magnitude, one, 1); self.out.push(0);
            self.encode(0, 1, 0x10, low, 0, one, 1);
        }
        if let Some(b) = power {
            for (v, equal) in [(b, zero), (input, one)] {
                self.compare(1, v, equal, 0);
                self.encode(0, 1, 0x10, low, 0, one, 1);
            }
        }
        if let Some(at) = jump {
            let delta = (self.out.len() - at) as u32;
            self.out[at - 4..at].copy_from_slice(&delta.to_le_bytes());
        }
        self.made(out, low);
    }
}
