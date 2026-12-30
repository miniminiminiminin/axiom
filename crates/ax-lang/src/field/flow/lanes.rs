//! What one instruction does. The constants the reader works out beforehand (ir.rs) and the interpreter (cpu.rs) go by the same functions, so they cannot come to different
//! numbers. A register is 32 bits: a float by its bits, a whole number, or a truth as 1 and 0.
use super::ir::{Bin, Un};
pub use crate::field::cpu::{cells, dice, noise};
use crate::field::{
    cpu::{binary, unary},
    Binary, Unary,
};
use std::array::from_fn;

pub type Reg<const N: usize> = [u32; N];

#[inline(always)]
pub fn floats<const N: usize>(a: &Reg<N>) -> [f32; N] {
    from_fn(|l| f32::from_bits(a[l]))
}
#[inline(always)]
pub fn bits<const N: usize>(a: [f32; N]) -> Reg<N> {
    from_fn(|l| a[l].to_bits())
}
#[inline(always)]
fn whole<const N: usize>(a: &Reg<N>, f: impl Fn(i32) -> i32) -> Reg<N> {
    from_fn(|l| f(a[l] as i32) as u32)
}
#[inline(always)]
fn two<const N: usize>(a: &Reg<N>, b: &Reg<N>, f: impl Fn(i32, i32) -> i32) -> Reg<N> {
    from_fn(|l| f(a[l] as i32, b[l] as i32) as u32)
}
#[inline(always)]
fn asks<const N: usize>(a: &Reg<N>, b: &Reg<N>, f: impl Fn(f32, f32) -> bool) -> Reg<N> {
    from_fn(|l| f(f32::from_bits(a[l]), f32::from_bits(b[l])) as u32)
}

/// Towards minus infinity; by nothing 0.
#[inline(always)]
pub fn idiv(a: i32, b: i32) -> i32 {
    if b == 0 {
        return 0;
    }
    let (q, r) = (a.wrapping_div(b), a.wrapping_rem(b));
    if r != 0 && (r < 0) != (b < 0) { q - 1 } else { q }
}
#[inline(always)]
pub fn irem(a: i32, b: i32) -> i32 {
    if b == 0 {
        return 0;
    }
    let r = a.wrapping_rem(b);
    if r != 0 && (r < 0) != (b < 0) { r + b } else { r }
}

#[inline(always)]
pub fn un<const N: usize>(f: Un, a: &Reg<N>) -> Reg<N> {
    match f {
        Un::Neg => bits(unary(Unary::Neg, floats(a))),
        Un::Abs => bits(unary(Unary::Abs, floats(a))),
        Un::Floor => bits(unary(Unary::Floor, floats(a))),
        Un::Ceil => bits(unary(Unary::Ceil, floats(a))),
        Un::Fract => bits(unary(Unary::Fract, floats(a))),
        Un::Sqrt => bits(unary(Unary::Sqrt, floats(a))),
        Un::Sin => bits(unary(Unary::Sin, floats(a))),
        Un::Cos => bits(unary(Unary::Cos, floats(a))),
        Un::Exp => bits(unary(Unary::Exp, floats(a))),
        Un::Log => bits(unary(Unary::Log, floats(a))),
        Un::Atan => bits(unary(Unary::Atan, floats(a))),
        Un::INeg => whole(a, i32::wrapping_neg),
        Un::IAbs => whole(a, i32::wrapping_abs),
        Un::Not => from_fn(|l| a[l] ^ 1),
        Un::ToF => from_fn(|l| (a[l] as i32 as f32).to_bits()),
        Un::Count => *a,
        Un::ToI => from_fn(|l| f32::from_bits(a[l]) as i32 as u32),
    }
}

#[inline(always)]
pub fn bin<const N: usize>(f: Bin, a: &Reg<N>, b: &Reg<N>) -> Reg<N> {
    let plain = |f: Binary| bits(binary(f, floats(a), floats(b)));
    match f {
        Bin::Add => plain(Binary::Add),
        Bin::Sub => plain(Binary::Sub),
        Bin::Mul => plain(Binary::Mul),
        Bin::Div => plain(Binary::Div),
        Bin::Pow => plain(Binary::Pow),
        // `f32::min` leaves open which of 0 and -0 it gives, and compilers and processors choose otherwise. Said out, it is what the older
        // interpreter comes to on a desktop, and the same everywhere: one that is no number gives way to the other.
        Bin::Min => from_fn(|l| {
            let (x, y) = (f32::from_bits(a[l]), f32::from_bits(b[l]));
            if y < x || x.is_nan() { b[l] } else { a[l] }
        }),
        Bin::Max => from_fn(|l| {
            let (x, y) = (f32::from_bits(a[l]), f32::from_bits(b[l]));
            if y > x || x.is_nan() { b[l] } else { a[l] }
        }),
        Bin::Atan2 => plain(Binary::Atan2),
        Bin::Hash => plain(Binary::Hash),
        Bin::Lt => asks(a, b, |x, y| x < y),
        Bin::Le => asks(a, b, |x, y| x <= y),
        Bin::Gt => asks(a, b, |x, y| x > y),
        Bin::Ge => asks(a, b, |x, y| x >= y),
        Bin::Eq => asks(a, b, |x, y| x == y),
        Bin::Ne => asks(a, b, |x, y| x != y),
        Bin::IAdd => two(a, b, i32::wrapping_add),
        Bin::ISub => two(a, b, i32::wrapping_sub),
        Bin::IMul => two(a, b, i32::wrapping_mul),
        Bin::IDiv => two(a, b, idiv),
        Bin::IRem => two(a, b, irem),
        Bin::IMin => two(a, b, i32::min),
        Bin::IMax => two(a, b, i32::max),
        Bin::Both => from_fn(|l| a[l] & b[l]),
        Bin::Either => from_fn(|l| a[l] | b[l]),
        Bin::Differ => from_fn(|l| a[l] ^ b[l]),
        Bin::ILt => two(a, b, |x, y| (x < y) as i32),
        Bin::ILe => two(a, b, |x, y| (x <= y) as i32),
        Bin::IEq => from_fn(|l| (a[l] == b[l]) as u32),
        Bin::INe => from_fn(|l| (a[l] != b[l]) as u32),
    }
}
