//! One kernel as few instructions as say the same to the last bit: all its outputs in one program, what is constant reckoned beforehand, equal expressions once, unused ones not at
//! all, and registers taken up again as soon as they are free. A shader compiler does it by itself, the CPU has nobody.
use super::{thrift::{self, Lazy, Simpler}, cpu::{binary, cellses, diced, noises, unary, Machine}, dispatch::row, kernel::{Index, Kernel}, Binary, Compiler, Op, Program, Unary};
use std::{collections::HashMap, ops::Range};

type Res<T> = Result<T, String>;

#[path = "verify.rs"]
mod verify;

/// Evaluate each pass output separately so the first divergence names the
/// pass, including when a subsequent pass would hide the error.
#[cfg(all(test, target_arch = "x86_64", any(windows, target_os = "linux")))]
pub(super) fn check_stages(input: &Program, mut check: impl FnMut(&str, &Program)) {
    let a = trim(input);
    check("trim", &a);
    for wide in [false, true] {
        let expanded = super::grain::expand(&a, wide);
        check("grain", &expanded);
        let b = trimmed(&expanded, false, true);
        check("native trim", &b);
        if wide {
            let b = thrift::overlap(b);
            check("overlap", &b);
            let mut s = thrift::native_rows(&b, LEAST);
            check("native rows", &s.program);
            if s.waits.iter().all(Vec::is_empty) { s.program = b }
            thrift::pair_angles(&mut s);
            check("pair angles", &s.program);
        } else {
            check("guards", &thrift::tape_rows(&b, LEAST).program);
        }
    }
}

/// The same outputs out of fewer instructions, reckoned to the same bits.
pub fn trim(p: &Program) -> Program { trimmed(p, false, false) }
/// The same with every dial still a dial.
pub fn trim_live(p: &Program) -> Program { trimmed(p, true, false) }
/// `live`: dials stay what they are and are not reckoned into what is constant.
fn trimmed(p: &Program, live: bool, native: bool) -> Program {
    #[derive(PartialEq, Eq, Hash, Clone, Copy)]
    enum Key { Input(usize), Const(u32), Dial(u16), One(u8, usize), Two(u8, usize, usize), Pick(usize, usize, usize), Dice(u8, [usize; 4]), Noise([usize; 3]), Cells(u8, [usize; 3]) }
    let mut ops: Vec<Op> = vec![];
    let mut known: HashMap<Key, usize> = HashMap::new();
    let mut to: Vec<usize> = Vec::with_capacity(p.ops.len());
    let mut machine = Machine::<1>::default();
    // Reckoned by the machine that would reckon it later, or a constant could differ in its last bit from what it stands for.
    let mut now = |op: Op, args: &[f32]| -> f32 {
        let mut ops: Vec<Op> = args.iter().map(|v| Op::Const(*v)).collect();
        ops.push(op);
        machine.eval(&Program { outputs: vec![args.len()], ops, inputs: vec![] }, &[]).expect("a constant")[0]
    };
    let key_of = |op: &Op| match *op { Op::Input(k) => Key::Input(k), Op::Const(v) => Key::Const(v.to_bits()), Op::Dial(k, _) => Key::Dial(k), Op::Unary(f, a) => Key::One(f as u8, a), Op::Binary(f, a, b) => Key::Two(f as u8, a, b), Op::Select(c, a, b) => Key::Pick(c, a, b), Op::Dice(k, from) => Key::Dice(k, from), Op::Noise(from) => Key::Noise(from), Op::Cells(k, from) => Key::Cells(k, from) };
    // Hash reads the bits of a NaN, including its sign. Even x * -1 and
    // -x can give different finite hashes. Trace both inputs back through
    // shared expressions before rewriting or reordering any arithmetic.
    let mut hashed = vec![false; p.ops.len()];
    for (i, op) in p.ops.iter().enumerate().rev() {
        if hashed[i] || matches!(op, Op::Binary(Binary::Hash, ..)) {
            for r in op.reads() { hashed[r] = true }
        }
    }
    for (op, preserve_bits) in p.ops.iter().zip(hashed) {
        let constant = |ops: &[Op], r: usize| if let Op::Const(v) = ops[r] { Some(v) } else { None };
        let mut same = None;
        let op = match *op {
            Op::Unary(f, a) => { let a = to[a]; match constant(&ops, a) { Some(x) => Op::Const(now(Op::Unary(f, 0), &[x])), None => Op::Unary(f, a) } }
            Op::Binary(f, a, b) => {
                let (mut a, mut b) = (to[a], to[b]);
                let (x, y) = (constant(&ops, a), constant(&ops, b));
                use Binary::*;
                match (x, y, f) {
                    (Some(x), Some(y), _) => Op::Const(now(Op::Binary(f, 0, 1), &[x, y])),
                    _ if preserve_bits => Op::Binary(f, a, b),
                    _ => {
                        if matches!(f, Add | Mul | Eq | Ne) && a > b { std::mem::swap(&mut a, &mut b) }
                        let is = |r, v: f32| constant(&ops, r).is_some_and(|c| c.to_bits() == v.to_bits());
                        // What leaves every number as it is, also a zero with its sign.
                        if f == Mul && is(b, 1.) || f == Sub && is(b, 0.) || f == Div && is(b, 1.) { same = Some(a) }
                        if f == Mul && is(a, 1.) { same = Some(b) }
                        Op::Binary(f, a, b)
                    }
                }
            }
            Op::Select(c, a, b) => {
                let (c, a, b) = (to[c], to[a], to[b]);
                match constant(&ops, c) { Some(v) => same = Some(if v != 0. { a } else { b }), None if a == b => same = Some(a), None => () }
                Op::Select(c, a, b)
            }
            Op::Dice(k, from) => {
                let from = from.map(|r| to[r]);
                if let [Some(x), Some(y), Some(z), Some(own)] = from.map(|r| constant(&ops, r)) { Op::Const(now(Op::Dice(k, [0, 1, 2, 3]), &[x, y, z, own])) } else { Op::Dice(k, from) }
            }
            Op::Noise(from) => {
                let from = from.map(|r| to[r]);
                if let [Some(x), Some(y), Some(z)] = from.map(|r| constant(&ops, r)) { Op::Const(now(Op::Noise([0, 1, 2]), &[x, y, z])) } else { Op::Noise(from) }
            }
            Op::Cells(k, from) => {
                let from = from.map(|r| to[r]);
                if let [Some(x), Some(y), Some(z)] = from.map(|r| constant(&ops, r)) { Op::Const(now(Op::Cells(k, [0, 1, 2]), &[x, y, z])) } else { Op::Cells(k, from) }
            }
            Op::Dial(_, v) if !live => Op::Const(v),
            other => other,
        };
        let mut op = op;
        // From one way to say it to the next cheaper one, until there is none.
        // Lowered derivatives may wrap the same condition in (c ? 1 : 0)
        // and compare it to zero again. Unify these predicates before
        // scheduling native guards, even on the way to a bitwise hash.
        // Selection copies a whole operand unchanged. Arithmetic remains
        // protected, including the input order for two NaNs.
        while same.is_none() && (!preserve_bits || native && matches!(op, Op::Select(..) | Op::Binary(Binary::Ne, ..))) {
            let step = thrift::simpler(&ops, op);
            let mut number = |v: f32| *known.entry(Key::Const(v.to_bits())).or_insert_with(|| { ops.push(Op::Const(v)); ops.len() - 1 });
            op = match step {
                None => break,
                Some(Simpler::Same(r)) => { same = Some(r); break }
                Some(Simpler::Is(op)) => op,
                Some(Simpler::Times(a, v)) => Op::Binary(Binary::Mul, a, number(v)),
                Some(Simpler::Bound(f, a, v)) => Op::Binary(f, a, number(v)),
            };
            if let Op::Binary(Binary::Add | Binary::Mul, a, b) = &mut op { if a > b { std::mem::swap(a, b) } }
        }
        if let Some(r) = same { to.push(r); continue }
        to.push(*known.entry(key_of(&op)).or_insert_with(|| { ops.push(op); ops.len() - 1 }));
    }
    let mut out = Program { outputs: p.outputs.iter().map(|o| to[*o]).collect(), ops, inputs: p.inputs.clone() };
    out.prune(false);
    out
}

/// Where a number goes that nobody asks for.
pub(super) const NOWHERE: u16 = u16::MAX;
#[derive(Clone, Copy, Debug)]
pub(super) enum Do { /** Nobody asks for the next so many where no lane has this register other than 0 (true), or 0 (false). */ Unless(u16, bool, u32), Const(f32), One(Unary, u16), Two(Binary, u16, u16), Pick(u16, u16, u16), Dice([u16; 4], [u16; 3]), Noise([u16; 3]), /** From where, and where each of its three numbers goes. */ Cells([u16; 3], [u16; 3]), /** The lane of a buffer in the row a register says. */ Fetch(u16, u16, u16) }
impl Do {
    /// The registers it reads.
    #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
    pub(super) fn reads(&self) -> impl Iterator<Item = u16> {
        let mut r = [NOWHERE; 4];
        match *self {
            Do::Const(_) => (),
            Do::One(_, a) | Do::Unless(a, ..) | Do::Fetch(a, ..) => r[0] = a,
            Do::Two(_, a, b) => r[..2].copy_from_slice(&[a, b]),
            Do::Pick(c, a, b) => r[..3].copy_from_slice(&[c, a, b]),
            Do::Dice(of, _) => r = of,
            Do::Noise(of) | Do::Cells(of, _) => r[..3].copy_from_slice(&of),
        }
        r.into_iter().take_while(|a| *a != NOWHERE)
    }
}
/// A row that waits behind a choice has to be worth this many sums, or asking costs more than doing it.
const LEAST: u32 = 24;

/// Give every number a register and take it up again after the last that reads it. `fetched`: for an input that is read only once a row is known, that row's
/// place among the instructions, the buffer and the lane; the others are there before anything runs.
struct Laid { at: Vec<u16>, code: Vec<(u16, Do)>, registers: usize }
fn lay(Lazy { program: p, waits }: &Lazy, keep: &[usize], fetched: impl Fn(usize) -> Option<(usize, u16, u16)>) -> Res<Laid> {
    let mut last = vec![0usize; p.ops.len()];
    // Multi-result operations share a single input snapshot even when a result
    // takes the register of an input that dies here.
    let mut dice: HashMap<[usize; 4], [Option<usize>; 3]> = HashMap::new();
    let mut cells: HashMap<[usize; 3], [Option<usize>; 3]> = HashMap::new();
    for (i, op) in p.ops.iter().enumerate() {
        if let Op::Input(n) = *op { if let Some((r, ..)) = fetched(n) { last[r] = i } }
        if let Op::Dice(k, of) = *op { dice.entry(of).or_default()[k as usize] = Some(i) }
        if let Op::Cells(k, of) = *op { cells.entry(of).or_default()[k as usize] = Some(i) }
        op.reads().for_each(|r| last[r] = i);
    }
    keep.iter().for_each(|o| last[*o] = usize::MAX);
    let (mut at, mut free, mut registers) = (vec![0u16; p.ops.len()], vec![], 0usize);
    let mut ends: HashMap<usize, Vec<usize>> = HashMap::new();
    last.iter().enumerate().filter(|(_, l)| **l != usize::MAX).for_each(|(r, l)| ends.entry(*l).or_default().push(r));
    let mut code = vec![];
    let mut take = |free: &mut Vec<u16>| -> Res<u16> { free.pop().map_or_else(|| { registers += 1; u16::try_from(registers - 1).ok().filter(|r| *r != NOWHERE).ok_or_else(|| "too many registers".to_string()) }, Ok) };
    let given = |op: &Op| matches!(op, Op::Input(n) if fetched(*n).is_none());
    for (i, op) in p.ops.iter().enumerate() { if given(op) { at[i] = take(&mut free)? } }
    let rows = thrift::rows(waits);
    let (mut row, mut open): (_, Option<(usize, usize, usize)>) = (rows.iter().peekable(), None);
    // Everything before `code[to]` that waits jumps there.
    let shut = |code: &mut Vec<(u16, Do)>, (first, many, _): (usize, usize, usize)| { let end = code.len(); for k in first..first + many { if let Do::Unless(_, _, n) = &mut code[k].1 { *n = (end - k - 1) as u32 } } };
    for (i, op) in p.ops.iter().enumerate() {
        if open.is_some_and(|o| o.2 == i) { shut(&mut code, open.take().unwrap()) }
        if let Some(r) = row.next_if(|r| r.start == i) {
            open = Some((code.len(), waits[i].len(), r.end));
            for (c, want) in &waits[i] { code.push((NOWHERE, Do::Unless(at[*c], *want, 0))) }
        }
        if given(op) { continue }
        let group = match *op {
            Op::Cells(_, of) => Some(cells[&of]),
            Op::Dice(_, of) => Some(dice[&of]),
            _ => None,
        };
        if let Some(all) = group {
            ends.get(&i).into_iter().flatten().filter(|r| **r != i).for_each(|r| free.push(at[*r]));
            if all.iter().flatten().min() == Some(&i) {
                let mut to = [NOWHERE; 3];
                for (to, r) in to.iter_mut().zip(all) { if let Some(r) = r { at[r] = take(&mut free)?; *to = at[r] } }
                code.push((NOWHERE, match *op {
                    Op::Dice(_, of) => Do::Dice(of.map(|r| at[r]), to),
                    Op::Cells(_, of) => Do::Cells(of.map(|r| at[r]), to),
                    _ => unreachable!(),
                }));
            }
            continue;
        }
        let does = match *op { Op::Input(n) => { let (r, buffer, lane) = fetched(n).unwrap(); Do::Fetch(at[r], buffer, lane) } Op::Const(v) | Op::Dial(_, v) => Do::Const(v), Op::Unary(f, a) => Do::One(f, at[a]), Op::Binary(f, a, b) => Do::Two(f, at[a], at[b]), Op::Select(c, a, b) => Do::Pick(at[c], at[a], at[b]), Op::Noise(from) => Do::Noise(from.map(|r| at[r])), Op::Cells(..) | Op::Dice(..) => continue };
        // An instruction may write where it has just read for the last time: each is read whole before it is written.
        ends.get(&i).into_iter().flatten().filter(|r| **r != i).for_each(|r| free.push(at[*r]));
        at[i] = take(&mut free)?;
        code.push((at[i], does));
    }
    if let Some(o) = open { shut(&mut code, o) }
    let laid = Laid { at, code, registers };
    verify::slots(&laid, p.ops.len())?;
    Ok(laid)
}
/// The same instructions with the widest registers this processor has. Nothing is fused, so the numbers are the same to the bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn go_wide<const N: usize>(code: &[(u16, Do)], r: &mut [[f32; N]], fetch: impl Fn(&[f32; N], u16, u16) -> [f32; N]) { go::<N, true>(code, r, fetch) }
/// By itself, so that a compiler sees that all lanes go the same way: among the other instructions it did them one by one.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
fn powers<const N: usize>(a: &[f32; N], b: &[f32; N], out: &mut [f32; N]) {
    let ((a, a_), (b, b_), (out, out_)) = (a.as_chunks::<8>(), b.as_chunks::<8>(), out.as_chunks_mut::<8>());
    for ((a, b), out) in a.iter().zip(b).zip(out) { *out = super::wide::avx2::pow(a, b) }
    for ((a, b), out) in a_.iter().zip(b_).zip(out_) { *out = super::wide::pow([*a], [*b])[0] }
}
#[inline]
fn go_best<const N: usize>(code: &[(u16, Do)], r: &mut [[f32; N]], fetch: impl Fn(&[f32; N], u16, u16) -> [f32; N]) {
    #[cfg(target_arch = "x86_64")]
    if N >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: it was just asked for.
        return unsafe { go_wide(code, r, fetch) };
    }
    go::<N, false>(code, r, fetch)
}
/// `WIDE`: the processor has AVX2, and whoever calls has asked.
#[inline(always)]
fn go<const N: usize, const WIDE: bool>(code: &[(u16, Do)], r: &mut [[f32; N]], fetch: impl Fn(&[f32; N], u16, u16) -> [f32; N]) {
    let mut i = 0;
    while let Some((out, op)) = code.get(i) {
        i += 1;
        let v = match *op {
            Do::Unless(c, want, n) => { if !r[c as usize].iter().any(|c| (*c != 0.) == want) { i += n as usize } continue }
            Do::Const(v) => [v; N],
            Do::One(f, a) => unary(f, r[a as usize]),
            #[cfg(target_arch = "x86_64")]
            Do::Two(Binary::Pow, a, b) if WIDE => {
                let mut v = [0.; N];
                // SAFETY: `WIDE` is said only by `go_wide`, which is called where AVX2 is.
                unsafe { powers(&r[a as usize], &r[b as usize], &mut v) };
                v
            }
            Do::Two(f, a, b) => binary(f, r[a as usize], r[b as usize]),
            Do::Pick(c, a, b) => { let (c, a, b) = (&r[c as usize], &r[a as usize], &r[b as usize]); std::array::from_fn(|l| if c[l] != 0. { a[l] } else { b[l] }) }
            Do::Dice(from, to) => {
                let args = from.map(|i| r[i as usize]);
                for (k, dst) in to.into_iter().enumerate() {
                    if dst != NOWHERE { r[dst as usize] = diced(k as u8, args) }
                }
                continue;
            }
            Do::Noise(from) => noises(from.map(|i| r[i as usize])),
            Do::Cells(from, to) => {
                let v = cellses(from.map(|i| r[i as usize]));
                for (to, v) in to.into_iter().zip(v) { if to != NOWHERE { r[to as usize] = v } }
                continue;
            }
            Do::Fetch(k, buffer, lane) => fetch(&r[k as usize], buffer, lane),
        };
        r[*out as usize] = v;
    }
}

/// A formula as numbers a card reads one after the other (the GPU VM), so that one program there reckons any of them: what to do and where to, two registers
/// it reads, two more, and a number or which of what is given. The same instructions as everywhere, and no constant is lost: dials are asked for while it runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Wire { pub code: Vec<[u32; 4]>, /** The registers that hold what it gives. */ pub gives: Vec<u32>, pub registers: usize }
impl Wire {
    /// As many as the card has for each place.
    pub const REGISTERS: usize = 128;
    /// `input`: where the n-th number it takes stands among what is given; `dial`: where a dial stands there, if it does.
    pub fn of(p: &Program, input: impl Fn(usize) -> u32, dial: impl Fn(u16) -> Option<u32>) -> Res<Wire> {
        let sig = verify::Signature::point(p)?;
        sig.program("wire input", p)?;
        let p = trim_live(p);
        sig.program("wire trim", &p)?;
        let mut last = vec![0usize; p.ops.len()];
        for (i, op) in p.ops.iter().enumerate() { op.reads().for_each(|r| last[r] = i) }
        p.outputs.iter().for_each(|o| last[*o] = usize::MAX);
        let (mut at, mut free, mut registers, mut code) = (vec![0u32; p.ops.len()], vec![], 0u32, Vec::with_capacity(p.ops.len()));
        for (i, op) in p.ops.iter().enumerate() {
            let of: Vec<usize> = op.reads().collect();
            let r = |k: usize| of.get(k).map_or(0, |r| at[*r]);
            let (does, number) = match *op {
                Op::Const(v) => (0, v.to_bits()),
                Op::Input(n) => (1, input(n)),
                Op::Dial(k, v) => dial(k).map_or((0, v.to_bits()), |at| (1, at)),
                Op::Select(..) => (2, 0),
                Op::Dice(k, _) => (3, k as u32),
                Op::Noise(_) => (4, 0),
                // 4 more: the instruction before asked the same cell, and the card still has all three.
                Op::Cells(k, of) => (5, k as u32 | if matches!(p.ops.get(i.wrapping_sub(1)), Some(Op::Cells(_, was)) if *was == of) { 4 } else { 0 }),
                Op::Unary(f, _) => (8 + f as u32, 0),
                Op::Binary(f, ..) => (32 + f as u32, 0),
            };
            let (y, z) = (r(0) | r(1) << 16, r(2) | r(3) << 16);
            // It may write where it has just read for the last time: each is read whole before it is written.
            let mut done: Vec<usize> = of.into_iter().filter(|r| last[*r] == i).collect();
            done.sort_unstable();
            done.dedup();
            free.extend(done.into_iter().map(|r| at[r]));
            at[i] = free.pop().unwrap_or_else(|| { registers += 1; registers - 1 });
            code.push([does | at[i] << 8, y, z, number]);
        }
        if registers as usize > Wire::REGISTERS { return Err(format!("{registers} numbers at once are more than the {} the card has for each place", Wire::REGISTERS)) }
        Ok(Wire { code, gives: p.outputs.iter().map(|o| at[*o]).collect(), registers: registers as usize })
    }
    /// Both registers in one number, as the card is told them.
    pub fn pair(&self) -> u32 { self.gives.first().copied().unwrap_or(0) | self.gives.get(1).copied().unwrap_or(0xffff) << 16 }
}

/// The processor's own instructions for a tape, where it is one that has them.
#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
type Quick = Option<std::sync::Arc<super::native::Native>>;
#[cfg(not(all(target_arch = "x86_64", any(windows, target_os = "linux"))))]
type Quick = Option<()>;
#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
fn quick(l: &Laid, made: &[u16], given: Option<&[(u16, usize)]>) -> Quick { super::native::Native::of(&l.code, l.registers, made, given).map(std::sync::Arc::new) }
#[cfg(not(all(target_arch = "x86_64", any(windows, target_os = "linux"))))]
fn quick(_: &Laid, _: &[u16], _: Option<&[(u16, usize)]>) -> Quick { None }
fn quick_here() -> bool { cfg!(all(target_arch = "x86_64", any(windows, target_os = "linux"))) }
#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
#[inline]
fn ran(q: &Quick, r: &mut [[f32; LANES]]) -> bool { q.as_ref().map(|n| n.run(r)).is_some() }
#[cfg(not(all(target_arch = "x86_64", any(windows, target_os = "linux"))))]
#[inline]
fn ran(_: &Quick, _: &mut [[f32; LANES]]) -> bool { false }

/// Where a number a kernel asks for comes from: a buffer among those bound, the row, the lane in it.
#[derive(Clone, Copy, Debug)]
struct Read { to: u16, buffer: u16, row: Index, lane: u16 }
#[derive(Clone, Copy, Debug)]
struct Write { from: u16, buffer: u16, lane: u16 }

/// A kernel ready to run. Buffers are bound in the order it names them.
#[derive(Clone, Debug)]
pub struct Tape { native: Quick, reads: Vec<Read>, index: Option<u16>, code: Vec<(u16, Do)>, writes: Vec<Write>, widths: Vec<usize>, registers: usize, /** Instructions the compiler gave, over all outputs, and those left. */ pub ops: [usize; 2] }

pub const LANES: usize = 16;

impl Tape {
    pub fn of(c: &Compiler, k: &Kernel) -> Res<Tape> {
        verify::bindings(k)?;
        // All outputs in one: they begin with the same lines, and those are reckoned once. Rows that are worked out stand before all that is read by them.
        let mut all = Program::default();
        for (name, width) in k.rows.iter().map(|r| (&r.function, 1)).chain(k.stores.iter().map(|s| (&s.function, s.width))) {
            let p = c.function(name).ok_or_else(|| format!("missing function {name}"))?;
            verify::Signature::point(p)?.program("kernel component", p)?;
            if p.outputs.len() != width { return Err(format!("kernel result width mismatch in {name}")) }
            let base = all.ops.len();
            all.ops.extend(p.ops.iter().map(|op| op.moved(|r| r + base)));
            all.outputs.extend(p.outputs.iter().map(|o| o + base));
        }
        let given = all.ops.len();
        let width = k.loads.iter().try_fold(1usize, |n, l| n.checked_add(l.width))
            .ok_or("kernel input width overflow")?;
        let sig = verify::Signature::kernel(width, all.outputs.len());
        sig.program("kernel input", &all)?;
        let p = trim(&all);
        sig.program("kernel trim", &p)?;
        let found = p.outputs.get(..k.rows.len()).ok_or("missing kernel row")?;
        let source: Vec<(usize, Index, usize)> = k.loads.iter().flat_map(|l| (0..l.width).map(|j| (l.buffer, l.index, l.offset + j))).collect();
        for (i, op) in p.ops.iter().enumerate() {
            if let Op::Input(n) = *op {
                if let Some(&(_, Index::At(r), _)) = source.get(n.wrapping_sub(1)) {
                    if found[r] >= i { return Err(format!("kernel load before row {r}")) }
                }
            }
        }
        // (A row that is worked out has to stand before what is read by it: such a kernel keeps its order.)
        let lazy = if k.rows.is_empty() { thrift::tape_rows(&p, LEAST) } else { thrift::eager(&p) };
        sig.schedule("kernel guards", &lazy)?;
        let (p, made) = (&lazy.program, &lazy.program.outputs[k.rows.len()..]);
        let laid = lay(&lazy, made, |n| match source.get(n.wrapping_sub(1)) { Some((b, Index::At(r), lane)) => Some((found[*r], *b as u16, *lane as u16)), _ => None })?;
        let (mut reads, mut index) = (vec![], None);
        for (i, op) in p.ops.iter().enumerate() { if let Op::Input(n) = *op {
            if n == 0 { index = Some(laid.at[i]); continue }
            let (buffer, row, lane) = *source.get(n - 1).ok_or("an input nobody gives")?;
            if !matches!(row, Index::At(_)) { reads.push(Read { to: laid.at[i], buffer: buffer as u16, row, lane: lane as u16 }) }
        } }
        let mut writes = vec![];
        let mut o = made.iter();
        for s in &k.stores { for j in 0..s.width { writes.push(Write { from: laid.at[*o.next().ok_or("an output is missing")?], buffer: s.buffer as u16, lane: (s.offset + j) as u16 }) } }
        let native = quick(&laid, &writes.iter().map(|w: &Write| w.from).collect::<Vec<_>>(), None);
        Ok(Tape { native, reads, index, ops: [given, p.ops.len()], code: laid.code, writes, widths: k.buffers.iter().map(|b| b.width).collect(), registers: laid.registers })
    }

    /// The rows of `span`. `from`: every buffer it reads, by its place among those it names. `to`: those it writes, each beginning with the row where `span` begins.
    pub fn run(&self, span: Range<usize>, from: &[&[f32]], to: &mut [&mut [f32]]) {
        const N: usize = LANES;
        let mut r = vec![[0f32; N]; self.registers.max(1)];
        let begin = span.start;
        let mut base = begin;
        while base < span.end {
            let live = (span.end - base).min(N);
            if let Some(k) = self.index { r[k as usize] = std::array::from_fn(|l| (base + l) as f32) }
            for q in &self.reads {
                let (data, wide) = (from[q.buffer as usize], self.widths[q.buffer as usize]);
                let last = data.len() / wide - 1;
                let lane = q.lane as usize;
                r[q.to as usize] = match q.row {
                    Index::Absolute(j) => [data[j.min(last) * wide + lane]; N],
                    row => std::array::from_fn(|l| {
                        let i = base + l.min(live - 1);
                        let j = match row { Index::Relative(d) => i.saturating_add_signed(d as isize), Index::Div(d) => i / d, Index::Mod(d) => i % d, Index::Absolute(j) | Index::At(j) => j };
                        data[j.min(last) * wide + lane]
                    }),
                };
            }
            if ran(&self.native, &mut r) {} else { go_best(&self.code, &mut r, |k, buffer, lane| {
                let (data, wide) = (from[buffer as usize], self.widths[buffer as usize]);
                let last = data.len() / wide - 1;
                k.map(|v| data[row(v).min(last) * wide + lane as usize])
            }) }
            for w in &self.writes {
                let (data, wide) = (&mut to[w.buffer as usize], self.widths[w.buffer as usize]);
                let v = &r[w.from as usize];
                for l in 0..live { data[(base - begin + l) * wide + w.lane as usize] = v[l] }
            }
            base += N;
        }
    }
}

/// An external frame is needed only if the emitter cannot take columns directly.
#[derive(Debug)]
struct Frame { of: Quick, given: Vec<(u16, usize)>, made: Vec<u16>, registers: usize }
#[derive(Clone, Debug)]
enum Fast {
    #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
    Columns(super::native::Entry),
    Frame(std::sync::Arc<Frame>),
}
impl Fast {
    fn of(p: &Program, sig: &verify::Signature<'_>) -> Res<Option<Fast>> {
        if !quick_here() || !super::grain::fits(p, 120_000) { return Ok(None) }
        #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
        let keep_noise = super::native::sixteen();
        #[cfg(not(all(target_arch = "x86_64", any(windows, target_os = "linux"))))]
        let keep_noise = false;
        let p = super::grain::expand(p, keep_noise);
        sig.program("grain expansion", &p)?;
        let p = trimmed(&p, false, true);
        sig.program("native trim", &p)?;
        let p = if keep_noise { thrift::overlap(p) } else { p };
        sig.program("native overlap", &p)?;
        let mut lazy = if keep_noise { thrift::native_rows(&p, LEAST) } else { thrift::tape_rows(&p, LEAST) };
        sig.schedule("native guards", &lazy)?;
        if keep_noise {
            // Scheduling guards pulls unconditional work before both arms.
            // Without a surviving branch that only lengthens live ranges.
            if lazy.waits.iter().all(Vec::is_empty) { lazy.program = p }
            thrift::pair_angles(&mut lazy);
            sig.schedule("native angles", &lazy)?;
        }
        let p = &lazy.program;
        let laid = lay(&lazy, &p.outputs, |_| None)?;
        let made: Vec<u16> = p.outputs.iter().map(|o| laid.at[*o]).collect();
        let given: Vec<_> = p.ops.iter().enumerate().filter_map(|(i, op)| if let Op::Input(n) = op { Some((laid.at[i], *n)) } else { None }).collect();
        let of = quick(&laid, &made, Some(&given));
        if of.is_none() { return Ok(None) }
        #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
        if let Some(entry) = of.as_ref().and_then(|n| n.entry()) { return Ok(Some(Fast::Columns(entry))) }
        Ok(Some(Fast::Frame(std::sync::Arc::new(Frame { of, given, made, registers: laid.registers }))))
    }
}

// Keep the slow paths' aligned return slots separate from register returns.
// Sharing a stack destination here makes LLVM spill even a short leaf's result.
#[repr(C, align(64))]
pub(super) struct Output<const M: usize>(pub(super) [[f32; LANES]; M]);

/// One function, ready to be asked at any place by any number of threads.
#[derive(Clone, Debug)]
pub struct Point { native: Option<Fast>, code: Vec<(u16, Do)>, given: Vec<(u16, usize)>, made: Vec<u16>, registers: usize, pub ops: usize, whole: Program, /** For a card, where it can be said shortly. */ pub text: Option<String> }
impl Point {
    pub fn of(p: &Program) -> Res<Point> { Point::made(p, true) }
    /// One line after the other, every line, by the interpreter alone: what all else is held against.
    pub fn plain(p: &Program) -> Res<Point> { Point::made(p, false) }
    /// Whether it runs as the processor's own instructions, and not by the interpreter.
    pub fn is_native(&self) -> bool { self.native.is_some() }
    /// For a disassembler. Helper addresses and the constant pool belong to
    /// this process. The bytes alone cannot be used as a saved program.
    pub fn machine_code(&self) -> Option<&[u8]> {
        #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
        if let Some(f) = &self.native {
            return Some(match f { Fast::Columns(c) => c.bytes(), Fast::Frame(f) => f.of.as_ref()?.bytes() });
        }
        None
    }
    fn made(p: &Program, best: bool) -> Res<Point> {
        let sig = verify::Signature::point(p)?;
        sig.program("point input", p)?;
        let whole = p.clone();
        let p = trim(p);
        sig.program("point trim", &p)?;
        let native = if best { Fast::of(&p, &sig)? } else { None };
        let lazy = if best { thrift::tape_rows(&p, LEAST) } else { thrift::eager(&p) };
        sig.schedule("point guards", &lazy)?;
        let laid = lay(&lazy, &lazy.program.outputs, |_| None)?;
        let p = lazy.program;
        let given = p.ops.iter().enumerate().filter_map(|(i, op)| if let Op::Input(n) = op { Some((laid.at[i], *n)) } else { None }).collect();
        Ok(Point { native, given, made: p.outputs.iter().map(|o| laid.at[*o]).collect(), code: laid.code, registers: laid.registers, ops: p.ops.len(), whole, text: None })
    }
    /// What it was made of, its dials where they stand: for whoever has more to ask of it than numbers at places (space/).
    pub fn program(&self) -> &Program { &self.whole }
    /// `ax_field` for a card, and where its dials stand: the text is the same however they are turned.
    pub fn for_card(&self) -> (String, Vec<f32>) {
        // The differentiator preserves u16 dial identities beyond the live
        // uniform bank. Bake only the excess on this target.
        let mut p = if self.text.is_some() { Program::default() } else { trim_live(&self.whole) };
        let mut dials = vec![0.; super::lower::DIALS];
        for op in &self.whole.ops {
            if let Op::Dial(k, v) = *op {
                if let Some(slot) = dials.get_mut(k as usize) { *slot = v }
            }
        }
        for op in &mut p.ops {
            if let Op::Dial(k, v) = *op {
                if k as usize >= dials.len() { *op = Op::Const(v) }
            }
        }
        (self.text.clone().unwrap_or_else(|| super::shader::hlsl_live(&p)), dials)
    }
    /// The same as a list for the card, and where its dials stand: the place comes first, the dials after it.
    pub fn wire(&self) -> Res<Wire> {
        Wire::of(&self.whole, |n| n as u32, |k| ((k as usize) < super::lower::DIALS).then_some(3 + k as u32))
    }
    /// A name for what it reckons, with its dials where they stand and nothing it does not use: the same for two texts that come to the same work, whatever else was written beside it.
    pub fn mark(&self) -> String {
        let p = trim(&self.whole);
        format!("{:?} {:?}", p.ops, p.outputs)
    }
    /// Its first `M` numbers.
    pub fn at<const M: usize>(&self, args: &[f32]) -> [f32; M] {
        thread_local!(static R: std::cell::RefCell<Vec<[f32; 1]>> = const { std::cell::RefCell::new(vec![]) });
        R.with_borrow_mut(|r| {
            if r.len() < self.registers { r.resize(self.registers, [0.]) }
            for (to, n) in &self.given { r[*to as usize] = [args[*n]] }
            go::<1, false>(&self.code, r, |_, _, _| [0.]);
            std::array::from_fn(|k| r[self.made[k] as usize][0])
        })
    }
    /// Its first number at `LANES` places at once; `args`: a column for each number it takes.
    #[inline(always)]
    pub fn wide(&self, args: &[[f32; LANES]]) -> [f32; LANES] { self.wides::<1>(args)[0] }
    /// Evaluate consecutive blocks of LANES points into matching output
    /// blocks. Like wides, this permits unused inputs and a prefix of outputs.
    pub fn blocks<const K: usize, const M: usize>(&self, inputs: &[[[f32; LANES]; K]], out: &mut [[[f32; LANES]; M]]) {
        assert_eq!(inputs.len(), out.len());
        #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
        if let Some(Fast::Columns(entry)) = &self.native { return entry.blocks(inputs, out) }
        for (src, dst) in inputs.iter().zip(out) { *dst = self.wides(src) }
    }
    /// Its first `M` numbers at `LANES` places at once.
    #[inline(always)]
    pub fn wides<const M: usize>(&self, args: &[[f32; LANES]]) -> [[f32; LANES]; M] {
        #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
        if let Some(Fast::Columns(entry)) = &self.native { return entry.evaluate(args) }
        self.framed(args).0
    }
    #[inline(never)]
    fn framed<const M: usize>(&self, args: &[[f32; LANES]]) -> Output<M> {
        thread_local!(static R: std::cell::RefCell<Vec<[f32; LANES]>> = const { std::cell::RefCell::new(vec![]) });
        Output(R.with_borrow_mut(|r| {
            if let Some(Fast::Frame(f)) = &self.native {
                // A lane fits one cache line. A Vec of arrays only promises
                // f32 alignment, so reserve one extra lane for the leading gap.
                let slots = f.registers + f.made.len();
                if r.len() <= slots { r.resize(slots + 1, [0.; LANES]) }
                let start = r.as_ptr().cast::<f32>().align_offset(64);
                let r = r.as_flattened_mut()[start..].as_chunks_mut::<LANES>().0;
                #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
                if let Some(n) = f.of.as_ref().filter(|n| n.takes_scratch()) {
                    return n.with_scratch(args, r)
                }
                for (to, n) in &f.given { r[*to as usize] = args[*n] }
                ran(&f.of, r);
                return std::array::from_fn(|k| r[f.made[k] as usize]);
            }
            if r.len() < self.registers { r.resize(self.registers, [0.; LANES]) }
            for (to, n) in &self.given { r[*to as usize] = args[*n] }
            go_best(&self.code, r, |_, _, _| [0.; LANES]);
            std::array::from_fn(|k| r[self.made[k] as usize])
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_native(p: &Program) -> Point {
        let point = Point::of(p).unwrap();
        #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
        if std::arch::is_x86_feature_detected!("avx2") { assert!(point.is_native()) }
        point
    }

    #[test]
    fn hash_observes_nan_bits_through_shared_arithmetic() {
        use Binary::{Div, Hash, Mul};
        for (a, b) in [(1, 2), (2, 1)] {
            let mut p = Program {
                inputs: vec![("x".into(), 1)],
                ops: vec![Op::Input(0), Op::Binary(Div, 0, 0), Op::Const(-1.),
                    Op::Binary(Mul, a, b), Op::Const(0.), Op::Unary(Unary::Neg, 3),
                    Op::Binary(Hash, 5, 4), Op::Binary(Hash, 4, 5)],
                outputs: vec![6, 7],
            };
            for t in [trim(&p), trim_live(&p)] {
                assert!(t.ops.iter().any(|o| matches!(o, Op::Binary(Mul, ..))));
            }
            let x = [std::array::from_fn(|i| [0., -0., -2., 1.][i % 4])];
            let expected = Machine::<LANES>::default().run(&p, &x).unwrap().to_vec();
            for point in [Point::plain(&p).unwrap(), check_native(&p)] {
                assert_eq!(point.wides::<2>(&x).as_slice(), expected);
            }
            p.ops.truncate(4);
            p.outputs = vec![3];
            assert!(matches!(trim(&p).ops.last(), Some(Op::Unary(Unary::Neg, _))));
        }
    }

    #[test]
    fn a_new_operand_cannot_evict_the_last_read_of_another() {
        for n in [15, 23, 40] {
            let mut ops = vec![Op::Input(0), Op::Input(1)];
            for j in 1..=n {
                ops.push(Op::Const(j as f32));
                ops.push(Op::Binary(Binary::Sub, 0, ops.len() - 1));
            }
            ops.push(Op::Binary(Binary::Sub, 1, ops.len() - 1));
            for j in 1..n { ops.push(Op::Binary(Binary::Add, ops.len() - 1, 2 * j + 1)) }
            ops.push(Op::Binary(Binary::Add, ops.len() - 1, 0));
            let p = Program { inputs: vec![("v".into(), 2)], outputs: vec![ops.len() - 1], ops };
            let x = [std::array::from_fn(|i| 30. + i as f32), [100.; LANES]];
            let result = check_native(&p).wide(&x);
            if n == 15 { assert_eq!(result[0], 430.) }
            assert_eq!(result, Machine::<LANES>::default().run(&p, &x).unwrap()[0]);
        }
    }

    #[test]
    fn columns_keep_constants_duplicates_untouched_inputs_and_prefixes() {
        for f in [Unary::Abs, Unary::Sin] {
            let p = Program { inputs: vec![("x".into(), 2)], ops: vec![Op::Input(1), Op::Const(-0.), Op::Unary(f, 0)], outputs: vec![0, 1, 0, 2] };
            let x = [[2.; LANES], std::array::from_fn(|i| i as f32 - 8.)];
            let point = check_native(&p);
            let values = point.wides::<4>(&x);
            assert_eq!(values[1].map(f32::to_bits), [(-0f32).to_bits(); LANES]);
            assert_eq!(point.wide(&x), x[1]);
            assert_eq!(values, Machine::<LANES>::default().run(&p, &x).unwrap());
            assert!(std::panic::catch_unwind(|| point.wide(&x[..1])).is_err());
        }
    }

    #[test]
    fn dice_channels_share_a_draw_with_reordered_or_missing_results() {
        let args: [[f32; LANES]; 4] = std::array::from_fn(|k| std::array::from_fn(|i| (i * 7 + k) as f32 - 20.5));
        for mask in 1..8 {
            let mut ops: Vec<_> = (0..4).map(Op::Input).collect();
            for k in [2, 0, 1] { if mask & (1 << k) != 0 { ops.push(Op::Dice(k, [0, 1, 2, 3])) } }
            let p = Program { inputs: vec![("x".into(), 4)], outputs: vec![4, 5.min(ops.len()-1), ops.len()-1], ops };
            let point = check_native(&p);
            assert_eq!(point.code.iter().filter(|c| matches!(c.1, Do::Dice(..))).count(), 1);
            let expected = Machine::<LANES>::default().run(&p, &args).unwrap().to_vec();
            assert_eq!(point.wides::<3>(&args).as_slice(), expected);
            assert_eq!(Point::plain(&p).unwrap().wides::<3>(&args).as_slice(), expected);
        }
    }

    #[test]
    fn expansion_budget_counts_each_distinct_cell_even_without_x() {
        for k in [1, 2] {
            let p = Program { inputs: vec![("p".into(), 3)], outputs: vec![3, 4],
                ops: vec![Op::Input(0), Op::Input(1), Op::Input(2), Op::Cells(k, [0, 1, 2]), Op::Cells(0, [0, 1, 2])] };
            let total = super::super::grain::spelled(&p).ops.len();
            assert!(super::super::grain::fits(&p, total));
            let mut one = p;
            one.ops.pop();
            one.outputs.pop();
            assert!(!super::super::grain::fits(&one, total - 1));
        }
    }

    /// Every instruction at the numbers where cards, libraries and processors part: the processor's own instructions and the interpreter give the same bits.
    #[test]
    fn the_fast_way_gives_the_bits_of_the_plain_one_at_the_edges_of_numbers() {
        let odd = [0., -0., 1., -1., 0.5, -2.5, 3., 1e-40, -1e-40, 8388609., 2147483520., 2147483648., -2147483648., 3e9, 4294967040., 4294967296., 1e20, -1e20, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MIN_POSITIVE, f32::MAX, 0.1];
        use {Binary::*, Unary::*};
        let mut all: Vec<Op> = [Neg, Abs, Floor, Ceil, Fract, Sqrt, Sin, Cos, Exp, Log, Atan].map(|f| Op::Unary(f, 0)).to_vec();
        all.extend([Add, Sub, Mul, Div, Pow, Min, Max, Atan2, Hash, Lt, Le, Gt, Ge, Eq, Ne].map(|f| Op::Binary(f, 0, 1)));
        all.extend([Op::Select(0, 1, 2), Op::Noise([0, 1, 2]), Op::Cells(0, [0, 1, 2]), Op::Cells(1, [0, 1, 2]), Op::Cells(2, [0, 1, 2])]);
        all.extend((0..3).map(|k| Op::Dice(k, [0, 1, 2, 3])));
        for op in all {
            // Noise of what has no end is nobody's question.
            let tame = matches!(op, Op::Noise(_) | Op::Cells(..));
            let p = Program { inputs: vec![("a".into(), 4)], ops: vec![Op::Input(0), Op::Input(1), Op::Input(2), Op::Input(3), op], outputs: vec![4] };
            let (plain, best) = (Point::plain(&p).unwrap(), Point::of(&p).unwrap());
            for shift in 0..odd.len() * odd.len() {
                let x: [[f32; LANES]; 4] = std::array::from_fn(|a| std::array::from_fn(|l| { let v = odd[(l + [0, shift, shift / odd.len(), shift * 7][a]) % odd.len()]; if tame && !(v.abs() < 1e6) { 1.25 } else { v } }));
                let (a, b) = (plain.wide(&x), best.wide(&x));
                for l in 0..LANES { assert!(a[l].to_bits() == b[l].to_bits() || a[l].is_nan() && b[l].is_nan(), "{op:?} of {:?}: {} and {}", x.map(|x| x[l]), a[l], b[l]) }
            }
        }
    }
}
