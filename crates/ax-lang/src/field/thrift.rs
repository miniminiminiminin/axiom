//! What a program need not do. Lines that say the same more dearly than they have to, to the same bit; and lines that only one side of a choice asks for, which wait behind that choice
//! until somebody takes that side. tape.rs, native.rs and shader.rs take both from here.
use super::{Binary, Op, Program, Unary};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub enum Simpler { Same(usize), Is(Op), /** The first operand times this number. */ Times(usize, f32), /** The bound of the first, with this number in place of both. */ Bound(Binary, usize, f32) }

fn told(ops: &[Op], r: usize) -> bool {
    use Binary::*;
    match ops[r] { Op::Const(v) => v.to_bits() == 0 || v == 1., Op::Binary(Lt | Le | Gt | Ge | Eq | Ne, ..) => true, _ => false }
}
/// One step to something cheaper that gives the same bits for every number (of what is no number only that it is none). `op` reads what stands in `ops`.
pub fn simpler(ops: &[Op], op: Op) -> Option<Simpler> {
    use {Binary::*, Simpler::*, Unary::*};
    let number = |r: usize| if let Op::Const(v) = ops[r] { Some(v) } else { None };
    let turned = |r: usize| if let Op::Unary(Neg, a) = ops[r] { Some(a) } else { None };
    let nothing = |r: usize| number(r) == Some(0.);
    Some(match op {
        Op::Unary(Neg, a) => Same(turned(a)?),
        Op::Unary(Abs, a) => match ops[a] { Op::Unary(Abs, _) => Same(a), Op::Unary(Neg, b) => Is(Op::Unary(Abs, b)), _ => return None },
        Op::Unary(Floor | Ceil, a) => match ops[a] { Op::Unary(Floor | Ceil, _) => Same(a), _ => return None },
        Op::Binary(f, a, b) => match f {
            Add => match (turned(a), turned(b)) { (_, Some(b)) => Is(Op::Binary(Sub, a, b)), (Some(a), _) => Is(Op::Binary(Sub, b, a)), _ => return None },
            Sub => Is(Op::Binary(Add, a, turned(b)?)),
            Mul if number(a) == Some(-1.) => Is(Op::Unary(Neg, b)),
            Mul if number(b) == Some(-1.) => Is(Op::Unary(Neg, a)),
            Mul if a == b && told(ops, a) => Same(a),
            Mul | Div if turned(a).is_some() && turned(b).is_some() => Is(Op::Binary(f, turned(a)?, turned(b)?)),
            Div => {
                // By a power of two: its reciprocal is a number without a rest.
                let by = number(b)?;
                let whole = by.is_normal() && by.to_bits() & 0x7f_ffff == 0 && (1. / by).is_normal();
                if whole { Times(a, 1. / by) } else { return None }
            }
            Min | Max if a == b => Same(a),
            Min | Max => {
                let by = number(b).filter(|v| *v != 0. && !v.is_nan())?;
                let Op::Binary(g, x, c) = ops[a] else { return None };
                let was = number(c).filter(|v| *v != 0. && !v.is_nan() && g == f)?;
                Bound(f, x, if f == Min { was.min(by) } else { was.max(by) })
            }
            Ne if nothing(b) && told(ops, a) => Same(a),
            Ne if nothing(a) && told(ops, b) => Same(b),
            _ => return None,
        },
        Op::Select(c, a, b) => match (ops[c], ops[a], ops[b]) {
            (Op::Binary(Ne, x, y), ..) if nothing(y) => Is(Op::Select(x, a, b)),
            (Op::Binary(Ne, y, x), ..) if nothing(y) => Is(Op::Select(x, a, b)),
            (Op::Binary(Eq, x, y), ..) if nothing(y) => Is(Op::Select(x, b, a)),
            (Op::Binary(Eq, y, x), ..) if nothing(y) => Is(Op::Select(x, b, a)),
            (_, Op::Select(d, yes, _), _) if d == c => Is(Op::Select(c, yes, b)),
            (_, _, Op::Select(d, _, no)) if d == c => Is(Op::Select(c, a, no)),
            (_, Op::Const(y), Op::Const(n)) if y == 1. && n.to_bits() == 0 && told(ops, c) => Same(c),
            _ => return None,
        },
        _ => return None,
    })
}

/// About how many sums an instruction is worth.
pub fn cost(op: &Op) -> u32 {
    match op {
        Op::Input(_) | Op::Const(_) | Op::Dial(..) => 0,
        Op::Unary(Unary::Sin | Unary::Cos | Unary::Exp | Unary::Log | Unary::Atan, _) => 10,
        Op::Unary(Unary::Sqrt, _) | Op::Binary(Binary::Div, ..) => 3,
        Op::Binary(Binary::Pow | Binary::Atan2, ..) => 20,
        Op::Binary(Binary::Hash, ..) | Op::Dice(..) => 6,
        Op::Noise(_) => 100,
        Op::Cells(..) => 600,
        _ => 1,
    }
}
/// A choice and the side of it: whoever has it is asked for only where the register is not 0 (true) or 0 (false).
pub type Guard = (usize, bool);
/// A program in an order where all that waits behind the same choices stands together, and of every line which choices those are. A row of lines worth less than `least` waits for nobody.
pub struct Lazy { pub program: Program, pub waits: Vec<Vec<Guard>> }
pub fn eager(p: &Program) -> Lazy { Lazy { waits: vec![vec![]; p.ops.len()], program: p.clone() } }

/// Interleave independent chains of expensive operations, such as the bands of a
/// spectrum. Preserve the dependency order and every operation's operands.
/// Keep guarded and multi-result operations in their original scheduling pass.
pub(super) fn overlap(p: Program) -> Program {
    if p.ops.len() < 80 || p.ops.iter().any(|op| matches!(op, Op::Select(..) | Op::Dice(..) | Op::Cells(..) | Op::Noise(..))) ||
        p.ops.iter().filter(|op| matches!(op, Op::Binary(Binary::Pow, ..))).count() < 3 { return p }
    let mut ready = Vec::with_capacity(p.ops.len());
    for op in &p.ops {
        let at = op.reads().map(|r| ready[r]).max().unwrap_or(0usize);
        ready.push(at + (cost(op) as usize).max(1));
    }
    let mut order: Vec<_> = (0..p.ops.len()).collect();
    order.sort_unstable_by_key(|&i| (ready[i], i));
    let mut slot = vec![0; order.len()];
    for (i, &old) in order.iter().enumerate() { slot[old] = i }
    Program {
        ops: order.into_iter().map(|i| p.ops[i].moved(|r| slot[r])).collect(),
        outputs: p.outputs.into_iter().map(|r| slot[r]).collect(), inputs: p.inputs,
    }
}

pub fn lazy(p: &Program, least: u32) -> Lazy {
    schedule(p, least, Target::Shader)
}

#[derive(Clone, Copy, PartialEq)]
enum Target { Shader, Tape, Native }

pub(super) fn tape_rows(p: &Program, least: u32) -> Lazy {
    schedule(p, least, Target::Tape)
}

/// A native helper call and a branch both force live values to memory.
/// Start a ready guarded row near its first use instead of moving every
/// independent calculation ahead of it.
pub(super) fn native_rows(p: &Program, least: u32) -> Lazy {
    schedule(p, least, Target::Native)
}

fn schedule(p: &Program, least: u32, target: Target) -> Lazy {
    let near = target == Target::Native;
    let n = p.ops.len();
    if !p.ops.iter().any(|o| matches!(o, Op::Select(..))) { return eager(p) }
    let mut users: Vec<Vec<usize>> = vec![vec![]; n];
    for (i, op) in p.ops.iter().enumerate() { op.reads().for_each(|r| if users[r].last() != Some(&i) { users[r].push(i) }) }
    let mut given = vec![false; n];
    p.outputs.iter().for_each(|o| given[*o] = true);
    // What draws several numbers at once draws them where the first is asked for: they wait for the same.
    let mut kin: HashMap<(u8, [usize; 4]), Vec<usize>> = HashMap::new();
    for (i, op) in p.ops.iter().enumerate() {
        match *op { Op::Dice(_, of) => kin.entry((0, of)).or_default().push(i), Op::Cells(_, [a, b, c]) => kin.entry((1, [a, b, c, 0])).or_default().push(i), _ => () }
    }
    let mut with: Vec<Vec<usize>> = vec![vec![]; n];
    for all in kin.into_values().filter(|k| k.len() > 1) {
        // One instruction writes every surviving projection. Returning
        // any channel makes the entire group unconditional, even when the
        // first channel would otherwise skip guard intersection below.
        if all.iter().any(|&i| given[i]) {
            for i in all { given[i] = true }
        } else {
            for i in &all { with[*i] = all.clone() }
        }
    }
    let mut waits: Vec<Vec<Guard>> = vec![vec![]; n];
    for i in (0..n).rev() {
        if given[i] || cost(&p.ops[i]) == 0 { continue }
        let mut all: Option<BTreeSet<Guard>> = None;
        for u in &users[i] {
            let mut its: BTreeSet<Guard> = waits[*u].iter().copied().collect();
            if let Op::Select(c, a, b) = p.ops[*u] { if c != i && (a == i) != (b == i) { its.insert((c, a == i)); } }
            all = Some(match all { None => its, Some(w) => w.intersection(&its).copied().collect() });
            if all.as_ref().is_some_and(BTreeSet::is_empty) { break }
        }
        waits[i] = all.unwrap_or_default().into_iter().collect();
        if with[i].first() == Some(&i) {
            let mut both: BTreeSet<Guard> = waits[i].iter().copied().collect();
            for k in &with[i] { both.retain(|g| waits[*k].contains(g)) }
            for k in &with[i] { waits[*k] = both.iter().copied().collect() }
        }
        waits[i].truncate(4);
        // Of a kin all wait for the same, also when cut short.
        if with[i].first() == Some(&i) { let own = waits[i].clone(); for k in &with[i] { waits[*k] = own.clone() } }
    }
    if waits.iter().all(Vec::is_empty) { return eager(p) }
    // As it was told, but whoever waits for the same comes in one row.
    let mut open: Vec<usize> = vec![0; n];
    let mut frees: Vec<Vec<usize>> = vec![vec![]; n];
    for (i, op) in p.ops.iter().enumerate() {
        let needs: BTreeSet<usize> = op.reads().chain(waits[i].iter().map(|g| g.0)).collect();
        open[i] = needs.len();
        needs.into_iter().for_each(|r| frees[r].push(i));
    }
    let mut ready: BTreeMap<&[Guard], BTreeSet<usize>> = BTreeMap::new();
    let mut by_index = BTreeSet::new();
    for i in 0..n { if open[i] == 0 {
        ready.entry(&waits[i]).or_default().insert(i);
        if near { by_index.insert(i); }
    } }
    let (mut order, mut now): (Vec<usize>, &[Guard]) = (Vec::with_capacity(n), &[]);
    while order.len() < n {
        if near && (now.is_empty() || ready.get(now).is_none_or(BTreeSet::is_empty)) {
            let Some(&i) = by_index.first() else { return eager(p) };
            now = &waits[i];
        } else if ready.get(now).is_none_or(BTreeSet::is_empty) {
            // All that everybody asks for goes first; then the row whose first line was told first.
            now = if ready.get(&[][..]).is_some_and(|r| !r.is_empty()) { &[] } else { match ready.iter().filter(|r| !r.1.is_empty()).min_by_key(|r| r.1.first().copied()) { Some(r) => r.0, None => return eager(p) } };
        }
        let i = ready.get_mut(now).and_then(BTreeSet::pop_first).expect("one is ready");
        if near { by_index.remove(&i); }
        order.push(i);
        for &k in &frees[i] {
            open[k] -= 1;
            if open[k] == 0 {
                ready.entry(&waits[k]).or_default().insert(k);
                if near { by_index.insert(k); }
            }
        }
    }
    let mut place = vec![0; n];
    order.iter().enumerate().for_each(|(at, i)| place[*i] = at);
    let ops: Vec<Op> = order.iter().map(|i| p.ops[*i].moved(|r| place[r])).collect();
    let mut out: Vec<Vec<Guard>> = order.iter().map(|i| waits[*i].iter().map(|g| (place[g.0], g.1)).collect()).collect();
    for run in rows(&out) {
        // Don't speculate a consumer across a skipped definition. In a
        // native local frame even a discarded helper result could require
        // reading a stack slot that was never written.
        let must_wait = target != Target::Shader && ops[run.clone()].iter().any(|op| {
            (near && matches!(op, Op::Unary(Unary::Atan, _) | Op::Binary(Binary::Atan2, ..)))
                || op.reads().any(|r| r < run.start && !out[r].is_empty())
        });
        if must_wait { continue }
        if ops[run.clone()].iter().map(cost).sum::<u32>() < least { out[run].iter_mut().for_each(Vec::clear) }
    }
    Lazy { program: Program { ops, outputs: p.outputs.iter().map(|o| place[*o]).collect(), inputs: p.inputs.clone() }, waits: out }
}
/// The rows of lines one after another that wait for the same choices; none for those that wait for nothing.
pub fn rows(waits: &[Vec<Guard>]) -> Vec<std::ops::Range<usize>> {
    let (mut all, mut i) = (vec![], 0);
    while i < waits.len() {
        let mut end = i + 1;
        while end < waits.len() && waits[end] == waits[i] { end += 1 }
        if !waits[i].is_empty() { all.push(i..end) }
        i = end;
    }
    all
}

/// Bring both projections of an angle together without crossing a guard.
/// The second projection reads only the operand of the first.
pub(super) fn pair_angles(lazy: &mut Lazy) {
    use Unary::{Sin, Cos};
    let p = &mut lazy.program;
    let mut seen = HashMap::new();
    let mut pairs = vec![None; p.ops.len()];
    let mut used = vec![false; p.ops.len()];
    for (i, op) in p.ops.iter().enumerate() {
        if i != 0 && lazy.waits[i] != lazy.waits[i - 1] { seen.clear() }
        if let Op::Unary(f @ (Sin | Cos), a) = *op {
            if let Some((g, prev)) = seen.insert(a, (f, i)) {
                if f != g { pairs[prev] = Some(i); used[i] = true; seen.remove(&a); }
            }
        }
    }
    if !used.contains(&true) { return }
    let mut order = Vec::with_capacity(p.ops.len());
    for i in 0..p.ops.len() {
        if !used[i] { order.push(i); order.extend(pairs[i]); }
    }
    let mut slot = vec![0; order.len()];
    for (i, &old) in order.iter().enumerate() { slot[old] = i }
    p.ops = order.into_iter().map(|i| p.ops[i].moved(|r| slot[r])).collect();
    for out in &mut p.outputs { *out = slot[*out] }
    for guard in lazy.waits.iter_mut().flatten() { guard.0 = slot[guard.0] }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::cpu::Machine;

    #[test]
    fn a_small_helper_cannot_speculate_a_skipped_noise_operand() {
        let p = Program { inputs: vec![("x".into(), 5)],
            ops: vec![Op::Input(0), Op::Input(1), Op::Input(2), Op::Input(3), Op::Input(4),
                Op::Noise([0,1,2]), Op::Unary(Unary::Atan, 5), Op::Select(4, 6, 5),
                Op::Select(3, 7, 0)], outputs: vec![0, 1, 2, 8] };
        for s in [native_rows(&p, 24), tape_rows(&p, 24)] {
            let (at, src) = s.program.ops.iter().enumerate().find_map(|(i, op)| match *op {
                Op::Unary(Unary::Atan, src) => Some((i, src)), _ => None,
            }).unwrap();
            assert!(!s.waits[src].is_empty());
            assert!(s.waits[src].iter().all(|g| s.waits[at].contains(g)));
        }
        // HLSL rows have initialized temporaries and no host call frame.
        let shader = lazy(&p, 24);
        let at = shader.program.ops.iter().position(|op| matches!(op, Op::Unary(Unary::Atan, _))).unwrap();
        assert!(shader.waits[at].is_empty());
    }

    #[test]
    fn a_returned_dice_channel_cannot_be_skipped_with_another_channel() {
        let p = Program { inputs: vec![("x".into(), 5)],
            ops: vec![Op::Input(0), Op::Input(1), Op::Input(2), Op::Input(3), Op::Input(4),
                Op::Binary(Binary::Atan2, 0, 1), Op::Dice(0, [0,1,2,3]), Op::Dice(1, [0,1,2,3]),
                Op::Binary(Binary::Add, 5, 7), Op::Select(4, 8, 0)], outputs: vec![6, 9] };
        for schedule in [native_rows(&p, 24), lazy(&p, 1)] {
            for (op, waits) in schedule.program.ops.iter().zip(&schedule.waits) {
                if matches!(op, Op::Dice(..)) { assert!(waits.is_empty()) }
            }
        }
        let point = crate::field::tape::Point::of(&p).unwrap();
        for flag in [[0.; 16], [1.; 16], std::array::from_fn(|i| (i % 2) as f32)] {
            let x = [[1.; 16], [2.; 16], [3.; 16], [4.; 16], flag];
            assert_eq!(point.wides::<2>(&x).as_slice(), Machine::<16>::default().run(&p, &x).unwrap());
        }
    }

    #[test]
    fn overlapping_powers_keep_shared_inputs_and_output_order() {
        let mut ops = vec![Op::Input(0), Op::Input(1)];
        let mut outputs = vec![];
        for i in 0..9 {
            let r = ops.len();
            ops.push(Op::Const(0.25 + i as f32));
            ops.push(Op::Binary(Binary::Add, 0, r));
            ops.push(Op::Binary(Binary::Pow, r + 1, 1));
            for _ in 0..8 { ops.push(Op::Binary(Binary::Mul, ops.len() - 1, 0)) }
            outputs.push(ops.len() - 1);
        }
        outputs.reverse();
        let p = Program { ops, outputs, inputs: vec![("x".into(), 1), ("e".into(), 1)] };
        let q = overlap(p.clone());
        assert!(q.ops.iter().enumerate().all(|(i, op)| op.reads().all(|r| r < i)));
        let data = [[0.5, 1., 1.5, 2.], [-0.25, 0., 0.5, 2.]];
        let mut machine = Machine::<4>::default();
        let expected = machine.run(&p, &data).unwrap().to_vec();
        assert_eq!(machine.run(&q, &data).unwrap(), expected);
    }

    #[test]
    fn native_guard_can_wait_for_a_later_condition_before_calling_atan2() {
        let p = Program { inputs: vec![("x".into(), 1), ("y".into(), 1)],
            ops: vec![Op::Input(0), Op::Input(1), Op::Binary(Binary::Atan2, 0, 1),
                Op::Const(0.), Op::Binary(Binary::Lt, 1, 3), Op::Select(4, 2, 0)],
            outputs: vec![5, 4] };
        let scheduled = native_rows(&p, 24);
        let at = scheduled.program.ops.iter().position(|op| matches!(op, Op::Binary(Binary::Atan2, ..))).unwrap();
        let test = scheduled.program.outputs[1];
        assert!(test < at);
        assert_eq!(scheduled.waits[at], [(test, true)]);
        let point = crate::field::tape::Point::of(&p).unwrap();
        for y in [[-1.; 16], [1.; 16], std::array::from_fn(|i| i as f32 - 7.)] {
            let x = [[0.75; 16], y];
            assert_eq!(point.wides::<2>(&x).as_slice(), Machine::<16>::default().run(&p, &x).unwrap());
        }
    }
}
