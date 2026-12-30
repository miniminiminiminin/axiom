//! Validate scalar SSA, its interface and guard groups before lowering it to native slots.
use super::{Do, Laid, Lazy, Op, Program, Res, NOWHERE};
use std::collections::HashMap;
use super::{Index, Kernel};

/// Check all conversions to the tape's 16-bit buffer and lane numbers
/// before constructing a flat load table or asking the emitter for offsets.
pub(super) fn bindings(k: &Kernel) -> Res<()> {
    let check = |buffer: usize, offset: usize, width: usize| {
        let limit = u16::MAX as usize + 1;
        let end = offset.checked_add(width).ok_or("kernel offset overflow")?;
        if buffer >= limit || end > limit || k.buffers.get(buffer).is_none_or(|b| end > b.width) {
            return Err(format!("kernel access exceeds buffer {buffer} or its lane range"));
        }
        Ok(())
    };
    for l in &k.loads {
        check(l.buffer, l.offset, l.width)?;
        if matches!(l.index, Index::At(r) if r >= k.rows.len()) || matches!(l.index, Index::Mod(0) | Index::Div(0)) {
            return Err("invalid kernel load index".into());
        }
    }
    for s in &k.stores { check(s.buffer, s.offset, s.width)? }
    Ok(())
}

/// Arithmetic and condition registers are all f32 in field::Program. The
/// enum fixes each opcode's arity. Vector types are flattened at the edge.
pub(super) struct Signature<'a> {
    inputs: &'a [(String, usize)],
    width: usize,
    results: usize,
}

impl<'a> Signature<'a> {
    pub(super) fn point(p: &'a Program) -> Res<Self> {
        let width = p.inputs.iter().try_fold(0usize, |n, (_, w)| n.checked_add(*w))
            .ok_or("point input width overflow")?;
        Ok(Self { inputs: &p.inputs, width, results: p.outputs.len() })
    }

    pub(super) fn kernel(width: usize, results: usize) -> Self {
        Self { inputs: &[], width, results }
    }

    pub(super) fn program(&self, stage: &str, p: &Program) -> Res<()> {
        if self.inputs != p.inputs || self.results != p.outputs.len() {
            return Err(format!("{stage}: changed the input or output signature"));
        }
        for (i, op) in p.ops.iter().enumerate() {
            if let Some(r) = op.reads().find(|&r| r >= i) {
                return Err(format!("{stage}: %{i} reads %{r} before its definition"));
            }
            match *op {
                Op::Input(n) if n >= self.width =>
                    return Err(format!("{stage}: %{i} input {n} exceeds width {}", self.width)),
                Op::Dice(k, _) | Op::Cells(k, _) if k >= 3 =>
                    return Err(format!("{stage}: %{i} has invalid projection {k}")),
                _ => (),
            }
        }
        if let Some(r) = p.outputs.iter().find(|&&r| r >= p.ops.len()) {
            return Err(format!("{stage}: result %{r} has no definition"));
        }
        Ok(())
    }

    pub(super) fn schedule(&self, stage: &str, s: &Lazy) -> Res<()> {
        let p = &s.program;
        self.program(stage, p)?;
        if s.waits.len() != p.ops.len() {
            return Err(format!("{stage}: missing guard rows"));
        }
        let mut groups = HashMap::new();
        let mut begin = 0;
        for (i, (op, guards)) in p.ops.iter().zip(&s.waits).enumerate() {
            if i == 0 || s.waits[i - 1] != *guards { begin = i }
            if let Some((r, _)) = guards.iter().find(|(r, _)| *r >= begin) {
                return Err(format!("{stage}: guard %{r} unavailable at row {begin}"));
            }
            let key = match *op {
                Op::Dice(_, from) => (false, from),
                Op::Cells(_, [a, b, c]) => (true, [a, b, c, 0]),
                _ => continue,
            };
            if let Some(prior) = groups.insert(key, guards) {
                if prior != guards { return Err(format!("{stage}: split guards on shared operation at %{i}")) }
            }
        }
        if let Some(r) = p.outputs.iter().find(|&&r| !s.waits[r].is_empty()) {
            return Err(format!("{stage}: conditional result %{r}"));
        }
        Ok(())
    }
}

/// Native and interpreted tapes reuse slots, so definition order is checked
/// in SSA above. Validate all offsets and jumps before an emitter sees them.
pub(super) fn slots(laid: &Laid, count: usize) -> Res<()> {
    let outside = |r: u16| r as usize >= laid.registers;
    if laid.at.len() != count || laid.at.iter().any(|&r| outside(r)) {
        return Err("layout: invalid SSA to slot mapping".into());
    }
    for (i, &(dst, op)) in laid.code.iter().enumerate() {
        let bad = match op {
            Do::Unless(r, _, n) => outside(r) || n as usize > laid.code.len() - i - 1,
            Do::Dice(src, out) => src.into_iter().any(outside) || out.into_iter().any(|r| r != NOWHERE && outside(r)),
            Do::Cells(src, out) => src.into_iter().any(outside) || out.into_iter().any(|r| r != NOWHERE && outside(r)),
            Do::One(_, r) | Do::Fetch(r, ..) => outside(r) || outside(dst),
            Do::Two(_, a, b) => outside(a) || outside(b) || outside(dst),
            Do::Pick(c, a, b) => outside(c) || outside(a) || outside(b) || outside(dst),
            Do::Noise(src) => src.into_iter().any(outside) || outside(dst),
            Do::Const(_) => outside(dst),
        };
        if bad { return Err(format!("layout: invalid operand or jump at instruction {i}")) }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{Binary, tape::Point};

    #[test]
    fn reject_invalid_buffer_offsets_indices_and_result_widths() {
        use crate::field::{Compiler, kernel::Module, tape::Tape};
        let m = Module::parse("kernel f(i uint, a Buffer<float>, b Buffer<float>) { b[i] = a[i] }").unwrap();
        let mut k = m.kernels[0].clone();
        let mut c = Compiler::default();
        c.update(&m.source, &k.stores[0].function).unwrap();
        Tape::of(&c, &k).unwrap();
        let original = k.loads[0];
        for index in [Index::At(0), Index::Div(0), Index::Mod(0)] {
            k.loads[0].index = index;
            assert!(Tape::of(&c, &k).is_err());
        }
        k.loads[0] = original;
        k.loads[0].offset = usize::MAX;
        assert!(Tape::of(&c, &k).is_err());
        k.loads[0] = original;
        k.buffers[k.stores[0].buffer].width = 2;
        k.stores[0].width = 2;
        assert!(Tape::of(&c, &k).unwrap_err().contains("result width"));
    }

    #[test]
    fn reject_invalid_ssa_before_indexing_or_simplifying() {
        for op in [Op::Input(1), Op::Binary(Binary::Mul, 1, 0), Op::Select(0, 2, 0),
                   Op::Dice(3, [0; 4]), Op::Cells(3, [0; 3])] {
            let p = Program { inputs: vec![("x".into(), 1)], ops: vec![Op::Input(0), op], outputs: vec![0] };
            assert!(Point::of(&p).is_err());
            assert!(Point::plain(&p).is_err());
        }
        let p = Program { outputs: vec![0], ..Program::default() };
        assert!(Point::of(&p).is_err());
    }

    #[test]
    fn a_cpu_dial_outside_the_live_bank_becomes_a_constant_only_on_the_card() {
        use crate::field::lower::DIALS;
        let p = Program { inputs: vec![("x".into(), 1)], outputs: vec![4],
            ops: vec![Op::Input(0), Op::Dial(0, 3.), Op::Dial(DIALS as u16, 7.),
                Op::Binary(Binary::Mul, 0, 2), Op::Binary(Binary::Add, 1, 3)] };
        for point in [Point::plain(&p).unwrap(), Point::of(&p).unwrap()] {
            assert_eq!(point.wide(&[[2.; 16]]), [17.; 16]);
            assert!(matches!(point.program().ops[2], Op::Dial(64, 7.)));
            let (_, dials) = point.for_card();
            assert_eq!(dials.len(), DIALS);
            assert_eq!(dials[0], 3.);
            let wire = point.wire().unwrap();
            assert!(wire.code.iter().any(|w| w[0] & 255 == 0 && w[3] == 7f32.to_bits()));
            assert!(!wire.code.iter().any(|w| w[0] & 255 == 1 && w[3] >= 3 + DIALS as u32));
        }
    }

    #[test]
    fn detect_bad_joins_projection_guards_and_slot_ranges() {
        let p = Program { inputs: vec![("c".into(), 1)],
            ops: vec![Op::Input(0), Op::Dice(0, [0; 4]), Op::Dice(1, [0; 4])], outputs: vec![1] };
        let sig = Signature::point(&p).unwrap();
        let mut s = super::super::thrift::eager(&p);
        sig.schedule("eager", &s).unwrap();
        s.waits[2].push((0, true));
        assert!(sig.schedule("split", &s).is_err());
        s.waits[2][0] = (2, true);
        assert!(sig.schedule("forward", &s).is_err());
        s.program.inputs[0].1 = 2;
        assert!(sig.program("signature", &s.program).is_err());
        for op in [Do::Unless(0, true, 1), Do::Pick(0, NOWHERE, 0), Do::Dice([0; 4], [0, 1, 2])] {
            assert!(slots(&Laid { registers: 1, at: vec![0], code: vec![(0, op)] }, 1).is_err());
        }
    }
}
