//! Noise and cells as one instruction each. Every rough thing here is made of them, and written out one is three hundred instructions and the other seven hundred: what draws them in
//! one go (cpu.rs `noises`, `cellses`, edge.rs `ax_noise`, `ax_cells`) does it several times faster. A function is known by what it is and not by its name: one that comes to the
//! same instructions as stdlib/noise.ax. Whoever has no such word takes them apart again (`spelled`), and the bits stay.
use super::{lower, parser, Arc, Cached, HashMap, Op, Program};
use std::sync::LazyLock;

/// `noise` and `cells`, written out as they stand in the library.
fn plain() -> &'static [Program; 2] {
    static PLAIN: LazyLock<[Program; 2]> = LazyLock::new(|| {
        let text = include_str!("../../../../stdlib/noise.ax").replacen("module noise", "", 1);
        let all = parser::split(&text).expect("noise.ax can be read");
        let mut done: HashMap<String, Arc<Cached>> = HashMap::new();
        for name in ["chance3", "ease", "leaning", "noise", "cells"] {
            let (_, body, _) = all.iter().find(|f| f.0 == name).unwrap_or_else(|| panic!("noise.ax has no {name}"));
            let syntax = Arc::new(parser::parse(body).unwrap_or_else(|(_, e)| panic!("noise.ax: {name}: {e}")));
            let program = lower::compile(name, &syntax, &done, None).unwrap_or_else(|(_, e)| panic!("noise.ax: {name}: {e}"));
            done.insert(name.to_string(), Arc::new(Cached { syntax, program }));
        }
        ["noise", "cells"].map(|n| done[n].program.clone())
    });
    &PLAIN
}
/// The same function as one instruction, if it is one of the two.
pub(super) fn known(p: &Program) -> Option<Program> {
    // Most are something else, and that is seen without a look into the library.
    if p.inputs.len() != 1 || p.inputs[0].1 != 3 || !matches!(p.outputs.len(), 1 | 3) || p.ops.len() < 100 { return None }
    let which = plain().iter().position(|k| k.outputs == p.outputs && k.ops == p.ops)?;
    let mut ops: Vec<Op> = (0..3).map(Op::Input).collect();
    if which == 0 { ops.push(Op::Noise([0, 1, 2])) } else { ops.extend((0..3).map(|k| Op::Cells(k, [0, 1, 2]))) }
    Some(Program { outputs: (3..ops.len()).collect(), ops, inputs: p.inputs.clone() })
}

/// Count the instructions spelled() will allocate, charging a cell only once,
/// regardless of which channels survived dead code elimination.
pub(super) fn fits(p: &Program, mut remaining: usize) -> bool {
    let mut cells = std::collections::HashSet::new();
    for op in &p.ops {
        let cost = match op {
            Op::Noise(_) => plain()[0].ops.len() - 3,
            Op::Cells(_, of) if cells.insert(*of) => plain()[1].ops.len() - 3,
            Op::Cells(..) => 0,
            _ => 1,
        };
        let Some(left) = remaining.checked_sub(cost) else { return false };
        remaining = left;
    }
    true
}

/// The same program with both written out in the other instructions, to the same bits: for derivatives and doubles.
pub fn spelled(p: &Program) -> Program {
    expand(p, false)
}

/// Keep gradient noise as a unit when sixteen pixels can share corners.
pub(super) fn expand(p: &Program, keep_noise: bool) -> Program {
    if !p.ops.iter().any(|op| matches!(op, Op::Noise(_) | Op::Cells(..))) { return p.clone() }
    fn put(to: &mut Program, from: &Program, of: [usize; 3]) -> Vec<usize> {
        let mut at: Vec<usize> = Vec::with_capacity(from.ops.len());
        for op in &from.ops {
            let place = if let Op::Input(k) = *op { of[k] } else {
                to.ops.push(op.moved(|r| at[r]));
                to.ops.len() - 1
            };
            at.push(place);
        }
        from.outputs.iter().map(|o| at[*o]).collect()
    }
    let mut out = Program { inputs: p.inputs.clone(), ..Program::default() };
    let mut at: Vec<usize> = Vec::with_capacity(p.ops.len());
    let mut cells: HashMap<[usize; 3], Vec<usize>> = HashMap::new();
    for op in &p.ops {
        let place = match *op {
            Op::Noise(of) if !keep_noise => put(&mut out, &plain()[0], of.map(|r| at[r]))[0],
            Op::Cells(k, of) => cells.entry(of).or_insert_with(|| put(&mut out, &plain()[1], of.map(|r| at[r])))[k as usize],
            other => {
                out.ops.push(other.moved(|r| at[r]));
                out.ops.len() - 1
            }
        };
        at.push(place);
    }
    out.outputs = p.outputs.iter().map(|o| at[*o]).collect();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{cpu::Machine, tape::{Point, LANES}, Compiler};

    /// What the instruction gives, one by one, sixteen at once, on a tape and taken apart, is what the lines of noise.ax give.
    #[test]
    fn one_instruction_says_what_the_lines_say() {
        let text = include_str!("../../../../stdlib/noise.ax").replacen("module noise", "", 1);
        let mut c = Compiler::default();
        c.update(&format!("{text}\nfunc both(p vec3) vec4 {{ c := cells(p*0.7)\n return vec4(noise(p), c.z, c.x, c.y + noise(p + 9)) }}"), "both").unwrap();
        for (name, which) in [("noise", 0), ("cells", 1)] {
            let short = c.function(name).unwrap();
            assert_eq!(short.ops.len(), [4, 6][which], "{name} was not known again");
            for k in 0..400 {
                let own = |i: usize| super::super::cpu::hash(k as f32, i as f32) * 60. - 30.;
                let mut at = [own(0), own(1), own(2)];
                if k % 5 == 0 { at = at.map(f32::floor) }
                if k == 7 { at = [-0., 0., 1e7] }
                let long = Machine::<1>::default().eval(&plain()[which], &at).unwrap().to_vec();
                assert_eq!(Machine::<1>::default().eval(short, &at).unwrap(), &long[..], "{name} at {at:?}");
            }
        }
        let p = c.program().unwrap();
        let (apart, point) = (spelled(p), Point::of(p).unwrap());
        assert!(p.ops.len() < 40 && apart.ops.len() > 500 && !apart.ops.iter().any(|op| matches!(op, Op::Noise(_) | Op::Cells(..))));
        let at: [[f32; LANES]; 3] = std::array::from_fn(|k| std::array::from_fn(|l| (l as f32 - 7.) * 1.37 + k as f32 * 3.1));
        let (long, wide) = (Machine::<LANES>::default().run(&apart, &at).unwrap().to_vec(), point.wides::<4>(&at));
        assert_eq!(&long[..], &wide[..]);
        for l in 0..LANES { assert_eq!(point.at::<4>(&at.map(|c| c[l])), std::array::from_fn(|k| long[k][l])) }
    }
}
