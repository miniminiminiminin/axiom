//! Lay a program out for a card that holds few numbers at once. A gradient wants every value of the way there on the
//! way back, so it is wide; the order of its instructions decides how wide.
//!
//! `ordered` only moves instructions, so every bit stays. `parts` goes further where that is not enough: it gives the
//! outputs to several programs, each of which reckons again what it shares with the others. That is the trade of time for
//! memory that survives: a second copy inside one program would be found and merged by `tape::trim` before it runs.
use super::{compact, moved, pick, reads, Res};
use crate::field::Program;

/// Numbers held at once when the instructions run as they stand, by the rule the card's own layout follows:
/// a register is free again after the last instruction that reads it, and that one may write there.
pub fn peak(p: &Program) -> Res<usize> {
    let mut last = vec![0; p.ops.len()];
    for (i, op) in p.ops.iter().enumerate() {
        let (from, n) = reads(op)?;
        from[..n].iter().for_each(|&r| last[r] = i);
    }
    p.outputs.iter().for_each(|&o| last[o] = usize::MAX);
    let (mut now, mut most) = (0usize, 0);
    for (i, op) in p.ops.iter().enumerate() {
        let (mut from, n) = reads(op)?;
        from[..n].sort_unstable();
        for k in 0..n {
            now -= usize::from(last[from[k]] == i && (k == 0 || from[k] != from[k - 1]));
        }
        now += 1;
        most = most.max(now);
    }
    Ok(most)
}

/// The same instructions, each output's own work together and the side that needs more registers first.
/// If that is no better than the order it came in, it stays as it was.
pub fn ordered(p: &Program) -> Res<Program> {
    let p = compact(p)?;
    // How many registers a value would need by itself, were nothing shared (Sethi and Ullman 1970).
    let mut need = vec![1usize; p.ops.len()];
    for (i, op) in p.ops.iter().enumerate() {
        let (from, n) = reads(op)?;
        let mut of: Vec<usize> = from[..n].iter().map(|&r| need[r]).collect();
        of.sort_unstable_by(|a, b| b.cmp(a));
        need[i] = of.iter().enumerate().map(|(k, v)| v + k).max().unwrap_or(1);
    }
    let mut roots: Vec<usize> = p.outputs.clone();
    roots.sort_by_key(|&r| std::cmp::Reverse(need[r]));
    let mut place = vec![usize::MAX; p.ops.len()];
    let mut out = Program { inputs: p.inputs.clone(), ..Program::default() };
    for root in roots {
        let mut stack = vec![(root, false)];
        while let Some((r, ready)) = stack.pop() {
            if place[r] != usize::MAX {
                continue;
            }
            let (from, n) = reads(&p.ops[r])?;
            if ready || n == 0 {
                place[r] = out.ops.len();
                out.ops.push(moved(p.ops[r], |a| place[a])?);
                continue;
            }
            stack.push((r, true));
            // The last one pushed is worked out first.
            let mut from = from[..n].to_vec();
            from.sort_by_key(|&a| need[a]);
            stack.extend(from.into_iter().map(|a| (a, false)));
        }
    }
    out.outputs = p.outputs.iter().map(|&o| place[o]).collect();
    Ok(if peak(&out)? < peak(&p)? { out } else { p })
}

/// One of several programs that together give what one gave.
#[derive(Clone, Debug)]
pub struct Part {
    /// Which outputs of the whole it gives, in its own order.
    pub outputs: Vec<usize>,
    pub program: Program,
    pub registers: usize,
}

/// What the interpreter on a card takes of one program: numbers at once and outputs (`Wire` of tape.rs and the GPU VM).
pub const CARD: (usize, usize) = (128, 2);

/// As few programs as halving finds, none of which holds more than `most.0` numbers at once or gives more than `most.1`.
pub fn parts(p: &Program, most: (usize, usize)) -> Res<Vec<Part>> {
    fn cut(p: &Program, outputs: Vec<usize>, most: (usize, usize), out: &mut Vec<Part>) -> Res<()> {
        let program = ordered(&pick(p, &outputs)?)?;
        let held = peak(&program)?;
        if held <= most.0 && outputs.len() <= most.1 {
            out.push(Part { outputs, program, registers: held });
            return Ok(());
        }
        if outputs.len() < 2 {
            return Err(format!("output {} alone holds {held} numbers at once, more than {}", outputs[0], most.0));
        }
        let mut left = outputs;
        let right = left.split_off(left.len() / 2);
        cut(p, left, most, out)?;
        cut(p, right, most, out)
    }
    if p.outputs.is_empty() || most.1 == 0 {
        return Err("a program without outputs, or none allowed".into());
    }
    let mut out = vec![];
    cut(p, (0..p.outputs.len()).collect(), most, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::{compile, grad, Var};
    use super::*;
    use crate::field::{cpu::Machine, source::Source};

    fn wide() -> Program {
        // Sixteen terms, all first and summed after: laid out badly on purpose.
        let mut text = String::from("func f(p vec4) float {\n");
        for k in 0..16 {
            text += &format!("a{k} := sin(p.x*{}.5 + p.y)*exp(p.z*0.{:02}) + p.w\n", k, k + 1);
        }
        text += &format!("return {}\n}}\n", (0..16).map(|k| format!("a{k}")).collect::<Vec<_>>().join(" + "));
        compile(&Source::plain(&text).unwrap(), "f").unwrap()
    }

    #[test]
    fn another_order_holds_less_and_changes_no_bit() {
        let p = wide();
        let (before, q) = (peak(&compact(&p).unwrap()).unwrap(), ordered(&p).unwrap());
        assert!(peak(&q).unwrap() < before, "{} of {before}", peak(&q).unwrap());
        let x = [0.3, -1.2, 0.7, 2.];
        let a = Machine::<1>::default().eval(&p, &x).unwrap()[0];
        assert_eq!(a.to_bits(), Machine::<1>::default().eval(&q, &x).unwrap()[0].to_bits());
    }

    #[test]
    fn parts_fit_and_together_say_what_the_whole_said() {
        let g = grad(&wide(), 0, &[Var::Input(0), Var::Input(1), Var::Input(2), Var::Input(3)]).unwrap();
        let x = [0.3, -1.2, 0.7, 2.];
        let whole = Machine::<1>::default().eval(&g, &x).unwrap().to_vec();
        // The narrowest that each output can be by itself.
        let least = (0..g.outputs.len()).map(|k| peak(&ordered(&pick(&g, &[k]).unwrap()).unwrap()).unwrap()).max().unwrap();
        let cut = parts(&g, (least, 4)).unwrap();
        let mut seen = vec![false; g.outputs.len()];
        for part in &cut {
            assert!(part.registers <= least && part.outputs.len() <= 4);
            let v = Machine::<1>::default().eval(&part.program, &x).unwrap().to_vec();
            for (&o, v) in part.outputs.iter().zip(v) {
                assert_eq!(v.to_bits(), whole[o].to_bits());
                seen[o] = true;
            }
        }
        assert!(seen.iter().all(|s| *s));
        assert!(parts(&g, (1, 4)).is_err() && parts(&g, (least, 0)).is_err());
        // What a card interprets: two outputs each, and here its registers are enough.
        assert!(parts(&g, CARD).unwrap().iter().all(|p| p.registers <= 128 && p.outputs.len() <= 2));
    }
}
