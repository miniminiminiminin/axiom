//! Run a field program in double precision over whole columns of rows, to tell structures apart below what an f32 can hold.
//! It is the reference of a search and of a fit. What a game or a card runs stays the f32 of cpu.rs and shader.rs,
//! and a proposal is measured there again before anybody relies on it. `hash` and `dice` use their original f32 inputs.
use super::{reads, width, Res};
use crate::field::{cpu, Binary as B, Op, Program, Unary as U};

/// Rows at a time: a few hundred registers of them stay within the second cache.
const BLOCK: usize = 64;
type Lane = [f64; BLOCK];

#[derive(Default)]
pub struct Columns {
    registers: Vec<Lane>,
}

impl Columns {
    /// `inputs`: one column for each number the program takes; a column of length 1 stands for all rows.
    /// `dials`: by their slot. A slot beyond them keeps what it stands at in the program.
    /// Gives one column for each output.
    pub fn run(&mut self, p: &Program, dials: &[f64], inputs: &[&[f64]], rows: usize) -> Res<Vec<Vec<f64>>> {
        // In doubles they are what they are made of.
        if p.ops.iter().any(|op| matches!(op, Op::Noise(_) | Op::Cells(..))) {
            return self.run(&crate::field::grain::spelled(p), dials, inputs, rows);
        }
        let need = width(p);
        if inputs.len() != need {
            return Err(format!("expected {need} input columns, got {}", inputs.len()));
        }
        if let Some(k) = inputs.iter().position(|c| c.len() != rows && c.len() != 1) {
            return Err(format!("column {k} has {} rows, not {rows}", inputs[k].len()));
        }
        for (i, op) in p.ops.iter().enumerate() {
            let (from, n) = reads(op)?;
            if from[..n].iter().any(|&r| r >= i) || matches!(*op, Op::Input(k) if k >= need) {
                return Err(format!("invalid register or input at {i}"));
            }
        }
        if p.outputs.iter().any(|&o| o >= p.ops.len()) {
            return Err("invalid output register".into());
        }
        if self.registers.len() < p.ops.len() {
            self.registers.resize(p.ops.len(), [0.; BLOCK]);
        }
        let mut out: Vec<Vec<f64>> = p.outputs.iter().map(|_| Vec::with_capacity(rows)).collect();
        let mut base = 0;
        while base < rows {
            let live = (rows - base).min(BLOCK);
            for (i, op) in p.ops.iter().enumerate() {
                let (before, rest) = self.registers.split_at_mut(i);
                let to = &mut rest[0];
                #[allow(unreachable_patterns)]
                match *op {
                    Op::Input(k) => {
                        let column = inputs[k];
                        if column.len() == 1 {
                            to.fill(column[0]);
                        } else {
                            to[..live].copy_from_slice(&column[base..base + live]);
                        }
                    }
                    Op::Const(v) => to.fill(v as f64),
                    Op::Dial(k, v) => to.fill(dials.get(k as usize).copied().unwrap_or(v as f64)),
                    Op::Unary(f, a) => unary(f, &before[a], to),
                    Op::Binary(f, a, b) => binary(f, &before[a], &before[b], to),
                    Op::Dice(k, [x, y, z, own]) => {
                        for l in 0..live {
                            let cell = [x, y, z].map(|r| before[r][l] as f32);
                            to[l] = cpu::dice(cell, before[own][l] as f32)[k as usize] as f64;
                        }
                    }
                    Op::Select(c, a, b) => {
                        for l in 0..BLOCK {
                            to[l] = if before[c][l] != 0. { before[a][l] } else { before[b][l] };
                        }
                    }
                    _ => return Err(format!("unsupported AX operation {op:?}")),
                }
            }
            for (column, &o) in out.iter_mut().zip(&p.outputs) {
                column.extend_from_slice(&self.registers[o][..live]);
            }
            base += live;
        }
        Ok(out)
    }

    /// One row.
    pub fn at(&mut self, p: &Program, dials: &[f64], inputs: &[f64]) -> Res<Vec<f64>> {
        let columns: Vec<&[f64]> = inputs.iter().map(std::slice::from_ref).collect();
        Ok(self.run(p, dials, &columns, 1)?.into_iter().map(|c| c[0]).collect())
    }
}

fn unary(f: U, a: &Lane, to: &mut Lane) {
    fn each(a: &Lane, to: &mut Lane, g: impl Fn(f64) -> f64) {
        to.iter_mut().zip(a).for_each(|(t, x)| *t = g(*x));
    }
    match f {
        U::Neg => each(a, to, |x| -x),
        U::Abs => each(a, to, f64::abs),
        U::Floor => each(a, to, f64::floor),
        U::Ceil => each(a, to, f64::ceil),
        U::Fract => each(a, to, |x| x - x.floor()),
        U::Sqrt => each(a, to, f64::sqrt),
        U::Sin => each(a, to, f64::sin),
        U::Cos => each(a, to, f64::cos),
        U::Exp => each(a, to, f64::exp),
        U::Log => each(a, to, f64::ln),
        U::Atan => each(a, to, f64::atan),
    }
}

fn binary(f: B, a: &Lane, b: &Lane, to: &mut Lane) {
    fn each(a: &Lane, b: &Lane, to: &mut Lane, g: impl Fn(f64, f64) -> f64) {
        for l in 0..BLOCK {
            to[l] = g(a[l], b[l]);
        }
    }
    let bit = |x: bool| x as u8 as f64;
    match f {
        B::Add => each(a, b, to, |x, y| x + y),
        B::Sub => each(a, b, to, |x, y| x - y),
        B::Mul => each(a, b, to, |x, y| x * y),
        B::Div => each(a, b, to, |x, y| x / y),
        B::Pow => each(a, b, to, f64::powf),
        B::Min => each(a, b, to, f64::min),
        B::Max => each(a, b, to, f64::max),
        B::Atan2 => each(a, b, to, f64::atan2),
        B::Hash => each(a, b, to, |x, y| cpu::hash(x as f32, y as f32) as f64),
        B::Lt => each(a, b, to, |x, y| bit(x < y)),
        B::Le => each(a, b, to, |x, y| bit(x <= y)),
        B::Gt => each(a, b, to, |x, y| bit(x > y)),
        B::Ge => each(a, b, to, |x, y| bit(x >= y)),
        B::Eq => each(a, b, to, |x, y| bit(x == y)),
        B::Ne => each(a, b, to, |x, y| bit(x != y)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{source::Source, Compiler};

    #[test]
    fn columns_say_what_the_machine_says_over_more_rows_than_a_block() -> Res<()> {
        let source = Source::plain(
            "dial gain = 2
            func f(p vec2, k float) vec2 { return vec2(gain*p.x/(1 + p.y) + sin(k), select(p.x > 0.5, hash(floor(p.x*8), 3), fract(p.y))) }",
        )?;
        let p = super::super::compile(&source, "f")?;
        let rows = 150;
        let (x, y): (Vec<f64>, Vec<f64>) = (0..rows).map(|i| (i as f64 / 149., (i * 7 % 150) as f64 / 150.)).unzip();
        let mut wide = Columns::default();
        let out = wide.run(&p, &[], &[&x, &y, &[0.5]], rows)?;
        let mut one = cpu::Machine::<1>::default();
        for i in 0..rows {
            let want = one.eval(&p, &[x[i] as f32, y[i] as f32, 0.5])?.to_vec();
            assert!((out[0][i] - want[0] as f64).abs() < 2e-6 && (out[1][i] - want[1] as f64).abs() < 1e-5, "row {i}");
        }
        let turned = wide.run(&p, &[3.], &[&x, &y, &[0.]], rows)?;
        assert!((turned[0][149] - 3. * x[149] / (1. + y[149])).abs() < 1e-12);
        assert!(wide.run(&p, &[], &[&x, &y[..9], &[0.]], rows).is_err());
        assert!(wide.run(&p, &[], &[&x], rows).is_err());
        Ok(())
    }

    #[test]
    fn a_program_out_of_order_is_refused() {
        let mut c = Compiler::default();
        c.update("func f(x float) float { return x*x }", "f").unwrap();
        let mut p = c.program().unwrap().clone();
        p.ops[0] = Op::Unary(U::Sin, 1);
        assert!(Columns::default().run(&p, &[], &[&[1.]], 1).is_err());
    }
}
