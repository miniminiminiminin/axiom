//! One shape: its formula as it is told and as it runs, the box it is looked for in, and which part of it a place belongs to.
use crate::{
    beside::{Beside, Sheet, Sides},
    law::{Code, Ready, Registers, Work, FAR},
    Res,
};
use ax_lang::{graph, kernel, pipeline, run::{self, Module}, source::Source, Binary, Compiler, Op, Program, Unary};
use glam::Vec3;
use rayon::prelude::*;
use std::{cell::RefCell, sync::Arc};

/// What a thread reckons with. It is lent for one piece of work and never while another holds it.
#[derive(Default)]
pub(crate) struct Desk {
    pub work: Work,
    pub regs: Registers,
}
thread_local!(static DESK: RefCell<Desk> = RefCell::default());
pub(crate) fn desk<T>(f: impl FnOnce(&mut Desk) -> T) -> T {
    DESK.with_borrow_mut(f)
}

#[derive(Clone)]
pub struct Field {
    pub name: String,
    pub low: Vec3,
    pub high: Vec3,
    program: Program,
    ready: Arc<Ready>,
    code: Arc<Code>,
    part: Option<Arc<Code>>,
    sides: Sides,
    /// Nothing of it is outside its box (`closed`).
    closed: bool,
}

/// Beyond this nothing is a distance any more.
const LARGE: f32 = 1e30;

impl Field {
    /// Of a formula the compiler gave: one place in, one number out.
    pub fn new(program: &Program, low: Vec3, high: Vec3) -> Res<Field> {
        Field::with(program, low, high, vec![])
    }
    /// Of a formula that is told besides its place how far each of `sides` is, in the order it takes them.
    pub fn with(program: &Program, low: Vec3, high: Vec3, sides: Vec<Arc<dyn Beside>>) -> Res<Field> {
        Field::made(program, low, high, Sides(sides))
    }
    /// The same box, name and parts with another formula, one that is told of `sides`.
    pub fn beside(&self, program: &Program, sides: Vec<Arc<dyn Beside>>) -> Res<Field> {
        let f = Field::with(program, self.low, self.high, sides)?;
        Ok(Field { name: self.name.clone(), part: self.part.clone(), ..f })
    }
    fn made(program: &Program, low: Vec3, high: Vec3, sides: Sides) -> Res<Field> {
        if !(low.is_finite() && high.is_finite() && low.cmplt(high).all()) {
            return Err(format!("its box goes from {low} to {high}"));
        }
        let ready = Ready::with(program, sides.0.len())?;
        let code = Code::of(&ready)?;
        Ok(Field { name: String::new(), low, high, program: program.clone(), ready: Arc::new(ready), code: Arc::new(code), part: None, sides, closed: false })
    }
    /// Of a module: the solid behind its mesh `mesh`, or behind `result`, or its last. A function `NAME_part(p vec3) float` beside the solid's own says which of its parts a place is.
    pub fn of(source: &Source, mesh: Option<&str>) -> Res<Field> {
        Field::told(source, mesh).map_err(|e| source.blame(&e))
    }
    fn told(source: &Source, mesh: Option<&str>) -> Res<Field> {
        let (text, steps) = pipeline::split(&source.text)?;
        let solids: Vec<_> = steps.iter().filter_map(|s| match s { pipeline::Step::Solid { name, function, low, high } => Some((name, function, *low, *high)), _ => None }).collect();
        let found = match mesh {
            Some(m) => solids.iter().find(|s| s.0 == m),
            None => solids.iter().find(|s| s.0 == "result").or(solids.last()),
        };
        let (name, function, low, high) = found.ok_or_else(|| match mesh { Some(m) => format!("no solid `{m}` in it"), None => "no solid in it".into() })?;
        let module = kernel::Module::parse(&text)?;
        pipeline::validate(&steps, &module.kernels)?;
        let plan = graph::Plan::parse(&module.source)?;
        let mut compiler = Compiler::default();
        compiler.update(&plan.source, function)?;
        plan.validate(&compiler)?;
        let program = compiler.program().ok_or_else(|| format!("no function {function}"))?;
        let mut f = Field::new(program, Vec3::from(*low), Vec3::from(*high))?;
        f.name = name.to_string();
        if let Some(p) = compiler.function(&format!("{function}_part")) { f.part = Some(Arc::new(Code::of(&Ready::of(p)?)?)) }
        Ok(f)
    }
    /// The same out of a module that stands ready, for whoever makes scenes and games. If a function `NAME_on(p vec3, MESH float ...)` stands beside the solid's own, that one is
    /// asked, and is told how far each mesh of the module it names is: so a drawn sheet or a mesh out of a file is thickened, carved and filleted like any formula.
    pub fn among(source: &Source, m: &mut Module, name: &str) -> Res<Field> {
        let plain = Field::of(source, Some(name))?;
        let steps = pipeline::split(&source.text).map_err(|e| source.blame(&e))?.1;
        let function = steps.iter().find_map(|s| match s { pipeline::Step::Solid { name: n, function, .. } if n == name => Some(function.clone()), _ => None }).ok_or_else(|| format!("no solid `{name}`"))?;
        let on = format!("{function}_on");
        let Some(program) = m.compiler().function(&on).cloned() else { return Ok(plain) };
        let told = program.inputs.get(1..).unwrap_or(&[]);
        if program.inputs.first().map(|i| i.1) != Some(3) || told.is_empty() || told.iter().any(|i| i.1 != 1) || program.outputs.len() != 1 {
            return Err(format!("{on} takes a place and then one number for each mesh it is told of: `func {on}(p vec3, MESH float) float`"));
        }
        if let Some((n, _)) = told.iter().find(|i| !m.meshes.contains(&i.0) || i.0 == name) { return Err(format!("{on} asks how far `{n}` is, and there is no other mesh of that name")) }
        // The sheets it names have to be drawn first.
        m.run(run::Part::All)?;
        let mut sides: Vec<Arc<dyn Beside>> = vec![];
        for (n, _) in told {
            let [at, faces] = m.shape(n).ok_or_else(|| format!("no mesh `{n}`"))?;
            sides.push(Arc::new(Sheet::of(at, faces).map_err(|e| format!("{n}: {e}"))?));
        }
        plain.beside(&program, sides)
    }
    /// A module that stands alone in one text.
    pub fn read(text: &str) -> Res<Field> {
        Field::of(&Source::plain(text)?, None)
    }
    /// Whatever sticks out of its box is cut off at its sides, so its skin is closed.
    pub fn closed(&self) -> Field {
        if self.closed { return self.clone() }
        let mut p = self.program.clone();
        let mut put = |op: Op| { p.ops.push(op); p.ops.len() - 1 };
        let mut far = None;
        for k in 0..3 {
            let (mid, half) = ((self.low[k] + self.high[k]) * 0.5, (self.high[k] - self.low[k]) * 0.5);
            let at = put(Op::Input(k));
            let mid = put(Op::Const(mid));
            let off = put(Op::Binary(Binary::Sub, at, mid));
            let off = put(Op::Unary(Unary::Abs, off));
            let half = put(Op::Const(half));
            let side = put(Op::Binary(Binary::Sub, off, half));
            far = Some(match far { Some(o) => put(Op::Binary(Binary::Max, o, side)), None => side });
        }
        let (is, far) = (self.program.outputs[0], far.expect("three sides"));
        let out = put(Op::Binary(Binary::Max, is, far));
        // The larger of no number and another is the other, and that one is inside: what is no number has to be seen before. Wherever a box is known to have numbers only, this goes.
        let (large, small) = (put(Op::Const(LARGE)), put(Op::Const(-LARGE)));
        let (below, above) = (put(Op::Binary(Binary::Le, is, large)), put(Op::Binary(Binary::Ge, is, small)));
        let told = put(Op::Binary(Binary::Mul, below, above));
        let outside = put(Op::Const(FAR));
        let out = put(Op::Select(told, out, outside));
        p.outputs = vec![out];
        let mut f = Field::made(&p, self.low, self.high, self.sides.clone()).expect("a formula that was read before");
        (f.name, f.part) = (self.name.clone(), self.part.clone());
        f.closed = true;
        f
    }
    pub fn is_closed(&self) -> bool {
        self.closed
    }
    /// At which sides of its box it goes on: the low and the high one along x, y and z. Looked at in a net of places, so a thread that sticks out may be passed by.
    pub fn cut(&self) -> [[bool; 2]; 3] {
        self.sides_cut(self.low, self.high)
    }
    fn sides_cut(&self, low: Vec3, high: Vec3) -> [[bool; 2]; 3] {
        const N: usize = 72;
        let mut out = [[false; 2]; 3];
        for (k, out) in out.iter_mut().enumerate() {
            let (a, b) = ((k + 1) % 3, (k + 2) % 3);
            for (side, out) in out.iter_mut().enumerate() {
                let at: Vec<Vec3> = (0..N * N).map(|i| {
                    let mut p = Vec3::ZERO;
                    p[k] = if side == 0 { low[k] } else { high[k] };
                    p[a] = low[a] + (high[a] - low[a]) * ((i % N) as f32 + 0.5) / N as f32;
                    p[b] = low[b] + (high[b] - low[b]) * ((i / N) as f32 + 0.5) / N as f32;
                    p
                }).collect();
                let mut v = vec![0.; at.len()];
                self.many(&at, &mut v);
                *out = v.iter().any(|v| *v < 0.);
            }
        }
        out
    }
    /// The same shape in a box that holds it: a side it goes on at is moved out by half, again and again. One where it is `meant` to be cut stays, and so does one behind which it
    /// has not ended when the box is three times as long, as with ground: that is told by `cut` as before.
    pub fn reaching(&self, meant: [[bool; 2]; 3]) -> Field {
        const MOST: u8 = 4;
        let (typed, half) = ([self.low, self.high], (self.high - self.low) * 0.5);
        let (mut ends, mut often) = (typed, [[0u8; 2]; 3]);
        loop {
            let cut = self.sides_cut(ends[0], ends[1]);
            let mut moved = false;
            for k in 0..3 {
                for s in 0..2 {
                    if !cut[k][s] || meant[k][s] || often[k][s] > MOST { continue }
                    often[k][s] += 1;
                    moved = true;
                    ends[s][k] = if often[k][s] > MOST { typed[s][k] } else { ends[s][k] + if s == 0 { -half[k] } else { half[k] } };
                }
            }
            if !moved { break }
        }
        Field { low: ends[0], high: ends[1], ..self.clone() }
    }
    /// A number for all that its skin comes of: its formula, dials where they stand, its box and what stands beside it.
    pub fn mark(&self) -> u64 {
        let [a, b] = self.ready.print();
        [a, b, self.sides.print(), self.closed as u64].into_iter().chain(self.low.to_array().into_iter().chain(self.high.to_array()).map(|v| v.to_bits() as u64)).fold(0xcbf2_9ce4_8422_2325, |h, v| (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(31))
    }

    /// Whether it asks how far a mesh is that stands beside it.
    pub fn asks_beside(&self) -> bool {
        !self.sides.0.is_empty()
    }
    pub fn program(&self) -> &Program {
        &self.program
    }
    /// The formula as boxes are asked of it.
    pub fn ready(&self) -> &Arc<Ready> {
        &self.ready
    }
    pub(crate) fn sides(&self) -> &Sides {
        &self.sides
    }
    /// Instructions for one place.
    pub fn ops(&self) -> usize {
        self.ready.len()
    }

    /// How far, or whatever its formula gives, below 0 inside.
    pub fn at(&self, p: Vec3) -> f32 {
        let mut out = [0.];
        desk(|d| { self.sides.many(&[p.to_array()], &mut d.regs); self.code.many(&[p.to_array()], &mut out, &mut d.regs) });
        out[0]
    }
    pub fn inside(&self, p: Vec3) -> bool {
        self.at(p) < 0.
    }
    /// At many places, on every thread.
    pub fn many(&self, at: &[Vec3], out: &mut [f32]) {
        assert_eq!(at.len(), out.len());
        out.par_chunks_mut(1024).zip(at.par_chunks(1024)).for_each(|(o, p)| {
            let p: Vec<[f32; 3]> = p.iter().map(|p| p.to_array()).collect();
            desk(|d| { self.sides.many(&p, &mut d.regs); self.code.many(&p, o, &mut d.regs) });
        });
    }
    /// At many places, each with its slope along x, y and z behind it. On an edge it is the slope of the side that is taken.
    pub fn slopes(&self, at: &[Vec3]) -> Vec<[f32; 4]> {
        let mut out = vec![[0.; 4]; at.len()];
        out.par_chunks_mut(256).zip(at.par_chunks(256)).for_each(|(o, p)| {
            let p: Vec<[f32; 3]> = p.iter().map(|p| p.to_array()).collect();
            desk(|d| { self.sides.leans(&p, &mut d.regs); self.code.slopes(&p, o, &mut d.regs) });
        });
        out
    }
    /// Which of its parts each place belongs to; 0 where it says nothing of parts.
    pub fn parts(&self, at: &[Vec3]) -> Vec<u16> {
        let Some(code) = &self.part else { return vec![0; at.len()] };
        let mut out = vec![0u16; at.len()];
        out.par_chunks_mut(1024).zip(at.par_chunks(1024)).for_each(|(o, p)| {
            let p: Vec<[f32; 3]> = p.iter().map(|p| p.to_array()).collect();
            let mut v = vec![0.; p.len()];
            desk(|d| code.many(&p, &mut v, &mut d.regs));
            o.iter_mut().zip(v).for_each(|(o, v)| *o = v.round().clamp(0., 65535.) as u16);
        });
        out
    }
    pub fn has_parts(&self) -> bool {
        self.part.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::law::On;
    use glam::vec3;

    fn of(body: &str, sides: &str) -> Field {
        Field::read(&format!("func body(p vec3) float {{ return {body} }}\nmesh result = solid(body, {sides})\n")).unwrap()
    }

    #[test]
    fn a_ball_says_where_it_is_and_of_what() {
        let f = Field::read("dial r = 20 in 1..90\nfunc body(p vec3) float { return length(p) - r }\nfunc body_part(p vec3) float { return select(p.y > 0, 1, 0) }\nmesh result = solid(body, -30, -30, -30, 30, 30, 30)\n").unwrap();
        assert_eq!(f.name, "result");
        assert_eq!(f.at(vec3(0., 25., 0.)), 5.);
        assert!(f.inside(Vec3::ZERO));
        assert_eq!(f.parts(&[Vec3::Y, -Vec3::Y]), [1, 0]);
        let s = f.slopes(&[vec3(12., 16., 0.)])[0];
        assert!((vec3(s[1], s[2], s[3]) - vec3(0.6, 0.8, 0.)).length() < 1e-6 && s[0].abs() < 1e-5);
    }

    #[test]
    fn cut_off_at_its_box_it_is_closed() {
        let f = of("max(p.x, p.y)", "-3, -3, -3, 3, 3, 3");
        let c = f.closed();
        assert!(c.is_closed() && !f.is_closed() && c.closed().mark() == c.mark() && c.mark() != f.mark());
        assert!(c.at(vec3(-1., -1., 0.)) < 0. && c.at(vec3(-1., -1., 3.5)) > 0. && f.at(vec3(-1., -1., 3.5)) < 0.);
    }

    /// A rod longer than its box, on ground that never ends, beside a side where the cut was meant.
    #[test]
    fn a_box_that_is_too_small_is_told_and_moved_out_as_far_as_the_body_goes() {
        let f = of("min(max(length(p.yz) - 2, abs(p.x) - 17), p.y + 5)", "-10, -8, -6, 10, 6, 6");
        assert_eq!(f.cut(), [[true, true], [true, false], [true, true]]);
        // The ground goes on for ever along x and z, so nothing holds it.
        let g = f.reaching([[false; 2]; 3]);
        assert_eq!((g.low, g.high), (f.low, f.high));
        let rod = of("max(length(p.yz) - 2, abs(p.x) - 17)", "-10, -8, -6, 10, 6, 6");
        assert_eq!(rod.cut(), [[true, true], [false; 2], [false; 2]]);
        let whole = rod.reaching([[false; 2]; 3]);
        assert!(whole.cut() == [[false; 2]; 3] && whole.low.x <= -17. && whole.high.x >= 17. && whole.low.y == -8., "{} {}", whole.low, whole.high);
        let half = rod.reaching([[true, false], [false; 2], [false; 2]]);
        assert!(half.low.x == -10. && half.high.x >= 17.);
    }

    #[test]
    fn what_is_no_number_is_outside_closed_or_not() {
        // The root of less than nothing for x below 1, and a quotient by nothing in the middle.
        for text in ["sqrt(p.x - 1) - 1", "0 - 1/(p.x*p.x + p.y*p.y + p.z*p.z)"] {
            let f = of(text, "-3, -3, -3, 3, 3, 3");
            for q in [Vec3::ZERO, vec3(0.5, 0.5, 0.), vec3(1.5, 0., 0.), vec3(2.5, 1., 1.)] { assert_eq!(f.inside(q), f.closed().inside(q), "{text} at {q}") }
            assert!(!f.closed().inside(Vec3::ZERO), "{text}");
        }
        // All of it is numbers here: nothing is left of the question.
        let f = of("length(p) - 2", "-3, -3, -3, 3, 3, 3").closed();
        let mut w = Work::default();
        f.ready().bound([-2.5; 3], [2.5; 3], On::Processor, &mut w);
        let left = f.ready().shorten(&mut w, 1).unwrap().program();
        assert!(!left.ops.iter().any(|op| matches!(op, Op::Select(..) | Op::Binary(Binary::Le | Binary::Ge, ..))), "{left:?}");
    }
}
