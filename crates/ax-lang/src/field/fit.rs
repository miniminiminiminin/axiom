//! Find the dials of an AX program that explain measurements, and say which of them the measurements decide.
//!
//! Many samples are fitted together. A dial is either shared by all or each sample's own, so a law and its
//! specimens are told apart. Steps are Levenberg and Marquardt's on the exact derivatives of diff.rs, in double precision
//! on the program itself. What a miss costs, whether a step is kept and when to stop are AX functions (stdlib/fit.ax).
//! A dial the data cannot tell from another is reported loose with its companions. It is never published as found.
use super::{compact, compile, double::Columns, grad, linear, transform, Op, Pass, Program, Request, Res, Var};
use crate::field::source::Source;

#[derive(Clone, Copy, Debug)]
pub struct Dial {
    pub slot: u16,
    pub range: [f32; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct Observation<'a> {
    pub point: &'a [f32],
    pub target: f32,
}

/// A number to be found.
#[derive(Clone, Debug)]
pub struct Unknown {
    pub name: String,
    pub slot: u16,
    pub start: f64,
    pub range: [f64; 2],
    /// Every sample has its own.
    pub own: bool,
    /// Moves by factors instead of by sums. The range has to be above 0.
    pub log: bool,
    /// What was known before: where it should be, and how far from there is no surprise.
    pub prior: Option<[f64; 2]>,
}

impl Unknown {
    pub fn new(name: &str, slot: u16, start: f64, range: [f64; 2]) -> Self {
        Self { name: name.into(), slot, start, range, own: false, log: false, prior: None }
    }
    pub fn own(self) -> Self {
        Self { own: true, ..self }
    }
    pub fn log(self) -> Self {
        Self { log: true, ..self }
    }
}

/// One specimen, picture or run: a column for each number the program takes, and for each it gives.
#[derive(Clone, Debug)]
pub struct Sample<'a> {
    pub name: &'a str,
    pub inputs: Vec<&'a [f64]>,
    pub targets: Vec<&'a [f64]>,
    /// The expected miss of each output, in its own unit.
    pub noise: Vec<f64>,
    /// How much each row counts; without it all the same.
    pub weight: Option<&'a [f64]>,
}

impl Sample<'_> {
    pub fn rows(&self) -> usize {
        self.targets.first().map_or(0, |t| t.len())
    }
}

/// What the dials have to keep to: each output of a program that takes nothing and reads the same dials.
#[derive(Clone, Copy, Debug)]
pub struct Limit<'a> {
    pub name: &'a str,
    pub program: &'a Program,
    /// Zero, instead of not below zero.
    pub zero: bool,
}

/// The rules of a fit, out of an AX module.
#[derive(Clone, Debug)]
pub struct Rule {
    /// The loss with its slope. Nothing means the plain square, which needs no program.
    loss: Option<Program>,
    accept: Program,
    stop: Program,
}

pub const RULES: &str = include_str!("../../../../stdlib/fit.ax");

impl Rule {
    /// Squares, and the rules of stdlib/fit.ax.
    pub fn standard() -> Self {
        Self::of(&Source::plain(RULES).expect("stdlib/fit.ax"), None, "accept", "stop").expect("stdlib/fit.ax")
    }
    /// The same with one of its robust losses.
    pub fn robust(loss: &str, scale: f32) -> Res<Self> {
        let source = Source::compose("fit", RULES, &|_| None, &[("scale".into(), vec![scale])])?;
        Self::of(&source, Some(loss), "accept", "stop")
    }
    /// Rules of one's own: `loss(r) float`, `accept(gain, damping) vec2`, `stop(turn, loss, goal, change, slope) float`.
    pub fn of(source: &Source, loss: Option<&str>, accept: &str, stop: &str) -> Res<Self> {
        let get = |name: &str, takes: usize, gives: usize| -> Res<Program> {
            let p = compile(source, name)?;
            if p.outputs.len() != gives || p.inputs.iter().any(|i| i.1 != 1) || p.inputs.len() != takes {
                return Err(format!("the rule {name} takes {takes} numbers and gives {gives}"));
            }
            Ok(p)
        };
        let loss = loss.map(|name| grad(&get(name, 1, 1)?, 0, &[Var::Input(0)])).transpose()?;
        Ok(Self { loss, accept: compact(&get(accept, 2, 2)?)?, stop: compact(&get(stop, 5, 1)?)? })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub iterations: usize,
    /// The root mean square miss that is good enough, in units of the noise.
    pub tolerance: f64,
    pub damping: f64,
    /// Places to begin at: the first is the one given, the others are spread over the ranges.
    pub starts: usize,
    /// Every sample counts the same however many rows it has.
    pub balanced: bool,
    /// `noise` is the true spread of a repeated measurement, not a guess to be corrected by what is left over.
    pub noise_known: bool,
    /// An axis of the problem shorter than this next to the longest decides nothing.
    pub rank: f64,
}

impl Default for Options {
    fn default() -> Self {
        Self { iterations: 60, tolerance: 1e-5, damping: 1e-6, starts: 1, balanced: true, noise_known: false, rank: 1e-12 }
    }
}

/// How well one number is held by the data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hold {
    /// With this standard deviation, infinite where no row was left to tell it from.
    Settled(f64),
    /// The best is at an end of its range, or beyond.
    Edge,
    /// The data do not say. See `Fit::loose` for what it trades against.
    Loose,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Content,
    Still,
    Turns,
}

/// A direction in which everything can move without the misses changing: which sample's, which unknown, how much of it,
/// in shares of its range (of its logarithm for one that moves by factors).
pub type Direction = Vec<(usize, usize, f64)>;

#[derive(Clone, Debug)]
pub struct Fit {
    /// For each sample, the numbers in the order of the unknowns. Shared ones stand in each.
    pub values: Vec<Vec<f64>>,
    pub holds: Vec<Vec<Hold>>,
    pub loose: Vec<Direction>,
    /// Root mean square misses in units of the noise, as the loss sees them, over the same rows.
    pub before: f64,
    pub after: f64,
    /// For each sample and output, the plain root mean square miss in the output's own unit.
    pub rms: Vec<Vec<f64>>,
    pub iterations: usize,
    pub end: End,
    pub rows: usize,
    /// Rows left out from the beginning because the program gave no number there.
    pub silent: usize,
    /// Rows without a derivative at the answer: kinks, ties, edges of cells.
    pub kinks: usize,
    /// How far the worst limit is missed.
    pub beyond: f64,
    /// Other places where the search ended nearly as well, with their misses.
    pub rivals: Vec<(f64, Vec<Vec<f64>>)>,
}

impl Fit {
    /// Nothing loose, nothing at an edge and no rival: the numbers may be used as numbers.
    pub fn decided(&self) -> bool {
        self.rivals.is_empty() && self.holds.iter().flatten().all(|h| matches!(h, Hold::Settled(sd) if sd.is_finite()))
    }
}

struct Problem<'a> {
    value: Program,
    slopes: Program,
    limits: Vec<(Program, Program, bool)>,
    unknowns: &'a [Unknown],
    samples: &'a [Sample<'a>],
    rule: &'a Rule,
    /// For each sample, where its unknowns stand among all numbers.
    place: Vec<Vec<usize>>,
    /// For each number, the unknown it is of.
    of: Vec<usize>,
    share: Vec<f64>,
    slots: usize,
    /// Squares for now, whatever the rule says.
    plain: bool,
    wide: Columns,
}

/// Misses already divided by noise, and which rows count.
struct Judged {
    loss: f64,
    misses: Vec<Vec<Vec<f64>>>,
    beyond: f64,
}

struct Normal {
    h: linear::Matrix,
    g: Vec<f64>,
    kinks: usize,
}

const CANCELLED: &str = "cancelled";

impl<'a> Problem<'a> {
    fn new(
        p: &Program,
        unknowns: &'a [Unknown],
        samples: &'a [Sample<'a>],
        limits: &[Limit],
        rule: &'a Rule,
        options: &Options,
    ) -> Res<Self> {
        let (takes, gives) = (super::width(p), p.outputs.len());
        if unknowns.is_empty() || samples.is_empty() || gives == 0 {
            return Err("need unknowns, samples and an output".into());
        }
        for u in unknowns {
            let [lo, hi] = u.range;
            if !lo.is_finite() || !hi.is_finite() || lo >= hi || !(lo..=hi).contains(&u.start) {
                return Err(format!("{} begins at {} outside its range {lo}..{hi}", u.name, u.start));
            }
            if u.log && lo <= 0. {
                return Err(format!("{} moves by factors, so its range has to be above 0", u.name));
            }
            if u.prior.is_some_and(|[at, by]| !at.is_finite() || !(by.is_finite() && by > 0.)) {
                return Err(format!("{} has no usable prior", u.name));
            }
        }
        for s in samples {
            let rows = s.rows();
            let fits = |c: &&[f64]| c.len() == rows || c.len() == 1;
            if rows == 0 || s.targets.len() != gives || s.noise.len() != gives || s.inputs.len() != takes {
                return Err(format!("{}: need {takes} input columns and {gives} targets with their noise", s.name));
            }
            if !s.inputs.iter().all(fits)
                || s.targets.iter().any(|t| t.len() != rows)
                || s.weight.is_some_and(|w| w.len() != rows)
            {
                return Err(format!("{}: columns of different lengths", s.name));
            }
            if s.noise.iter().any(|v| !(v.is_finite() && *v > 0.))
                || s.targets.iter().flat_map(|t| t.iter()).any(|v| !v.is_finite())
            {
                return Err(format!("{}: a target that is no number, or noise that is not above 0", s.name));
            }
            if s.weight.is_some_and(|w| w.iter().any(|v| !v.is_finite() || *v < 0.)) {
                return Err(format!("{}: weights have to be 0 or more", s.name));
            }
        }
        let wrt: Vec<Var> = unknowns.iter().map(|u| Var::Dial(u.slot)).collect();
        let value = compact(p)?;
        let slopes = super::jacobian(p, &wrt)?;
        let limits = limits
            .iter()
            .map(|l| {
                if super::width(l.program) != 0 {
                    return Err(format!("the limit {} may only read dials", l.name));
                }
                let slopes = transform(l.program, &l.program.outputs, &wrt, Request::Columns, Pass::Second, &[])?;
                Ok((compact(l.program)?, slopes, l.zero))
            })
            .collect::<Res<Vec<_>>>()?;
        let shared: Vec<usize> = (0..unknowns.len()).filter(|&u| !unknowns[u].own).collect();
        let own: Vec<usize> = (0..unknowns.len()).filter(|&u| unknowns[u].own).collect();
        let mut of = shared.clone();
        samples.iter().for_each(|_| of.extend(&own));
        let place = (0..samples.len())
            .map(|s| {
                (0..unknowns.len())
                    .map(|u| match shared.iter().position(|&k| k == u) {
                        Some(k) => k,
                        None => shared.len() + s * own.len() + own.iter().position(|&k| k == u).unwrap_or(0),
                    })
                    .collect()
            })
            .collect();
        if of.len() > 1024 {
            return Err(format!("{} numbers at once are too many for a dense solve", of.len()));
        }
        // All rows together weigh as many as there are, however they are shared out.
        let rows: usize = samples.iter().map(Sample::rows).sum();
        let share =
            samples.iter().map(|s| if options.balanced { rows as f64 / (samples.len() * s.rows()) as f64 } else { 1. }).collect();
        let slots = unknowns.iter().map(|u| u.slot as usize + 1).max().unwrap_or(0);
        Ok(Self {
            value,
            slopes,
            limits,
            unknowns,
            samples,
            rule,
            place,
            of,
            share,
            slots,
            plain: false,
            wide: Columns::default(),
        })
    }

    /// Dials as the program reads them. Slots nobody asked about keep what stands in it.
    fn dials(&self, p: &Program, x: &[f64], sample: usize) -> Vec<f64> {
        let mut d = vec![0.; self.slots];
        for op in &p.ops {
            if let Op::Dial(k, v) = *op {
                if (k as usize) < d.len() {
                    d[k as usize] = v as f64;
                }
            }
        }
        for (u, &at) in self.unknowns.iter().zip(&self.place[sample]) {
            d[u.slot as usize] = x[at];
        }
        d
    }

    /// How much a unit step of the solver moves a number.
    fn reach(&self, x: &[f64], k: usize) -> f64 {
        let u = &self.unknowns[self.of[k]];
        if u.log {
            x[k]
        } else {
            u.range[1] - u.range[0]
        }
    }
    fn stepped(&self, x: &[f64], d: &[f64]) -> Vec<f64> {
        (0..x.len())
            .map(|k| {
                let u = &self.unknowns[self.of[k]];
                let to = if u.log { x[k] * d[k].clamp(-5., 5.).exp() } else { x[k] + d[k] * (u.range[1] - u.range[0]) };
                to.clamp(u.range[0], u.range[1])
            })
            .collect()
    }

    /// The loss at `x`. `count`: rows that have to give a number; without it, those that do are counted.
    fn judge(&mut self, x: &[f64], count: Option<&[Vec<bool>]>, multipliers: &[Vec<[f64; 2]>]) -> Res<Judged> {
        let mut all = Judged { loss: 0., misses: vec![], beyond: 0. };
        for s in 0..self.samples.len() {
            let sample = &self.samples[s];
            let dials = self.dials(&self.value, x, s);
            let out = self.wide.run(&self.value, &dials, &sample.inputs, sample.rows())?;
            let mut misses = vec![];
            for ((column, target), noise) in out.iter().zip(&sample.targets).zip(&sample.noise) {
                misses.push(column.iter().zip(*target).map(|(a, b)| (a - b) / noise).collect::<Vec<f64>>());
            }
            if let Some(count) = count {
                if let Some(row) = (0..sample.rows()).find(|&i| count[s][i] && misses.iter().any(|m| !m[i].is_finite())) {
                    return Err(format!("{}: no number at row {row}", sample.name));
                }
            }
            for m in &misses {
                let cost = match self.rule.loss.as_ref().filter(|_| !self.plain) {
                    None => m.iter().map(|r| r * r).collect(),
                    Some(p) => self.wide.run(p, &[], &[m], m.len())?.swap_remove(0),
                };
                for (i, c) in cost.iter().enumerate() {
                    if count.map_or(m[i].is_finite(), |count| count[s][i]) {
                        all.loss += self.share[s] * sample.weight.map_or(1., |w| w[i]) * c;
                    }
                }
            }
            all.misses.push(misses);
        }
        for (k, &x) in x.iter().enumerate() {
            if let Some([at, by]) = self.unknowns[self.of[k]].prior {
                all.loss += ((x - at) / by).powi(2);
            }
        }
        for (l, m) in multipliers.iter().enumerate() {
            for s in 0..self.samples.len() {
                let dials = self.dials(&self.limits[l].0, x, s);
                let c = self.wide.at(&self.limits[l].0, &dials, &[])?;
                let outputs = c.len();
                for (o, c) in c.into_iter().enumerate() {
                    if !c.is_finite() {
                        return Err("a limit gives no number".into());
                    }
                    let [push, stiff] = m[s * outputs + o];
                    let pulled = c - push / stiff;
                    if self.limits[l].2 || pulled < 0. {
                        all.loss += stiff * pulled * pulled;
                    }
                    all.beyond = all.beyond.max(if self.limits[l].2 { c.abs() } else { (-c).max(0.) });
                }
            }
        }
        if !all.loss.is_finite() {
            return Err("the loss is no number".into());
        }
        Ok(all)
    }

    /// The quadratic the loss looks like at `x`: `L(x + d) = L + 2 g.d + d.H d`, d in the solver's own units.
    fn normal(&mut self, x: &[f64], judged: &Judged, count: &[Vec<bool>], multipliers: &[Vec<[f64; 2]>]) -> Res<Normal> {
        let (n, m) = (x.len(), self.value.outputs.len());
        let many = self.unknowns.len();
        let mut all = Normal { h: linear::Matrix::new(n, n), g: vec![0.; n], kinks: 0 };
        let reach: Vec<f64> = (0..n).map(|k| self.reach(x, k)).collect();
        for s in 0..self.samples.len() {
            let sample = &self.samples[s];
            let dials = self.dials(&self.slopes, x, s);
            let out = self.wide.run(&self.slopes, &dials, &sample.inputs, sample.rows())?;
            let place = self.place[s].clone();
            let mut row = vec![0.; many];
            for o in 0..m {
                let misses = &judged.misses[s][o];
                // rho'(r) / 2r: what a squared miss has to be weighted with to pull as this loss does.
                let pull: Option<Vec<f64>> = match self.rule.loss.as_ref().filter(|_| !self.plain) {
                    None => None,
                    Some(p) => {
                        let far: Vec<f64> = misses.iter().map(|r| if r.abs() < 1e-6 { 1e-6 } else { *r }).collect();
                        let slope = self.wide.run(p, &[], &[&far], far.len())?.swap_remove(1);
                        Some(slope.iter().zip(&far).map(|(d, r)| (d / (2. * r)).max(0.)).collect())
                    }
                };
                for i in 0..sample.rows() {
                    if !count[s][i] {
                        continue;
                    }
                    if out[m + m * many + o][i] != 1. {
                        all.kinks += 1;
                        continue;
                    }
                    let weight = self.share[s] * sample.weight.map_or(1., |w| w[i]) * pull.as_ref().map_or(1., |p| p[i]);
                    if weight == 0. {
                        continue;
                    }
                    for (u, to) in row.iter_mut().enumerate() {
                        *to = out[m + u * m + o][i] / sample.noise[o] * reach[place[u]];
                    }
                    for u in 0..many {
                        all.g[place[u]] += weight * row[u] * misses[i];
                        for v in 0..=u {
                            all.h.add(place[u], place[v], weight * row[u] * row[v]);
                        }
                    }
                }
            }
        }
        for k in 0..n {
            if let Some([at, by]) = self.unknowns[self.of[k]].prior {
                let j = reach[k] / by;
                all.g[k] += j * (x[k] - at) / by;
                all.h.add(k, k, j * j);
            }
        }
        for (l, multiplier) in multipliers.iter().enumerate() {
            for s in 0..self.samples.len() {
                let dials = self.dials(&self.limits[l].1, x, s);
                let c = self.wide.at(&self.limits[l].1, &dials, &[])?;
                let outputs = self.limits[l].0.outputs.len();
                for o in 0..outputs {
                    let [push, stiff] = multiplier[s * outputs + o];
                    let pulled = c[o] - push / stiff;
                    if !self.limits[l].2 && pulled >= 0. {
                        continue;
                    }
                    let row: Vec<f64> = (0..many).map(|u| c[outputs + u * outputs + o] * reach[self.place[s][u]]).collect();
                    for u in 0..many {
                        all.g[self.place[s][u]] += stiff * pulled * row[u];
                        for v in 0..=u {
                            all.h.add(self.place[s][u], self.place[s][v], stiff * row[u] * row[v]);
                        }
                    }
                }
            }
        }
        // Each pair was added once, on whichever side of the diagonal its places lie.
        for i in 0..n {
            for j in 0..i {
                let v = all.h.at(i, j) + all.h.at(j, i);
                all.h.set(i, j, v);
                all.h.set(j, i, v);
            }
        }
        if !all.g.iter().chain(&all.h.data).all(|v| v.is_finite()) {
            return Err("a derivative is no number".into());
        }
        Ok(all)
    }

    fn edges(&self, x: &[f64], g: &[f64]) -> Vec<bool> {
        (0..x.len())
            .map(|k| {
                let [lo, hi] = self.unknowns[self.of[k]].range;
                x[k] <= lo && g[k] > 0. || x[k] >= hi && g[k] < 0.
            })
            .collect()
    }
}

/// Where one search ended.
struct Ended {
    x: Vec<f64>,
    judged: Judged,
    before: f64,
    turns: usize,
    end: End,
    count: Vec<Vec<bool>>,
}

fn descend(problem: &mut Problem, begin: Vec<f64>, options: &Options, cancelled: &mut dyn FnMut() -> bool) -> Res<Ended> {
    let mut x = begin;
    let outputs: Vec<usize> = problem.limits.iter().map(|l| l.0.outputs.len()).collect();
    let samples = problem.samples.len();
    let mut multipliers: Vec<Vec<[f64; 2]>> = outputs.iter().map(|o| vec![[0., 1.]; o * samples]).collect();
    // Which rows count is settled once. A step that silences one of them is no better for it.
    let first = problem.judge(&x, None, &multipliers)?;
    let count: Vec<Vec<bool>> =
        first.misses.iter().map(|m| (0..m[0].len()).map(|i| m.iter().all(|m| m[i].is_finite())).collect()).collect();
    let rows = count.iter().flatten().filter(|c| **c).count();
    if rows == 0 {
        return Err("the program gives no number at any row where the search begins".into());
    }
    let scale = |loss: f64| (loss / (rows * problem_outputs(&first)) as f64).sqrt();
    let mut now = problem.judge(&x, Some(&count), &multipliers)?;
    // Told without what leaning against the limits adds, as the end is.
    let before = scale(problem.judge(&x, Some(&count), &[])?.loss);
    let (mut turns, mut end) = (0, End::Turns);
    // Limits are leant against, then leant against harder (augmented Lagrangian; Nocedal and Wright, chapter 17).
    for round in 0..if outputs.is_empty() { 1 } else { 12 } {
        let mut damping = options.damping.max(0.);
        let mut change = 1.;
        end = End::Turns;
        for turn in 0..=options.iterations {
            if cancelled() {
                return Err(CANCELLED.into());
            }
            let normal = problem.normal(&x, &now, &count, &multipliers)?;
            let edge = problem.edges(&x, &normal.g);
            let free: Vec<usize> = (0..x.len()).filter(|&k| !edge[k]).collect();
            // A gradient next to the loss and the bend it stands on: no units left.
            let slope = free
                .iter()
                .map(|&k| {
                    let size = (normal.h.at(k, k) * now.loss).sqrt();
                    if size > 0. {
                        normal.g[k].abs() / size
                    } else {
                        0.
                    }
                })
                .fold(0., f64::max);
            let said =
                problem.wide.at(&problem.rule.stop, &[], &[turn as f64, scale(now.loss), options.tolerance, change, slope])?[0];
            if said == 1. {
                end = End::Content;
                break;
            }
            if said != 0. || free.is_empty() {
                end = End::Still;
                break;
            }
            if turn == options.iterations {
                break;
            }
            turns += 1;
            let mut moved = false;
            for _ in 0..24 {
                if cancelled() {
                    return Err(CANCELLED.into());
                }
                let n = free.len();
                let most = free.iter().map(|&k| normal.h.at(k, k)).fold(0., f64::max);
                let mut h = linear::Matrix::new(n, n);
                for (i, &a) in free.iter().enumerate() {
                    for (j, &b) in free.iter().enumerate() {
                        h.set(i, j, normal.h.at(a, b));
                    }
                    h.add(i, i, damping * normal.h.at(a, a).max(most * 1e-12).max(f64::MIN_POSITIVE));
                }
                let g: Vec<f64> = free.iter().map(|&k| -normal.g[k]).collect();
                let Some(step) = linear::positive(&h, &g) else {
                    damping = (damping * 8.).max(1e-10);
                    continue;
                };
                let mut d = vec![0.; x.len()];
                free.iter().zip(step).for_each(|(&k, v)| d[k] = v);
                let trial = problem.stepped(&x, &d);
                if trial == x {
                    break;
                }
                // What the quadratic promised for the step that the ranges left of it.
                let real: Vec<f64> = (0..x.len())
                    .map(|k| {
                        if problem.unknowns[problem.of[k]].log {
                            (trial[k] / x[k]).ln()
                        } else {
                            (trial[k] - x[k]) / problem.reach(&x, k)
                        }
                    })
                    .collect();
                let promised = -2. * linear::dot(&normal.g, &real) - linear::dot(&real, &normal.h.times(&real));
                let next = problem.judge(&trial, Some(&count), &multipliers);
                let brought = next.as_ref().map_or(f64::NEG_INFINITY, |j| now.loss - j.loss);
                let gain = if brought <= 0. { -1. } else { brought / promised.max(brought * 1e-3) };
                let verdict = problem.wide.at(&problem.rule.accept, &[], &[gain, damping])?;
                if !verdict[1].is_finite() || verdict[1] < 0. {
                    return Err("the rule for keeping a step gives no damping".into());
                }
                damping = verdict[1];
                match next {
                    // Whatever the rule says, a loss that did not fall is not kept.
                    Ok(next) if verdict[0] != 0. && brought > 0. => {
                        change = brought / now.loss;
                        (x, now, moved) = (trial, next, true);
                        break;
                    }
                    _ => {}
                }
            }
            if !moved {
                end = End::Still;
                break;
            }
        }
        if outputs.is_empty() || now.beyond <= 1e-9 && round > 0 {
            break;
        }
        for l in 0..outputs.len() {
            for s in 0..samples {
                let dials = problem.dials(&problem.limits[l].0, &x, s);
                let c = problem.wide.at(&problem.limits[l].0, &dials, &[])?;
                for (o, c) in c.into_iter().enumerate() {
                    let [push, stiff] = &mut multipliers[l][s * outputs[l] + o];
                    *push -= *stiff * c;
                    if !problem.limits[l].2 {
                        *push = push.max(0.);
                    }
                    *stiff = (*stiff * 8.).min(1e10);
                }
            }
        }
        now = problem.judge(&x, Some(&count), &multipliers)?;
    }
    if !outputs.is_empty() {
        // What is told of the answer is how it fits, without what leaning against the limits added.
        let beyond = now.beyond;
        now = Judged { beyond, ..problem.judge(&x, Some(&count), &[])? };
    }
    Ok(Ended { x, judged: now, before, turns, end, count })
}
fn problem_outputs(j: &Judged) -> usize {
    j.misses.first().map_or(1, Vec::len)
}

/// Places spread evenly over a box of any width: multiples of the powers of the root of `x^(n+1) = x + 1`, whole parts dropped.
pub fn spread(n: usize, k: usize) -> Vec<f64> {
    let mut root: f64 = 2.;
    for _ in 0..64 {
        root = (1. + root).powf(1. / (n as f64 + 1.));
    }
    (0..n).map(|j| (0.5 + (k as f64 + 1.) * root.powi(-(j as i32 + 1))).fract()).collect()
}

/// Find the dials. Only an answer that all counted rows accept is returned, and it says what it does not know.
#[allow(clippy::too_many_arguments)]
pub fn solve(
    p: &Program,
    unknowns: &[Unknown],
    samples: &[Sample],
    limits: &[Limit],
    rule: &Rule,
    options: &Options,
    cancelled: &mut dyn FnMut() -> bool,
) -> Res<Fit> {
    let mut problem = Problem::new(p, unknowns, samples, limits, rule, options)?;
    let n = problem.of.len();
    let mut ends: Vec<Ended> = vec![];
    let mut wrong = String::new();
    for start in 0..options.starts.max(1) {
        let at = spread(n, start);
        let mut x: Vec<f64> = (0..n)
            .map(|k| {
                let u = &unknowns[problem.of[k]];
                let [lo, hi] = u.range;
                match (start, u.log) {
                    (0, _) => u.start,
                    (_, true) => (lo * (hi / lo).powf(at[k])).clamp(lo, hi),
                    _ => lo + (hi - lo) * at[k],
                }
            })
            .collect();
        let begin = x.clone();
        let mut led = 0;
        if rule.loss.is_some() {
            // A loss that gives up on far misses has hollows everywhere. Squares lead it to the right one.
            problem.plain = true;
            let near = descend(&mut problem, x.clone(), options, cancelled);
            problem.plain = false;
            match near {
                Ok(e) => (x, led) = (e.x, e.turns),
                Err(e) if e == CANCELLED => return Err(e),
                Err(_) => {}
            }
        }
        match descend(&mut problem, x, options, cancelled) {
            Ok(mut e) => {
                if rule.loss.is_some() {
                    // Before is where it was begun, not where squares had led it.
                    e.turns += led;
                    let rows = e.count.iter().flatten().filter(|c| **c).count();
                    if let Ok(j) = problem.judge(&begin, Some(&e.count), &[]) {
                        e.before = (j.loss / (rows * p.outputs.len()) as f64).sqrt();
                    }
                }
                ends.push(e);
            }
            Err(e) if e == CANCELLED => return Err(e),
            Err(e) => wrong = e,
        }
    }
    // Rows that speak come first: a start that silences most of them must not win by it.
    let spoken = |e: &Ended| e.count.iter().flatten().filter(|c| **c).count();
    let most = ends.iter().map(spoken).max().ok_or(wrong)?;
    ends.retain(|e| spoken(e) == most);
    // Of places that are as deep as each other the one that was begun at first: where the data leave a number open, the answer
    // stays near what it was told and does not wander off to an end of the range.
    let least = ends.iter().map(|e| e.judged.loss).fold(f64::INFINITY, f64::min);
    let same = least * (1. + 1e-6) + (most * p.outputs.len()) as f64 * options.tolerance * options.tolerance;
    let first = ends.iter().position(|e| e.judged.loss <= same).unwrap_or(0);
    let split = |x: &[f64]| -> Vec<Vec<f64>> { problem.place.iter().map(|p| p.iter().map(|&k| x[k]).collect()).collect() };
    let outputs = p.outputs.len();
    let scale = |loss: f64| (loss / (most * outputs) as f64).sqrt();
    let best = ends.remove(first);
    let mut rivals = vec![];
    for e in &ends {
        let far = |a: &[f64]| {
            (0..n).any(|k| (a[k] - e.x[k]).abs() > 1e-3 * (unknowns[problem.of[k]].range[1] - unknowns[problem.of[k]].range[0]))
        };
        let close = e.judged.loss <= best.judged.loss * 1.02 + most as f64 * options.tolerance * options.tolerance;
        if close && far(&best.x) && !rivals.iter().any(|(_, x): &(f64, Vec<f64>)| !far(x)) {
            rivals.push((scale(e.judged.loss), e.x.clone()));
        }
    }
    let rivals = rivals.into_iter().map(|(l, x)| (l, split(&x))).collect();
    let values = split(&best.x);
    let rms = (0..samples.len())
        .map(|s| {
            (0..outputs)
                .map(|o| {
                    let of: Vec<f64> = best.judged.misses[s][o]
                        .iter()
                        .zip(&best.count[s])
                        .filter(|(_, c)| **c)
                        .map(|(m, _)| m * samples[s].noise[o])
                        .collect();
                    (linear::dot(&of, &of) / of.len().max(1) as f64).sqrt()
                })
                .collect()
        })
        .collect();
    // What the data alone say about each number: no damping, no limits, but what was known before counts.
    let normal = problem.normal(&best.x, &best.judged, &best.count, &[])?;
    let spare = (most * outputs).saturating_sub(n);
    let noise = if options.noise_known { 1. } else { best.judged.loss / spare.max(1) as f64 };
    let (sd, directions) = held(&normal.h, options.rank, noise);
    let edge = problem.edges(&best.x, &normal.g);
    let mut holds: Vec<Vec<Hold>> = vec![];
    for place in &problem.place {
        let mut of = vec![];
        for (u, &k) in unknowns.iter().zip(place) {
            let at_end = best.x[k] <= u.range[0] || best.x[k] >= u.range[1];
            let whole = if u.log { (u.range[1] / u.range[0]).ln() } else { 1. };
            of.push(match sd[k] {
                _ if edge[k] || at_end => Hold::Edge,
                // Anywhere in its range is no surprise: that is not knowing it.
                Some(sd) if sd > whole => Hold::Loose,
                // As many numbers as rows: they pass through all of them, and nothing is left to say how surely.
                Some(_) if spare == 0 && !options.noise_known => Hold::Settled(f64::INFINITY),
                Some(sd) => Hold::Settled(sd * problem.reach(&best.x, k)),
                None => Hold::Loose,
            });
        }
        holds.push(of);
    }
    let loose = directions
        .into_iter()
        .map(|way| {
            let mut of = vec![];
            for (k, v) in way.into_iter().enumerate().filter(|(_, v)| v.abs() > 0.05) {
                let s = problem.place.iter().position(|p| p.contains(&k)).unwrap_or(0);
                of.push((s, problem.of[k], v));
            }
            of
        })
        .collect();
    Ok(Fit {
        values,
        holds,
        loose,
        before: best.before,
        after: scale(best.judged.loss),
        rms,
        iterations: best.turns,
        end: best.end,
        rows: most,
        silent: samples.iter().map(Sample::rows).sum::<usize>() - most,
        kinks: normal.kinks,
        beyond: best.judged.beyond,
        rivals,
    })
}

/// The standard deviation of each number from the bend of the loss, none where the data leave it open, and the
/// directions in which they do.
pub fn held(h: &linear::Matrix, rank: f64, noise: f64) -> (Vec<Option<f64>>, Vec<Vec<f64>>) {
    let n = h.rows;
    let size: Vec<f64> = (0..n).map(|k| h.at(k, k).max(0.).sqrt()).collect();
    let most = size.iter().copied().fold(0., f64::max);
    // A number nothing depends on is loose by itself, and would only spoil the scale of the others.
    let live: Vec<usize> = (0..n).filter(|&k| size[k] > most * 1e-9 && size[k] > 0.).collect();
    let mut sd = vec![None; n];
    let mut ways: Vec<Vec<f64>> =
        (0..n).filter(|k| !live.contains(k)).map(|k| (0..n).map(|j| f64::from(u8::from(j == k))).collect()).collect();
    let mut c = linear::Matrix::new(live.len(), live.len());
    for (i, &a) in live.iter().enumerate() {
        for (j, &b) in live.iter().enumerate() {
            c.set(i, j, h.at(a, b) / (size[a] * size[b]));
        }
    }
    let (long, way) = linear::axes(&c);
    let limit = long.first().copied().unwrap_or(0.) * rank;
    let mut open = vec![false; live.len()];
    let mut var = vec![0.; live.len()];
    for (k, &l) in long.iter().enumerate() {
        if l > limit {
            for (i, v) in var.iter_mut().enumerate() {
                *v += way.at(i, k).powi(2) / l;
            }
            continue;
        }
        // Back from the scaled numbers to shares of their ranges.
        let mut whole = vec![0.; n];
        for (i, &a) in live.iter().enumerate() {
            whole[a] = way.at(i, k) / size[a];
        }
        let long = linear::dot(&whole, &whole).sqrt();
        whole.iter_mut().for_each(|v| *v /= long);
        for (i, &a) in live.iter().enumerate() {
            open[i] |= whole[a].abs() > 0.05;
        }
        ways.push(whole);
    }
    for (i, &a) in live.iter().enumerate() {
        if !open[i] {
            sd[a] = Some((var[i] * noise).sqrt() / size[a]);
        }
    }
    (sd, ways)
}

#[derive(Debug)]
pub struct Preview {
    pub values: Vec<f32>,
    pub iterations: usize,
    /// RMS in output units, measured on exactly the same rows.
    pub before: f64,
    pub after: f64,
    pub observations: usize,
}

/// The short way in for one scalar field, one set of points and an answer that has to be reached: anything less than
/// every dial decided and the tolerance met is an error, so nothing half-found can be published.
pub fn estimate(
    field: &Program,
    dials: &[Dial],
    observations: &[Observation<'_>],
    options: Options,
    mut cancelled: impl FnMut() -> bool,
) -> Res<Preview> {
    let (n, takes) = (dials.len(), super::width(field));
    if field.outputs.len() != 1 || !(1..=64).contains(&n) || observations.len() < n {
        return Err("need one output, 1..64 selected dials and at least as many observations".into());
    }
    let mut columns = vec![Vec::with_capacity(observations.len()); takes];
    let mut target = Vec::with_capacity(observations.len());
    for (row, o) in observations.iter().enumerate() {
        if cancelled() {
            return Err(CANCELLED.into());
        }
        if o.point.len() != takes || !o.target.is_finite() || o.point.iter().any(|v| !v.is_finite()) {
            return Err(format!("invalid measurement at row {row} of {}", observations.len()));
        }
        columns.iter_mut().zip(o.point).for_each(|(c, v)| c.push(*v as f64));
        target.push(o.target as f64);
    }
    let mut unknowns = vec![];
    for d in dials {
        let stands = field.ops.iter().find_map(|op| match *op {
            Op::Dial(k, x) if k == d.slot => Some(x as f64),
            _ => None,
        });
        unknowns.push(Unknown::new(&format!("dial {}", d.slot), d.slot, stands.ok_or("missing dial")?, d.range.map(f64::from)));
    }
    let sample = Sample {
        name: "observations",
        inputs: columns.iter().map(Vec::as_slice).collect(),
        targets: vec![&target],
        noise: vec![1.],
        weight: None,
    };
    let fit = solve(field, &unknowns, &[sample], &[], &Rule::standard(), &options, &mut cancelled)?;
    if fit.silent > 0 || fit.kinks > 0 {
        return Err(format!("{} rows without a number and {} without a derivative", fit.silent, fit.kinks));
    }
    if let Some(way) = fit.loose.first() {
        let of: Vec<_> = way.iter().map(|(_, u, v)| format!("{} x {v:.2}", unknowns[*u].name)).collect();
        return Err(format!("singular observations: they do not decide {}", of.join(", ")));
    }
    if fit.after > options.tolerance {
        let ends: Vec<_> =
            unknowns.iter().zip(&fit.holds[0]).filter(|(_, h)| **h == Hold::Edge).map(|(u, _)| u.name.clone()).collect();
        let why = if ends.is_empty() { format!("{:?}", fit.end) } else { format!("{} at the end of its range", ends.join(", ")) };
        return Err(format!("stopped at RMS {}: {why}", fit.after));
    }
    Ok(Preview {
        values: fit.values[0].iter().map(|v| *v as f32).collect(),
        iterations: fit.iterations,
        before: fit.before,
        after: fit.after,
        observations: observations.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn law(text: &str) -> Program {
        compile(&Source::plain(text).unwrap(), "f").unwrap()
    }
    fn run(p: &Program, unknowns: &[Unknown], samples: &[Sample], limits: &[Limit], rule: &Rule, options: &Options) -> Fit {
        solve(p, unknowns, samples, limits, rule, options, &mut || false).unwrap()
    }
    fn line(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64 / (n - 1) as f64).collect()
    }

    /// One bend shared by three specimens, a base and a gain of their own, and two outputs at once.
    #[test]
    fn a_shared_law_and_the_dials_of_each_specimen_come_apart() {
        let p = law("dial bend = 1 in 0.1..10\ndial base = 0\ndial gain = 1\nfunc f(x float) vec2 { v := x/(1 + bend*x)\n return vec2(base + gain*v, v) }");
        let x = line(24);
        let truth = [[0.2, 0.4], [0.43, 0.28], [0.3, -0.5]];
        let targets: Vec<[Vec<f64>; 2]> = truth
            .iter()
            .map(|[b, g]| {
                [x.iter().map(|x| b + g * x / (1. + 2.5 * x)).collect(), x.iter().map(|x| x / (1. + 2.5 * x)).collect()]
            })
            .collect();
        let samples: Vec<Sample> = ["a", "b", "c"]
            .iter()
            .zip(&targets)
            .map(|(name, t)| Sample {
                name,
                inputs: vec![&x],
                targets: vec![&t[0], &t[1]],
                noise: vec![0.01, 0.01],
                weight: None,
            })
            .collect();
        let unknowns = [
            Unknown::new("bend", 0, 1., [0.1, 10.]).log(),
            Unknown::new("base", 1, 0., [-1., 1.]).own(),
            Unknown::new("gain", 2, 0.1, [-1., 1.]).own(),
        ];
        let fit = run(&p, &unknowns, &samples, &[], &Rule::standard(), &Options::default());
        assert!(fit.decided() && fit.after < 1e-5, "{fit:?}");
        for (v, [b, g]) in fit.values.iter().zip(truth) {
            assert!((v[0] - 2.5).abs() < 1e-5 && (v[1] - b).abs() < 1e-6 && (v[2] - g).abs() < 1e-5, "{v:?}");
        }
        assert_eq!(fit.values[0][0], fit.values[2][0]);
    }

    #[test]
    fn what_only_shows_as_a_product_is_not_given_as_two_numbers() {
        let p = law("dial light = 1\ndial paint = 1\nfunc f(x float) float { return light*paint*x }");
        let (x, y): (Vec<f64>, Vec<f64>) = line(12).into_iter().map(|x| (x, 0.6 * x)).unzip();
        let sample = [Sample { name: "photo", inputs: vec![&x], targets: vec![&y], noise: vec![0.01], weight: None }];
        let mut unknowns = [Unknown::new("light", 0, 2., [0.1, 10.]).log(), Unknown::new("paint", 1, 0.5, [0.01, 1.]).log()];
        let fit = run(&p, &unknowns, &sample, &[], &Rule::standard(), &Options::default());
        assert!((fit.values[0][0] * fit.values[0][1] - 0.6).abs() < 1e-5);
        assert_eq!(fit.holds[0], [Hold::Loose, Hold::Loose]);
        // The way they trade: one up by a factor, the other down by the same.
        assert_eq!(fit.loose.len(), 1);
        assert!((fit.loose[0][0].2 + fit.loose[0][1].2).abs() < 1e-6 && !fit.decided());
        // Knowing the lamp decides the paint.
        unknowns[0].prior = Some([1.2, 0.01]);
        let fit = run(&p, &unknowns, &sample, &[], &Rule::standard(), &Options::default());
        assert!(fit.decided() && (fit.values[0][1] - 0.5).abs() < 1e-3, "{fit:?}");
    }

    #[test]
    fn robust_losses_pass_over_a_few_wrong_rows() {
        let p = law("dial slope = 0\ndial base = 0\nfunc f(x float) float { return base + slope*x }");
        let x = line(40);
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, x)| 1. + 2. * x + if i % 9 == 4 { 5. } else { 0.01 * (i as f64 * 1.7).sin() })
            .collect();
        let sample = [Sample { name: "scan", inputs: vec![&x], targets: vec![&y], noise: vec![0.02], weight: None }];
        let unknowns = [Unknown::new("slope", 0, 0., [-10., 10.]), Unknown::new("base", 1, 0., [-10., 10.])];
        let off = |rule: &Rule| {
            let fit = run(&p, &unknowns, &sample, &[], rule, &Options::default());
            (fit.values[0][0] - 2.).abs() + (fit.values[0][1] - 1.).abs()
        };
        let (plain, huber, cauchy) =
            (off(&Rule::standard()), off(&Rule::robust("huber", 1.5).unwrap()), off(&Rule::robust("cauchy", 2.).unwrap()));
        assert!(plain > 0.3 && huber < plain * 0.2 && cauchy < 0.02, "{plain} {huber} {cauchy}");
        // Before is told from where it was begun, though squares lead it on first.
        let fit = run(&p, &unknowns, &sample, &[], &Rule::robust("huber", 1.5).unwrap(), &Options::default());
        assert!(fit.before > 1.5 * fit.after && fit.iterations > 0, "{} {}", fit.before, fit.after);
        assert!(Rule::robust("accept", 1.).is_err() && Rule::robust("nothing", 1.).is_err());
    }

    #[test]
    fn limits_hold_and_edges_and_lost_rows_are_told() {
        let p = law("dial a = 1\ndial b = 1\nfunc f(x float) float { return a + b*x }");
        let x = line(20);
        let y: Vec<f64> = x.iter().map(|x| 1. + 3. * x).collect();
        let sample = [Sample { name: "s", inputs: vec![&x], targets: vec![&y], noise: vec![1.], weight: None }];
        let unknowns = [Unknown::new("a", 0, 0.5, [-10., 10.]), Unknown::new("b", 1, 0.5, [-10., 10.])];
        // a + b may not pass 2, though the rows ask for 4.
        let limit = compile(&Source::plain("dial a = 1\ndial b = 1\nfunc f() float { return 2 - a - b }").unwrap(), "f").unwrap();
        let limits = [Limit { name: "most", program: &limit, zero: false }];
        let fit = run(&p, &unknowns, &sample, &limits, &Rule::standard(), &Options::default());
        assert!(fit.beyond < 1e-6 && (fit.values[0][0] + fit.values[0][1] - 2.).abs() < 1e-5, "{fit:?}");
        // The best of all lines through that wall: least squares by hand.
        let (sx, sxx) = (x.iter().map(|x| 1. - x).sum::<f64>(), x.iter().map(|x| (1. - x).powi(2)).sum::<f64>());
        let a = x.iter().zip(&y).map(|(x, y)| (1. - x) * (y - 2. * x)).sum::<f64>() / sxx;
        assert!((fit.values[0][0] - a).abs() < 1e-4 && sx > 0., "{fit:?} {a}");
        let tight = [Unknown::new("a", 0, 0.5, [-10., 10.]), Unknown::new("b", 1, 0.5, [-2., 2.])];
        assert_eq!(run(&p, &tight, &sample, &[], &Rule::standard(), &Options::default()).holds[0][1], Hold::Edge);
        // Rows where the program is silent are counted out, and stay out.
        let q = law("dial a = 1\nfunc f(x float) float { return a*sqrt(x - 0.2) }");
        let y: Vec<f64> = x.iter().map(|x| if *x > 0.2 { 2. * (x - 0.2).sqrt() } else { 7. }).collect();
        let sample = [Sample { name: "s", inputs: vec![&x], targets: vec![&y], noise: vec![1.], weight: None }];
        let fit = run(&q, &unknowns[..1], &sample, &[], &Rule::standard(), &Options::default());
        assert!((fit.values[0][0] - 2.).abs() < 1e-5 && fit.silent == 4, "{fit:?}");
    }

    #[test]
    fn several_beginnings_find_the_deeper_hollow_and_name_an_equal_one() {
        let p = law("dial w = 1\nfunc f(x float) float { return sin(w*x) }");
        let x: Vec<f64> = (0..60).map(|i| i as f64 * 0.1).collect();
        let y: Vec<f64> = x.iter().map(|x| (4. * x).sin()).collect();
        let sample = [Sample { name: "wave", inputs: vec![&x], targets: vec![&y], noise: vec![0.1], weight: None }];
        let unknowns = [Unknown::new("w", 0, 0.7, [0.1, 9.])];
        let one = run(&p, &unknowns, &sample, &[], &Rule::standard(), &Options::default());
        let many = run(&p, &unknowns, &sample, &[], &Rule::standard(), &Options { starts: 24, ..Options::default() });
        assert!(one.after > 1. && many.after < 1e-4 && (many.values[0][0] - 4.).abs() < 1e-5, "{} {}", one.after, many.after);
        // Even in w: minus four says the same.
        let q = law("dial w = 1\nfunc f(x float) float { return cos(w*x) }");
        let y: Vec<f64> = x.iter().map(|x| (4. * x).cos()).collect();
        let sample = [Sample { name: "wave", inputs: vec![&x], targets: vec![&y], noise: vec![0.1], weight: None }];
        let both = [Unknown::new("w", 0, 3.8, [-9., 9.])];
        let fit = run(&q, &both, &sample, &[], &Rule::standard(), &Options { starts: 40, ..Options::default() });
        assert!(fit.rivals.iter().any(|(_, v)| (v[0][0] + fit.values[0][0]).abs() < 1e-4) && !fit.decided(), "{fit:?}");
    }

}
