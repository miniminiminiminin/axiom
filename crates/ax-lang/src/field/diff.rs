//! Differentiate a pure AX function into the same scalar register program used by the CPU and shader writers.
//! Only requested variables participate. Results are [values, derivatives, one validity bit per value].
//! Derivatives at a kink are deterministic representatives and must be consumed with their masks.
//! Request-based differentiation follows the idea in Jakob et al., SIGGRAPH 2022 (Dr.Jit).
//!
//! A derivative is a program again, so it can be differentiated once more (`hessian`), asked for fewer
//! outputs (`pick`), kept with its dials live (`compact`) and laid out for a card with few registers (`order`).

use crate::field::{grain::spelled, graph, kernel, pipeline, source::Source, tape, Binary as B, Compiler, Op, Program, Unary as U};
use std::cell::RefCell;
use std::collections::HashMap;

#[path = "descend.rs"]
pub mod descend;
#[path = "double.rs"]
pub mod double;
#[path = "fit.rs"]
pub mod fit;
#[path = "linear.rs"]
pub mod linear;
#[path = "order.rs"]
pub mod order;

type Res<T> = Result<T, String>;

/// Indices are flat component numbers in this program only, before constant folding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Var {
    Input(usize),
    Dial(u16),
}

/// The registers an instruction reads. Every walk over a program in this family of files asks here, so an
/// instruction the language gains is refused by name until its derivative is told in `transform`.
#[allow(unreachable_patterns)]
pub fn reads(op: &Op) -> Res<([usize; 4], usize)> {
    Ok(match *op {
        Op::Const(_) | Op::Input(_) | Op::Dial(..) => ([0; 4], 0),
        Op::Unary(_, a) => ([a, 0, 0, 0], 1),
        Op::Binary(_, a, b) => ([a, b, 0, 0], 2),
        Op::Select(c, a, b) => ([c, a, b, 0], 3),
        Op::Dice(k, of) if k < 3 => (of, 4),
        Op::Noise([a, b, c]) | Op::Cells(0..3, [a, b, c]) => ([a, b, c, 0], 3),
        _ => return Err(format!("unsupported AX operation {op:?}")),
    })
}

/// The same instruction reading other registers.
#[allow(unreachable_patterns)]
pub fn moved(op: Op, mut to: impl FnMut(usize) -> usize) -> Res<Op> {
    Ok(match op {
        Op::Const(_) | Op::Input(_) | Op::Dial(..) => op,
        Op::Unary(f, a) => Op::Unary(f, to(a)),
        Op::Binary(f, a, b) => Op::Binary(f, to(a), to(b)),
        Op::Select(c, a, b) => Op::Select(to(c), to(a), to(b)),
        Op::Dice(k, of) if k < 3 => Op::Dice(k, of.map(to)),
        Op::Noise(of) => Op::Noise(of.map(to)),
        Op::Cells(k, of) if k < 3 => Op::Cells(k, of.map(to)),
        _ => return Err(format!("unsupported AX operation {op:?}")),
    })
}

/// How many numbers a program takes.
pub fn width(p: &Program) -> usize {
    p.inputs.iter().map(|(_, n)| n).sum()
}

/// Compile one entry without losing the identities of dials beyond the live GPU uniform bank.
/// Each extra pass renumbers a bank in Source's generated dial wrappers. Only the newly tagged
/// constants are read back. Never infer a dial from its value or patch user-authored expressions.
pub fn compile(source: &Source, entry: &str) -> Res<Program> {
    const BANK: usize = 64;
    let count = source.dials.iter().map(|d| d.value.len()).sum::<usize>();
    if count > u16::MAX as usize + 1 {
        return Err("too many dial components".into());
    }
    let mut compiler = Compiler::default();
    let (text, steps) = pipeline::split(&source.text)?;
    let module = kernel::Module::parse(&text)?;
    pipeline::validate(&steps, &module.kernels)?;
    let plan = graph::Plan::parse(&module.source)?;
    compiler.update(&plan.source, entry)?;
    plan.validate(&compiler)?;
    let mut p = compiler.program().ok_or_else(|| format!("no function {entry}"))?.clone();
    for first in (BANK..count).step_by(BANK) {
        let mut text = plan.source.clone();
        for k in first..count.min(first + BANK) {
            let tag = format!("_axdial({k}, ");
            if !text.contains(&tag) {
                return Err(format!("ambiguous or missing generated dial {k}"));
            }
            text = text.replace(&tag, &format!("_axdial({}, ", k - first));
        }
        compiler.update(&text, entry)?;
        let probe = compiler.program().ok_or("missing dial probe")?;
        if probe.outputs != p.outputs || probe.ops.len() != p.ops.len() {
            return Err("dial banking changed the function layout".into());
        }
        for (op, &tag) in p.ops.iter_mut().zip(&probe.ops) {
            if let (Op::Const(old), Op::Dial(k, x)) = (*op, tag) {
                if old.to_bits() != x.to_bits() || k as usize >= BANK {
                    return Err("dial banking changed a value".into());
                }
                *op = Op::Dial((first + k as usize) as u16, old);
            }
        }
    }
    Ok(p)
}

/// `tape::trim`, but a dial stays a dial. The public compactor bakes their values in.
pub fn compact(p: &Program) -> Res<Program> {
    let width = width(p);
    let mut all = p.clone();
    let mut defaults = HashMap::new();
    for op in &mut all.ops {
        if let Op::Dial(slot, value) = *op {
            if defaults.insert(slot, value).is_some_and(|v: f32| v.to_bits() != value.to_bits()) {
                return Err(format!("inconsistent values for dial {slot}"));
            }
            *op = Op::Input(width + slot as usize);
        }
    }
    let mut program = tape::trim(&all);
    for op in &mut program.ops {
        if let Op::Input(k) = *op {
            if k >= width {
                let slot = (k - width) as u16;
                *op = Op::Dial(slot, defaults[&slot]);
            }
        }
    }
    Ok(program)
}

/// Some of the outputs, by their place among them, and only the instructions these need.
pub fn pick(p: &Program, outputs: &[usize]) -> Res<Program> {
    let mut q = p.clone();
    q.outputs = outputs
        .iter()
        .map(|&k| p.outputs.get(k).copied().ok_or_else(|| format!("no output {k} among {}", p.outputs.len())))
        .collect::<Res<_>>()?;
    compact(&q)
}

/// The same program with its dials turned. Those `value` does not know keep their place.
pub fn turned(p: &Program, value: impl Fn(u16) -> Option<f32>) -> Program {
    let mut q = p.clone();
    for op in &mut q.ops {
        if let Op::Dial(k, v) = op {
            *v = value(*k).unwrap_or(*v);
        }
    }
    q
}

/// A program as one `.ax` function that says the same, instruction by instruction. `dials`: those of the module it will stand in.
pub fn text(p: &Program, name: &str, dials: &[crate::field::source::Dial]) -> Res<String> {
    let result = match p.outputs.len() {
        1 => "float".to_string(),
        n @ 2..=4 => format!("vec{n}"),
        n => return Err(format!("{name}: a function gives one to four numbers, not {n}")),
    };
    let mut out = String::new();
    let p = spelled(p);
    super::derive::emit(&mut out, &p, dials, name, &result, &p.outputs)?;
    Ok(out)
}

/// Reverse gradient of one output component. No derivative work is generated for other outputs.
pub fn grad(p: &Program, output: usize, wrt: &[Var]) -> Res<Program> {
    let p = &spelled(p);
    let r = *p.outputs.get(output).ok_or("no such output")?;
    transform(p, &[r], wrt, Request::Reverse(Seed::Given(&[1.])), Pass::Only, &[])
}

/// Columns follow the order of wrt. Within each column, rows follow the AX result. Whether rows or
/// columns are walked is chosen by which are fewer. The layout and the masks are the same either way.
pub fn jacobian(p: &Program, wrt: &[Var]) -> Res<Program> {
    let p = &spelled(p);
    transform(p, &p.outputs, wrt, if p.outputs.len() < wrt.len() { Request::Rows } else { Request::Columns }, Pass::Only, &[])
}

/// The Jacobian by one mode only, for who compares their cost.
pub fn jacobian_by(p: &Program, wrt: &[Var], forward: bool) -> Res<Program> {
    let p = &spelled(p);
    transform(p, &p.outputs, wrt, if forward { Request::Columns } else { Request::Rows }, Pass::Only, &[])
}

pub fn jvp(p: &Program, wrt: &[Var], direction: &[f32]) -> Res<Program> {
    let p = &spelled(p);
    transform(p, &p.outputs, wrt, Request::Forward(Seed::Given(direction)), Pass::Only, &[])
}

pub fn vjp(p: &Program, wrt: &[Var], weights: &[f32]) -> Res<Program> {
    let p = &spelled(p);
    transform(p, &p.outputs, wrt, Request::Reverse(Seed::Given(weights)), Pass::Only, &[])
}

/// `jvp` whose direction is told while it runs: one more input for each of `wrt`, after the program's own.
pub fn jvp_live(p: &Program, wrt: &[Var]) -> Res<Program> {
    let p = &spelled(p);
    transform(p, &p.outputs, wrt, Request::Forward(Seed::Live), Pass::Only, &[])
}

/// `vjp` whose weights are told while it runs: one more input for each output, after the program's own.
pub fn vjp_live(p: &Program, wrt: &[Var]) -> Res<Program> {
    let p = &spelled(p);
    transform(p, &p.outputs, wrt, Request::Reverse(Seed::Live), Pass::Only, &[])
}

/// [value, gradient, second derivatives column by column, one validity bit] of one output.
///
/// The first gradient is differentiated again, forward over reverse. Its guards against unchosen infinities
/// are written so that a factor which merely happens to be zero does not count as a kink of the second.
pub fn hessian(p: &Program, output: usize, wrt: &[Var]) -> Res<Program> {
    let n = wrt.len();
    let g = first(p, output, wrt)?;
    let mut h = transform(&g, &g.outputs[1..=n], wrt, Request::Columns, Pass::Second, &[g.outputs[0], g.outputs[n + 1]])?;
    let o = h.outputs.clone();
    let (slopes, rest) = o.split_at(n);
    let (bends, rest) = rest.split_at(n * n);
    let (masks, kept) = rest.split_at(n);
    let ok = every(&mut h, &[masks, &kept[1..]].concat());
    h.outputs = [&kept[..1], slopes, bends, &[ok]].concat();
    compact(&h)
}

/// [gradient, H v, a validity bit for each row] with the direction v told while it runs, for problems whose
/// second derivatives do not fit in memory.
pub fn hessian_along(p: &Program, output: usize, wrt: &[Var]) -> Res<Program> {
    let n = wrt.len();
    let g = first(p, output, wrt)?;
    let mut h = transform(&g, &g.outputs[1..=n], wrt, Request::Forward(Seed::Live), Pass::Second, &[g.outputs[n + 1]])?;
    // A kink of the function itself may leave its slope smooth; its bit goes along.
    let kept = h.outputs.pop().ok_or("no validity bit")?;
    for k in 2 * n..3 * n {
        let own = h.outputs[k];
        h.outputs[k] = every(&mut h, &[own, kept]);
    }
    compact(&h)
}
/// `grad`, to be differentiated again.
fn first(p: &Program, output: usize, wrt: &[Var]) -> Res<Program> {
    let p = &spelled(p);
    let r = *p.outputs.get(output).ok_or("no such output")?;
    transform(p, &[r], wrt, Request::Reverse(Seed::Given(&[1.])), Pass::First, &[])
}

/// [value, sum of the unmixed second derivatives, one validity bit]: what diffusion, membranes and the mean
/// curvature of a distance ask for.
pub fn laplacian(p: &Program, output: usize, wrt: &[Var]) -> Res<Program> {
    let n = wrt.len();
    let mut h = hessian(p, output, wrt)?;
    let o = h.outputs.clone();
    let all = sum(&mut h, &(0..n).map(|k| o[1 + n + k * n + k]).collect::<Vec<_>>());
    h.outputs = vec![o[0], all, o[1 + n + n * n]];
    compact(&h)
}

/// [sum of d output_k / d wrt_k, one validity bit] of a flow with as many outputs as variables.
pub fn divergence(p: &Program, wrt: &[Var]) -> Res<Program> {
    let n = wrt.len();
    if p.outputs.len() != n {
        return Err(format!("a divergence needs as many outputs as variables, got {} and {n}", p.outputs.len()));
    }
    let mut j = jacobian(p, wrt)?;
    let o = j.outputs.clone();
    let all = sum(&mut j, &(0..n).map(|k| o[n + k * n + k]).collect::<Vec<_>>());
    let ok = every(&mut j, &o[n + n * n..]);
    j.outputs = vec![all, ok];
    compact(&j)
}

fn joined(p: &mut Program, f: B, of: &[usize], none: f32) -> usize {
    let Some((&first, rest)) = of.split_first() else {
        p.ops.push(Op::Const(none));
        return p.ops.len() - 1;
    };
    rest.iter().fold(first, |a, &b| {
        p.ops.push(Op::Binary(f, a, b));
        p.ops.len() - 1
    })
}
fn sum(p: &mut Program, of: &[usize]) -> usize {
    joined(p, B::Add, of, 0.)
}
/// 1 where all of them are.
fn every(p: &mut Program, of: &[usize]) -> usize {
    joined(p, B::Mul, of, 1.)
}

#[derive(Clone, Copy)]
enum Seed<'a> {
    Given(&'a [f32]),
    Live,
}

#[derive(Clone, Copy)]
enum Request<'a> {
    Columns,
    Rows,
    Forward(Seed<'a>),
    Reverse(Seed<'a>),
}

/// Whether a derivative is the last word, will be differentiated again, or comes of one that was.
#[derive(Clone, Copy, PartialEq)]
enum Pass {
    Only,
    First,
    /// A dial the first derivative no longer reads has the second derivative zero instead of being a mistake.
    Second,
}

struct Rule {
    /// The same local partials are read in either traversal order.
    edges: Vec<(usize, usize)>,
    seed: Option<usize>,
    active: bool,
    varying: bool,
    valid: usize,
}

/// Whether a register is finite for finite inputs of ordinary size. What is not needs a guard before a zero
/// may shut its path off; what is needs none, which keeps polynomials short and their second derivatives valid
/// at zero. An overflow in here still ends in the mask, never in a silent number.
fn tame(ops: &[Op], known: &[bool], op: &Op) -> bool {
    match *op {
        Op::Input(_) => true,
        Op::Const(v) | Op::Dial(_, v) => v.is_finite(),
        Op::Unary(f, a) => known[a] && !matches!(f, U::Sqrt | U::Exp | U::Log),
        Op::Binary(B::Lt | B::Le | B::Gt | B::Ge | B::Eq | B::Ne, ..) => true,
        Op::Binary(B::Div, a, b) => known[a] && matches!(ops[b], Op::Const(v) if v != 0. && v.is_finite()),
        Op::Binary(B::Pow, ..) => false,
        Op::Binary(_, a, b) => known[a] && known[b],
        Op::Select(_, a, b) => known[a] && known[b],
        Op::Dice(..) => true,
        #[allow(unreachable_patterns)]
        _ => false,
    }
}

/// Noise and cells are differentiated by what they are made of, so every way into `transform` spells them first.
/// [values][derivatives][a validity bit for each value][`keep`, registers of `p` handed on].
fn transform(p: &Program, outputs: &[usize], wrt: &[Var], request: Request<'_>, pass: Pass, keep: &[usize]) -> Res<Program> {
    if outputs.is_empty() || wrt.is_empty() {
        return Err("need an output and at least one independent variable".into());
    }
    match request {
        Request::Forward(Seed::Given(v)) if v.len() != wrt.len() => return Err("direction width mismatch".into()),
        Request::Reverse(Seed::Given(v)) if v.len() != outputs.len() => return Err("cotangent width mismatch".into()),
        Request::Forward(Seed::Given(v)) | Request::Reverse(Seed::Given(v)) if !v.iter().all(|x| x.is_finite()) => {
            return Err("non-finite derivative seed".into())
        }
        _ => {}
    }
    let width = width(p);
    let seeds: HashMap<_, _> = wrt.iter().enumerate().map(|(k, &v)| (v, k)).collect();
    if seeds.len() != wrt.len() {
        return Err("duplicate independent variable".into());
    }
    for &v in wrt {
        match v {
            Var::Input(k) if k >= width => return Err(format!("no input component {k}")),
            Var::Dial(k) if pass != Pass::Second && !p.ops.iter().any(|op| matches!(*op, Op::Dial(n, _) if n == k)) => {
                return Err(format!("dial component {k} absent or folded; compile before trimming"))
            }
            _ => {}
        }
    }

    // Traverse from the requested roots before creating partials. Reject malformed or
    // unsupported registers even in a dead branch, since the CPU also checks register order.
    let mut needed = vec![false; p.ops.len()];
    for &r in outputs {
        *needed.get_mut(r).ok_or("invalid output register")? = true;
    }
    if keep.iter().any(|&r| r >= p.ops.len()) {
        return Err("invalid kept register".into());
    }
    for (i, op) in p.ops.iter().enumerate().rev() {
        let (from, n) = reads(op).map_err(|e| format!("{e} at register {i}"))?;
        if let Some(r) = from[..n].iter().find(|&&r| r >= i) {
            return Err(format!("invalid register {r} at {i}"));
        }
        if matches!(*op, Op::Input(k) if k >= width) {
            return Err(format!("invalid input at {i}"));
        }
        if needed[i] {
            from[..n].iter().for_each(|&r| needed[r] = true);
        }
    }

    let mut calm: Vec<bool> = Vec::with_capacity(p.ops.len());
    for op in &p.ops {
        let t = tame(&p.ops, &calm, op);
        calm.push(t);
    }
    let ops = RefCell::new((p.ops.clone(), calm));
    let put = |op: Op| {
        let mut v = ops.borrow_mut();
        let t = tame(&v.0, &v.1, &op);
        v.0.push(op);
        v.1.push(t);
        v.0.len() - 1
    };
    let is_tame = |r: usize| ops.borrow().1[r];
    let constant = |x| put(Op::Const(x));
    let (zero, one, minus, max) = (constant(0.), constant(1.), constant(-1.), constant(f32::MAX));
    let u = |f, x| put(Op::Unary(f, x));
    let b = |f, x, y| put(Op::Binary(f, x, y));
    let select = |test, x, y| put(Op::Select(test, x, y));
    let finite = |x| b(B::Le, u(U::Abs, x), max);
    let and = |x, y| b(B::Mul, x, y);
    // Seeds that are told while it runs stand after what the program takes already.
    let extra = match request {
        Request::Forward(Seed::Live) => wrt.len(),
        Request::Reverse(Seed::Live) => outputs.len(),
        _ => 0,
    };
    let given: Vec<usize> = match request {
        Request::Forward(Seed::Given(v)) | Request::Reverse(Seed::Given(v)) => v.iter().map(|&x| constant(x)).collect(),
        _ => (0..extra).map(|k| put(Op::Input(width + k))).collect(),
    };
    let mut rules: Vec<Rule> = Vec::with_capacity(p.ops.len());
    for (i, &op) in p.ops.iter().enumerate() {
        let seed = match op {
            Op::Input(k) => seeds.get(&Var::Input(k)).copied(),
            Op::Dial(k, _) => seeds.get(&Var::Dial(k)).copied(),
            _ => None,
        };
        let mut r = Rule { seed, active: seed.is_some(), varying: seed.is_some(), edges: vec![], valid: one };
        if !needed[i] {
            rules.push(r);
            continue;
        }
        r.valid = finite(i);
        let mut edge = |parent: usize, slope| {
            if rules[parent].varying && slope != zero {
                r.edges.push((parent, slope));
            }
        };
        let mut ok = one;
        match op {
            Op::Unary(f, x) if rules[x].active => {
                r.active = true;
                r.varying = rules[x].varying;
                ok = rules[x].valid;
                let slope = match f {
                    U::Neg => minus,
                    U::Abs => {
                        ok = and(ok, b(B::Ne, x, zero));
                        b(B::Sub, b(B::Gt, x, zero), b(B::Lt, x, zero))
                    }
                    U::Floor | U::Ceil | U::Fract => {
                        ok = and(ok, b(B::Ne, x, u(U::Floor, x)));
                        r.varying &= f == U::Fract;
                        if f == U::Fract {
                            one
                        } else {
                            zero
                        }
                    }
                    U::Sqrt => {
                        let positive = b(B::Gt, x, zero);
                        ok = and(ok, positive);
                        select(positive, b(B::Div, constant(0.5), i), zero)
                    }
                    U::Sin => u(U::Cos, x),
                    U::Cos => u(U::Neg, u(U::Sin, x)),
                    U::Exp => i,
                    U::Log => {
                        ok = and(ok, b(B::Gt, x, zero));
                        b(B::Div, one, x)
                    }
                    U::Atan => b(B::Div, one, b(B::Add, one, b(B::Mul, x, x))),
                };
                edge(x, slope);
            }
            Op::Binary(f, x, y) if rules[x].active || rules[y].active => {
                r.active = true;
                r.varying = rules[x].varying || rules[y].varying;
                ok = and(rules[x].valid, rules[y].valid);
                let (dx, dy) = match f {
                    B::Add => (one, one),
                    B::Sub => (one, minus),
                    B::Mul => (y, x),
                    B::Div => {
                        ok = and(ok, b(B::Ne, y, zero));
                        (b(B::Div, one, y), b(B::Div, u(U::Neg, i), y))
                    }
                    B::Min | B::Max => {
                        let left = b(if f == B::Min { B::Le } else { B::Ge }, x, y);
                        ok = and(b(B::Ne, x, y), select(left, rules[x].valid, rules[y].valid));
                        ok = and(ok, and(finite(x), finite(y)));
                        (left, b(B::Sub, one, left))
                    }
                    B::Pow => {
                        let positive = b(B::Gt, x, zero);
                        let domain = if rules[y].varying {
                            positive
                        } else {
                            let integral = b(B::Eq, y, u(U::Floor, y));
                            let base = select(b(B::Eq, x, zero), b(B::Ge, y, one), one);
                            select(positive, one, and(integral, base))
                        };
                        ok = and(ok, domain);
                        (b(B::Mul, y, b(B::Pow, x, b(B::Sub, y, one))), b(B::Mul, i, u(U::Log, x)))
                    }
                    B::Atan2 => {
                        let d = b(B::Add, b(B::Mul, x, x), b(B::Mul, y, y));
                        let cut = and(b(B::Eq, x, zero), b(B::Le, y, zero));
                        ok = and(ok, and(b(B::Gt, d, zero), b(B::Eq, cut, zero)));
                        (b(B::Div, y, d), b(B::Div, u(U::Neg, x), d))
                    }
                    B::Hash => {
                        if r.varying {
                            return Err(format!("continuous hash input at register {i}; fix the cell and seed"));
                        }
                        (zero, zero)
                    }
                    B::Lt | B::Le | B::Gt | B::Ge | B::Eq | B::Ne => {
                        ok = and(ok, b(B::Ne, x, y));
                        r.varying = false;
                        (zero, zero)
                    }
                };
                edge(x, dx);
                edge(y, dy);
            }
            Op::Dice(_, of) => {
                // A fixed cell draws a constant. Keep the validity of each floor at its boundary.
                if of.iter().any(|&x| rules[x].varying) {
                    return Err(format!("continuous dice input at register {i}; fix the cell and seed"));
                }
                r.active = of.iter().any(|&x| rules[x].active);
                ok = of.iter().fold(one, |mask, &x| and(mask, rules[x].valid));
            }
            Op::Select(c, x, y) => {
                r.active = rules[c].active || rules[x].active || rules[y].active;
                r.varying = rules[x].varying || rules[y].varying;
                ok = and(rules[c].valid, select(c, rules[x].valid, rules[y].valid));
                edge(x, select(c, one, zero));
                edge(y, select(c, zero, one));
            }
            _ => {}
        }
        r.valid = and(r.valid, ok);
        rules.push(r);
    }

    // Zero cotangents shut off the path *before* its local factor can poison the sum.
    // This is equally important in forward mode for an unchosen NaN divided by zero.
    // A factor that cannot be infinite needs no guard on the other side of the product.
    let guarded = |x: usize, y: usize, z: usize| {
        let shut = select(b(B::Eq, y, zero), zero, z);
        if pass == Pass::First {
            select(and(b(B::Ge, x, constant(f32::MIN)), b(B::Le, x, max)), z, shut)
        } else {
            shut
        }
    };
    let times = |x: usize, y: usize| {
        if x == zero || y == zero {
            return zero;
        }
        if x == one {
            return y;
        }
        if y == one {
            return x;
        }
        let mut z = b(B::Mul, x, y);
        if !is_tame(x) {
            z = guarded(x, y, z);
        }
        if !is_tame(y) {
            z = guarded(y, x, z);
        }
        z
    };
    let plus = |x: usize, y: usize| {
        if x == zero {
            y
        } else if y == zero {
            x
        } else {
            b(B::Add, x, y)
        }
    };
    // What each of `wrt` gets when these registers are weighted so.
    let pull = |from: &[(usize, usize)]| -> Vec<usize> {
        let mut adj = vec![zero; rules.len()];
        for &(out, weight) in from {
            adj[out] = plus(adj[out], weight);
        }
        let mut sums = vec![zero; wrt.len()];
        for (i, rule) in rules.iter().enumerate().rev() {
            if adj[i] == zero {
                continue;
            }
            if let Some(k) = rule.seed {
                sums[k] = plus(sums[k], adj[i]);
            }
            for &(j, factor) in &rule.edges {
                adj[j] = plus(adj[j], times(adj[i], factor));
            }
        }
        sums
    };
    let mut result = outputs.to_vec();
    let mut valid: Vec<_> = outputs.iter().map(|&k| rules[k].valid).collect();
    match request {
        Request::Reverse(_) => {
            let sums = pull(&outputs.iter().copied().zip(given).collect::<Vec<_>>());
            let all_finite = sums.iter().fold(one, |a, &v| and(a, finite(v)));
            for mask in &mut valid {
                *mask = and(*mask, all_finite);
            }
            result.extend(sums);
        }
        Request::Rows => {
            let rows: Vec<Vec<usize>> = outputs.iter().map(|&out| pull(&[(out, one)])).collect();
            for (mask, row) in valid.iter_mut().zip(&rows) {
                *mask = row.iter().fold(*mask, |a, &v| and(a, finite(v)));
            }
            for k in 0..wrt.len() {
                result.extend(rows.iter().map(|row| row[k]));
            }
        }
        Request::Columns | Request::Forward(_) => {
            let cols = if matches!(request, Request::Columns) { wrt.len() } else { 1 };
            let mut tangent = vec![zero; rules.len()];
            for col in 0..cols {
                for (i, rule) in rules.iter().enumerate() {
                    tangent[i] = if let Some(k) = rule.seed {
                        match request {
                            Request::Forward(_) => given[k],
                            _ if k == col => one,
                            _ => zero,
                        }
                    } else {
                        rule.edges.iter().fold(zero, |sum, &(r, slope)| plus(sum, times(tangent[r], slope)))
                    };
                }
                for (&out, mask) in outputs.iter().zip(&mut valid) {
                    result.push(tangent[out]);
                    *mask = and(*mask, finite(tangent[out]));
                }
            }
        }
    }
    result.extend(valid);
    result.extend(keep);
    let mut inputs = p.inputs.clone();
    let word = if matches!(request, Request::Forward(_)) { "_along" } else { "_weight" };
    for first in (0..extra).step_by(4) {
        inputs.push((format!("{word}{}", first / 4), (extra - first).min(4)));
    }
    compact(&Program { inputs, ops: ops.into_inner().0, outputs: result })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::{cpu::Machine, shader};
    use Var::{Dial, Input};

    fn field(text: &str) -> Program {
        compile(&Source::plain(text).unwrap(), "f").unwrap()
    }
    fn at(p: &Program, point: &[f32]) -> Vec<f32> {
        Machine::<1>::default().eval(p, point).unwrap().to_vec()
    }

    #[test]
    fn sphere_plane_and_mixed_gradients_match_central_differences() {
        let xyz = [Input(0), Input(1), Input(2)];
        for (expr, expected) in
            [("length(p) - 2", [0.6, 0.8, 0.]), ("p.x + 2*p.y - p.z", [1., 2., -1.]), ("p.x*p.y + sin(p.z)", [4., 3., 1.])]
        {
            let p = field(&format!("func f(p vec3) float {{ return {expr} }}"));
            let g = grad(&p, 0, &xyz).unwrap();
            let point = [3., 4., 0.];
            let y = at(&g, &point);
            assert_eq!(y[0].to_bits(), at(&p, &point)[0].to_bits());
            assert_eq!(y[4], 1.);
            for k in 0..3 {
                assert!((y[k + 1] - expected[k]).abs() < 1e-6);
                for h in [0.1, 0.01, 0.001] {
                    let mut a = point;
                    let mut b = point;
                    a[k] += h;
                    b[k] -= h;
                    let fd = (at(&p, &a)[0] - at(&p, &b)[0]) / (2. * h);
                    assert!((fd - y[k + 1]).abs() < 0.002);
                }
            }
            // The existing emitters accept up to four scalar outputs per vector.
            let mut xyz_and_mask = g.clone();
            xyz_and_mask.outputs.remove(0);
            assert!(shader::hlsl(&xyz_and_mask).contains("float4 ax_field"));
            assert!(shader::glsl(&xyz_and_mask).contains("vec4 ax_field"));
        }
        let p = field("func f(p vec3) float {return length(p)}");
        assert_eq!(at(&grad(&p, 0, &xyz).unwrap(), &[0.; 3])[4], 0.);
    }

    #[test]
    fn inactive_nan_ties_and_cells() {
        for (expr, x, slope, mask) in [
            ("min(x,2*x)", 0., 1., 0.),
            ("max(2*x,x)", 0., 2., 0.),
            ("abs(x)", 0., 0., 0.),
            ("fract(x)", -1., 1., 0.),
            ("fract(x)", -1.4, 1., 1.),
            ("ceil(x)", 2., 0., 0.),
            ("floor(x)", -1.2, 0., 1.),
            ("hash(floor(x))", 1.25, 0., 1.),
            ("pow(x,3)", -2., 12., 1.),
            ("select(x>0,x*x,sqrt(-x))", 2., 4., 1.),
            ("select(x>0,x*x,-x)", 0., -1., 0.),
        ] {
            let p = field(&format!("func f(x float) float {{ return {expr} }}"));
            for g in [grad(&p, 0, &[Input(0)]).unwrap(), jvp(&p, &[Input(0)], &[1.]).unwrap()] {
                assert_eq!(&at(&g, &[x])[1..], &[slope, mask], "{expr}");
            }
        }
        let h = field("func f(x float) vec2 { return vec2(x*x, hash(x)) }");
        assert!(grad(&h, 1, &[Input(0)]).is_err());
        assert_eq!(at(&grad(&h, 0, &[Input(0)]).unwrap(), &[3.]), [9., 6., 1.]);
    }

    #[test]
    fn dice_keeps_cell_edges_owner_and_all_four_registers() {
        let p = field("func f(p vec3, owner float) float { return p.x*dice(floor(p),floor(owner)).y }");
        let vars = [Input(0), Input(3)];
        let g = grad(&p, 0, &vars).unwrap();
        let ordered = order::ordered(&g).unwrap();
        let emitted = field(&text(&ordered, "f", &[]).unwrap());
        let point = [-1.75, 3.25, 4.5, 7.125];
        let draw = crate::field::cpu::dice([-2., 3., 4.], 7.)[1];
        let expected = [point[0] * draw, draw, 0., 1.];
        for program in [&g, &ordered, &emitted] {
            assert_eq!(at(program, &point), expected);
            assert_eq!(at(program, &[-2., 3.25, 4.5, 7.125])[3], 0.);
            assert_eq!(at(program, &[-1.75, 3.25, 4.5, 7.])[3], 0.);
        }
        assert_eq!(at(&jvp(&p, &vars, &[1., 1.]).unwrap(), &point), [expected[0], draw, 1.]);
        let raw = field("func f(p vec3, owner float) float { return dice(p, owner).x }");
        for i in 0..4 {
            assert!(grad(&raw, 0, &[Input(i)]).unwrap_err().contains("continuous dice"));
        }
        // The reference evaluates an incomplete block after the first full block.
        let x = (0..69).map(|i| i as f64 - 35.).collect::<Vec<_>>();
        let mut columns = double::Columns::default();
        let got = columns.run(&raw, &[], &[&x, &[3.], &[4.], &[7.]], x.len()).unwrap();
        for (&x, &v) in x.iter().zip(&got[0]) {
            assert_eq!(v, crate::field::cpu::dice([x as f32, 3., 4.], 7.)[0] as f64);
        }
    }

    #[test]
    fn duality_repeated_inputs_and_column_order() {
        let p = field("func f(x float, y float) vec2 { return vec2(x*x+y, x*y) }");
        let vars = [Input(0), Input(1)];
        let x = [2., 3.];
        let v = [4., -2.];
        let w = [-3., 5.];
        let a = at(&jvp(&p, &vars, &v).unwrap(), &x);
        let b = at(&vjp(&p, &vars, &w).unwrap(), &x);
        assert_eq!(a[2] * w[0] + a[3] * w[1], b[2] * v[0] + b[3] * v[1]);
        assert_eq!(at(&jacobian(&p, &vars).unwrap(), &x), [7., 6., 4., 3., 1., 2., 1., 1.]);
        assert!(jvp(&p, &vars, &[1.]).is_err());
        assert!(vjp(&p, &vars, &[1.]).is_err());
        assert!(grad(&p, 0, &[Input(0), Input(0)]).is_err());
        let q = field("func f(a float, b float) float { return a*b }");
        assert_eq!(at(&grad(&q, 0, &[Input(0)]).unwrap(), &[3., 3.]), [9., 3., 1.]);
    }

    #[test]
    fn dial_65_survives_lowering_and_dead_code_elimination_without_aliases() {
        let mut text = (0..65).map(|k| format!("dial r{k} = 3\n")).collect::<String>();
        text += "func f(x float) float { return r0 + r64*r64*x }\n";
        let a = field(&text);
        let b = field(&text.replace("r64 = 3", "r64 = 7"));
        for (p, expected) in [(&a, 12.), (&b, 28.)] {
            let z = at(&grad(p, 0, &[Dial(0), Dial(64)]).unwrap(), &[2.]);
            assert_eq!(&z[1..], &[1., expected, 1.]);
            assert!(grad(&tape::trim(p), 0, &[Dial(64)]).is_err());
        }
    }

    #[test]
    fn recover_radii_from_four_surface_observations_and_never_publish_a_failed_step() {
        use fit::{estimate, Observation, Options};
        let p = field(
            "module limb\ndial ra = 15 in 1..50\ndial rb = 15 in 1..50\n\
            func f(p vec3) float {\n t := p.y/100\n return length(p.xz) - ((1-t)*ra + t*rb)\n}\n",
        );
        let original = p.clone();
        let dials = [0, 1].map(|slot| fit::Dial { slot, range: [1., 50.] });
        let points = [[21., 10., 0.], [19., 30., 0.], [16.5, 55., 0.], [13.5, 85., 0.]];
        let obs = points.each_ref().map(|point| Observation { point, target: 0. });
        let g = grad(&p, 0, &[Dial(0), Dial(1)]).unwrap();
        for pt in points {
            let row = at(&g, &pt);
            let t = pt[1] / 100.;
            assert_eq!(&row[1..], &[t - 1., -t, 1.]);
        }
        let preview = estimate(&p, &dials, &obs, Options::default(), || false).unwrap();
        assert!((preview.before - (56.5f64 / 4.).sqrt()).abs() < 1e-6);
        assert!(preview.after < 1e-5);
        assert!((preview.values[0] - 22.).abs() < 0.001 && (preview.values[1] - 12.).abs() < 0.001);
        assert_eq!(preview.observations, 4);
        let singular = estimate(&p, &dials, &[obs[0]; 4], Options { damping: 1., ..Options::default() }, || false).unwrap_err();
        assert!(singular.contains("singular"));
        let mut bounded = dials;
        bounded[0].range[1] = 16.;
        assert!(estimate(&p, &bounded, &obs, Options::default(), || false).is_err());
        let mut calls = 0;
        assert!(estimate(&p, &dials, &obs, Options::default(), || {
            calls += 1;
            calls > 5
        })
        .unwrap_err()
        .contains("cancelled"));
        assert_eq!(p, original);
    }

    #[test]
    fn second_derivatives_agree_with_the_formula_and_stay_valid_at_zero() {
        let p = field("func f(p vec2) float { return p.x*p.x*p.x + p.x*p.x*p.y + sin(p.y) }");
        let vars = [Input(0), Input(1)];
        let h = hessian(&p, 0, &vars).unwrap();
        for [x, y] in [[2f32, 0.5], [0., 0.], [-1., 3.]] {
            let v = at(&h, &[x, y]);
            let expected = [
                x * x * x + x * x * y + y.sin(),
                3. * x * x + 2. * x * y,
                x * x + y.cos(),
                6. * x + 2. * y,
                2. * x,
                2. * x,
                -y.sin(),
                1.,
            ];
            for (a, b) in v.iter().zip(expected) {
                assert!((a - b).abs() < 1e-5, "{v:?} {expected:?}");
            }
        }
        // A quotient keeps its guard: at the pole nothing is called valid.
        let q = field("func f(x float) float { return 1/x }");
        let h = hessian(&q, 0, &[Input(0)]).unwrap();
        let v = at(&h, &[2.]);
        assert!((v[2] - 0.25).abs() < 1e-6 && v[3] == 1.);
        assert_eq!(at(&h, &[0.])[3], 0.);
    }

    #[test]
    fn a_ball_has_the_curvature_of_a_ball_and_a_linear_flow_its_trace() {
        let p = field("func f(p vec3) float { return length(p) - 2 }");
        let l = laplacian(&p, 0, &[Input(0), Input(1), Input(2)]).unwrap();
        // The Laplacian of a distance is 2 / r on a ball.
        let v = at(&l, &[0.6, 1.2, 1.2]);
        assert!((v[1] - 2. / 1.8).abs() < 1e-5 && v[2] == 1., "{v:?}");
        // Also where a coordinate is exactly zero, as on every grid.
        let v = at(&l, &[0., 4., 0.]);
        assert!((v[1] - 0.5).abs() < 1e-6 && v[2] == 1., "{v:?}");
        let flow = field("func f(p vec2) vec2 { return vec2(3*p.x + p.y, p.x*p.y) }");
        assert_eq!(at(&divergence(&flow, &[Input(0), Input(1)]).unwrap(), &[2., 5.]), [5., 1.]);
        assert!(divergence(&p, &[Input(0)]).is_ok());
        assert!(divergence(&p, &[Input(0), Input(1)]).is_err());
    }

    #[test]
    fn rows_and_columns_say_the_same_and_live_seeds_equal_given_ones() {
        let p = field("func f(p vec4) vec2 { return vec2(p.x*p.y/p.z + exp(p.w), length(p.xyz)) }");
        let vars = [Input(0), Input(1), Input(2), Input(3)];
        let point = [1.5, -2., 0.5, 0.25];
        let (a, b) = (at(&jacobian_by(&p, &vars, true).unwrap(), &point), at(&jacobian_by(&p, &vars, false).unwrap(), &point));
        assert_eq!(a.len(), 2 + 8 + 2);
        assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-5), "{a:?} {b:?}");
        let (v, w) = ([1., 2., -1., 0.5], [2., -3.]);
        let live = jvp_live(&p, &vars).unwrap();
        assert_eq!(live.inputs.last().unwrap(), &("_along0".to_string(), 4));
        assert_eq!(at(&live, &[&point[..], &v].concat()), at(&jvp(&p, &vars, &v).unwrap(), &point));
        let live = vjp_live(&p, &vars).unwrap();
        assert_eq!(at(&live, &[&point[..], &w].concat()), at(&vjp(&p, &vars, &w).unwrap(), &point));
        // A step of the function that leaves its slope as it was is a kink all the same.
        let q = field("func f(x float) float { return fract(x) + x*x }");
        let along = hessian_along(&q, 0, &[Input(0)]).unwrap();
        assert_eq!(at(&along, &[1.25, 1.]), [3.5, 2., 1.]);
        assert_eq!(at(&along, &[1., 1.])[2], 0.);
        let turn = hessian_along(&p, 0, &vars).unwrap();
        let h = at(&hessian(&p, 0, &vars).unwrap(), &point);
        let hv = at(&turn, &[&point[..], &v].concat());
        for row in 0..4 {
            let want: f32 = (0..4).map(|c| h[5 + c * 4 + row] * v[c]).sum();
            assert!((hv[4 + row] - want).abs() < 1e-4);
        }
    }

    #[test]
    fn picked_outputs_drop_the_work_of_the_others_and_keep_dials() {
        let p = field("dial k = 3\nfunc f(x float) vec2 { return vec2(k*x, sin(cos(exp(x)))) }");
        let one = pick(&p, &[0]).unwrap();
        assert!(one.ops.iter().any(|op| matches!(op, Op::Dial(0, _))));
        assert!(!one.ops.iter().any(|op| matches!(op, Op::Unary(..))));
        assert_eq!(at(&turned(&one, |k| (k == 0).then_some(5.)), &[2.]), [10.]);
        assert!(pick(&p, &[2]).is_err());
    }
}
