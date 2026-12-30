//! Between this reader and the compiler that writes everything out (`field::lower`), whose programs every host runs: what is said in the newer words goes out as a program, or as
//! plain `.ax` that means the same.
use super::{
    check::{Function, Shape, Ty, Types},
    ease::{ease, Ease},
    ir::{Bin, Body, Item, Kernel, Kind, Op, Un, Val},
};
use crate::field::{Binary, Op as Plain, Program, Unary};
use std::{collections::HashMap, fmt::Write};

type Res<T> = Result<T, String>;

/// What the older compiler has no instruction for.
fn unknown(what: impl std::fmt::Debug) -> String {
    format!("{what:?} cannot be said there")
}

/// A body written out as registers, for everything that takes a `Program`: derivatives, bounds of boxes, fitting. Whole numbers become floats
/// there and are exact to 16,777,216 either way.
pub fn program(f: &Function, types: &Types, dial: &dyn Fn(u16) -> f32) -> Res<Program> {
    let flat = ease(&f.body, &Ease::FLAT).map_err(|e| format!("{}: {e}", f.name))?;
    let mut p = Program { inputs: f.params.iter().map(|(n, t)| (n.clone(), types.lanes(t))).collect(), ..Program::default() };
    let mut at = vec![usize::MAX; flat.nodes.len()];
    let mut put = |op: Plain| {
        p.ops.push(op);
        p.ops.len() - 1
    };
    for item in &flat.code {
        let Item::Do(v) = item else { return Err(format!("{}: a loop or a branch was left standing", f.name)) };
        let r = |v: Val| at[v as usize];
        let two = |f: Binary, a: Val, b: Val| Plain::Binary(f, r(a), r(b));
        let made = match flat.op(*v) {
            Op::F(x) => put(Plain::Const(f32::from_bits(x))),
            Op::I(x) => put(Plain::Const(x as f32)),
            Op::B(x) => put(Plain::Const(x as u8 as f32)),
            Op::Arg(k) if flat.kind(*v) != Kind::I32 => put(Plain::Input(k as usize)),
            Op::Dial(k) => put(Plain::Dial(k, dial(k))),
            Op::Un(f, a) => {
                let a_ = r(a);
                match f {
                    Un::Neg | Un::INeg => put(Plain::Unary(Unary::Neg, a_)),
                    Un::Abs | Un::IAbs => put(Plain::Unary(Unary::Abs, a_)),
                    Un::Floor => put(Plain::Unary(Unary::Floor, a_)),
                    Un::Ceil => put(Plain::Unary(Unary::Ceil, a_)),
                    Un::Fract => put(Plain::Unary(Unary::Fract, a_)),
                    Un::Sqrt => put(Plain::Unary(Unary::Sqrt, a_)),
                    Un::Sin => put(Plain::Unary(Unary::Sin, a_)),
                    Un::Cos => put(Plain::Unary(Unary::Cos, a_)),
                    Un::Exp => put(Plain::Unary(Unary::Exp, a_)),
                    Un::Log => put(Plain::Unary(Unary::Log, a_)),
                    Un::Atan => put(Plain::Unary(Unary::Atan, a_)),
                    Un::Count => a_,
                    Un::ToF if matches!(flat.op(a), Op::Row | Op::I(_) | Op::Un(Un::Count, _)) => a_,
                    // A whole number has one nothing, a float two.
                    Un::ToF => {
                        let zero = put(Plain::Const(0.));
                        put(Plain::Binary(Binary::Add, a_, zero))
                    }
                    Un::Not => {
                        let zero = put(Plain::Const(0.));
                        put(Plain::Binary(Binary::Eq, a_, zero))
                    }
                    Un::ToI => {
                        let zero = put(Plain::Const(0.));
                        let below = put(Plain::Binary(Binary::Lt, a_, zero));
                        let (up, down) = (put(Plain::Unary(Unary::Ceil, a_)), put(Plain::Unary(Unary::Floor, a_)));
                        let k = put(Plain::Select(below, up, down));
                        let is = put(Plain::Binary(Binary::Eq, a_, a_));
                        put(Plain::Select(is, k, zero))
                    }
                }
            }
            Op::Bin(g, a, b) => {
                let op = match g {
                    Bin::Add | Bin::IAdd => two(Binary::Add, a, b),
                    Bin::Sub | Bin::ISub => two(Binary::Sub, a, b),
                    Bin::Mul | Bin::IMul => two(Binary::Mul, a, b),
                    Bin::Div => two(Binary::Div, a, b),
                    Bin::Pow => two(Binary::Pow, a, b),
                    Bin::Min | Bin::IMin | Bin::Both => two(Binary::Min, a, b),
                    Bin::Max | Bin::IMax | Bin::Either => two(Binary::Max, a, b),
                    Bin::Atan2 => two(Binary::Atan2, a, b),
                    Bin::Hash => two(Binary::Hash, a, b),
                    Bin::Lt | Bin::ILt => two(Binary::Lt, a, b),
                    Bin::Le | Bin::ILe => two(Binary::Le, a, b),
                    Bin::Gt => two(Binary::Gt, a, b),
                    Bin::Ge => two(Binary::Ge, a, b),
                    Bin::Eq | Bin::IEq => two(Binary::Eq, a, b),
                    Bin::Ne | Bin::INe | Bin::Differ => two(Binary::Ne, a, b),
                    Bin::IDiv | Bin::IRem => {
                        // By a number that is known and above nothing.
                        let Some(by) = flat.whole(b).filter(|k| (1..=1 << 24).contains(k)) else { return Err(format!("{}: {}", f.name, unknown(g))) };
                        let (a, by) = (r(a), put(Plain::Const(by as f32)));
                        let q = put(Plain::Binary(Binary::Div, a, by));
                        let q = put(Plain::Unary(Unary::Floor, q));
                        if g == Bin::IDiv {
                            at[*v as usize] = q;
                            continue;
                        }
                        let back = put(Plain::Binary(Binary::Mul, q, by));
                        Plain::Binary(Binary::Sub, a, back)
                    }
                };
                put(op)
            }
            Op::Pick(c, a, b) => put(Plain::Select(r(c), r(a), r(b))),
            Op::Dice(k, of) => put(Plain::Dice(k, of.map(r))),
            Op::Noise(of) => put(Plain::Noise(of.map(r))),
            Op::Cells(k, of) => put(Plain::Cells(k, of.map(r))),
            other => return Err(format!("{}: {}", f.name, unknown(other))),
        };
        at[*v as usize] = made;
    }
    p.outputs = flat.outs.iter().map(|v| at[*v as usize]).collect();
    Ok(p)
}
/// How the older words write a type, if they have it.
fn word(types: &Types, t: &Ty) -> Option<String> {
    match t {
        Ty::Plain(s) if s.kind != Kind::I32 => Some(types.told(t)).filter(|w| !w.contains(' ')),
        _ => None,
    }
}

/// What a row of a buffer is called there: a struct by its name, anything else by how many numbers it is.
pub fn lies(types: &Types, t: &Ty) -> String {
    match (t, types.lanes(t)) {
        (Ty::Record(_), _) => types.told(t),
        (_, 1) => "float".into(),
        (_, n) => format!("vec{n}"),
    }
}

struct Teller<'a> {
    of: &'a Body,
    /// How often a value is read, and in which block it was made and read.
    uses: Vec<u32>,
    home: Vec<u32>,
    away: Vec<bool>,
    said: Vec<String>,
    out: String,
    dial: &'a dyn Fn(u16) -> f32,
    /// What an argument, a load and a row are called.
    arg: &'a dyn Fn(u32) -> String,
    load: &'a dyn Fn(u16, u16, &str) -> Res<String>,
    row: &'a str,
    /// Per-scope cached `cells(vec3(...))` locals so reading .x/.y/.z only calls `cells` once.
    cells: Vec<HashMap<[Val; 3], Val>>,
}
impl<'a> Teller<'a> {
    fn new(of: &'a Body, dial: &'a dyn Fn(u16) -> f32, arg: &'a dyn Fn(u32) -> String, load: &'a dyn Fn(u16, u16, &str) -> Res<String>, row: &'a str) -> Teller<'a> {
        let n = of.nodes.len();
        let mut t = Teller { of, uses: vec![0; n], home: vec![0; n], away: vec![false; n], said: vec![String::new(); n], out: String::new(), dial, arg, load, row, cells: vec![HashMap::new()] };
        let mut blocks = 0;
        t.count(&of.code, 0, &mut blocks);
        of.outs.iter().for_each(|v| t.read(*v, 0, 1));
        t
    }
    fn read(&mut self, v: Val, block: u32, times: u32) {
        self.uses[v as usize] += times;
        self.away[v as usize] |= self.home[v as usize] != block;
    }
    fn count(&mut self, code: &[Item], block: u32, blocks: &mut u32) {
        for item in code {
            match item {
                Item::Do(v) => {
                    self.home[*v as usize] = block;
                    let op = self.of.op(*v);
                    let times = if matches!(op, Op::Un(Un::ToI, _)) { 2 } else { 1 };
                    op.reads().for_each(|r| self.read(r, block, times));
                }
                Item::If(x) => {
                    self.read(x.test, block, 1);
                    for (arm, k) in [(&x.yes, 1), (&x.no, 2)] {
                        *blocks += 1;
                        let own = *blocks;
                        self.count(arm, own, blocks);
                        x.outs.iter().for_each(|o| self.read(o[k], own, 1));
                    }
                    x.outs.iter().for_each(|o| self.home[o[0] as usize] = block);
                }
                Item::Loop(l) => {
                    [l.from, l.to].into_iter().for_each(|v| self.read(v, block, 2));
                    l.carries.iter().for_each(|c| self.read(c.first, block, 1));
                    *blocks += 1;
                    let own = *blocks;
                    self.home[l.counter as usize] = own;
                    l.carries.iter().for_each(|c| self.home[c.inside as usize] = own);
                    self.count(&l.head, own, blocks);
                    l.go.iter().for_each(|g| self.read(*g, own, 1));
                    *blocks += 1;
                    let inner = *blocks;
                    self.count(&l.body, inner, blocks);
                    l.carries.iter().for_each(|c| self.read(c.next, inner, 1));
                    l.carries.iter().for_each(|c| self.home[c.after as usize] = block);
                }
            }
        }
    }
    fn number(x: f32) -> Res<String> {
        if !x.is_finite() {
            return Err("a number that is none cannot be written down".into());
        }
        Ok(if x < 0. || x == 0. && x.is_sign_negative() { format!("(-{:?})", -x) } else { format!("{x:?}") })
    }
    fn op(&self, v: Val) -> Res<String> {
        let s = |v: Val| self.said[v as usize].as_str();
        Ok(match self.of.op(v) {
            Op::F(x) => Self::number(f32::from_bits(x))?,
            Op::I(x) => Self::number(x as f32)?,
            Op::B(x) => x.to_string(),
            Op::Arg(k) => (self.arg)(k),
            Op::Row => self.row.into(),
            Op::Dial(k) => format!("_axdial({k}, {})", Self::number((self.dial)(k))?),
            Op::Load { buffer, lane, row } => (self.load)(buffer, lane, s(row))?,
            Op::Un(f, a) => match f {
                Un::Neg | Un::INeg => format!("(-{})", s(a)),
                Un::Abs | Un::IAbs => format!("abs({})", s(a)),
                Un::Floor => format!("floor({})", s(a)),
                Un::Ceil => format!("ceil({})", s(a)),
                Un::Fract => format!("fract({})", s(a)),
                Un::Sqrt => format!("sqrt({})", s(a)),
                Un::Sin => format!("sin({})", s(a)),
                Un::Cos => format!("cos({})", s(a)),
                Un::Exp => format!("exp({})", s(a)),
                Un::Log => format!("log({})", s(a)),
                Un::Atan => format!("atan({})", s(a)),
                Un::Not => format!("(!{})", s(a)),
                // A whole number has one nothing, a float two.
                Un::ToF => match self.of.op(a) {
                    Op::Row | Op::I(_) | Op::Un(Un::Count, _) => s(a).into(),
                    _ => format!("({} + 0.0)", s(a)),
                },
                Un::Count => format!("select({}, 1.0, 0.0)", s(a)),
                Un::ToI => format!("select({0} < 0.0, ceil({0}), select({0} >= 0.0, floor({0}), 0.0))", s(a)),
            },
            Op::Bin(f, a, b) => {
                let (a, b) = (s(a), s(b));
                let infix = |w: &str| format!("({a} {w} {b})");
                match f {
                    Bin::Add | Bin::IAdd => infix("+"),
                    Bin::Sub | Bin::ISub => infix("-"),
                    Bin::Mul | Bin::IMul => infix("*"),
                    Bin::Div => infix("/"),
                    Bin::Pow => format!("pow({a}, {b})"),
                    Bin::Min | Bin::IMin => format!("min({a}, {b})"),
                    Bin::Max | Bin::IMax => format!("max({a}, {b})"),
                    Bin::Atan2 => format!("atan2({a}, {b})"),
                    Bin::Hash => format!("hash({a}, {b})"),
                    Bin::Lt | Bin::ILt => infix("<"),
                    Bin::Le | Bin::ILe => infix("<="),
                    Bin::Gt => infix(">"),
                    Bin::Ge => infix(">="),
                    Bin::Eq | Bin::IEq => infix("=="),
                    Bin::Ne | Bin::INe | Bin::Differ => infix("!="),
                    Bin::Both => infix("&&"),
                    Bin::Either => infix("||"),
                    Bin::IDiv | Bin::IRem => match self.of.op(v) {
                        Op::Bin(Bin::IDiv, _, k) if self.of.whole(k).is_some_and(|k| k > 0) => format!("floor({a}/{b})"),
                        Op::Bin(Bin::IRem, _, k) if self.of.whole(k).is_some_and(|k| k > 0) => format!("mod({a}, {b})"),
                        _ => return Err(unknown(f)),
                    },
                }
            }
            Op::Pick(c, a, b) => format!("select({}, {}, {})", s(c), s(a), s(b)),
            Op::Dice(k, [x, y, z, own]) => format!("dice(vec3({}, {}, {}), {}).{}", s(x), s(y), s(z), s(own), ["x", "y", "z"][k as usize]),
            Op::Noise([x, y, z]) => format!("noise(vec3({}, {}, {}))", s(x), s(y), s(z)),
            Op::Cells(k, [x, y, z]) => format!("cells(vec3({}, {}, {})).{}", s(x), s(y), s(z), ["x", "y", "z"][k as usize]),
            other @ Op::Var => return Err(unknown(other)),
        })
    }
    fn zero(&self, v: Val) -> &'static str {
        if self.of.kind(v) == Kind::Bool { "false" } else { "0.0" }
    }
    fn block(&mut self, code: &[Item]) -> Res<()> {
        for item in code {
            match item {
                Item::Do(v) => {
                    if let Op::Cells(lane, [x, y, z]) = self.of.op(*v) {
                        let key = [x, y, z];
                        let first = match self.cells.iter().rev().find_map(|m| m.get(&key).copied()) {
                            Some(id) => id,
                            None => {
                                writeln!(self.out, "_c{v} := cells(vec3({}, {}, {}))", self.said[x as usize], self.said[y as usize], self.said[z as usize]).unwrap();
                                self.cells.last_mut().unwrap().insert(key, *v);
                                *v
                            }
                        };
                        self.said[*v as usize] = format!("_c{first}.{}", ["x", "y", "z"][lane as usize]);
                        continue;
                    }
                    let text = self.op(*v)?;
                    let k = *v as usize;
                    let short = self.of.op(*v).reads().next().is_none() && !matches!(self.of.op(*v), Op::Dial(_));
                    if short || self.uses[k] < 2 && !self.away[k] && text.len() < 300 && text.bytes().filter(|c| *c == b'(').count() < 16 && !matches!(self.of.op(*v), Op::Load { .. } | Op::Noise(_)) {
                        self.said[k] = text;
                    } else {
                        writeln!(self.out, "_v{v} := {text}").unwrap();
                        self.said[k] = format!("_v{v}");
                    }
                }
                Item::If(x) => {
                    for o in &x.outs {
                        let zero = self.zero(o[0]);
                        writeln!(self.out, "_v{} := {zero}", o[0]).unwrap();
                    }
                    writeln!(self.out, "if {} {{", self.said[x.test as usize]).unwrap();
                    for (arm, k) in [(&x.yes, 1), (&x.no, 2)] {
                        self.cells.push(HashMap::new());
                        self.block(arm)?;
                        self.cells.pop();
                        for o in &x.outs {
                            writeln!(self.out, "_v{} = {}", o[0], self.said[o[k] as usize]).unwrap();
                        }
                        self.out.push_str(if k == 1 { "} else {\n" } else { "}\n" });
                    }
                    x.outs.iter().for_each(|o| self.said[o[0] as usize] = format!("_v{}", o[0]));
                }
                Item::Loop(l) => {
                    for c in &l.carries {
                        writeln!(self.out, "_v{} := {}", c.after, self.said[c.first as usize]).unwrap();
                        self.said[c.inside as usize] = format!("_v{}", c.after);
                        self.said[c.after as usize] = format!("_v{}", c.after);
                    }
                    let fixed = match (self.of.whole(l.from), self.of.whole(l.to)) {
                        (Some(a), Some(z)) if a >= 0 && z <= 65535 && (z - a) as i64 <= l.most as i64 => Some((a, z.max(a))),
                        _ => None,
                    };
                    let on = format!("_on{}", l.counter);
                    let guarded = l.go.is_some() || fixed.is_none();
                    if guarded {
                        writeln!(self.out, "{on} := true").unwrap();
                    }
                    let k = format!("_i{}", l.counter);
                    let (a, z) = fixed.unwrap_or((0, l.most as i32));
                    if z - a > 4096 {
                        return Err(format!("a loop of {} rounds: all of them are written out, and 4096 are the most", z - a));
                    }
                    writeln!(self.out, "for {k} := {a}; {k} < {z}; {k}++ {{").unwrap();
                    self.said[l.counter as usize] = if fixed.is_some() { k } else { format!("({} + {k})", self.said[l.from as usize]) };
                    if fixed.is_none() {
                        writeln!(self.out, "{on} = {on} && {} < {}", self.said[l.counter as usize], self.said[l.to as usize]).unwrap();
                    }
                    self.cells.push(HashMap::new());
                    self.block(&l.head)?;
                    if let Some(go) = l.go {
                        writeln!(self.out, "{on} = {on} && {}", self.said[go as usize]).unwrap();
                    }
                    if guarded {
                        writeln!(self.out, "if {on} {{").unwrap();
                    }
                    self.cells.push(HashMap::new());
                    self.block(&l.body)?;
                    self.cells.pop();
                    self.cells.pop();
                    // All that comes next is read before any of it is written.
                    for c in &l.carries {
                        writeln!(self.out, "_n{} := {}", c.after, self.said[c.next as usize]).unwrap();
                    }
                    for c in &l.carries {
                        writeln!(self.out, "_v{0} = _n{0}", c.after).unwrap();
                    }
                    self.out.push_str(if guarded { "}\n}\n" } else { "}\n" });
                }
            }
        }
        Ok(())
    }
    fn packed(&self, name: &str, of: &[Val]) -> String {
        let all: Vec<&str> = of.iter().map(|v| self.said[*v as usize].as_str()).collect();
        if all.len() == 1 { all[0].into() } else { format!("{name}({})", all.join(", ")) }
    }
}

/// A function in the older words, one that says the same and is named the same. Loops and branches stay what they are.
pub fn function(f: &Function, types: &Types, dial: &dyn Fn(u16) -> f32) -> Res<String> {
    let bad = |e: String| format!("{}: {e}", f.name);
    let mut args: Vec<String> = vec![];
    let mut params = vec![];
    for (name, t) in &f.params {
        let ty = word(types, t).ok_or_else(|| bad(format!("`{name}` is a {}, which only functions of this module know", types.told(t))))?;
        let n = types.lanes(t);
        match (ty.as_str(), n) {
            ("mm" | "s", _) => args.push(format!("({name}/1{ty})")),
            (_, 1) => args.push(name.clone()),
            (_, 2..=4) if !ty.starts_with("mat") => args.extend("xyzw"[..n].chars().map(|c| format!("{name}.{c}"))),
            _ => return Err(bad(format!("`{name}` is a {ty}: its numbers cannot be asked for one by one there"))),
        }
        params.push(format!("{name} {ty}"));
    }
    let result = word(types, &f.result).ok_or_else(|| bad(format!("it gives a {}, which only functions of this module know", types.told(&f.result))))?;
    let arg = |k: u32| args[k as usize].clone();
    let load = |_: u16, _: u16, _: &str| -> Res<String> { Err("a function reads no buffer there".into()) };
    let mut t = Teller::new(&f.body, dial, &arg, &load, "");
    t.block(&f.body.code).map_err(bad)?;
    let unit = if matches!(result.as_str(), "mm" | "s") { format!("*1{result}") } else { String::new() };
    let out = t.packed(&result, &f.body.outs);
    Ok(format!("func {}({}) {result} {{\n{}return {out}{unit}\n}}\n", f.name, params.join(", "), t.out))
}

/// A kernel in the older words: straight from its reads to its writes. `types` as the module has them, `of` what each buffer holds.
pub fn kernel(k: &Kernel, types: &Types, of: &[Ty], dial: &dyn Fn(u16) -> f32) -> Res<String> {
    let bad = |e: String| format!("kernel {}: {e}", k.name);
    // The words for every field of a buffer with how many numbers it has, and for every lane.
    let (mut fields, mut lanes): (Vec<Vec<(String, usize)>>, Vec<Vec<String>>) = (vec![], vec![]);
    for (p, t) in k.ports.iter().zip(of) {
        let own: Vec<(String, Ty)> = match t {
            Ty::Record(r) => types.records[*r].1.iter().map(|(n, t)| (format!(".{n}"), t.clone())).collect(),
            t => vec![(String::new(), t.clone())],
        };
        let (mut sizes, mut all) = (vec![], vec![]);
        for (field, t) in own {
            match t {
                // Whole numbers, truths and words of an enum lie there as floats, one each.
                Ty::Plain(Shape { matrix: false, unit: [0, 0], .. }) | Ty::Choice(_) => {
                    let n = types.lanes(&t);
                    all.extend((0..n).map(|c| if n == 1 { field.clone() } else { format!("{field}.{}", ["x", "y", "z", "w"][c]) }));
                    sizes.push((field, n));
                }
                t => return Err(bad(format!("{}{field} holds {}, and a buffer lies in numbers and vectors of them", p.name, types.told(&t)))),
            }
        }
        fields.push(sizes);
        lanes.push(all);
    }
    let flat = ease(&k.body, &Ease::FLAT).map_err(bad)?;
    let arg = |_: u32| String::new();
    let load = |b: u16, lane: u16, row: &str| -> Res<String> {
        // A row that is known is a plain whole number there.
        let row = row.strip_suffix(".0").filter(|r| r.bytes().all(|c| c.is_ascii_digit())).unwrap_or(row);
        Ok(format!("{}[{row}]{}", k.ports[b as usize].name, lanes[b as usize][lane as usize]))
    };
    // The older reader takes a kernel of 32768 words.
    if flat.len() > 6000 {
        return Err(bad(format!("written out it is {} instructions, and a kernel has 6000 at most: loops of fewer rounds, or a kernel before this one", flat.len())));
    }
    let mut t = Teller::new(&flat, dial, &arg, &load, "_row");
    t.block(&flat.code).map_err(bad)?;
    let mut out = t.out.clone();
    for (b, p) in k.ports.iter().enumerate().filter(|(_, p)| p.write) {
        let mut own: Vec<(u16, Val)> = k.stores.iter().zip(&flat.outs).filter(|(s, _)| s.0 as usize == b).map(|(s, v)| (s.1, *v)).collect();
        own.sort_unstable();
        let v: Vec<Val> = own.into_iter().map(|o| o.1).collect();
        // Field by field, so that a struct of many numbers is no call of many arguments.
        let mut from = 0;
        for (field, n) in &fields[b] {
            writeln!(out, "{}[_row]{field} = {}", p.name, t.packed(&format!("vec{n}"), &v[from..from + n])).unwrap();
            from += n;
        }
    }
    let ports: Vec<String> = k
        .ports
        .iter()
        .zip(of)
        .map(|(p, t)| match p.len {
            Some(n) => format!("{} Buffer<{},{n}>", p.name, lies(types, t)),
            None => format!("{} Buffer<{}>", p.name, lies(types, t)),
        })
        .collect();
    Ok(format!("kernel {}(_row uint, {}) {{\n{out}}}\n", k.name, ports.join(", ")))
}
