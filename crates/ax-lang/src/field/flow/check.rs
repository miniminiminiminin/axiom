//! Give every expression its type and say it in instructions (ir.rs). A function is written out where it is called, with the types it is
//! called with, so one function serves many. What older modules say comes to the same bits as by `field::lower`.
use super::{
    ir::{Bin, Body, Builder, Carry, Item, Kernel, Kind, Loop, Op, Port, Scope, Un, Val, NONE},
    read::{always, ends, leaves, returns, written, Constant, Does, Expr, Fault, Func, Is, Spot, Stmt, Tree, TypeName},
};
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    sync::{Arc, LazyLock},
};

type Res<T> = Result<T, Fault>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub kind: Kind,
    /// Numbers side by side: 1 to 4, or 4, 9 and 16 of a matrix, column after column.
    pub n: usize,
    pub matrix: bool,
    /// Exponents of length and time.
    pub unit: [i16; 2],
}
#[derive(Clone, Debug, PartialEq)]
pub enum Ty {
    Plain(Shape),
    Choice(usize),
    Record(usize),
    List(Box<Ty>, usize),
}
const NUMBER: Shape = Shape { kind: Kind::F32, n: 1, matrix: false, unit: [0, 0] };
pub const FLOAT: Ty = Ty::Plain(NUMBER);
pub const INT: Ty = Ty::Plain(Shape { kind: Kind::I32, ..NUMBER });
pub const BOOL: Ty = Ty::Plain(Shape { kind: Kind::Bool, ..NUMBER });

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Types {
    pub records: Vec<(String, Vec<(String, Ty)>)>,
    pub choices: Vec<(String, Vec<String>)>,
}
impl Types {
    pub fn kinds(&self, t: &Ty) -> Vec<Kind> {
        match t {
            Ty::Plain(s) => vec![s.kind; s.n],
            Ty::Choice(_) => vec![Kind::I32],
            Ty::Record(r) => self.records[*r].1.iter().flat_map(|f| self.kinds(&f.1)).collect(),
            Ty::List(of, n) => self.kinds(of).repeat(*n),
        }
    }
    pub fn lanes(&self, t: &Ty) -> usize {
        match t {
            Ty::Plain(s) => s.n,
            Ty::Choice(_) => 1,
            Ty::Record(r) => self.records[*r].1.iter().map(|f| self.lanes(&f.1)).sum(),
            Ty::List(of, n) => self.lanes(of) * n,
        }
    }
    pub fn told(&self, t: &Ty) -> String {
        match t {
            Ty::Plain(s) => {
                let base = match (s.kind, s.n, s.matrix) {
                    (Kind::Bool, ..) => "bool".into(),
                    (Kind::I32, 1, _) => "int".into(),
                    (Kind::I32, n, _) => format!("ivec{n}"),
                    (_, n, true) => format!("mat{}", n.isqrt()),
                    (_, 1, _) => "float".into(),
                    (_, n, _) => format!("vec{n}"),
                };
                match s.unit {
                    [0, 0] => base,
                    [1, 0] if s.n == 1 => "mm".into(),
                    [0, 1] if s.n == 1 => "s".into(),
                    [a, b] => format!("{base} in mm^{a} s^{b}"),
                }
            }
            Ty::Choice(c) => self.choices[*c].0.clone(),
            Ty::Record(r) => self.records[*r].0.clone(),
            Ty::List(of, n) => format!("[{n}]{}", self.told(of)),
        }
    }
}
/// A type that is a word of the language.
fn plain(name: &str) -> Option<Ty> {
    let shape = |kind, n, matrix| Ty::Plain(Shape { kind, n, matrix, unit: [0, 0] });
    Some(match name {
        "float" | "f32" => FLOAT,
        "int" => INT,
        "bool" => BOOL,
        "mm" | "m" => Ty::Plain(Shape { unit: [1, 0], ..NUMBER }),
        "s" => Ty::Plain(Shape { unit: [0, 1], ..NUMBER }),
        "quat" => shape(Kind::F32, 4, false),
        "vec2" | "vec3" | "vec4" => shape(Kind::F32, (name.as_bytes()[3] - b'0') as usize, false),
        "ivec2" | "ivec3" | "ivec4" => shape(Kind::I32, (name.as_bytes()[4] - b'0') as usize, false),
        "mat2" | "mat3" | "mat4" => shape(Kind::F32, ((name.as_bytes()[3] - b'0') as usize).pow(2), true),
        _ => return None,
    })
}
const BUILT_IN: [&str; 36] = [
    "abs", "floor", "ceil", "fract", "sqrt", "sin", "cos", "exp", "log", "atan", "pow", "min", "max", "atan2", "dot", "length", "normalize", "clamp", "mix", "smoothstep", "step", "select", "mod", "saturate", "cross", "distance", "sign",
    "round", "tan", "lerp", "hash", "dice", "asin", "acos", "reflect", "_axdial",
];
/// Words that came later. A module that has a function or a dial of such a name keeps it.
const LATER: [&str; 3] = ["len", "sum", "isnan"];

/// A value in hand: its type and its numbers one after the other, as `Types::kinds` has them.
#[derive(Clone, Debug)]
pub struct Value {
    pub ty: Ty,
    pub v: Vec<Val>,
    /// Written as a plain number without a point: it is whatever kind of number is wanted.
    literal: Option<i64>,
    /// The same as a whole number, where a float is known to be one.
    whole: Option<Val>,
}
fn value(ty: Ty, v: Vec<Val>) -> Value {
    Value { ty, v, literal: None, whole: None }
}

#[derive(Clone, Debug)]
enum Slot {
    Value(Value),
    /// A buffer that is read.
    Port(usize),
    /// The row of a buffer that is written, as far as it is known by now.
    Out(usize, Vec<Val>),
}
/// Written on some ways through and not on others.
const MAYBE: Val = NONE - 1;
fn lost(v: Val) -> bool {
    v == NONE || v == MAYBE
}

/// What is known at one point of a function.
#[derive(Clone)]
struct Here {
    names: Vec<(String, Slot)>,
    given: Vec<Val>,
    /// It has returned; the rest of this round of a loop is not done; the loop is over.
    done: Val,
    skip: Val,
    over: Val,
}
impl Here {
    fn lanes(&mut self) -> Vec<&mut Val> {
        let mut all: Vec<&mut Val> = vec![];
        for (_, s) in &mut self.names {
            match s {
                Slot::Value(v) => all.extend(&mut v.v),
                Slot::Out(_, v) => all.extend(v),
                Slot::Port(_) => (),
            }
        }
        all.extend(&mut self.given);
        all.extend([&mut self.done, &mut self.skip, &mut self.over]);
        all
    }
    fn find(&self, name: &str) -> Option<&Slot> {
        self.names.iter().rev().find(|n| n.0 == name).map(|n| &n.1)
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Bound {
    Type(Ty),
    Many(i64),
}
struct Within<'t> {
    any: Vec<(&'t str, Bound)>,
    /// None in a kernel.
    result: Option<Ty>,
    /// The buffers it writes are written by the row it is asked for.
    kernel: bool,
}
enum Given {
    Value(Value),
    Port(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Grain {
    Noise,
    Cells,
}

/// Canonical bodies of `noise` and `cells` from `stdlib/noise.ax`, lowered without folding to `Op::Noise`/`Op::Cells`.
fn canonical_grain() -> &'static [Body; 2] {
    static CANON: LazyLock<[Body; 2]> = LazyLock::new(|| {
        let text = include_str!("../../../../../stdlib/noise.ax").replacen("module noise", "", 1);
        let mut faults = vec![];
        let tree = super::read::read(&text, &mut faults);
        assert!(faults.iter().all(|f| !f.grave), "noise.ax faults: {faults:?}");
        let names = Names::of(&tree, &mut faults);
        let quiet = |_: u16| -> Option<[f32; 2]> { None };
        ["noise", "cells"].map(|n| {
            let f = names.functions[n];
            let mut l = Lower::new(&names, &quiet);
            l.fold_grain = false;
            let made = l.function(f).expect("noise.ax lowers cleanly");
            super::ease::ease(&made.body, &super::ease::Ease::default()).expect("noise.ax eases cleanly")
        })
    });
    &CANON
}

pub struct Names<'t> {
    pub types: Types,
    functions: HashMap<&'t str, &'t Func>,
    constants: HashMap<&'t str, &'t Constant>,
    records: HashMap<&'t str, usize>,
    choices: HashMap<&'t str, usize>,
    grain: RefCell<HashMap<String, Option<Grain>>>,
}
/// Between what two numbers a dial goes, by its place, where it says so.
pub type Span<'a> = &'a dyn Fn(u16) -> Option<[f32; 2]>;

impl<'t> Names<'t> {
    pub fn of(tree: &'t Tree, faults: &mut Vec<Fault>) -> Names<'t> {
        let mut n = Names { types: Types::default(), functions: HashMap::new(), constants: HashMap::new(), records: HashMap::new(), choices: HashMap::new(), grain: RefCell::new(HashMap::new()) };
        let mut seen: HashMap<&str, Spot> = HashMap::new();
        let all = tree
            .functions
            .iter()
            .map(|f| (&f.name, f.at, "function"))
            .chain(tree.records.iter().map(|r| (&r.name, r.at, "struct")))
            .chain(tree.choices.iter().map(|c| (&c.name, c.at, "enum")))
            .chain(tree.constants.iter().map(|c| (&c.name, c.at, "constant")));
        for (name, at, what) in all {
            if BUILT_IN.contains(&name.as_str()) || plain(name).is_some() || name == "uint" || name == "Buffer" {
                faults.push(Fault::new(at, format!("reserved {what} name {name}")));
            } else if let Some(first) = seen.insert(name, at) {
                faults.push(Fault::new(at, format!("duplicate {what} {name}")).help(format!("it is there already in line {}", first.line)));
            }
        }
        for f in &tree.functions {
            n.functions.entry(&f.name).or_insert(f);
        }
        for c in &tree.constants {
            n.constants.entry(&c.name).or_insert(c);
        }
        for c in &tree.choices {
            n.choices.insert(&c.name, n.types.choices.len());
            n.types.choices.push((c.name.clone(), c.words.iter().map(|w| w.0.clone()).collect()));
        }
        for r in &tree.records {
            n.records.insert(&r.name, n.types.records.len());
            n.types.records.push((r.name.clone(), vec![]));
        }
        for (k, r) in tree.records.iter().enumerate() {
            let fields = {
                let quiet = |_: u16| -> Option<[f32; 2]> { None };
                let mut l = Lower::new(&n, &quiet);
                r.fields
                    .iter()
                    .enumerate()
                    .map(|(i, f)| {
                        if r.fields[..i].iter().any(|o| o.name == f.name) {
                            return Err(Fault::new(f.at, format!("duplicate field {}", f.name)));
                        }
                        Ok((f.name.clone(), l.ty(&f.ty, &[])?))
                    })
                    .collect::<Res<Vec<_>>>()
            };
            match fields {
                Ok(f) => n.types.records[k].1 = f,
                Err(e) => {
                    faults.push(e);
                    // Something to go on with, so that what uses it is not all wrong as well.
                    n.types.records[k].1 = r.fields.iter().map(|f| (f.name.clone(), FLOAT)).collect();
                }
            }
        }
        // A struct that holds itself would have no end.
        fn deep(t: &Types, ty: &Ty, left: usize) -> bool {
            match ty {
                Ty::Record(r) => left == 0 || t.records[*r].1.iter().any(|f| deep(t, &f.1, left - 1)),
                Ty::List(of, _) => deep(t, of, left),
                _ => false,
            }
        }
        for (k, r) in tree.records.iter().enumerate() {
            if deep(&n.types, &Ty::Record(k), 16) {
                faults.push(Fault::new(r.at, format!("struct {} holds itself, or goes more than 16 deep", r.name)));
                n.types.records[k].1.clear();
                n.types.records[k].1.push(("_".into(), FLOAT));
            }
        }
        n
    }
    fn known(&self) -> impl Iterator<Item = &'t str> + '_ {
        self.functions.keys().chain(self.constants.keys()).chain(self.records.keys()).chain(self.choices.keys()).copied()
    }
    /// Recognise `noise` and `cells` from `noise.ax` by their lowered body, not by name alone, cached per function.
    pub(crate) fn grain_of(&self, f: &'t Func) -> Option<Grain> {
        if let Some(&cached) = self.grain.borrow().get(f.name.as_str()) {
            return cached;
        }
        let found = self.detect_grain(f);
        self.grain.borrow_mut().insert(f.name.clone(), found);
        found
    }
    fn detect_grain(&self, f: &'t Func) -> Option<Grain> {
        if !f.any.is_empty() || f.params.len() != 1 || f.body.len() > 16 {
            return None;
        }
        if !matches!(&f.params[0].ty, TypeName::Named(n, _) if n == "vec3") {
            return None;
        }
        let expect = match &f.result {
            Some(TypeName::Named(r, _)) if matches!(r.as_str(), "float" | "f32") => Grain::Noise,
            Some(TypeName::Named(r, _)) if r == "vec3" => Grain::Cells,
            _ => return None,
        };
        // Fast structural filter: noise.ax's noise/cells only reach a handful of tiny helpers and call `hash`.
        let mut seen: Vec<&str> = vec![&f.name];
        let mut stack: Vec<&Func> = vec![f];
        let mut uses_hash = false;
        while let Some(cur) = stack.pop() {
            for n in &cur.names {
                if n == "hash" {
                    uses_hash = true;
                } else if let Some(callee) = self.functions.get(n.as_str()) {
                    if !seen.contains(&callee.name.as_str()) {
                        seen.push(&callee.name);
                        if seen.len() > 6 || callee.body.len() > 16 {
                            return None;
                        }
                        stack.push(callee);
                    }
                }
            }
        }
        if !uses_hash {
            return None;
        }
        let quiet = |_: u16| -> Option<[f32; 2]> { None };
        let mut l = Lower::new(self, &quiet);
        l.fold_grain = false;
        let made = l.function(f).ok()?;
        let body = super::ease::ease(&made.body, &super::ease::Ease::default()).ok()?;
        let canon = &canonical_grain()[if expect == Grain::Noise { 0 } else { 1 }];
        (body == *canon).then_some(expect)
    }
}
/// The word that is most like one nobody knows.
pub fn like<'a>(word: &str, known: impl Iterator<Item = &'a str>) -> Option<&'a str> {
    let away = |a: &str, b: &str| {
        let b: Vec<char> = b.chars().collect();
        let mut row: Vec<usize> = (0..=b.len()).collect();
        for (i, x) in a.chars().enumerate() {
            let mut corner = std::mem::replace(&mut row[0], i + 1);
            for (j, y) in b.iter().enumerate() {
                let next = (corner + !x.eq_ignore_ascii_case(y) as usize).min(row[j] + 1).min(row[j + 1] + 1);
                corner = std::mem::replace(&mut row[j + 1], next);
            }
        }
        row[b.len()]
    };
    known.filter(|k| !k.starts_with('_')).map(|k| (away(word, k), k)).filter(|(d, k)| *d <= 1 + k.len().min(word.len()) / 4).min().map(|m| m.1)
}
fn maybe(e: Fault, near: Option<&str>) -> Fault {
    match near {
        Some(n) => e.help(format!("did you mean `{n}`?")),
        None => e,
    }
}

/// A function ready to be asked: it takes the numbers of its parameters one after the other.
#[derive(Clone, Debug, PartialEq)]
pub struct Function {
    pub name: String,
    pub params: Vec<(String, Ty)>,
    pub result: Ty,
    pub body: Body,
}

/// Where a value that is written to lies: its numbers, and if a row of a list is asked for that is not known before, which one.
struct Place {
    name: usize,
    ty: Ty,
    lanes: Vec<usize>,
    moving: Option<(Val, usize, usize)>,
}

pub struct Lower<'t> {
    pub b: Builder,
    names: &'t Names<'t>,
    ports: Vec<(Port, Ty)>,
    stack: Vec<&'t str>,
    budget: usize,
    span: Span<'t>,
    row: Val,
    pub(crate) fold_grain: bool,
}

/// Instructions two arms of a branch may come to and still both be worked out.
const BOTH: usize = 10;

impl<'t> Lower<'t> {
    pub fn new(names: &'t Names<'t>, span: Span<'t>) -> Lower<'t> {
        Lower { b: Builder::new(), names, ports: vec![], stack: vec![], budget: 1 << 21, span, row: NONE, fold_grain: true }
    }
    /// A function by itself. One for any type is only looked at where it is called.
    pub fn function(mut self, f: &'t Func) -> Res<Function> {
        let mut args = vec![];
        let mut params = vec![];
        let mut n = 0;
        for p in &f.params {
            let ty = self.ty(&p.ty, &[])?;
            let v = self.names.types.kinds(&ty).into_iter().map(|k| { n += 1; self.b.leaf(Op::Arg(n - 1), k) }).collect();
            args.push(Given::Value(value(ty.clone(), v)));
            params.push((p.name.clone(), ty));
        }
        let out = self.call(f, args, f.at)?;
        let body = self.b.finish(out.v).map_err(|e| Fault::new(f.at, format!("{}: {e}", f.name)))?;
        Ok(Function { name: f.name.clone(), params, result: out.ty, body })
    }
    /// Whether a function takes a buffer and so can only be asked by a kernel.
    pub fn takes_buffer(f: &Func) -> bool {
        f.params.iter().any(|p| matches!(p.ty, TypeName::Buffer(..)))
    }
    pub fn kernel(mut self, f: &'t Func) -> Res<Made> {
        let one = |t: &TypeName| if let TypeName::Named(n, _) = t { n.clone() } else { String::new() };
        let first = f.params.first().filter(|p| ["uint", "int"].contains(&one(&p.ty).as_str())).ok_or_else(|| Fault::new(f.at, "first parameter must be the invocation index (i uint)").help("kernel move(i int, src Buffer<vec3>, dst Buffer<vec3>) { ... }"))?;
        self.row = self.b.leaf(Op::Row, Kind::I32);
        let i = if one(&first.ty) == "int" {
            Value { whole: Some(self.row), ..value(INT, vec![self.row]) }
        } else {
            let v = self.b.un(Un::ToF, self.row);
            Value { whole: Some(self.row), ..value(FLOAT, vec![v]) }
        };
        let mut here = self.start(vec![(first.name.clone(), Slot::Value(i))], vec![]);
        let mut wrote = vec![];
        written(&f.body, &mut wrote);
        for p in &f.params[1..] {
            let (of, many) = match &p.ty {
                TypeName::Buffer(of, many) => (&**of, many.as_deref()),
                TypeName::List(many, of) => (&**of, Some(&**many)),
                _ => return Err(Fault::new(p.at, "expected Buffer<T>, Buffer<T,N> or [N]T").help("a number that is the same for every row is a dial, or the only row of a buffer")),
            };
            if here.find(&p.name).is_some() || self.ports.len() >= 32 {
                return Err(Fault::new(p.at, format!("duplicate or excessive buffer: {}", p.name)));
            }
            let ty = self.ty(of, &[])?;
            let len = many.map(|m| self.many(m, &[])).transpose()?;
            let write = wrote.contains(&p.name.as_str());
            let width = self.names.types.lanes(&ty);
            let k = self.ports.len();
            here.names.push((p.name.clone(), if write { Slot::Out(k, vec![NONE; width]) } else { Slot::Port(k) }));
            self.ports.push((Port { name: p.name.clone(), ty: self.names.types.told(&ty), width, len, write }, ty));
        }
        if !self.ports.iter().any(|p| p.0.write) {
            return Err(Fault::new(f.at, "kernel must write an output"));
        }
        self.stray(f)?;
        let within = Within { any: vec![], result: None, kernel: true };
        // `return` lays the row down as it is there; who comes to the end does so there.
        let row: Vec<(usize, usize, Kind)> = here.names.iter().filter_map(|n| if let Slot::Out(k, _) = n.1 { Some(k) } else { None }).flat_map(|k| self.names.types.kinds(&self.ports[k].1).into_iter().enumerate().map(move |(lane, kind)| (k, lane, kind))).collect();
        here.given = row.iter().map(|r| self.b.zero(r.2)).collect();
        self.block(&mut here, &within, &f.body)?;
        if self.b.as_b(here.done) != Some(true) {
            let last = self.laid(&here, f.at)?;
            here.given = here.given.iter().zip(last).map(|(early, last)| self.b.pick(here.done, *early, last)).collect();
        }
        let (mut stores, mut outs) = (vec![], vec![]);
        for ((k, lane, kind), v) in row.into_iter().zip(here.given) {
            stores.push((k as u16, lane as u16));
            outs.push(match kind {
                Kind::F32 => v,
                Kind::I32 => self.b.un(Un::ToF, v),
                Kind::Bool => {
                    let n = self.b.un(Un::Count, v);
                    self.b.un(Un::ToF, n)
                }
            });
        }
        let (ports, holds) = self.ports.into_iter().unzip();
        let body = self.b.finish(outs).map_err(|e| Fault::new(f.at, e))?;
        Ok(Made { kernel: Arc::new(Kernel { name: f.name.clone(), ports, body, stores }), holds })
    }
    /// The row a kernel writes, as it is here. All of it has to be there.
    fn laid(&self, here: &Here, at: Spot) -> Res<Vec<Val>> {
        let mut all = vec![];
        for (name, slot) in &here.names {
            let Slot::Out(_, v) = slot else { continue };
            if let Some(v) = v.iter().find(|v| lost(**v)) {
                let what = if *v == NONE { format!("{name} must write every output field") } else { format!("{name} is written on some ways through the kernel and not on others") };
                return Err(Fault::new(at, what).help(format!("give `{name}[i]` something in every branch, also before a `return`: a row nobody writes would hold what lay there before")));
            }
            all.extend(v.iter().copied());
        }
        Ok(all)
    }
    /// How many numbers a type is that goes by one name.
    pub fn width_of(&self, name: &str) -> Option<usize> {
        let types = &self.names.types;
        let ty = plain(name).or_else(|| self.names.records.get(name).map(|r| Ty::Record(*r))).or_else(|| self.names.choices.get(name).map(|c| Ty::Choice(*c)))?;
        Some(types.lanes(&ty))
    }
    fn stray(&self, f: &Func) -> Res<()> {
        let [_, breaks, goes_on] = leaves(&f.body);
        if breaks || goes_on { Err(Fault::new(f.at, format!("{}: `{}` stands in no loop", f.name, if breaks { "break" } else { "continue" }))) } else { Ok(()) }
    }
    /// What an expression that goes by nothing comes to.
    pub fn worth(&mut self, e: &'t Expr) -> Res<Vec<f32>> {
        let here = self.start(vec![], vec![]);
        let v = self.expr(&here, &Within { any: vec![], result: None, kernel: false }, e, 0)?;
        v.v.iter()
            .map(|v| match self.b.op(*v) {
                Op::F(x) => Ok(f32::from_bits(x)),
                Op::I(x) => Ok(x as f32),
                Op::B(x) => Ok(x as u8 as f32),
                _ => Err(Fault::new(e.at, "this goes by something that is not known yet")),
            })
            .collect()
    }

    fn start(&mut self, names: Vec<(String, Slot)>, given: Vec<Val>) -> Here {
        let no = self.b.truth(false);
        Here { names, given, done: no, skip: no, over: no }
    }
    /// A type as it is written. `any`: what the free names of a function stand for.
    fn ty(&mut self, t: &'t TypeName, any: &[(&'t str, Bound)]) -> Res<Ty> {
        match t {
            TypeName::Named(n, at) => {
                if let Some((_, Bound::Type(t))) = any.iter().find(|a| a.0 == n) {
                    return Ok(t.clone());
                }
                if let Some(t) = plain(n) {
                    return Ok(t);
                }
                if let Some(r) = self.names.records.get(n.as_str()) {
                    return Ok(Ty::Record(*r));
                }
                if let Some(c) = self.names.choices.get(n.as_str()) {
                    return Ok(Ty::Choice(*c));
                }
                let words = ["float", "int", "bool", "mm", "s", "vec2", "vec3", "vec4", "quat", "ivec2", "ivec3", "ivec4", "mat2", "mat3", "mat4"];
                Err(maybe(Fault::new(*at, format!("unknown type {n}")), like(n, words.into_iter().chain(self.names.records.keys().copied()).chain(self.names.choices.keys().copied()))))
            }
            TypeName::List(many, of) => {
                let (n, of) = (self.many(many, any)?, self.ty(of, any)?);
                if self.names.types.lanes(&of).checked_mul(n).is_none_or(|n| n > 4096) {
                    return Err(Fault::new(many.at, "a list of more than 4096 numbers").help("what is that long is a buffer"));
                }
                Ok(Ty::List(Box::new(of), n))
            }
            TypeName::Buffer(of, _) => {
                let at = self.spot_of(of);
                Err(Fault::new(at, "a buffer is a parameter of a kernel or a function, not a value"))
            }
        }
    }
    fn spot_of(&self, t: &TypeName) -> Spot {
        match t {
            TypeName::Named(_, at) => *at,
            TypeName::List(e, _) => e.at,
            TypeName::Buffer(of, _) => self.spot_of(of),
        }
    }
    /// How many rows, as a number that is known now.
    fn many(&mut self, e: &'t Expr, any: &[(&'t str, Bound)]) -> Res<usize> {
        let here = self.start(vec![], vec![]);
        let v = self.expr(&here, &Within { any: any.to_vec(), result: None, kernel: false }, e, 0)?;
        let n = if let [one] = v.v[..] { self.b.as_i(one).map(|k| k as f32).or(self.b.as_f(one)) } else { None };
        n.filter(|n| n.fract() == 0. && (1. ..=16_777_216.).contains(n)).map(|n| n as usize).ok_or_else(|| Fault::new(e.at, "expected integer 1..16777216, known when the module is read"))
    }

    fn call(&mut self, f: &'t Func, args: Vec<Given>, at: Spot) -> Res<Value> {
        if self.stack.contains(&f.name.as_str()) {
            return Err(Fault::new(at, format!("recursive call to {}", f.name)).help("say it as a loop: `while ... most N`"));
        }
        if self.stack.len() >= 64 {
            return Err(Fault::new(at, "function call depth exceeds 64"));
        }
        if args.len() != f.params.len() {
            return Err(Fault::new(at, format!("{} takes {} arguments", f.name, f.params.len())));
        }
        let mut any: Vec<(&'t str, Bound)> = vec![];
        // A plain number is of whatever kind the others are, so it says what a free name stands for only where nobody else does.
        for plain in [false, true] {
            for (p, a) in f.params.iter().zip(&args) {
                match (a, &p.ty) {
                    (Given::Port(k), TypeName::Buffer(of, _)) if !plain => {
                        let has = self.ports[*k].1.clone();
                        self.fits(f, of, &has, &mut any, at)?;
                    }
                    (Given::Value(v), t) if v.literal.is_some() == plain => self.fits(f, t, &v.ty, &mut any, at)?,
                    _ => (),
                }
            }
        }
        let mut names = vec![];
        for (p, a) in f.params.iter().zip(args) {
            let slot = match (a, &p.ty) {
                (Given::Port(k), TypeName::Buffer(of, _)) => {
                    let has = self.ports[k].1.clone();
                    let want = self.ty(of, &any)?;
                    if want != has {
                        return Err(Fault::new(at, format!("{} takes a buffer of {}, not of {}", f.name, self.names.types.told(&want), self.names.types.told(&has))));
                    }
                    Slot::Port(k)
                }
                (Given::Value(v), t) if !matches!(t, TypeName::Buffer(..)) => {
                    let want = self.ty(t, &any)?;
                    let v = self.turned(v, &want, at).map_err(|e| if e.help.is_empty() { e.help(format!("this is `{}` of {}", p.name, f.name)) } else { e })?;
                    Slot::Value(Value { literal: None, ..v })
                }
                (_, TypeName::Buffer(..)) => return Err(Fault::new(at, format!("`{}` of {} is a buffer", p.name, f.name))),
                (Given::Port(_), _) => return Err(Fault::new(at, format!("`{}` of {} is a value: say which row of the buffer", p.name, f.name))),
                (Given::Value(_), _) => unreachable!("all types but buffers were taken above"),
            };
            if names.iter().any(|(n, _): &(String, Slot)| *n == p.name) {
                return Err(Fault::new(p.at, format!("duplicate parameter {}", p.name)));
            }
            names.push((p.name.clone(), slot));
        }
        let result = match &f.result {
            Some(t) => self.ty(t, &any)?,
            None => return Err(Fault::new(at, format!("{} is a kernel: `dispatch` runs it", f.name))),
        };
        if self.fold_grain && any.is_empty() && f.params.len() == 1 {
            if let Some(kind) = self.names.grain_of(f) {
                if let Some((_, Slot::Value(p))) = names.first() {
                    if p.v.len() == 3 {
                        let of = [p.v[0], p.v[1], p.v[2]];
                        let v = match kind {
                            Grain::Noise => vec![self.b.noise(of)],
                            Grain::Cells => (0..3).map(|k| self.b.cells(k, of)).collect(),
                        };
                        return Ok(value(result, v));
                    }
                }
            }
        }
        self.stray(f)?;
        let given = self.names.types.kinds(&result).into_iter().map(|k| self.b.zero(k)).collect();
        let mut here = self.start(names, given);
        let open = !any.is_empty();
        let within = Within { any, result: Some(result.clone()), kernel: false };
        self.stack.push(&f.name);
        let done = self.block(&mut here, &within, &f.body);
        self.stack.pop();
        done.map_err(|e| if open && e.help.is_empty() { e.help(format!("as {} is called in line {}", f.name, at.line)) } else { e })?;
        // A `match` that says every word of an enum and returns in each needs no `else`, which its words alone do not tell.
        if !returns(&f.body) && self.b.as_b(here.done) != Some(true) {
            return Err(Fault::new(f.at, "not all paths return a value").help(format!("{} may come to its end without a `return`", f.name)));
        }
        Ok(value(result, here.given))
    }
    /// Learn what the free names of a function stand for from what it is given.
    fn fits(&mut self, f: &'t Func, t: &'t TypeName, has: &Ty, any: &mut Vec<(&'t str, Bound)>, at: Spot) -> Res<()> {
        let free = |n: &str| f.any.iter().find(|a| *a == n).map(String::as_str);
        match (t, has) {
            (TypeName::Named(n, _), has) => {
                if let (Some(n), None) = (free(n), any.iter().find(|a| a.0 == n)) {
                    any.push((n, Bound::Type(has.clone())));
                }
            }
            (TypeName::List(many, of), Ty::List(inner, n)) => {
                if let Is::Name(k) = &many.is {
                    if let Some(k) = free(k) {
                        match any.iter().find(|a| a.0 == k) {
                            Some((_, Bound::Many(m))) if *m != *n as i64 => return Err(Fault::new(at, format!("{} takes lists of one length: {m} and {n} are not", f.name))),
                            Some(_) => (),
                            None => any.push((k, Bound::Many(*n as i64))),
                        }
                    }
                }
                self.fits(f, of, inner, any, at)?;
            }
            _ => (),
        }
        Ok(())
    }

    /// The same value as another type, where nothing is lost: a plain number is any kind, a whole number may be a float.
    fn turned(&mut self, v: Value, want: &Ty, at: Spot) -> Res<Value> {
        if v.ty == *want {
            return Ok(v);
        }
        if let (Ty::Plain(a), Ty::Plain(b)) = (&v.ty, want) {
            if let (Some(k), Kind::I32, 1) = (v.literal, b.kind, b.n) {
                let k = i32::try_from(k).map_err(|_| Fault::new(at, format!("{k} is no int: they go to 2147483647")))?;
                let k = self.b.whole(k);
                return Ok(Value { literal: v.literal, whole: Some(k), ..value(INT, vec![k]) });
            }
            if a.kind == Kind::I32 && b.kind == Kind::F32 && a.n == b.n && !b.matrix && b.unit == [0, 0] {
                return Ok(self.floated(v));
            }
            if a.kind == b.kind && a.n == b.n && a.matrix == b.matrix {
                return Err(Fault::new(at, "unit mismatch").help(format!("expected {}, got {}", self.names.types.told(want), self.names.types.told(&v.ty))));
            }
            if a.kind == Kind::F32 && b.kind == Kind::I32 && a.n == b.n {
                return Err(Fault::new(at, "a float is no int by itself").help("say how: int(x) towards zero, int(floor(x)) down, int(round(x)) to the nearest"));
            }
        }
        Err(Fault::new(at, format!("type mismatch: expected {}, got {}", self.names.types.told(want), self.names.types.told(&v.ty))))
    }
    fn floated(&mut self, v: Value) -> Value {
        match v.ty {
            Ty::Plain(s) if s.kind == Kind::I32 => {
                let whole = if s.n == 1 { v.whole.or(Some(v.v[0])) } else { None };
                let out = v.v.iter().map(|k| self.b.un(Un::ToF, *k)).collect();
                Value { whole, literal: v.literal, ..value(Ty::Plain(Shape { kind: Kind::F32, ..s }), out) }
            }
            _ => v,
        }
    }

    // ---- statements

    fn spend(&mut self, n: usize, at: Spot) -> Res<()> {
        self.budget = self.budget.checked_sub(n).ok_or_else(|| Fault::new(at, "function exceeds evaluation budget"))?;
        if self.b.overflow { Err(Fault::new(at, "expanded function exceeds instruction limit")) } else { Ok(()) }
    }
    /// Names made in a block are gone at its end.
    fn block(&mut self, here: &mut Here, within: &Within<'t>, body: &'t [Stmt]) -> Res<()> {
        let names = here.names.len();
        self.steps(here, within, body)?;
        here.names.truncate(names);
        Ok(())
    }
    fn steps(&mut self, here: &mut Here, within: &Within<'t>, body: &'t [Stmt]) -> Res<()> {
        for (i, s) in body.iter().enumerate() {
            self.spend(1 + here.names.len() / 8, s.at)?;
            let rest = &body[i + 1..];
            if let (true, Some(next)) = (ends(s), rest.first()) {
                return Err(Fault::new(next.at, "unreachable statement"));
            }
            if let Does::If(test, yes, no) = &s.does {
                let c = self.truth(here, within, test)?;
                // What follows an arm that never comes back belongs to the other one.
                let (a, b) = (always(yes), always(no));
                if (a || b) && !rest.is_empty() && !(a && b) {
                    return self.fork(
                        here,
                        c,
                        &mut |l, h| {
                            l.block(h, within, yes)?;
                            if a { Ok(()) } else { l.after(h, within, yes, rest) }
                        },
                        &mut |l, h| {
                            l.block(h, within, no)?;
                            if b { Ok(()) } else { l.after(h, within, no, rest) }
                        },
                    );
                }
                self.fork(here, c, &mut |l, h| l.block(h, within, yes), &mut |l, h| l.block(h, within, no))?;
            } else {
                self.step(here, within, s)?;
            }
            if !rest.is_empty() && leaves(std::slice::from_ref(s)).contains(&true) {
                return self.after(here, within, std::slice::from_ref(s), rest);
            }
        }
        Ok(())
    }
    /// What follows statements out of which some ways may have left: whoever has does not do the rest.
    fn after(&mut self, here: &mut Here, within: &Within<'t>, those: &'t [Stmt], rest: &'t [Stmt]) -> Res<()> {
        let out = self.b.bin(Bin::Either, here.done, here.skip);
        if !leaves(those).contains(&true) || self.b.as_b(out) == Some(false) {
            return self.steps(here, within, rest);
        }
        let on = self.b.un(Un::Not, out);
        // Where nobody leaves but by `return`, each way knows whether it has.
        let by_return = self.b.as_b(here.skip) == Some(false);
        self.fork(
            here,
            on,
            &mut |l, h| {
                if by_return {
                    h.done = l.b.truth(false);
                }
                l.steps(h, within, rest)
            },
            &mut |l, h| {
                if by_return {
                    h.done = l.b.truth(true);
                }
                Ok(())
            },
        )
    }
    /// Two ways on from here, and what is known where they meet again.
    fn fork(&mut self, here: &mut Here, test: Val, yes: &mut dyn FnMut(&mut Self, &mut Here) -> Res<()>, no: &mut dyn FnMut(&mut Self, &mut Here) -> Res<()>) -> Res<()> {
        let names = here.names.len();
        if let Some(c) = self.b.as_b(test) {
            // The way nobody takes has to be right as well.
            let mut other = here.clone();
            self.b.open(Scope::Straight);
            if c { no(self, &mut other)? } else { yes(self, &mut other)? }
            self.b.close();
            let done = if c { yes(self, here) } else { no(self, here) };
            here.names.truncate(names);
            return done;
        }
        let (mut one, mut two) = (here.clone(), here.clone());
        self.b.open(Scope::Straight);
        yes(self, &mut one)?;
        let a = self.b.close();
        self.b.open(Scope::Straight);
        no(self, &mut two)?;
        let b = self.b.close();
        one.names.truncate(names);
        two.names.truncate(names);
        for ((_, x), (_, y)) in one.names.iter_mut().zip(&two.names) {
            if let (Slot::Value(x), Slot::Value(y)) = (x, y) {
                if x.whole != y.whole {
                    x.whole = None;
                }
                x.literal = None;
            }
        }
        let mut pairs: Vec<[Val; 2]> = vec![];
        let mut join: Vec<&mut Val> = vec![];
        let [one_done, two_done] = [one.done, two.done].map(|d| self.b.as_b(d) == Some(true));
        for (x, y) in one.lanes().into_iter().zip(two.lanes()) {
            if *x == *y {
                continue;
            }
            // A way that has returned laid its row down there: what is written from here on is the other's alone.
            pairs.push(match (lost(*x), lost(*y)) {
                (false, false) => [*x, *y],
                (true, false) if one_done => [self.b.zero(self.b.kind(*y)), *y],
                (false, true) if two_done => [*x, self.b.zero(self.b.kind(*x))],
                _ => {
                    if one_done {
                        *x = *y
                    } else if !two_done {
                        *x = MAYBE
                    }
                    continue;
                }
            });
            join.push(x);
        }
        let met = self.b.branch(test, a, b, &pairs, BOTH);
        join.into_iter().zip(met).for_each(|(x, v)| *x = v);
        *here = one;
        Ok(())
    }
    fn step(&mut self, here: &mut Here, within: &Within<'t>, s: &'t Stmt) -> Res<()> {
        match &s.does {
            Does::Let(name, ty, e) => {
                if here.find(name).is_some() {
                    return Err(Fault::new(s.at, format!("{name} already declared")).help(format!("`{name} = ...` changes it")));
                }
                let want = ty.as_ref().map(|t| self.ty(t, &within.any)).transpose()?;
                let mut v = match (e, &want) {
                    (Some(e), _) => self.expr(here, within, e, 0)?,
                    (None, Some(t)) => {
                        let v = self.names.types.kinds(t).into_iter().map(|k| self.b.zero(k)).collect();
                        value(t.clone(), v)
                    }
                    (None, None) => return Err(Fault::new(s.at, format!("`{name}` needs a type or a value"))),
                };
                if let Some(t) = &want {
                    v = self.turned(v, t, s.at)?;
                }
                here.names.push((name.clone(), Slot::Value(Value { literal: None, ..v })));
                Ok(())
            }
            Does::Set(place, op, e) => {
                let to = self.place(here, within, place)?;
                let mut v = self.expr(here, within, e, 0)?;
                if let Some(op) = op {
                    let old = self.taken(here, &to, place.at)?;
                    v = self.binary(op, old, v, s.at)?;
                }
                let v = self.turned(v, &to.ty, s.at)?;
                let plain = to.lanes.len() == self.width(here, to.name) && to.moving.is_none();
                let mut lanes = to.lanes.clone();
                for j in 0..to.moving.map_or(1, |m| m.1) {
                    let hit = to.moving.map(|(k, _, _)| {
                        let j = self.b.whole(j as i32);
                        self.b.bin(Bin::IEq, k, j)
                    });
                    for (l, new) in lanes.iter().zip(&v.v) {
                        let old = self.lane(here, to.name, *l);
                        let new = match hit {
                            Some(hit) if !lost(old) => self.b.pick(hit, *new, old),
                            Some(_) => MAYBE,
                            None => *new,
                        };
                        match &mut here.names[to.name].1 {
                            Slot::Value(v) => v.v[*l] = new,
                            Slot::Out(_, v) => v[*l] = new,
                            Slot::Port(_) => unreachable!("`place` gives no buffer that is read"),
                        }
                    }
                    lanes.iter_mut().for_each(|l| *l += to.moving.map_or(0, |m| m.2));
                }
                if let Slot::Value(x) = &mut here.names[to.name].1 {
                    x.whole = if plain { v.whole } else { None };
                }
                Ok(())
            }
            Does::Return(e) => {
                match (e, &within.result) {
                    (Some(e), Some(want)) => {
                        let v = self.expr(here, within, e, 0)?;
                        here.given = self.turned(v, want, e.at)?.v;
                    }
                    (None, None) => here.given = self.laid(here, s.at)?,
                    (Some(e), None) => return Err(Fault::new(e.at, "a kernel gives nothing back: it writes its row")),
                    (None, Some(t)) => return Err(Fault::new(s.at, format!("`return` needs a {}", self.names.types.told(t)))),
                }
                here.done = self.b.truth(true);
                Ok(())
            }
            Does::Break | Does::Continue => {
                here.skip = self.b.truth(true);
                if s.does == Does::Break {
                    here.over = here.skip;
                }
                Ok(())
            }
            Does::If(..) => unreachable!("`steps` takes branches itself"),
            Does::Match { on, arms, other } => {
                let v = self.expr(here, within, on, 0)?;
                if let Ty::Choice(c) = v.ty {
                    if other.is_none() {
                        let said: Vec<&str> = arms.iter().flat_map(|a| &a.0).filter_map(|e| if let Is::Member(_, w) | Is::Name(w) = &e.is { Some(w.as_str()) } else { None }).collect();
                        let left: Vec<&str> = self.names.types.choices[c].1.iter().map(String::as_str).filter(|w| !said.contains(w)).collect();
                        if !left.is_empty() {
                            return Err(Fault::new(s.at, format!("this `match` says nothing about {}", left.join(", "))).help("give them an arm, or `else { }`"));
                        }
                    }
                }
                // With all words of an enum said, the last arm needs no question.
                let sure = other.is_none() && matches!(v.ty, Ty::Choice(_));
                self.arms(here, within, &v, arms, other.as_deref(), sure)
            }
            Does::Count { name, from, to, most, whole, body } => {
                let (a, z) = (self.bound(here, within, from, false)?, self.bound(here, within, to, true)?);
                let most = self.most(within, most.as_ref(), a, z, s.at)?;
                self.round(here, within, s.at, Some((name, *whole)), [a, z], most, None, body)
            }
            Does::While { test, most, body } => {
                let (a, z) = (self.b.whole(0), self.many(most, &within.any)?);
                let z = self.b.whole(z as i32);
                let most = self.most(within, None, a, z, s.at)?;
                self.round(here, within, s.at, None, [a, z], most, Some(test), body)
            }
        }
    }
    fn arms(&mut self, here: &mut Here, within: &Within<'t>, on: &Value, arms: &'t [(Vec<Expr>, Vec<Stmt>)], other: Option<&'t [Stmt]>, sure: bool) -> Res<()> {
        let Some(((of, body), left)) = arms.split_first() else {
            return if let Some(o) = other { self.block(here, within, o) } else { Ok(()) };
        };
        if left.is_empty() && sure {
            return self.block(here, within, body);
        }
        let mut hit = self.b.truth(false);
        for e in of {
            // A word of the enum that is matched may stand alone.
            let v = match (&on.ty, &e.is) {
                (Ty::Choice(c), Is::Name(w)) if here.find(w).is_none() && self.names.types.choices[*c].1.contains(w) => self.word(*c, w, e.at)?,
                _ => self.expr(here, within, e, 0)?,
            };
            let same = self.binary("==", on.clone(), v, e.at)?;
            hit = self.b.bin(Bin::Either, hit, same.v[0]);
        }
        self.fork(here, hit, &mut |l, h| l.block(h, within, body), &mut |l, h| l.arms(h, within, on, left, other, sure))
    }

    /// An end of a loop as a whole number. `up`: `i < 2.5` still counts 2.
    fn bound(&mut self, here: &Here, within: &Within<'t>, e: &'t Expr, up: bool) -> Res<Val> {
        let v = self.expr(here, within, e, 0)?;
        match (&v.ty, v.whole) {
            (_, Some(k)) => Ok(k),
            (Ty::Plain(Shape { kind: Kind::I32, n: 1, .. }), _) => Ok(v.v[0]),
            (Ty::Plain(Shape { kind: Kind::F32, n: 1, unit: [0, 0], .. }), _) => {
                let edge = self.b.un(if up { Un::Ceil } else { Un::Floor }, v.v[0]);
                let k = self.b.un(Un::ToI, edge);
                if let Some(([lo, hi], nan)) = self.spread(edge, 0) {
                    // ToI(NaN) is zero, regardless of any offset after the invalid operation.
                    let [lo, hi] = if nan { [lo.min(0.), hi.max(0.)] } else { [lo, hi] };
                    self.b.within(k, lo as i64, hi as i64);
                }
                Ok(k)
            }
            _ => Err(Fault::new(e.at, "a loop counts from one number to another")),
        }
    }
    /// Bounds on the numbers a float can take, and whether it can also be NaN.
    fn spread(&self, v: Val, deep: u32) -> Option<([f32; 2], bool)> {
        if deep > 16 {
            return None;
        }
        let of = |v: Val| self.spread(v, deep + 1);
        match self.b.op(v) {
            Op::F(x) => Some(([f32::from_bits(x); 2], false)).filter(|(x, _)| x[0].is_finite()),
            Op::Dial(k) => (self.span)(k).map(|r| (r, false)),
            Op::Un(Un::ToF, k) => {
                let [lo, hi] = self.b.range(k);
                Some(([lo as f32, hi as f32], false))
            }
            Op::Un(f @ (Un::Floor | Un::Ceil), a) => of(a).map(|(r, nan)| (r.map(if f == Un::Floor { f32::floor } else { f32::ceil }), nan)),
            Op::Un(Un::Neg, a) => of(a).map(|([a, b], nan)| ([-b, -a], nan)),
            Op::Bin(f, a, b) => {
                // One side of a minimum is enough to know how far it goes.
                let (x, y) = (of(a), of(b));
                let unknown = ([f32::NEG_INFINITY, f32::INFINITY], true);
                let (([a, b], xn), ([c, d], yn)) = match f {
                    Bin::Min | Bin::Max => (x.unwrap_or(unknown), y.unwrap_or(unknown)),
                    _ => (x?, y?),
                };
                let mut nan = xn || yn;
                let r = match f {
                    Bin::Add => {
                        nan |= (a + d).is_nan() || (b + c).is_nan();
                        [a + c, b + d]
                    }
                    Bin::Sub => {
                        nan |= (a - c).is_nan() || (b - d).is_nan();
                        [a - d, b - c]
                    }
                    Bin::Mul => {
                        // The zero in infinity times zero may be inside the interval.
                        let crosses = (a <= 0. && b >= 0. && (!c.is_finite() || !d.is_finite()))
                            || (c <= 0. && d >= 0. && (!a.is_finite() || !b.is_finite()));
                        nan |= crosses;
                        let all = [a * c, a * d, b * c, b * d, if crosses { 0. } else { a * c }];
                        [all.iter().copied().fold(f32::INFINITY, f32::min), all.iter().copied().fold(f32::NEG_INFINITY, f32::max)]
                    }
                    Bin::Min | Bin::Max => {
                        // A NaN gives way to the other operand.
                        let pick = if f == Bin::Min { f32::min } else { f32::max };
                        let (mut lo, mut hi) = (pick(a, c), pick(b, d));
                        if xn { lo = lo.min(c); hi = hi.max(d); }
                        if yn { lo = lo.min(a); hi = hi.max(b); }
                        nan = xn && yn;
                        [lo, hi]
                    }
                    _ => return None,
                };
                (r[0] <= r[1]).then_some((r, nan))
            }
            _ => None,
        }
    }
    /// So often at most a loop goes round.
    fn most(&mut self, within: &Within<'t>, said: Option<&'t Expr>, from: Val, to: Val, at: Spot) -> Res<u32> {
        const LONG: i64 = 65536;
        if let Some(e) = said {
            let n = self.many(e, &within.any)?;
            return if n as i64 <= LONG { Ok(n as u32) } else { Err(Fault::new(e.at, format!("loop exceeds {LONG} iterations"))) };
        }
        let n = self.b.range(to)[1] - self.b.range(from)[0];
        if n <= LONG {
            return Ok(n.max(0) as u32);
        }
        let known = self.b.as_i(from).is_some() && self.b.as_i(to).is_some();
        Err(if known { Fault::new(at, format!("loop exceeds {LONG} iterations")) } else { Fault::new(at, "nobody can say how often this loop goes round").help("say it: `for i in 0..n most 64 { ... }`, or give the dial it goes by a range") })
    }
    #[allow(clippy::too_many_arguments)]
    fn round(&mut self, here: &mut Here, within: &Within<'t>, at: Spot, counts: Option<(&'t String, bool)>, [from, to]: [Val; 2], most: u32, test: Option<&'t Expr>, body: &'t [Stmt]) -> Res<()> {
        self.spend(4, at)?;
        if let Some((name, _)) = counts {
            if here.find(name).is_some() {
                return Err(Fault::new(at, format!("{name} already declared")));
            }
        }
        let mut changes = vec![];
        written(body, &mut changes);
        let [gives, breaks, _] = leaves(body);
        // Which numbers may go round changed.
        let mut moves: Vec<bool> = vec![];
        for (name, s) in &here.names {
            let n = match s {
                Slot::Value(v) => v.v.len(),
                Slot::Out(_, v) => v.len(),
                Slot::Port(_) => 0,
            };
            moves.resize(moves.len() + n, changes.contains(&name.as_str()));
        }
        moves.resize(moves.len() + here.given.len(), gives);
        moves.extend([gives, false, breaks]);
        let outer = here.clone();
        let no = self.b.truth(false);
        (here.skip, here.over) = (no, no);
        let before: Vec<Val> = here.lanes().into_iter().map(|v| *v).collect();

        self.b.open(Scope::Head);
        let counter = self.b.var(Kind::I32);
        let (lo, hi) = (self.b.range(from)[0], self.b.range(to)[1] - 1);
        self.b.within(counter, lo, hi.max(lo).min(self.b.range(from)[1] + most as i64));
        for ((slot, moves), before) in here.lanes().into_iter().zip(&moves).zip(&before) {
            // A row that was not written yet is not there in a round either, until that round writes it.
            if *moves && !lost(*before) {
                *slot = self.b.var(self.b.kind(*before));
            }
        }
        for (_, s) in &mut here.names {
            if let Slot::Value(v) = s {
                v.literal = None;
            }
        }
        for name in &changes {
            if let Some((_, Slot::Value(v))) = here.names.iter_mut().rev().find(|n| n.0 == *name) {
                v.whole = None;
            }
        }
        let inside: Vec<Val> = here.lanes().into_iter().map(|v| *v).collect();
        let mut go = None;
        if gives || breaks {
            let out = self.b.bin(Bin::Either, here.done, here.over);
            go = Some(self.b.un(Un::Not, out));
        }
        if let Some(test) = test {
            let t = self.truth(here, within, test)?;
            go = Some(match go {
                Some(g) => self.b.bin(Bin::Both, g, t),
                None => t,
            });
        }
        self.b.open(Scope::Body);
        let names = here.names.len();
        if let Some((name, whole)) = counts {
            let v = if whole { value(INT, vec![counter]) } else { value(FLOAT, vec![self.b.un(Un::ToF, counter)]) };
            here.names.push((name.clone(), Slot::Value(Value { whole: Some(counter), ..v })));
        }
        self.block(here, within, body)?;
        here.names.truncate(names);
        let next: Vec<Val> = here.lanes().into_iter().map(|v| *v).collect();
        let inner = self.b.close();
        let head = self.b.close();
        let surely = go.is_none() && self.b.range(from)[1] < self.b.range(to)[0];
        let (mut carries, mut after) = (vec![], before.clone());
        for k in 0..next.len() {
            if !moves[k] {
                continue;
            }
            // Written by some rounds and not by others, or by a loop that may not go round at all.
            let fresh = lost(before[k]);
            if lost(next[k]) || fresh && !surely {
                if next[k] != before[k] {
                    after[k] = MAYBE;
                }
                continue;
            }
            let kind = self.b.kind(next[k]);
            let (first, inside, left) = if fresh { (self.b.zero(kind), self.b.var(kind), self.b.var(kind)) } else { (before[k], inside[k], self.b.var(kind)) };
            carries.push(Carry { first, inside, next: next[k], after: left });
            // One that comes out as it went in goes along all the same, for the rounds may read it. `ease` takes it out again.
            if next[k] != inside {
                after[k] = left;
            }
        }
        if carries.iter().any(|c| c.next != c.inside) {
            self.b.push(Item::Loop(Box::new(Loop { counter, from, to, most, carries, head, go, body: inner })));
        }
        here.lanes().into_iter().zip(after).for_each(|(slot, v)| *slot = v);
        (here.skip, here.over) = (outer.skip, outer.over);
        for ((_, s), (_, old)) in here.names.iter_mut().zip(&outer.names) {
            if let (Slot::Value(v), Slot::Value(old)) = (s, old) {
                if v.v != old.v {
                    v.whole = None;
                }
            }
        }
        Ok(())
    }

    // ---- places that are written to

    fn width(&self, here: &Here, name: usize) -> usize {
        match &here.names[name].1 {
            Slot::Value(v) => v.v.len(),
            Slot::Out(_, v) => v.len(),
            Slot::Port(_) => 0,
        }
    }
    fn lane(&self, here: &Here, name: usize, lane: usize) -> Val {
        match &here.names[name].1 {
            Slot::Value(v) => v.v[lane],
            Slot::Out(_, v) => v[lane],
            Slot::Port(_) => NONE,
        }
    }
    fn place(&mut self, here: &Here, within: &Within<'t>, e: &'t Expr) -> Res<Place> {
        match &e.is {
            Is::Name(n) => {
                let k = here.names.iter().rposition(|x| x.0 == *n).ok_or_else(|| maybe(Fault::new(e.at, format!("undeclared variable {n}")).help(format!("`{n} := ...` makes it")), like(n, here.names.iter().map(|x| x.0.as_str()))))?;
                match &here.names[k].1 {
                    Slot::Value(v) => Ok(Place { name: k, ty: v.ty.clone(), lanes: (0..v.v.len()).collect(), moving: None }),
                    Slot::Out(..) => Err(Fault::new(e.at, format!("say which row: `{n}[i] = ...`"))),
                    Slot::Port(_) => Err(Fault::new(e.at, format!("{n} is a buffer that is read"))),
                }
            }
            Is::Index(of, k) => {
                if let Is::Name(n) = &of.is {
                    if let Some(at) = here.names.iter().rposition(|x| x.0 == *n) {
                        if let Slot::Out(p, v) = &here.names[at].1 {
                            if !within.kernel || self.row_of(here, within, k)? != self.row {
                                return Err(Fault::new(k.at, "scatter writes are forbidden: destination must use the invocation index").help("to add up by a row that is worked out, write value and row and `gather x = onto(values, rows) over N`"));
                            }
                            return Ok(Place { name: at, ty: self.ports[*p].1.clone(), lanes: (0..v.len()).collect(), moving: None });
                        }
                    }
                }
                let p = self.place(here, within, of)?;
                let (one, many) = self.parts(&p.ty, of.at)?;
                let wide = self.names.types.lanes(&one);
                let row = self.row_of(here, within, k)?;
                if let Some(j) = self.b.as_i(row) {
                    if j < 0 || j as usize >= many {
                        return Err(Fault::new(k.at, format!("constant index {j} outside [0,{many})")));
                    }
                    let from = j as usize * wide;
                    return Ok(Place { ty: one, lanes: p.lanes[from..from + wide].to_vec(), ..p });
                }
                if p.lanes.windows(2).any(|w| w[1] != w[0] + 1) {
                    return Err(Fault::new(k.at, "a row that is worked out needs numbers that lie side by side").help("name the component, or change the whole vector"));
                }
                if p.moving.is_some() {
                    return Err(Fault::new(k.at, "two rows that are worked out in one place").help("take the inner list out, change it, and put it back"));
                }
                let (zero, last) = (self.b.whole(0), self.b.whole(many as i32 - 1));
                let row = self.b.bin(Bin::IMax, row, zero);
                let row = self.b.bin(Bin::IMin, row, last);
                Ok(Place { name: p.name, ty: one, lanes: p.lanes[..wide].to_vec(), moving: Some((row, many, wide)) })
            }
            Is::Member(of, field) => {
                let p = self.place(here, within, of)?;
                let (ty, picked) = self.member(&p.ty, field, e.at)?;
                if (1..picked.len()).any(|k| picked[..k].contains(&picked[k])) {
                    return Err(Fault::new(e.at, format!(".{field} would be written twice")));
                }
                Ok(Place { ty, lanes: picked.iter().map(|k| p.lanes[*k]).collect(), ..p })
            }
            _ => Err(Fault::new(e.at, "nothing can be put there").help("a name, a field, or a row of a list")),
        }
    }
    /// What stands at a place now.
    fn taken(&mut self, here: &Here, p: &Place, at: Spot) -> Res<Value> {
        let row = |s: &Self, j: usize| -> Vec<Val> { p.lanes.iter().map(|l| s.lane(here, p.name, l + j)).collect() };
        let (many, wide) = p.moving.map_or((1, 0), |m| (m.1, m.2));
        let all: Vec<Vec<Val>> = (0..many).map(|j| row(self, j * wide)).collect();
        if all.iter().flatten().any(|v| lost(*v)) {
            return Err(Fault::new(at, "this row was not written yet"));
        }
        let v = match p.moving {
            Some((k, ..)) => self.choose(&all, k),
            None => all.concat(),
        };
        Ok(value(p.ty.clone(), v))
    }
    /// One of several, by a number; outside of them the nearest.
    fn choose(&mut self, of: &[Vec<Val>], k: Val) -> Vec<Val> {
        let mut now = of[of.len() - 1].clone();
        for j in (0..of.len() - 1).rev() {
            let edge = self.b.whole(j as i32);
            let here = self.b.bin(Bin::ILe, k, edge);
            now = of[j].iter().zip(&now).map(|(a, b)| self.b.pick(here, *a, *b)).collect();
        }
        now
    }
    /// What a list is made of, and a matrix of its columns.
    fn parts(&self, t: &Ty, at: Spot) -> Res<(Ty, usize)> {
        match t {
            Ty::List(of, n) => Ok(((**of).clone(), *n)),
            Ty::Plain(s) if s.matrix => Ok((Ty::Plain(Shape { n: s.n.isqrt(), matrix: false, ..*s }), s.n.isqrt())),
            Ty::Plain(s) if s.n > 1 => Ok((Ty::Plain(Shape { n: 1, ..*s }), s.n)),
            _ => Err(Fault::new(at, format!("{} has no rows", self.names.types.told(t)))),
        }
    }
    /// The type of `.field`, and which numbers of the whole it is.
    fn member(&self, t: &Ty, field: &str, at: Spot) -> Res<(Ty, Vec<usize>)> {
        match t {
            Ty::Record(r) => {
                let fields = &self.names.types.records[*r].1;
                let mut from = 0;
                for (name, ty) in fields {
                    let n = self.names.types.lanes(ty);
                    if name == field {
                        return Ok((ty.clone(), (from..from + n).collect()));
                    }
                    from += n;
                }
                Err(maybe(Fault::new(at, format!("unknown field {field}")), like(field, fields.iter().map(|f| f.0.as_str()))))
            }
            Ty::Plain(s) if s.n > 1 && !s.matrix && field.len() <= 4 => {
                let mut of = vec![];
                for c in field.bytes() {
                    let k = match c {
                        b'x' | b'r' => 0,
                        b'y' | b'g' => 1,
                        b'z' | b'b' => 2,
                        b'w' | b'a' => 3,
                        _ => return Err(Fault::new(at, format!("bad swizzle .{field}"))),
                    };
                    if k >= s.n {
                        return Err(Fault::new(at, format!("component .{field} out of range")));
                    }
                    of.push(k);
                }
                Ok((Ty::Plain(Shape { n: of.len(), ..*s }), of))
            }
            _ => Err(Fault::new(at, format!("invalid vector selection .{field}")).help(format!("{} has no parts of that name", self.names.types.told(t)))),
        }
    }

    // ---- expressions

    fn truth(&mut self, here: &Here, within: &Within<'t>, e: &'t Expr) -> Res<Val> {
        let v = self.expr(here, within, e, 0)?;
        if v.ty != BOOL {
            return Err(Fault::new(e.at, format!("type mismatch: expected bool, got {}", self.names.types.told(&v.ty))).help("ask a question: `x > 0`, `x != 0`"));
        }
        Ok(v.v[0])
    }
    /// The row an index means. A float is cut off, and one that is no number is the first row. `i/3` and `i%3` of a float that is known to be
    /// whole are reckoned in whole numbers, as they always were.
    fn row_of(&mut self, here: &Here, within: &Within<'t>, e: &'t Expr) -> Res<Val> {
        if let Is::Binary(op @ ("/" | "%"), a, b) = &e.is {
            if let (Is::Name(n), Is::Number(_, _, Some(by @ 1..=16_777_216))) = (&a.is, &b.is) {
                if let Some(Slot::Value(Value { whole: Some(w), ty, .. })) = here.find(n) {
                    if *ty == FLOAT {
                        let (w, by) = (*w, self.b.whole(*by as i32));
                        return Ok(self.b.bin(if *op == "/" { Bin::IDiv } else { Bin::IRem }, w, by));
                    }
                }
            }
        }
        let v = self.expr(here, within, e, 0)?;
        match (&v.ty, v.whole) {
            (_, Some(k)) => Ok(k),
            (Ty::Choice(_), _) => Ok(v.v[0]),
            (Ty::Plain(Shape { kind: Kind::I32, n: 1, .. }), _) => Ok(v.v[0]),
            (Ty::Plain(Shape { kind: Kind::F32, n: 1, unit: [0, 0], .. }), _) => Ok(self.b.un(Un::ToI, v.v[0])),
            (t, _) => Err(Fault::new(e.at, format!("a row is a number, not a {}", self.names.types.told(t)))),
        }
    }
    fn word(&mut self, c: usize, w: &str, at: Spot) -> Res<Value> {
        let words = &self.names.types.choices[c].1;
        let k = words.iter().position(|x| x == w).ok_or_else(|| maybe(Fault::new(at, format!("{} has no word {w}", self.names.types.choices[c].0)), like(w, words.iter().map(String::as_str))))?;
        let k = self.b.whole(k as i32);
        Ok(value(Ty::Choice(c), vec![k]))
    }
    /// A record out of a buffer.
    fn loaded(&mut self, port: usize, row: Val) -> Value {
        let ty = self.ports[port].1.clone();
        let v = self
            .names
            .types
            .kinds(&ty)
            .into_iter()
            .enumerate()
            .map(|(lane, kind)| {
                let x = self.b.load(port as u16, lane as u16, row);
                match kind {
                    Kind::F32 => x,
                    Kind::I32 => self.b.un(Un::ToI, x),
                    Kind::Bool => {
                        let zero = self.b.number(0.);
                        self.b.bin(Bin::Ne, x, zero)
                    }
                }
            })
            .collect();
        value(ty, v)
    }
    fn expr(&mut self, here: &Here, within: &Within<'t>, e: &'t Expr, deep: usize) -> Res<Value> {
        self.spend(1, e.at)?;
        if deep > 128 {
            return Err(Fault::new(e.at, "expression too deep"));
        }
        let d = deep + 1;
        match &e.is {
            Is::Number(x, unit, whole) => {
                let v = self.b.number(*x);
                let k = whole.and_then(|k| i32::try_from(k).ok()).map(|k| self.b.whole(k));
                Ok(Value { literal: *whole, whole: k, ..value(Ty::Plain(Shape { unit: *unit, ..NUMBER }), vec![v]) })
            }
            Is::Truth(x) => {
                let v = self.b.truth(*x);
                Ok(value(BOOL, vec![v]))
            }
            Is::Name(n) => {
                match here.find(n) {
                    Some(Slot::Value(v)) => return Ok(v.clone()),
                    Some(Slot::Port(_)) => return Err(Fault::new(e.at, format!("{n} is a buffer: say which row, `{n}[i]`"))),
                    Some(Slot::Out(..)) => return Err(Fault::new(e.at, format!("{n} cannot be both an input and an output"))),
                    None => (),
                }
                if let Some((_, Bound::Many(k))) = within.any.iter().find(|a| a.0 == n) {
                    let (v, w) = (self.b.number(*k as f32), self.b.whole(*k as i32));
                    return Ok(Value { literal: Some(*k), whole: Some(w), ..value(FLOAT, vec![v]) });
                }
                if let Some(c) = self.names.constants.get(n.as_str()).copied() {
                    if self.stack.contains(&n.as_str()) {
                        return Err(Fault::new(c.at, format!("{n} is made of itself")));
                    }
                    self.stack.push(&c.name);
                    let alone = self.start(vec![], vec![]);
                    // What the names of a caller stand for is nothing to it.
                    let v = self.expr(&alone, &Within { any: vec![], result: None, kernel: false }, &c.value, d);
                    self.stack.pop();
                    let v = v?;
                    if v.v.iter().any(|v| !self.b.op(*v).fixed()) {
                        return Err(Fault::new(c.at, format!("{n} is no constant")).help("a dial is what may be turned"));
                    }
                    return Ok(v);
                }
                // A function of nothing is a number that goes by a name.
                if let Some(f) = self.names.functions.get(n.as_str()).copied().filter(|f| f.params.is_empty()) {
                    return self.call(f, vec![], e.at);
                }
                let near = like(n, here.names.iter().map(|x| x.0.as_str()).chain(self.names.known()));
                Err(maybe(Fault::new(e.at, format!("unknown variable {n}")), near))
            }
            Is::Unary(sign, a) => {
                let v = self.expr(here, within, a, d)?;
                match (sign, &v.ty) {
                    ('!', t) if *t == BOOL => {
                        let n = self.b.un(Un::Not, v.v[0]);
                        Ok(value(BOOL, vec![n]))
                    }
                    ('+', Ty::Plain(s)) if s.kind != Kind::Bool => Ok(v),
                    ('-', Ty::Plain(s)) if s.kind != Kind::Bool => {
                        let f = if s.kind == Kind::F32 { Un::Neg } else { Un::INeg };
                        let out = v.v.iter().map(|x| self.b.un(f, *x)).collect();
                        let whole = v.whole.map(|w| self.b.un(Un::INeg, w));
                        Ok(Value { literal: v.literal.map(|k| -k), whole, ..value(v.ty.clone(), out) })
                    }
                    (sign, _) => Err(Fault::new(e.at, format!("invalid operand to {sign}"))),
                }
            }
            Is::Binary(op, a, b) => {
                let x = self.expr(here, within, a, d)?;
                let y = self.expr(here, within, b, d)?;
                self.binary(op, x, y, e.at)
            }
            Is::Member(of, field) => {
                if let Is::Name(n) = &of.is {
                    if here.find(n).is_none() {
                        if let Some(c) = self.names.choices.get(n.as_str()) {
                            return self.word(*c, field, e.at);
                        }
                    }
                }
                let v = self.expr(here, within, of, d)?;
                let (ty, lanes) = self.member(&v.ty, field, e.at)?;
                Ok(value(ty, lanes.into_iter().map(|k| v.v[k]).collect()))
            }
            Is::Index(of, k) => {
                if let Is::Name(n) = &of.is {
                    match here.find(n) {
                        Some(Slot::Port(p)) => {
                            let p = *p;
                            let row = self.row_of(here, within, k)?;
                            if let (Some(j), Some(len)) = (self.b.as_i(row), self.ports[p].0.len) {
                                if j < 0 || j as usize >= len {
                                    return Err(Fault::new(k.at, format!("constant index {j} outside [0,{len})")));
                                }
                            }
                            return Ok(self.loaded(p, row));
                        }
                        Some(Slot::Out(..)) => return Err(Fault::new(e.at, format!("{n} cannot be both an input and an output")).help("keep what you write under a name of its own and read that")),
                        _ => (),
                    }
                }
                let v = self.expr(here, within, of, d)?;
                let (one, many) = self.parts(&v.ty, of.at)?;
                let wide = self.names.types.lanes(&one);
                let row = self.row_of(here, within, k)?;
                if let Some(j) = self.b.as_i(row) {
                    if j < 0 || j as usize >= many {
                        return Err(Fault::new(k.at, format!("constant index {j} outside [0,{many})")));
                    }
                    let from = j as usize * wide;
                    return Ok(value(one, v.v[from..from + wide].to_vec()));
                }
                let all: Vec<Vec<Val>> = v.v.chunks_exact(wide).map(<[Val]>::to_vec).collect();
                let v = self.choose(&all, row);
                Ok(value(one, v))
            }
            Is::List(t, of, _) => {
                let ty = self.ty(t, &within.any)?;
                let Ty::List(one, many) = &ty else { return Err(Fault::new(e.at, "expected [N]T{...}")) };
                if of.is_empty() {
                    let v = self.names.types.kinds(&ty).into_iter().map(|k| self.b.zero(k)).collect();
                    return Ok(value(ty.clone(), v));
                }
                if of.len() != *many {
                    return Err(Fault::new(e.at, format!("expected {many} elements, got {}", of.len())));
                }
                let mut v = vec![];
                for x in of {
                    let one_of = self.expr(here, within, x, d)?;
                    v.extend(self.turned(one_of, one, x.at)?.v);
                }
                Ok(value(ty.clone(), v))
            }
            Is::Record(name, said) => {
                let r = *self.names.records.get(name.as_str()).ok_or_else(|| maybe(Fault::new(e.at, format!("no struct {name}")), like(name, self.names.records.keys().copied())))?;
                let fields = &self.names.types.records[r].1;
                if let Some((f, x)) = said.iter().find(|(f, _)| !fields.iter().any(|o| o.0 == *f)) {
                    return Err(maybe(Fault::new(x.at, format!("{name} has no field {f}")), like(f, fields.iter().map(|f| f.0.as_str()))));
                }
                let mut v = vec![];
                for (field, ty) in fields {
                    let mut one = said.iter().filter(|(f, _)| f == field);
                    match (one.next(), one.next()) {
                        (Some((_, x)), None) => {
                            let got = self.expr(here, within, x, d)?;
                            v.extend(self.turned(got, ty, x.at)?.v);
                        }
                        (None, _) => v.extend(self.names.types.kinds(ty).into_iter().map(|k| self.b.zero(k))),
                        (_, Some((f, x))) => return Err(Fault::new(x.at, format!("{f} twice"))),
                    }
                }
                Ok(value(Ty::Record(r), v))
            }
            Is::Call(name, args) => self.called(here, within, name, args, e.at, d),
        }
    }
    fn called(&mut self, here: &Here, within: &Within<'t>, name: &'t str, args: &'t [Expr], at: Spot, d: usize) -> Res<Value> {
        let own = self.names.functions.contains_key(name);
        if name == "len" && !own {
            let [one] = args else { return Err(Fault::new(at, "len(BUFFER) or len(LIST)")) };
            let port = if let Is::Name(n) = &one.is { here.find(n).and_then(|s| if let Slot::Port(p) | Slot::Out(p, _) = s { Some(*p) } else { None }) } else { None };
            let k = match port {
                Some(p) => match self.ports[p].0.len {
                    Some(n) => self.b.whole(n as i32),
                    None => return Err(Fault::new(at, "how many rows this buffer has is not known when the module is read").help("say it where it is taken: `Buffer<T, 256>`, or count to a constant")),
                },
                None => {
                    let v = self.expr(here, within, one, d)?;
                    let n = self.parts(&v.ty, one.at)?.1;
                    self.b.whole(n as i32)
                }
            };
            return Ok(Value { whole: Some(k), ..value(INT, vec![k]) });
        }
        let word = BUILT_IN.contains(&name) || LATER.contains(&name) || plain(name).is_some() || self.names.records.contains_key(name) || self.names.choices.contains_key(name);
        if own || !word {
            let f = *self.names.functions.get(name).ok_or_else(|| maybe(Fault::new(at, format!("no function {name}")), like(name, self.names.known().chain(BUILT_IN).chain(LATER))))?;
            let mut given = vec![];
            for (k, a) in args.iter().enumerate() {
                let buffer = f.params.get(k).is_some_and(|p| matches!(p.ty, TypeName::Buffer(..)));
                let port = if let (true, Is::Name(n)) = (buffer, &a.is) { here.find(n) } else { None };
                given.push(match port {
                    Some(Slot::Port(p)) => Given::Port(*p),
                    _ => Given::Value(self.expr(here, within, a, d)?),
                });
            }
            return self.call(f, given, at);
        }
        let v = args.iter().map(|a| self.expr(here, within, a, d)).collect::<Res<Vec<_>>>()?;
        if let Some(ty) = plain(name) {
            return self.made(ty, name, v, at);
        }
        if let Some(r) = self.names.records.get(name) {
            let fields = &self.names.types.records[*r].1;
            if fields.len() != v.len() {
                return Err(Fault::new(at, "wrong field count in struct constructor").help(format!("{name}({})", fields.iter().map(|f| f.0.as_str()).collect::<Vec<_>>().join(", "))));
            }
            let mut out = vec![];
            for ((x, (_, ty)), a) in v.into_iter().zip(fields).zip(args) {
                out.extend(self.turned(x, ty, a.at)?.v);
            }
            return Ok(value(Ty::Record(*r), out));
        }
        if let Some(c) = self.names.choices.get(name) {
            // A number out of a buffer: one that is no word is the nearest that is.
            let [x] = &v[..] else { return Err(Fault::new(at, format!("{name}(NUMBER)"))) };
            let k = match (&x.ty, x.whole) {
                (_, Some(k)) => k,
                (Ty::Plain(Shape { kind: Kind::I32, n: 1, .. }), _) => x.v[0],
                (Ty::Plain(Shape { kind: Kind::F32, n: 1, .. }), _) => self.b.un(Un::ToI, x.v[0]),
                _ => return Err(Fault::new(at, format!("{name}(NUMBER)"))),
            };
            let last = self.names.types.choices[*c].1.len() as i32 - 1;
            let (zero, last) = (self.b.whole(0), self.b.whole(last));
            let k = self.b.bin(Bin::IMax, k, zero);
            let k = self.b.bin(Bin::IMin, k, last);
            return Ok(value(Ty::Choice(*c), vec![k]));
        }
        self.built_in(name, v, at)
    }
    /// `vec3(...)`, `mat2(...)`, `int(x)`, `float(k)`.
    fn made(&mut self, ty: Ty, name: &str, args: Vec<Value>, at: Spot) -> Res<Value> {
        let Ty::Plain(shape) = ty else { unreachable!("only plain types have such names") };
        if shape.n == 1 {
            let [x] = &args[..] else { return Err(Fault::new(at, format!("{name}(NUMBER)"))) };
            let v = x.v.first().copied().filter(|_| x.v.len() == 1).ok_or_else(|| Fault::new(at, format!("{name} takes one number")))?;
            let (kind, unit) = match &x.ty {
                Ty::Choice(_) => (Kind::I32, [0, 0]),
                Ty::Plain(s) => (s.kind, s.unit),
                _ => return Err(Fault::new(at, format!("{name} takes one number"))),
            };
            return Ok(match (shape.kind, kind) {
                (Kind::I32, Kind::F32) if unit != [0, 0] => return Err(Fault::new(at, "expected dimensionless input").help("divide by 1mm or 1s first")),
                (Kind::I32, _) => {
                    let k = match (x.whole, kind) {
                        (Some(k), _) => k,
                        (_, Kind::F32) => self.b.un(Un::ToI, v),
                        (_, Kind::Bool) => self.b.un(Un::Count, v),
                        _ => v,
                    };
                    Value { whole: Some(k), literal: x.literal, ..value(INT, vec![k]) }
                }
                (Kind::F32, kind) => {
                    let v = match kind {
                        Kind::F32 => v,
                        Kind::I32 => self.b.un(Un::ToF, v),
                        Kind::Bool => {
                            let n = self.b.un(Un::Count, v);
                            self.b.un(Un::ToF, n)
                        }
                    };
                    Value { whole: x.whole, ..value(Ty::Plain(shape), vec![v]) }
                }
                (Kind::Bool, Kind::Bool) => x.clone(),
                (Kind::Bool, _) => return Err(Fault::new(at, "ask a question: `x != 0`")),
            });
        }
        if args.is_empty() {
            return Err(Fault::new(at, format!("expected {} components", shape.n)));
        }
        let mut out = vec![];
        let mut unit = None;
        for x in args {
            let x = if shape.kind == Kind::F32 { self.floated(x) } else if x.literal.is_some() { self.turned(x, &INT, at)? } else { x };
            match &x.ty {
                Ty::Plain(s) if s.kind == shape.kind => {
                    if *unit.get_or_insert(s.unit) != s.unit {
                        return Err(Fault::new(at, "incompatible vector component units"));
                    }
                }
                Ty::Plain(s) if s.kind == Kind::F32 => return Err(Fault::new(at, "a float is no int by itself").help("int(x) says which one it becomes")),
                _ => return Err(Fault::new(at, "incompatible vector component units")),
            }
            out.extend(x.v);
        }
        if out.len() == 1 {
            let x = out[0];
            out = if shape.matrix {
                let zero = self.b.number(0.);
                (0..shape.n).map(|i| if i % (shape.n.isqrt() + 1) == 0 { x } else { zero }).collect()
            } else {
                vec![x; shape.n]
            };
        }
        if out.len() != shape.n {
            return Err(Fault::new(at, format!("expected {} components", shape.n)));
        }
        Ok(value(Ty::Plain(Shape { unit: unit.unwrap_or([0, 0]), ..shape }), out))
    }

    /// Two numbers of one kind: a whole one beside a float is a float, a plain one is whatever the other is.
    fn meet(&mut self, a: Value, b: Value, at: Spot) -> Res<(Value, Value, Shape, Shape)> {
        let kind = |v: &Value| if let Ty::Plain(s) = &v.ty { Some(s.kind) } else { None };
        let (a, b) = match (kind(&a), kind(&b)) {
            (Some(Kind::I32), Some(Kind::F32)) if b.literal.is_some() => {
                let b = self.turned(b, &INT, at)?;
                (a, b)
            }
            (Some(Kind::F32), Some(Kind::I32)) if a.literal.is_some() => (self.turned(a, &INT, at)?, b),
            (Some(Kind::I32), Some(Kind::F32)) => (self.floated(a), b),
            (Some(Kind::F32), Some(Kind::I32)) => {
                let b = self.floated(b);
                (a, b)
            }
            _ => (a, b),
        };
        match (&a.ty, &b.ty) {
            (Ty::Plain(x), Ty::Plain(y)) if x.kind != Kind::Bool && y.kind != Kind::Bool => {
                let (x, y) = (*x, *y);
                Ok((a, b, x, y))
            }
            _ => Err(Fault::new(at, "numeric operands required").help(format!("{} and {}", self.names.types.told(&a.ty), self.names.types.told(&b.ty)))),
        }
    }
    fn common(&self, a: Shape, b: Shape, at: Spot) -> Res<Shape> {
        if a.n == 1 {
            return Ok(b);
        }
        if b.n == 1 || a.n == b.n && a.matrix == b.matrix {
            return Ok(a);
        }
        Err(Fault::new(at, "incompatible dimensions").help(format!("{} and {}", self.names.types.told(&Ty::Plain(a)), self.names.types.told(&Ty::Plain(b)))))
    }
    /// Component by component; one number goes with every component.
    fn pairs(&mut self, f: Bin, a: &[Val], b: &[Val]) -> Vec<Val> {
        let one = |v: &[Val], k: usize| v[if v.len() == 1 { 0 } else { k }];
        (0..a.len().max(b.len())).map(|k| self.b.bin(f, one(a, k), one(b, k))).collect()
    }
    fn binary(&mut self, op: &str, x: Value, y: Value, at: Spot) -> Res<Value> {
        if op == "&&" || op == "||" {
            if x.ty != BOOL || y.ty != BOOL {
                return Err(Fault::new(at, format!("type mismatch: `{op}` stands between two bools")));
            }
            let v = self.b.bin(if op == "&&" { Bin::Both } else { Bin::Either }, x.v[0], y.v[0]);
            return Ok(value(BOOL, vec![v]));
        }
        let numbers = |t: &Ty| matches!(t, Ty::Plain(s) if s.kind != Kind::Bool);
        if (op == "==" || op == "!=") && !(numbers(&x.ty) && numbers(&y.ty)) {
            if x.ty != y.ty {
                return Err(Fault::new(at, format!("type mismatch: {} and {} are never the same", self.names.types.told(&x.ty), self.names.types.told(&y.ty))));
            }
            let mut same = self.b.truth(true);
            for (k, kind) in self.names.types.kinds(&x.ty).into_iter().enumerate() {
                let one = match kind {
                    Kind::F32 => self.b.bin(Bin::Eq, x.v[k], y.v[k]),
                    Kind::I32 => self.b.bin(Bin::IEq, x.v[k], y.v[k]),
                    Kind::Bool => {
                        let differ = self.b.bin(Bin::Differ, x.v[k], y.v[k]);
                        self.b.un(Un::Not, differ)
                    }
                };
                same = self.b.bin(Bin::Both, same, one);
            }
            if op == "!=" {
                same = self.b.un(Un::Not, same);
            }
            return Ok(value(BOOL, vec![same]));
        }
        if op == "%" {
            return self.built_in("mod", vec![x, y], at);
        }
        let (literal, whole) = (x.literal.zip(y.literal), x.whole.zip(y.whole));
        let (a, b, s, t) = self.meet(x, y, at)?;
        let float = s.kind == Kind::F32;
        if op == "*" && (s.matrix || t.matrix) && s.n > 1 && t.n > 1 {
            return self.product(&a, &b, s, t, at);
        }
        let mut out = self.common(s, t, at)?;
        let f = match (op, float) {
            ("+", true) => Bin::Add,
            ("-", true) => Bin::Sub,
            ("*", true) => Bin::Mul,
            ("/", true) => Bin::Div,
            ("+", false) => Bin::IAdd,
            ("-", false) => Bin::ISub,
            ("*", false) => Bin::IMul,
            ("/", false) => Bin::IDiv,
            ("<", true) => Bin::Lt,
            ("<=", true) => Bin::Le,
            (">", true) => Bin::Gt,
            (">=", true) => Bin::Ge,
            ("==", true) => Bin::Eq,
            ("!=", true) => Bin::Ne,
            ("<" | ">", false) => Bin::ILt,
            ("<=" | ">=", false) => Bin::ILe,
            ("==", false) => Bin::IEq,
            ("!=", false) => Bin::INe,
            _ => return Err(Fault::new(at, "unknown operator")),
        };
        if op == "*" || op == "/" {
            out.unit = self.units(s.unit, t.unit, op == "/", at)?;
        } else if s.unit != t.unit {
            return Err(Fault::new(at, "unit mismatch").help(format!("{} and {}", self.names.types.told(&Ty::Plain(s)), self.names.types.told(&Ty::Plain(t)))));
        }
        if matches!(op, "<" | "<=" | ">" | ">=" | "==" | "!=") {
            if out.n != 1 {
                return Err(Fault::new(at, "comparison requires two scalars").help("compare lengths, or one component"));
            }
            // Whole numbers know only `less`: the other way round says the rest.
            let v = if !float && op.starts_with('>') { self.b.bin(f, b.v[0], a.v[0]) } else { self.b.bin(f, a.v[0], b.v[0]) };
            return Ok(value(BOOL, vec![v]));
        }
        let v = self.pairs(f, &a.v, &b.v);
        let literal = literal.and_then(|(a, b)| match op {
            "+" => a.checked_add(b),
            "-" => a.checked_sub(b),
            "*" => a.checked_mul(b),
            _ => a.checked_rem(b).filter(|r| *r == 0).map(|_| a / b),
        });
        let whole = if out.n != 1 || out.unit != [0, 0] {
            None
        } else if !float {
            Some(v[0])
        } else {
            whole.and_then(|(a, b)| {
                Some(match op {
                    "+" => self.b.bin(Bin::IAdd, a, b),
                    "-" => self.b.bin(Bin::ISub, a, b),
                    // What may go round at 2^31 is reckoned as the float it is written as. Rows are counted to 2^24.
                    "*" => {
                        let [p, q] = [a, b].map(|v| self.b.range(v).into_iter().map(|x| x.clamp(-(1 << 24), 1 << 24).abs()).max().unwrap_or(0));
                        if p * q > i32::MAX as i64 {
                            return None;
                        }
                        self.b.bin(Bin::IMul, a, b)
                    }
                    _ => return None,
                })
            })
        };
        Ok(Value { ty: Ty::Plain(out), v, literal, whole })
    }
    fn units(&self, a: [i16; 2], b: [i16; 2], divide: bool, at: Spot) -> Res<[i16; 2]> {
        let mut v = a;
        for (k, r) in v.iter_mut().enumerate() {
            *r += if divide { -b[k] } else { b[k] };
            if r.abs() > 64 {
                return Err(Fault::new(at, "unit exponent exceeds 64"));
            }
        }
        Ok(v)
    }
    fn product(&mut self, a: &Value, b: &Value, s: Shape, t: Shape, at: Spot) -> Res<Value> {
        let side = |s: Shape| if s.matrix { s.n.isqrt() } else { s.n };
        let n = side(s);
        if n != side(t) {
            return Err(Fault::new(at, "matrix product dimensions disagree"));
        }
        let rows = if s.matrix { n } else { 1 };
        let cols = if t.matrix { n } else { 1 };
        let unit = self.units(s.unit, t.unit, false, at)?;
        let mut v = Vec::with_capacity(rows * cols);
        for col in 0..cols {
            for row in 0..rows {
                let mut total = self.b.bin(Bin::Mul, a.v[row], b.v[col * n]);
                for k in 1..n {
                    let p = self.b.bin(Bin::Mul, a.v[k * rows + row], b.v[col * n + k]);
                    total = self.b.bin(Bin::Add, total, p);
                }
                v.push(total);
            }
        }
        Ok(value(Ty::Plain(Shape { kind: Kind::F32, n: rows * cols, matrix: rows > 1 && cols > 1, unit }), v))
    }

    /// The words of the language. Each comes to the same instructions in the same order as by `field::lower`, or bits would differ.
    fn built_in(&mut self, name: &str, args: Vec<Value>, at: Spot) -> Res<Value> {
        let wrong = || Fault::new(at, format!("wrong arguments for {name}"));
        if name == "select" {
            let mut it = args.into_iter();
            let (Some(c), Some(a), Some(b), None) = (it.next(), it.next(), it.next(), it.next()) else { return Err(wrong()) };
            if c.ty != BOOL {
                return Err(Fault::new(at, "type mismatch: select asks a bool first"));
            }
            let (a, b) = if a.ty == b.ty {
                (a, b)
            } else if a.literal.is_some() && b.ty == INT || a.ty == INT && b.literal.is_none() {
                let a = self.turned(a, &b.ty, at)?;
                (a, b)
            } else {
                let b = self.turned(b, &a.ty, at)?;
                (a, b)
            };
            let v = a.v.iter().zip(&b.v).map(|(x, y)| self.b.pick(c.v[0], *x, *y)).collect();
            return Ok(value(a.ty, v));
        }
        if name == "sum" {
            let [x] = &args[..] else { return Err(wrong()) };
            let (one, _) = self.parts(&x.ty, at)?;
            let Ty::Plain(s) = one else { return Err(wrong()) };
            let f = match s.kind {
                Kind::F32 => Bin::Add,
                Kind::I32 => Bin::IAdd,
                Kind::Bool => return Err(wrong()),
            };
            let mut rows = x.v.chunks_exact(s.n);
            let mut now = rows.next().ok_or_else(wrong)?.to_vec();
            for r in rows {
                now = self.pairs(f, &now, r);
            }
            return Ok(value(Ty::Plain(s), now));
        }
        if name == "_axdial" {
            let said = |s: &Self, v: &Value| v.v.first().and_then(|v| s.b.as_f(*v));
            let [k, v] = &args[..] else { return Err(wrong()) };
            let (Some(k), Some(_)) = (said(self, k), said(self, v)) else { return Err(wrong()) };
            let v = self.b.leaf(Op::Dial(k as u16), Kind::F32);
            return Ok(value(FLOAT, vec![v]));
        }
        // From here on everything takes numbers.
        let mut shapes = vec![];
        for a in &args {
            match &a.ty {
                Ty::Plain(s) if s.kind != Kind::Bool => shapes.push(*s),
                t => return Err(Fault::new(at, format!("{name} takes numbers, not {}", self.names.types.told(t)))),
            }
        }
        let ints = shapes.iter().any(|s| s.kind == Kind::I32) && args.iter().zip(&shapes).all(|(a, s)| s.kind == Kind::I32 || a.literal.is_some());
        if ints && matches!(name, "abs" | "min" | "max" | "clamp" | "sign" | "mod") {
            return self.whole_numbers(name, args, at);
        }
        let args: Vec<Value> = args.into_iter().map(|a| self.floated(a)).collect();
        let shapes: Vec<Shape> = args.iter().map(|a| if let Ty::Plain(s) = a.ty { s } else { NUMBER }).collect();
        // There a product of two matrices would be meant, which is no use to anybody.
        let grid = match name {
            "mod" | "mix" | "lerp" => shapes.last().is_some_and(|s| s.matrix),
            "smoothstep" | "asin" | "acos" => shapes.iter().any(|s| s.matrix),
            _ => false,
        };
        if grid {
            return Err(Fault::new(at, format!("{name} takes no matrix there")).help("say it for each column"));
        }
        let none = |s: Shape| if s.unit == [0, 0] { Ok(()) } else { Err(Fault::new(at, "expected dimensionless input").help("divide by 1mm or 1s first")) };
        let same = |a: Shape, b: Shape| if a.unit == b.unit { Ok(()) } else { Err(Fault::new(at, "unit mismatch")) };
        let one = |f: Un, l: &mut Self| -> Vec<Val> { args[0].v.iter().map(|v| l.b.un(f, *v)).collect() };
        let simple = match name {
            "abs" => Some(Un::Abs),
            "floor" => Some(Un::Floor),
            "ceil" => Some(Un::Ceil),
            "fract" => Some(Un::Fract),
            "sqrt" => Some(Un::Sqrt),
            "sin" => Some(Un::Sin),
            "cos" => Some(Un::Cos),
            "exp" => Some(Un::Exp),
            "log" => Some(Un::Log),
            "atan" => Some(Un::Atan),
            _ => None,
        };
        match (name, &args[..], &shapes[..]) {
            (_, [_], [s]) if simple.is_some() => {
                let f = simple.unwrap();
                let mut s = *s;
                match f {
                    Un::Abs => (),
                    Un::Sqrt => {
                        if s.unit.iter().any(|p| p % 2 != 0) {
                            return Err(Fault::new(at, "sqrt needs even unit exponents"));
                        }
                        s.unit = s.unit.map(|p| p / 2);
                    }
                    _ => none(s)?,
                }
                let v = one(f, &mut *self);
                Ok(value(Ty::Plain(s), v))
            }
            ("min" | "max" | "pow" | "atan2", [a, b], [s, t]) => {
                let mut out = self.common(*s, *t, at)?;
                if name == "pow" {
                    if s.unit != [0, 0] || t.unit != [0, 0] {
                        return Err(Fault::new(at, "pow needs dimensionless operands"));
                    }
                } else {
                    same(*s, *t)?;
                }
                let f = match name {
                    "min" => Bin::Min,
                    "max" => Bin::Max,
                    "pow" => Bin::Pow,
                    _ => {
                        out.unit = [0, 0];
                        Bin::Atan2
                    }
                };
                let v = self.pairs(f, &a.v, &b.v);
                Ok(value(Ty::Plain(out), v))
            }
            ("dot", [a, b], [s, t]) => {
                let (v, unit) = self.dot(a, b, *s, *t, at)?;
                Ok(value(Ty::Plain(Shape { unit, ..NUMBER }), vec![v]))
            }
            ("cross", [a, b], [s, t]) if s.n == 3 && t.n == 3 => {
                let unit = self.units(s.unit, t.unit, false, at)?;
                let spin = |v: &[Val], n: usize| -> Vec<Val> { (0..3).map(|i| v[(i + n) % 3]).collect() };
                let p = self.pairs(Bin::Mul, &spin(&a.v, 1), &spin(&b.v, 2));
                let q = self.pairs(Bin::Mul, &spin(&a.v, 2), &spin(&b.v, 1));
                let v = self.pairs(Bin::Sub, &p, &q);
                Ok(value(Ty::Plain(Shape { unit, ..*s }), v))
            }
            ("distance", [a, b], [s, t]) => {
                if s != t {
                    return Err(Fault::new(at, "distance needs two of one kind"));
                }
                let d = value(a.ty.clone(), self.pairs(Bin::Sub, &a.v, &b.v));
                let (v, _) = self.dot(&d, &d, *s, *s, at)?;
                let v = self.b.un(Un::Sqrt, v);
                Ok(value(Ty::Plain(Shape { unit: s.unit, ..NUMBER }), vec![v]))
            }
            ("length" | "normalize", [a], [s]) => {
                let (v, _) = self.dot(a, a, *s, *s, at)?;
                let len = self.b.un(Un::Sqrt, v);
                if name == "length" {
                    return Ok(value(Ty::Plain(Shape { unit: s.unit, ..NUMBER }), vec![len]));
                }
                let v = self.pairs(Bin::Div, &a.v, &[len]);
                Ok(value(Ty::Plain(Shape { unit: [0, 0], ..*s }), v))
            }
            ("saturate", [a], [s]) => {
                none(*s)?;
                let v = self.saturate(&a.v);
                Ok(value(a.ty.clone(), v))
            }
            ("clamp", [a, b, c], [s, t, u]) => {
                same(*s, *t)?;
                same(*s, *u)?;
                let out = self.common(self.common(*s, *t, at)?, *u, at)?;
                let x = self.pairs(Bin::Max, &a.v, &b.v);
                let v = self.pairs(Bin::Min, &x, &c.v);
                Ok(value(Ty::Plain(out), v))
            }
            ("mix" | "lerp", [a, b, t], [s, u, w]) => {
                if w.unit != [0, 0] {
                    return Err(Fault::new(at, "mix weight must be dimensionless"));
                }
                same(*s, *u)?;
                let out = self.common(*s, self.common(self.common(*u, *s, at)?, *w, at)?, at)?;
                let dx = self.pairs(Bin::Sub, &b.v, &a.v);
                let part = self.pairs(Bin::Mul, &dx, &t.v);
                let v = self.pairs(Bin::Add, &a.v, &part);
                Ok(value(Ty::Plain(out), v))
            }
            ("smoothstep", [lo, hi, x], [s, t, u]) => {
                same(*s, *u)?;
                same(*t, *u)?;
                let out = self.common(self.common(*u, *s, at)?, *t, at)?;
                let d = self.pairs(Bin::Sub, &x.v, &lo.v);
                let w = self.pairs(Bin::Sub, &hi.v, &lo.v);
                let ratio = self.pairs(Bin::Div, &d, &w);
                let t = self.saturate(&ratio);
                let t2 = self.pairs(Bin::Mul, &t, &t);
                let (two, three) = (self.b.number(2.), self.b.number(3.));
                let twice = self.pairs(Bin::Mul, &t, &[two]);
                let slope = self.pairs(Bin::Sub, &[three], &twice);
                let v = self.pairs(Bin::Mul, &t2, &slope);
                Ok(value(Ty::Plain(Shape { unit: [0, 0], ..out }), v))
            }
            ("step", [a, b], [s, t]) => {
                same(*s, *t).map_err(|_| Fault::new(at, "step needs matching units"))?;
                let out = Shape { unit: [0, 0], ..self.common(*s, *t, at)? };
                let v = self.pairs(Bin::Ge, &b.v, &a.v).into_iter().map(|c| self.counted(c)).collect();
                Ok(value(Ty::Plain(out), v))
            }
            ("mod", [a, b], [s, t]) => {
                same(*s, *t)?;
                let out = self.common(*s, *t, at)?;
                let q = self.pairs(Bin::Div, &a.v, &b.v);
                let f: Vec<Val> = q.iter().map(|q| self.b.un(Un::Floor, *q)).collect();
                let p = self.pairs(Bin::Mul, &f, &b.v);
                let v = self.pairs(Bin::Sub, &a.v, &p);
                Ok(value(Ty::Plain(out), v))
            }
            ("hash", [a, more @ ..], [s, ..]) if s.n == 1 && more.len() < 2 => {
                shapes.iter().try_for_each(|s| none(*s))?;
                let b = match more {
                    [b] if b.v.len() == 1 => b.v[0],
                    [] => self.b.number(0.),
                    _ => return Err(wrong()),
                };
                let v = self.b.bin(Bin::Hash, a.v[0], b);
                Ok(value(FLOAT, vec![v]))
            }
            ("dice", [at_, own], [s, t]) if s.n == 3 && !s.matrix && t.n == 1 => {
                none(*s)?;
                none(*t)?;
                let of = [at_.v[0], at_.v[1], at_.v[2], own.v[0]];
                let v = (0..3).map(|k| self.b.dice(k, of)).collect();
                Ok(value(at_.ty.clone(), v))
            }
            ("round", [a], [s]) => {
                none(*s)?;
                let half = self.b.number(0.5);
                let t = self.pairs(Bin::Add, &a.v, &[half]);
                let v = t.iter().map(|t| self.b.un(Un::Floor, *t)).collect();
                Ok(value(a.ty.clone(), v))
            }
            ("sign", [a], [s]) => {
                let zero = self.b.number(0.);
                let mut v = vec![];
                for x in &a.v {
                    let more = self.b.bin(Bin::Gt, *x, zero);
                    let less = self.b.bin(Bin::Lt, *x, zero);
                    let (more, less) = (self.counted(more), self.counted(less));
                    v.push(self.b.bin(Bin::Sub, more, less));
                }
                Ok(value(Ty::Plain(Shape { unit: [0, 0], ..*s }), v))
            }
            ("asin" | "acos", [a], [s]) => {
                none(*s)?;
                let (zero, unit) = (self.b.number(0.), self.b.number(1.));
                let square = self.pairs(Bin::Mul, &a.v, &a.v);
                let rest = self.pairs(Bin::Sub, &[unit], &square);
                let rest = self.pairs(Bin::Max, &rest, &[zero]);
                let other: Vec<Val> = rest.iter().map(|r| self.b.un(Un::Sqrt, *r)).collect();
                let v = if name == "asin" { self.pairs(Bin::Atan2, &a.v, &other) } else { self.pairs(Bin::Atan2, &other, &a.v) };
                Ok(value(a.ty.clone(), v))
            }
            ("reflect", [v, n], [s, t]) => {
                none(*t)?;
                let (d, _) = self.dot(v, n, *s, *t, at)?;
                let two = self.b.number(2.);
                let twice = self.b.bin(Bin::Mul, two, d);
                let back = self.pairs(Bin::Mul, &n.v, &[twice]);
                let out = self.pairs(Bin::Sub, &v.v, &back);
                Ok(value(v.ty.clone(), out))
            }
            ("tan", [_], [s]) => {
                none(*s)?;
                let (sin, cos) = (one(Un::Sin, &mut *self), one(Un::Cos, &mut *self));
                let v = self.pairs(Bin::Div, &sin, &cos);
                Ok(value(Ty::Plain(*s), v))
            }
            ("isnan", [a], [s]) if s.n == 1 => {
                let v = self.b.bin(Bin::Ne, a.v[0], a.v[0]);
                Ok(value(BOOL, vec![v]))
            }
            _ => Err(wrong()),
        }
    }
    /// A truth as 0 or 1 among floats.
    fn counted(&mut self, c: Val) -> Val {
        let n = self.b.un(Un::Count, c);
        self.b.un(Un::ToF, n)
    }
    fn saturate(&mut self, v: &[Val]) -> Vec<Val> {
        let (zero, one) = (self.b.number(0.), self.b.number(1.));
        let lower = self.pairs(Bin::Max, &[zero], v);
        self.pairs(Bin::Min, &[one], &lower)
    }
    fn dot(&mut self, a: &Value, b: &Value, s: Shape, t: Shape, at: Spot) -> Res<(Val, [i16; 2])> {
        if s.n != t.n || s.matrix || t.matrix {
            return Err(Fault::new(at, "dot needs matching vectors"));
        }
        let unit = self.units(s.unit, t.unit, false, at)?;
        let p = self.pairs(Bin::Mul, &a.v, &b.v);
        let mut sum = p[0];
        for x in &p[1..] {
            sum = self.b.bin(Bin::Add, sum, *x);
        }
        Ok((sum, unit))
    }
    fn whole_numbers(&mut self, name: &str, args: Vec<Value>, at: Spot) -> Res<Value> {
        let mut of = vec![];
        for a in args {
            of.push(if a.literal.is_some() { self.turned(a, &INT, at)? } else { a });
        }
        let mut out = Shape { kind: Kind::I32, ..NUMBER };
        for a in &of {
            match &a.ty {
                Ty::Plain(s) if s.kind == Kind::I32 => out = self.common(out, *s, at)?,
                _ => return Err(Fault::new(at, format!("{name} takes whole numbers")).help("int(x) makes one of a float")),
            }
        }
        let v = match (name, &of[..]) {
            ("abs", [a]) => a.v.iter().map(|v| self.b.un(Un::IAbs, *v)).collect(),
            ("sign", [a]) => {
                let (low, high) = (self.b.whole(-1), self.b.whole(1));
                let v = self.pairs(Bin::IMax, &a.v, &[low]);
                self.pairs(Bin::IMin, &v, &[high])
            }
            ("clamp", [a, b, c]) => {
                let v = self.pairs(Bin::IMax, &a.v, &b.v);
                self.pairs(Bin::IMin, &v, &c.v)
            }
            ("min" | "max" | "mod", [a, b]) => {
                let f = match name {
                    "min" => Bin::IMin,
                    "max" => Bin::IMax,
                    _ => Bin::IRem,
                };
                self.pairs(f, &a.v, &b.v)
            }
            _ => return Err(Fault::new(at, format!("wrong arguments for {name}"))),
        };
        let v: Vec<Val> = v;
        let whole = if out.n == 1 { Some(v[0]) } else { None };
        Ok(Value { whole, ..value(Ty::Plain(out), v) })
    }
}

/// A kernel, and what a row of each of its buffers is.
#[derive(Clone, Debug, PartialEq)]
pub struct Made {
    pub kernel: Arc<Kernel>,
    pub holds: Vec<Ty>,
}
/// Everything a module says, checked. What is wrong is told once, however many call it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Checked {
    pub types: Types,
    pub functions: BTreeMap<String, Arc<Function>>,
    pub kernels: Vec<Made>,
}
pub fn check(tree: &Tree, span: Span, faults: &mut Vec<Fault>) -> Checked {
    check_with(tree, span, true, faults)
}
pub(crate) fn check_with(tree: &Tree, span: Span, fold_grain: bool, faults: &mut Vec<Fault>) -> Checked {
    let names = Names::of(tree, faults);
    let mut out = Checked { types: names.types.clone(), ..Checked::default() };
    let tell = |e: Fault, faults: &mut Vec<Fault>| {
        if !faults.iter().any(|f| f.at == e.at && f.says == e.says) {
            faults.push(e)
        }
    };
    for f in tree.functions.iter().filter(|f| f.any.is_empty() && !Lower::takes_buffer(f)) {
        let mut l = Lower::new(&names, span);
        l.fold_grain = fold_grain;
        match l.function(f) {
            Ok(g) => _ = out.functions.insert(f.name.clone(), Arc::new(g)),
            Err(e) => tell(e, faults),
        }
    }
    for f in &tree.kernels {
        if out.kernels.iter().any(|k| k.kernel.name == f.name) || tree.functions.iter().any(|g| g.name == f.name) {
            faults.push(Fault::new(f.at, format!("too many or duplicate declarations: {}", f.name)));
            continue;
        }
        let mut l = Lower::new(&names, span);
        l.fold_grain = fold_grain;
        match l.kernel(f) {
            Ok(k) => out.kernels.push(k),
            Err(e) => tell(e, faults),
        }
    }
    faults.retain(|f| !tree.broken.iter().any(|b| f.says.strip_prefix("no function ").or(f.says.strip_prefix("unknown variable ")) == Some(b)));
    faults.sort_by_key(|f| (f.at, !f.grave));
    out
}
