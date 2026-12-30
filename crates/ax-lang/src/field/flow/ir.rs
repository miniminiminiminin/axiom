//! A function, or one row of a kernel, as typed scalars whose loops and branches are kept. Every instruction is pure and defined for every
//! input, so any of them may be worked out early, for rows nobody asked for, or not at all, and nothing but the time it takes can change.
use super::lanes;
use std::{collections::HashMap, fmt::Write};

type Res<T> = Result<T, String>;

/// An instruction's place in `Body::nodes`. It names what it gives.
pub type Val = u32;
pub const NONE: Val = u32::MAX;
/// More than this is a slip, not a program.
pub const MAX_NODES: usize = 1 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    F32,
    I32,
    Bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Un {
    Neg,
    Abs,
    Floor,
    Ceil,
    Fract,
    Sqrt,
    Sin,
    Cos,
    Exp,
    Log,
    Atan,
    INeg,
    IAbs,
    Not,
    /// A whole number or a truth as a number. Beyond 2^24 the nearest there is.
    ToF,
    /// A truth as 0 or 1.
    Count,
    /// Towards zero. What is too large is the largest there is, no number is 0.
    ToI,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bin {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Min,
    Max,
    Atan2,
    Hash,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    /// Whole numbers go round at 2^31.
    IAdd,
    ISub,
    IMul,
    /// Towards minus infinity, as `floor(a/b)`. By nothing it is 0.
    IDiv,
    /// What `IDiv` leaves: it has the sign of the divisor. By nothing it is 0.
    IRem,
    IMin,
    IMax,
    ILt,
    ILe,
    IEq,
    INe,
    Both,
    Either,
    Differ,
}

impl Un {
    pub fn gives(self) -> Kind {
        use Un::*;
        match self {
            INeg | IAbs | Count | ToI => Kind::I32,
            Not => Kind::Bool,
            _ => Kind::F32,
        }
    }
    /// `ToF` takes a whole number; a truth goes through `Count` first.
    pub fn takes(self) -> Kind {
        use Un::*;
        match self {
            INeg | IAbs | ToF => Kind::I32,
            Not | Count => Kind::Bool,
            _ => Kind::F32,
        }
    }
}
impl Bin {
    pub fn gives(self) -> Kind {
        use Bin::*;
        match self {
            Add | Sub | Mul | Div | Pow | Min | Max | Atan2 | Hash => Kind::F32,
            IAdd | ISub | IMul | IDiv | IRem | IMin | IMax => Kind::I32,
            _ => Kind::Bool,
        }
    }
    pub fn takes(self) -> Kind {
        use Bin::*;
        match self {
            Both | Either | Differ => Kind::Bool,
            IAdd | ISub | IMul | IDiv | IRem | IMin | IMax | ILt | ILe | IEq | INe => Kind::I32,
            _ => Kind::F32,
        }
    }
    /// The same either way round, to the bit.
    pub fn commutes(self) -> bool {
        use Bin::*;
        matches!(self, Add | Mul | Eq | Ne | IAdd | IMul | IMin | IMax | IEq | INe | Both | Either | Differ)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// A number by its bits, so that -0 and 0 are two.
    F(u32),
    I(i32),
    B(bool),
    /// The n-th scalar the function is asked with.
    Arg(u32),
    /// Which row this is.
    Row,
    /// A component of a dial by its place among all of them.
    Dial(u16),
    /// A lane of a buffer. A row outside means the nearest end; a buffer without rows holds 0.
    Load { buffer: u16, lane: u16, row: Val },
    Un(Un, Val),
    Bin(Bin, Val, Val),
    Pick(Val, Val, Val),
    /// One of the three numbers of `dice(cell, own)`: x, y, z and own are whole.
    Dice(u8, [Val; 4]),
    /// `noise(p)` of noise.ax as one instruction: the same bits as its 300-op expansion.
    Noise([Val; 3]),
    /// One of the three numbers of `cells(p)` of noise.ax (nearest, next, id).
    Cells(u8, [Val; 3]),
    /// What a branch or a loop hands over: its arms, its counter, what goes round in it and what is left at its end.
    Var,
}

impl Op {
    pub fn reads(&self) -> impl Iterator<Item = Val> {
        let of = match *self {
            Op::Load { row, .. } => [row, NONE, NONE, NONE],
            Op::Un(_, a) => [a, NONE, NONE, NONE],
            Op::Bin(_, a, b) => [a, b, NONE, NONE],
            Op::Pick(c, a, b) => [c, a, b, NONE],
            Op::Dice(_, of) => of,
            Op::Noise([x, y, z]) | Op::Cells(_, [x, y, z]) => [x, y, z, NONE],
            _ => [NONE; 4],
        };
        of.into_iter().filter(|v| *v != NONE)
    }
    /// The same with other operands.
    pub fn map(self, mut to: impl FnMut(Val) -> Val) -> Op {
        match self {
            Op::Load { buffer, lane, row } => Op::Load { buffer, lane, row: to(row) },
            Op::Un(f, a) => Op::Un(f, to(a)),
            Op::Bin(f, a, b) => Op::Bin(f, to(a), to(b)),
            Op::Pick(c, a, b) => Op::Pick(to(c), to(a), to(b)),
            Op::Dice(k, of) => Op::Dice(k, of.map(to)),
            Op::Noise(of) => Op::Noise(of.map(to)),
            Op::Cells(k, of) => Op::Cells(k, of.map(to)),
            other => other,
        }
    }
    pub fn fixed(&self) -> bool {
        matches!(self, Op::F(_) | Op::I(_) | Op::B(_))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub op: Op,
    pub kind: Kind,
}

pub type Block = Vec<Item>;
#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    Do(Val),
    If(Box<Branch>),
    Loop(Box<Loop>),
}
#[derive(Clone, Debug, PartialEq)]
pub struct Branch {
    pub test: Val,
    pub yes: Block,
    pub no: Block,
    /// What it gives, out of the one arm and out of the other.
    pub outs: Vec<[Val; 3]>,
}
/// `counter` goes from `from` up to `to` and never more than `most` times. `head` comes first every time, also the last, and says by `go`
/// whether there is another; `body` sees what `head` found.
#[derive(Clone, Debug, PartialEq)]
pub struct Loop {
    pub counter: Val,
    pub from: Val,
    pub to: Val,
    pub most: u32,
    pub carries: Vec<Carry>,
    pub head: Block,
    pub go: Option<Val>,
    pub body: Block,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Carry {
    pub first: Val,
    pub inside: Val,
    pub next: Val,
    pub after: Val,
}

/// Every item of some code, those inside branches and loops as well.
pub fn each<'a>(code: &'a [Item], f: &mut dyn FnMut(&'a Item)) {
    for item in code {
        f(item);
        match item {
            Item::Do(_) => (),
            Item::If(b) => {
                each(&b.yes, f);
                each(&b.no, f)
            }
            Item::Loop(l) => {
                each(&l.head, f);
                each(&l.body, f)
            }
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Body {
    pub nodes: Vec<Node>,
    pub code: Block,
    pub outs: Vec<Val>,
}

impl Body {
    pub fn kind(&self, v: Val) -> Kind {
        self.nodes[v as usize].kind
    }
    pub fn op(&self, v: Val) -> Op {
        self.nodes[v as usize].op
    }
    pub fn whole(&self, v: Val) -> Option<i32> {
        if let Op::I(k) = self.op(v) { Some(k) } else { None }
    }
    /// What the values that branches and loops hand over come from.
    pub fn sources(&self) -> HashMap<Val, Vec<Val>> {
        fn walk(code: &[Item], to: &mut HashMap<Val, Vec<Val>>) {
            for item in code {
                match item {
                    Item::Do(_) => (),
                    Item::If(b) => {
                        for [out, yes, no] in &b.outs {
                            to.insert(*out, vec![b.test, *yes, *no]);
                        }
                        walk(&b.yes, to);
                        walk(&b.no, to);
                    }
                    Item::Loop(l) => {
                        let steer: Vec<Val> = [l.from, l.to].into_iter().chain(l.go).collect();
                        to.insert(l.counter, vec![l.from, l.to]);
                        for c in &l.carries {
                            to.insert(c.inside, [&[c.first, c.next], &steer[..]].concat());
                            to.insert(c.after, [&[c.inside, c.first, c.next], &steer[..]].concat());
                        }
                        walk(&l.head, to);
                        walk(&l.body, to);
                    }
                }
            }
        }
        let mut to = HashMap::new();
        walk(&self.code, &mut to);
        to
    }
    /// Which instructions something that is given out depends on.
    pub fn live(&self) -> Vec<bool> {
        let sources = self.sources();
        let mut live = vec![false; self.nodes.len()];
        let mut left = self.outs.clone();
        while let Some(v) = left.pop() {
            if std::mem::replace(&mut live[v as usize], true) {
                continue;
            }
            match self.op(v) {
                Op::Var => left.extend(sources.get(&v).into_iter().flatten()),
                op => left.extend(op.reads()),
            }
        }
        live
    }
    /// Every item, those inside branches and loops as well.
    pub fn each<'a>(&'a self, f: &mut dyn FnMut(&'a Item)) {
        each(&self.code, f)
    }
    /// Instructions as written, each once however often it runs.
    pub fn len(&self) -> usize {
        let mut n = 0;
        self.each(&mut |i| n += matches!(i, Item::Do(v) if !self.op(*v).fixed()) as usize);
        n
    }
    pub fn is_empty(&self) -> bool {
        self.outs.is_empty()
    }

    /// Whether it is well formed: everything is there before it is read, where it is read, and of the kind that is asked.
    pub fn check(&self) -> Res<()> {
        struct Check<'a> {
            of: &'a Body,
            there: Vec<bool>,
        }
        impl Check<'_> {
            fn read(&self, v: Val, kind: Kind) -> Res<()> {
                if self.there.get(v as usize) != Some(&true) {
                    return Err(format!("%{v} is read where it is not known"));
                }
                if self.of.kind(v) != kind {
                    return Err(format!("%{v} is {:?}, not {kind:?}", self.of.kind(v)));
                }
                Ok(())
            }
            fn give(&mut self, v: Val, own: &mut Vec<Val>) -> Res<()> {
                match self.there.get_mut(v as usize) {
                    Some(t) if !*t => *t = true,
                    _ => return Err(format!("%{v} is given twice or is nowhere")),
                }
                own.push(v);
                Ok(())
            }
            fn var(&mut self, v: Val, own: &mut Vec<Val>) -> Res<()> {
                if self.of.nodes.get(v as usize).map(|n| n.op) != Some(Op::Var) {
                    return Err(format!("%{v} is handed over and is no Var"));
                }
                self.give(v, own)
            }
            /// `then` sees what the block gave before all of it is forgotten again.
            fn block(&mut self, code: &[Item], then: &mut dyn FnMut(&mut Self) -> Res<()>) -> Res<()> {
                let mut own = vec![];
                for item in code {
                    match item {
                        Item::Do(v) => {
                            let node = *self.of.nodes.get(*v as usize).ok_or("an instruction that is not there")?;
                            let kind = match node.op {
                                Op::F(_) | Op::Dial(_) => Kind::F32,
                                Op::I(_) | Op::Row => Kind::I32,
                                Op::B(_) => Kind::Bool,
                                Op::Arg(_) => node.kind,
                                Op::Load { row, .. } => {
                                    self.read(row, Kind::I32)?;
                                    Kind::F32
                                }
                                Op::Un(f, a) => {
                                    self.read(a, f.takes())?;
                                    f.gives()
                                }
                                Op::Bin(f, a, b) => {
                                    self.read(a, f.takes())?;
                                    self.read(b, f.takes())?;
                                    f.gives()
                                }
                                Op::Pick(c, a, b) => {
                                    self.read(c, Kind::Bool)?;
                                    self.read(a, node.kind)?;
                                    self.read(b, node.kind)?;
                                    node.kind
                                }
                                Op::Dice(k, of) => {
                                    of.into_iter().try_for_each(|v| self.read(v, Kind::F32))?;
                                    if k > 2 {
                                        return Err("dice are three".into());
                                    }
                                    Kind::F32
                                }
                                Op::Noise(of) => {
                                    of.into_iter().try_for_each(|v| self.read(v, Kind::F32))?;
                                    Kind::F32
                                }
                                Op::Cells(k, of) => {
                                    of.into_iter().try_for_each(|v| self.read(v, Kind::F32))?;
                                    if k > 2 {
                                        return Err("cells are three".into());
                                    }
                                    Kind::F32
                                }
                                Op::Var => return Err(format!("%{v} is nobody's Var")),
                            };
                            if kind != node.kind {
                                return Err(format!("%{v} gives {kind:?} and says {:?}", node.kind));
                            }
                            self.give(*v, &mut own)?;
                        }
                        Item::If(b) => {
                            self.read(b.test, Kind::Bool)?;
                            for arm in [1, 2] {
                                self.block(if arm == 1 { &b.yes } else { &b.no }, &mut |s| b.outs.iter().try_for_each(|o| s.read(o[arm], s.of.kind(o[0]))))?;
                            }
                            for o in &b.outs {
                                self.var(o[0], &mut own)?;
                            }
                        }
                        Item::Loop(l) => {
                            self.read(l.from, Kind::I32)?;
                            self.read(l.to, Kind::I32)?;
                            for c in &l.carries {
                                self.read(c.first, self.of.kind(c.inside))?;
                                if self.of.kind(c.after) != self.of.kind(c.inside) {
                                    return Err(format!("%{} changes its kind on its way round", c.inside));
                                }
                            }
                            let mut inner = vec![];
                            self.var(l.counter, &mut inner)?;
                            if self.of.kind(l.counter) != Kind::I32 {
                                return Err("a loop counts in whole numbers".into());
                            }
                            for c in &l.carries {
                                self.var(c.inside, &mut inner)?;
                            }
                            self.block(&l.head, &mut |s| {
                                if let Some(go) = l.go {
                                    s.read(go, Kind::Bool)?;
                                }
                                s.block(&l.body, &mut |s| l.carries.iter().try_for_each(|c| s.read(c.next, s.of.kind(c.inside))))
                            })?;
                            inner.into_iter().for_each(|v| self.there[v as usize] = false);
                            for c in &l.carries {
                                self.var(c.after, &mut own)?;
                            }
                        }
                    }
                }
                then(self)?;
                own.into_iter().for_each(|v| self.there[v as usize] = false);
                Ok(())
            }
        }
        let mut c = Check { of: self, there: vec![false; self.nodes.len()] };
        c.block(&self.code, &mut |s| {
            self.outs.iter().try_for_each(|v| match s.there.get(*v as usize) {
                Some(true) => Ok(()),
                _ => Err(format!("%{v} is given out and is not known at the end")),
            })
        })
    }

    /// As a person may read it.
    pub fn told(&self) -> String {
        fn block(b: &Body, code: &[Item], deep: usize, out: &mut String) {
            let pad = "  ".repeat(deep);
            for item in code {
                match item {
                    Item::Do(v) => {
                        let what = match b.op(*v) {
                            Op::F(x) => format!("{:?}", f32::from_bits(x)),
                            Op::I(x) => format!("{x}i"),
                            Op::B(x) => x.to_string(),
                            Op::Arg(k) => format!("arg {k}"),
                            Op::Row => "row".into(),
                            Op::Dial(k) => format!("dial {k}"),
                            Op::Load { buffer, lane, row } => format!("b{buffer}[%{row}].{lane}"),
                            Op::Un(f, a) => format!("{f:?} %{a}"),
                            Op::Bin(f, x, y) => format!("{f:?} %{x} %{y}"),
                            Op::Pick(c, x, y) => format!("pick %{c} %{x} %{y}"),
                            Op::Dice(k, of) => format!("dice.{k} {of:?}"),
                            Op::Noise(of) => format!("noise {of:?}"),
                            Op::Cells(k, of) => format!("cells.{k} {of:?}"),
                            Op::Var => "?".into(),
                        };
                        writeln!(out, "{pad}%{v} = {what}").unwrap();
                    }
                    Item::If(x) => {
                        writeln!(out, "{pad}if %{} {{", x.test).unwrap();
                        block(b, &x.yes, deep + 1, out);
                        writeln!(out, "{pad}}} else {{").unwrap();
                        block(b, &x.no, deep + 1, out);
                        writeln!(out, "{pad}}} -> {}", x.outs.iter().map(|o| format!("%{} = %{} | %{}", o[0], o[1], o[2])).collect::<Vec<_>>().join(", ")).unwrap();
                    }
                    Item::Loop(l) => {
                        let round = l.carries.iter().map(|c| format!("%{} = %{}", c.inside, c.first)).collect::<Vec<_>>().join(", ");
                        writeln!(out, "{pad}loop %{} in %{}..%{} most {} with {round} {{", l.counter, l.from, l.to, l.most).unwrap();
                        block(b, &l.head, deep + 1, out);
                        if let Some(go) = l.go {
                            writeln!(out, "{pad}  while %{go}").unwrap();
                        }
                        block(b, &l.body, deep + 1, out);
                        writeln!(out, "{pad}}} -> {}", l.carries.iter().map(|c| format!("%{} next %{}", c.after, c.next)).collect::<Vec<_>>().join(", ")).unwrap();
                    }
                }
            }
        }
        let mut out = String::new();
        block(self, &self.code, 0, &mut out);
        writeln!(out, "give {}", self.outs.iter().map(|v| format!("%{v}")).collect::<Vec<_>>().join(", ")).unwrap();
        out
    }
}

/// Where new instructions go. A loop is two frames: `Head`, and `Body` on top of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Straight,
    Head,
    Body,
}
struct Frame {
    code: Block,
    known: HashMap<Op, Val>,
    scope: Scope,
    stamp: u32,
}

const ALL: [i64; 2] = [i32::MIN as i64, i32::MAX as i64];

/// Once a bound can wrap, the endpoints no longer bound the result.
fn fit(lo: i64, hi: i64) -> [i64; 2] {
    if lo < ALL[0] || hi > ALL[1] { ALL } else { [lo, hi] }
}

/// Floor is monotone. For a positive divisor, a negative numerator is
/// least at the smallest divisor and a positive one at the largest.
/// Negate both intervals in i64 for negative divisors, including MIN.
fn quotient([a, b]: [i64; 2], [c, d]: [i64; 2]) -> [i64; 2] {
    if (c == 0 && d == 0) || (a == 0 && b == 0) {
        return [0, 0];
    }
    let (a, b, c, d) = if d < 0 { (-b, -a, -d, -c) } else { (a, b, c, d) };
    if c <= 0 {
        return ALL;
    }
    if a >= 0 && b < c {
        return [0, 0];
    }
    fit(a.div_euclid(if a < 0 { c } else { d }), b.div_euclid(if b < 0 { d } else { c }))
}

/// Writes a body and tidies it on the way: what is constant is worked out, what was said before is not said again, and what does not
/// change in a loop goes before it. All of that keeps every bit.
pub struct Builder {
    pub nodes: Vec<Node>,
    depth: Vec<u32>,
    frames: Vec<Frame>,
    stamps: u32,
    /// Between what two whole numbers a value is known to stay.
    ranges: HashMap<Val, [i64; 2]>,
    pub overflow: bool,
}

impl Builder {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Builder {
        let root = Frame { code: vec![], known: HashMap::new(), scope: Scope::Straight, stamp: 0 };
        Builder { nodes: vec![], depth: vec![], frames: vec![root], stamps: 0, ranges: HashMap::new(), overflow: false }
    }
    pub fn finish(mut self, outs: Vec<Val>) -> Res<Body> {
        if self.overflow {
            return Err(format!("it comes to more than {MAX_NODES} instructions"));
        }
        if self.frames.len() != 1 {
            return Err("a block was left open".into());
        }
        Ok(Body { nodes: self.nodes, code: self.frames.pop().unwrap().code, outs })
    }
    pub fn kind(&self, v: Val) -> Kind {
        self.nodes[v as usize].kind
    }
    pub fn op(&self, v: Val) -> Op {
        self.nodes[v as usize].op
    }
    fn node(&mut self, op: Op, kind: Kind, depth: usize) -> Val {
        if self.nodes.len() >= MAX_NODES {
            // Told once at the end, so that no step on the way has to ask.
            self.overflow = true;
            return self.nodes.iter().position(|n| n.kind == kind).unwrap_or(0) as Val;
        }
        self.nodes.push(Node { op, kind });
        self.depth.push(depth as u32);
        self.nodes.len() as Val - 1
    }

    pub fn open(&mut self, scope: Scope) {
        self.stamps += 1;
        self.frames.push(Frame { code: vec![], known: HashMap::new(), scope, stamp: self.stamps });
    }
    pub fn close(&mut self) -> Block {
        assert!(self.frames.len() > 1, "the outermost block closes with `finish`");
        self.frames.pop().unwrap().code
    }
    /// The frame that is open now, by a name no other ever has. A value made under it is known for as long as `is_open` says so.
    pub fn here(&self) -> u32 {
        self.frames.last().unwrap().stamp
    }
    pub fn is_open(&self, stamp: u32) -> bool {
        self.frames.iter().any(|f| f.stamp == stamp)
    }
    pub fn push(&mut self, item: Item) {
        self.frames.last_mut().unwrap().code.push(item);
    }
    /// A value a branch or a loop is going to give in the block that is open now.
    pub fn var(&mut self, kind: Kind) -> Val {
        let d = self.frames.len() - 1;
        self.node(Op::Var, kind, d)
    }
    pub fn within(&mut self, v: Val, lo: i64, hi: i64) {
        // What is known of a float may have no end; the whole number that is made of it has.
        let fit = |x: i64| x.clamp(i32::MIN as i64, i32::MAX as i64);
        self.ranges.insert(v, [fit(lo), fit(hi)]);
    }

    pub fn number(&mut self, x: f32) -> Val {
        self.leaf(Op::F(x.to_bits()), Kind::F32)
    }
    pub fn whole(&mut self, x: i32) -> Val {
        self.leaf(Op::I(x), Kind::I32)
    }
    pub fn truth(&mut self, x: bool) -> Val {
        self.leaf(Op::B(x), Kind::Bool)
    }
    pub fn zero(&mut self, kind: Kind) -> Val {
        match kind {
            Kind::F32 => self.number(0.),
            Kind::I32 => self.whole(0),
            Kind::Bool => self.truth(false),
        }
    }
    /// What reads nothing stands before everything else.
    pub fn leaf(&mut self, op: Op, kind: Kind) -> Val {
        if let Some(v) = self.frames[0].known.get(&op) {
            return *v;
        }
        let v = self.node(op, kind, 0);
        self.frames[0].code.push(Item::Do(v));
        self.frames[0].known.insert(op, v);
        v
    }
    pub fn as_f(&self, v: Val) -> Option<f32> {
        if let Op::F(x) = self.op(v) { Some(f32::from_bits(x)) } else { None }
    }
    pub fn as_i(&self, v: Val) -> Option<i32> {
        if let Op::I(x) = self.op(v) { Some(x) } else { None }
    }
    pub fn as_b(&self, v: Val) -> Option<bool> {
        if let Op::B(x) = self.op(v) { Some(x) } else { None }
    }
    fn bits(&self, v: Val) -> Option<u32> {
        match self.op(v) {
            Op::F(x) => Some(x),
            Op::I(x) => Some(x as u32),
            Op::B(x) => Some(x as u32),
            _ => None,
        }
    }
    fn made(&mut self, kind: Kind, bits: u32) -> Val {
        match kind {
            Kind::F32 => self.leaf(Op::F(bits), kind),
            Kind::I32 => self.whole(bits as i32),
            Kind::Bool => self.truth(bits != 0),
        }
    }
    /// The narrowest range that is known of a whole number.
    pub fn range(&self, v: Val) -> [i64; 2] {
        fn go(b: &Builder, v: Val, deep: u32) -> [i64; 2] {
            if let Some(r) = b.ranges.get(&v) {
                return *r;
            }
            if deep > 12 {
                return ALL;
            }
            match b.op(v) {
                Op::I(k) => [k as i64; 2],
                Op::Row => [0, ALL[1]],
                Op::Un(Un::Count, _) => [0, 1],
                Op::Un(Un::INeg, x) => {
                    let [lo, hi] = go(b, x, deep + 1);
                    fit(-hi, -lo)
                }
                Op::Un(Un::IAbs, x) => {
                    let [lo, hi] = go(b, x, deep + 1);
                    // wrapping_abs(MIN) is MIN, so a nonnegative bound would be false.
                    if lo == ALL[0] { ALL } else if hi <= 0 { [-hi, -lo] } else { [lo.max(0), hi.max(-lo)] }
                }
                Op::Bin(f, x, y) => {
                    let [a, b1] = go(b, x, deep + 1);
                    let [c, d] = if x == y { [a, b1] } else { go(b, y, deep + 1) };
                    match f {
                        Bin::IAdd => fit(a + c, b1 + d),
                        Bin::ISub => fit(a - d, b1 - c),
                        Bin::IMul if x == y => {
                            let (l, h) = (a * a, b1 * b1);
                            fit(if a <= 0 && b1 >= 0 { 0 } else { l.min(h) }, l.max(h))
                        }
                        Bin::IMul => {
                            let all = [a * c, a * d, b1 * c, b1 * d];
                            fit(*all.iter().min().unwrap(), *all.iter().max().unwrap())
                        }
                        Bin::IMin => [a.min(c), b1.min(d)],
                        Bin::IMax => [a.max(c), b1.max(d)],
                        Bin::IRem if c > 0 && a >= 0 => [0, b1.min(d - 1)],
                        Bin::IRem if d < 0 && b1 <= 0 => [a.max(c + 1), 0],
                        Bin::IRem => [(c + 1).min(0), (d - 1).max(0)],
                        Bin::IDiv => quotient([a, b1], [c, d]),
                        _ => ALL,
                    }
                }
                Op::Pick(_, x, y) => {
                    let ([a, b1], [c, d]) = (go(b, x, deep + 1), go(b, y, deep + 1));
                    [a.min(c), b1.max(d)]
                }
                _ => ALL,
            }
        }
        go(self, v, 0)
    }

    fn put(&mut self, op: Op, kind: Kind) -> Val {
        if let Some(v) = self.frames.iter().rev().find_map(|f| f.known.get(&op)) {
            return *v;
        }
        let need = op.reads().map(|v| self.depth[v as usize] as usize).max().unwrap_or(0);
        let mut d = self.frames.len() - 1;
        // Out of a loop as far as what it reads is known there, but never out of a branch: nobody may ever go that way.
        loop {
            match self.frames[d].scope {
                Scope::Head if need < d => d -= 1,
                Scope::Body if need + 1 < d => d -= 2,
                _ => break,
            }
        }
        let v = self.node(op, kind, d);
        self.frames[d].code.push(Item::Do(v));
        self.frames[d].known.insert(op, v);
        v
    }
    /// Any instruction whose operands are already here.
    pub fn emit(&mut self, op: Op, kind: Kind) -> Val {
        match op {
            Op::Un(f, a) => self.un(f, a),
            Op::Bin(f, a, b) => self.bin(f, a, b),
            Op::Pick(c, a, b) => self.pick(c, a, b),
            Op::Dice(k, of) => self.dice(k, of),
            Op::Noise(of) => self.noise(of),
            Op::Cells(k, of) => self.cells(k, of),
            Op::Load { .. } => self.put(op, kind),
            _ => self.leaf(op, kind),
        }
    }
    pub fn load(&mut self, buffer: u16, lane: u16, row: Val) -> Val {
        self.put(Op::Load { buffer, lane, row }, Kind::F32)
    }
    pub fn dice(&mut self, k: u8, of: [Val; 4]) -> Val {
        if let [Some(x), Some(y), Some(z), Some(own)] = of.map(|v| self.as_f(v)) {
            return self.number(lanes::dice([x, y, z], own)[k as usize]);
        }
        self.put(Op::Dice(k, of), Kind::F32)
    }
    pub fn noise(&mut self, of: [Val; 3]) -> Val {
        if let [Some(x), Some(y), Some(z)] = of.map(|v| self.as_f(v)) {
            return self.number(lanes::noise([x, y, z]));
        }
        self.put(Op::Noise(of), Kind::F32)
    }
    pub fn cells(&mut self, k: u8, of: [Val; 3]) -> Val {
        if let [Some(x), Some(y), Some(z)] = of.map(|v| self.as_f(v)) {
            return self.number(lanes::cells([x, y, z])[k as usize]);
        }
        self.put(Op::Cells(k, of), Kind::F32)
    }
    pub fn un(&mut self, f: Un, a: Val) -> Val {
        use Un::*;
        if let Some(x) = self.bits(a) {
            return self.made(f.gives(), lanes::un::<1>(f, &[x])[0]);
        }
        if let Op::Un(g, x) = self.op(a) {
            match (f, g) {
                (Neg, Neg) | (INeg, INeg) | (Not, Not) => return x,
                (Abs, Neg | Abs) => return self.un(Abs, x),
                (IAbs, IAbs) => return a,
                (IAbs, INeg) => return self.un(IAbs, x),
                (Floor | Ceil, Floor | Ceil | ToF) => return a,
                (ToI, ToF) if self.exact(x) => return x,
                _ => (),
            }
        }
        if f == IAbs {
            let [lo, hi] = self.range(a);
            if lo >= 0 { return a }
            if hi <= 0 { return self.un(INeg, a) }
        }
        if let (Not, Op::Bin(g, x, y)) = (f, self.op(a)) {
            match g {
                Bin::ILt => return self.bin(Bin::ILe, y, x),
                Bin::ILe => return self.bin(Bin::ILt, y, x),
                Bin::IEq => return self.bin(Bin::INe, x, y),
                Bin::INe => return self.bin(Bin::IEq, x, y),
                Bin::Eq => return self.bin(Bin::Ne, x, y),
                Bin::Ne => return self.bin(Bin::Eq, x, y),
                _ => (),
            }
        }
        self.put(Op::Un(f, a), f.gives())
    }
    /// Whether a whole number keeps every digit as a float.
    fn exact(&self, v: Val) -> bool {
        let [lo, hi] = self.range(v);
        lo >= -(1 << 24) && hi <= 1 << 24
    }
    pub fn bin(&mut self, f: Bin, a: Val, b: Val) -> Val {
        use Bin::*;
        let (mut a, mut b) = (a, b);
        if let (Some(x), Some(y)) = (self.bits(a), self.bits(b)) {
            return self.made(f.gives(), lanes::bin::<1>(f, &[x], &[y])[0]);
        }
        if f.commutes() && a > b {
            std::mem::swap(&mut a, &mut b);
        }
        // The constant of a pair that goes either way, and the other.
        let (k, other) = if self.bits(a).is_some() { (self.bits(a), b) } else { (self.bits(b), a) };
        let second = self.bits(b);
        const ONE: u32 = 1f32.to_bits();
        const LESS: u32 = (-0f32).to_bits();
        match f {
            Mul if k == Some(ONE) => return other,
            Add if k == Some(LESS) => return other,
            Sub if second == Some(0) => return a,
            Div if second == Some(ONE) => return a,
            // By a power of two both are the same real number, rounded once.
            Div if second.is_some_and(|c| c & 0x7f_ffff == 0 && (8..=246).contains(&(c >> 23 & 255))) => {
                let k = self.number(1. / f32::from_bits(second.unwrap()));
                return self.bin(Mul, a, k);
            }
            Min | Max | IMin | IMax | Both | Either if a == b => return a,
            IAdd if k == Some(0) => return other,
            ISub if second == Some(0) => return a,
            ISub if second.is_some() => {
                let k = self.whole((second.unwrap() as i32).wrapping_neg());
                return self.bin(IAdd, a, k);
            }
            ISub if a == b => return self.whole(0),
            IMul if k == Some(1) => return other,
            IMul if k == Some(0) => return self.whole(0),
            IMul if a == b => {
                // The sign drops out of a square even in wrapping arithmetic.
                if let Op::Un(Un::INeg | Un::IAbs, x) = self.op(a) {
                    return self.bin(IMul, x, x);
                }
            }
            IDiv | IRem if second == Some(0) || self.as_i(a) == Some(0) => return self.whole(0),
            IDiv if second == Some(1) => return a,
            IDiv if second == Some(u32::MAX) => return self.un(Un::INeg, a),
            IRem if a == b || matches!(second, Some(1 | u32::MAX)) => return self.whole(0),
            IDiv | IRem => {
                let by = self.range(b);
                if by == [0, 0] { return self.whole(0) }
                let [lo, hi] = quotient(self.range(a), by);
                if lo == hi {
                    if f == IDiv { return self.whole(lo as i32) }
                    // a % b = a - floor(a/b)*b, modulo 2^32. For a constant
                    // divisor this leaves at most one addition.
                    if lo == 0 { return a }
                    if lo == -1 { return self.bin(IAdd, a, b) }
                    let q = self.whole(lo as i32);
                    let back = self.bin(IMul, q, b);
                    return self.bin(ISub, a, back);
                }
            }
            ILe | IEq if a == b => return self.truth(true),
            ILt | INe | Differ if a == b => return self.truth(false),
            ILt | ILe | IEq | INe | IMin | IMax => {
                let ([lo, hi], [l, h]) = (self.range(a), self.range(b));
                match f {
                    ILt if hi < l => return self.truth(true),
                    ILt if lo >= h => return self.truth(false),
                    ILe if hi <= l => return self.truth(true),
                    ILe if lo > h => return self.truth(false),
                    IEq | INe if hi < l || h < lo => return self.truth(f == INe),
                    IEq | INe if lo == hi && lo == l && l == h => return self.truth(f == IEq),
                    IMin if hi <= l => return a,
                    IMin if h <= lo => return b,
                    IMax if lo >= h => return a,
                    IMax if l >= hi => return b,
                    _ => (),
                }
            }
            Both if k == Some(1) => return other,
            Both if k == Some(0) => return self.truth(false),
            Either if k == Some(0) => return other,
            Either if k == Some(1) => return self.truth(true),
            Differ if k == Some(0) => return other,
            Differ if k == Some(1) => return self.un(Un::Not, other),
            Both if self.opposite(a, b) => return self.truth(false),
            Either if self.opposite(a, b) => return self.truth(true),
            _ => (),
        }
        // A truth that was made a number and is asked about again.
        if let (Eq | Ne, Some(c @ (0 | ONE))) = (f, k) {
            if let Some(truth) = self.counted(other) {
                return if (f == Ne) == (c == 0) { truth } else { self.un(Un::Not, truth) };
            }
        }
        if let (Min | Max, Some(x), Some(y)) = (f, self.counted(a), self.counted(b)) {
            let both = self.bin(if f == Min { Both } else { Either }, x, y);
            let n = self.un(Un::Count, both);
            return self.un(Un::ToF, n);
        }
        // (x + 2) + 3, in whole numbers.
        if let (IAdd, Some(c)) = (f, k) {
            if let Op::Bin(IAdd, x, y) = self.op(other) {
                for (x, y) in [(x, y), (y, x)] {
                    if let Some(d) = self.as_i(y) {
                        let sum = self.whole(d.wrapping_add(c as i32));
                        return self.bin(IAdd, x, sum);
                    }
                }
            }
        }
        if f.commutes() && a > b {
            std::mem::swap(&mut a, &mut b);
        }
        self.put(Op::Bin(f, a, b), f.gives())
    }
    /// The truth behind a float that is 1 or 0 for it.
    fn counted(&self, v: Val) -> Option<Val> {
        match self.op(v) {
            Op::Un(Un::ToF, n) => if let Op::Un(Un::Count, b) = self.op(n) { Some(b) } else { None },
            _ => None,
        }
    }
    fn opposite(&self, a: Val, b: Val) -> bool {
        self.op(a) == Op::Un(Un::Not, b) || self.op(b) == Op::Un(Un::Not, a)
    }
    pub fn pick(&mut self, c: Val, a: Val, b: Val) -> Val {
        if let Some(c) = self.as_b(c) {
            return if c { a } else { b };
        }
        if a == b {
            return a;
        }
        if let Op::Un(Un::Not, c) = self.op(c) {
            return self.pick(c, b, a);
        }
        // Asked once more the same way, it answers the same.
        if let Op::Pick(d, x, _) = self.op(a) {
            if d == c {
                return self.pick(c, x, b);
            }
        }
        if let Op::Pick(d, _, y) = self.op(b) {
            if d == c {
                return self.pick(c, a, y);
            }
        }
        let kind = self.kind(a);
        if kind == Kind::Bool {
            let not = |s: &mut Self| s.un(Un::Not, c);
            match (self.as_b(a), self.as_b(b)) {
                (Some(true), Some(false)) => return c,
                (Some(false), Some(true)) => return not(self),
                (Some(true), _) => return self.bin(Bin::Either, c, b),
                (_, Some(false)) => return self.bin(Bin::Both, c, a),
                (Some(false), _) => {
                    let n = not(self);
                    return self.bin(Bin::Both, n, b);
                }
                (_, Some(true)) => {
                    let n = not(self);
                    return self.bin(Bin::Either, n, a);
                }
                _ if a == c => return self.bin(Bin::Either, c, b),
                _ if b == c => return self.bin(Bin::Both, c, a),
                _ => (),
            }
        }
        self.put(Op::Pick(c, a, b), kind)
    }

    /// Lay a closed block that holds nothing but instructions into the one that is open.
    fn splice(&mut self, code: Block) {
        let d = self.frames.len() - 1;
        for item in code {
            if let Item::Do(v) = item {
                self.depth[v as usize] = d as u32;
                let op = self.op(v);
                self.frames[d].known.entry(op).or_insert(v);
            }
            self.frames[d].code.push(item);
        }
    }
    /// Two closed blocks as a branch, or as both of them and a choice where that is no more than `both` instructions.
    pub fn branch(&mut self, test: Val, yes: Block, no: Block, outs: &[[Val; 2]], both: usize) -> Vec<Val> {
        let straight = |b: &Block| b.iter().all(|i| matches!(i, Item::Do(_)));
        if straight(&yes) && straight(&no) && yes.len() + no.len() <= both {
            self.splice(yes);
            self.splice(no);
            return outs.iter().map(|[a, b]| self.pick(test, *a, *b)).collect();
        }
        let mut handed: Vec<[Val; 3]> = vec![];
        let given = outs
            .iter()
            .map(|[a, b]| {
                if a == b {
                    return *a;
                }
                // Yes on the one way and no on the other is the question itself.
                if self.as_b(*a).is_some() && self.as_b(*b).is_some() {
                    return self.pick(test, *a, *b);
                }
                if let Some(h) = handed.iter().find(|h| h[1] == *a && h[2] == *b) {
                    return h[0];
                }
                let v = self.var(self.nodes[*a as usize].kind);
                handed.push([v, *a, *b]);
                v
            })
            .collect();
        if !handed.is_empty() {
            self.push(Item::If(Box::new(Branch { test, yes, no, outs: handed })));
        }
        given
    }
}

/// A buffer a kernel names, as it was declared.
#[derive(Clone, Debug, PartialEq)]
pub struct Port {
    pub name: String,
    pub ty: String,
    pub width: usize,
    pub len: Option<usize>,
    pub write: bool,
}
/// What is done for every row: one body, and which lane of which buffer each number it gives goes to. It writes its own row only.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Kernel {
    pub name: String,
    pub ports: Vec<Port>,
    pub body: Body,
    pub stores: Vec<(u16, u16)>,
}
