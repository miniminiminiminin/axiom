//! A function in WGSL or HLSL with its loops, branches, `ax_noise`, `ax_cells` and `ax_dice` kept: one `Body` serves both Direct3D 12 and WebGPU without unrolling 27-cell loops
//! into tens of thousands of lines. What a card means otherwise at the edges is told by the words of edge.rs.
use super::{
    check::{Function, Ty, Types},
    ease::{ease, Ease},
    ir::{Bin, Body, Item, Kind, Op, Un, Val, NONE},
    Module,
};
use crate::field::{
    edge::{number, product, words, Tongue, Word},
    lower::DIALS,
    source::Source,
};
use std::{collections::HashMap, fmt::Write};

type Res<T> = Result<T, String>;

struct Writer<'a> {
    tongue: Tongue,
    of: &'a Body,
    /// Which numbers are asked for their whole part (edge.rs `counted`).
    counted: Vec<bool>,
    /// Which floats stand under sqrt/log/pow and might be negative (edge.rs `rooted`, for HLSL `precise`).
    rooted: Vec<bool>,
    said: Vec<String>,
    out: String,
    deep: usize,
    dial: &'a dyn Fn(u16) -> Res<String>,
    args: Vec<String>,
    used: Vec<Word>,
    /// Per-scope deduplication of 3-component `ax_dice` (true) and `ax_cells` (false) calls so reading .x/.y/.z calls once.
    thrown: Vec<HashMap<(bool, [Val; 4]), Val>>,
    /// Whether whole numbers are divided, and floats cut off to whole ones.
    whole: bool,
    cut: bool,
}

fn kind(t: Tongue, k: Kind) -> &'static str {
    match (t, k) {
        (Tongue::Wgsl, Kind::F32) => "f32",
        (Tongue::Wgsl, Kind::I32) => "i32",
        (Tongue::Wgsl, Kind::Bool) => "bool",
        (_, Kind::F32) => "float",
        (_, Kind::I32) => "int",
        (_, Kind::Bool) => "bool",
    }
}

/// edge.rs `counted` for a body: a number is asked for its whole part also through a sum, a branch and a loop.
fn counted(b: &Body) -> Vec<bool> {
    let sources = b.sources();
    let mut asked = vec![false; b.nodes.len()];
    let mut left: Vec<Val> = vec![];
    for n in &b.nodes {
        match n.op {
            Op::Un(Un::Floor | Un::Ceil | Un::Fract | Un::ToI, a) => left.push(a),
            Op::Bin(Bin::Lt | Bin::Le | Bin::Gt | Bin::Ge | Bin::Eq | Bin::Ne | Bin::Hash, a, c) => left.extend([a, c]),
            Op::Dice(_, of) => left.extend(of),
            _ => (),
        }
    }
    while let Some(v) = left.pop() {
        if b.kind(v) != Kind::F32 || std::mem::replace(&mut asked[v as usize], true) {
            continue;
        }
        match b.op(v) {
            Op::Un(Un::Neg | Un::Abs, a) => left.push(a),
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul | Bin::Div | Bin::Min | Bin::Max, a, c) | Op::Pick(_, a, c) => left.extend([a, c]),
            Op::Var => left.extend(sources.get(&v).into_iter().flatten()),
            _ => (),
        }
    }
    asked
}

/// edge.rs `rooted` for a body: values under sqrt/log/pow that could be less than 0 must not be FMA-fused in HLSL.
fn rooted(b: &Body) -> Vec<bool> {
    let mut above = vec![false; b.nodes.len()];
    let mut under = vec![false; b.nodes.len()];
    for (i, n) in b.nodes.iter().enumerate() {
        above[i] = match n.op {
            Op::F(x) => f32::from_bits(x) >= 0.,
            Op::Un(Un::Abs | Un::Sqrt | Un::Exp | Un::Fract, _) | Op::Dice(..) | Op::Cells(..) => true,
            Op::Bin(Bin::Hash, ..) => true,
            Op::Bin(Bin::Mul, a, c) if a == c => true,
            Op::Bin(Bin::Max, a, c) => above[a as usize] || above[c as usize],
            Op::Bin(Bin::Add | Bin::Mul | Bin::Div | Bin::Min | Bin::Pow, a, c) | Op::Pick(_, a, c) => above[a as usize] && above[c as usize],
            _ => false,
        };
        if let Op::Un(Un::Sqrt | Un::Log, a) | Op::Bin(Bin::Pow, a, _) = n.op {
            under[a as usize] |= !above[a as usize];
        }
    }
    under
}

impl Writer<'_> {
    fn wgsl(&self) -> bool {
        self.tongue == Tongue::Wgsl
    }
    fn line(&mut self, text: std::fmt::Arguments) {
        for _ in 0..self.deep {
            self.out.push_str("    ");
        }
        self.out.write_fmt(text).unwrap();
        self.out.push('\n');
    }
    fn word(&mut self, w: Word) -> &'static str {
        if !self.used.contains(&w) {
            self.used.push(w)
        }
        w.name()
    }
    fn decl_let(&mut self, v: Val, text: &str) {
        let k = kind(self.tongue, self.of.kind(v));
        if self.wgsl() {
            self.line(format_args!("let v{v}: {k} = {text};"));
        } else {
            let p = if self.rooted[v as usize] && self.of.kind(v) == Kind::F32 { "precise " } else { "" };
            self.line(format_args!("{p}{k} v{v} = {text};"));
        }
        self.said[v as usize] = format!("v{v}");
    }
    /// A name for a value that is written to more than once.
    fn var(&mut self, v: Val, first: &str) {
        self.var_precise(v, first, false);
    }
    fn var_precise(&mut self, v: Val, first: &str, force_precise: bool) {
        let k = kind(self.tongue, self.of.kind(v));
        if self.wgsl() {
            self.line(format_args!("var v{v}: {k} = {first};"));
        } else {
            let p = if (force_precise || self.rooted[v as usize]) && self.of.kind(v) == Kind::F32 { "precise " } else { "" };
            self.line(format_args!("{p}{k} v{v} = {first};"));
        }
        self.said[v as usize] = format!("v{v}");
    }
    fn zero(&self, v: Val) -> &'static str {
        match self.of.kind(v) {
            Kind::F32 => if self.wgsl() { "0.0" } else { "0.0f" },
            Kind::I32 => "0",
            Kind::Bool => "false",
        }
    }
    fn op(&mut self, v: Val) -> Res<String> {
        let said = |s: &Self, v: Val| s.said[v as usize].clone();
        Ok(match self.of.op(v) {
            Op::F(x) if !self.wgsl() || f32::from_bits(x).is_finite() => number(self.tongue, f32::from_bits(x)),
            Op::F(_) => return Err("a constant that is no number: a browser refuses it".into()),
            Op::I(i32::MIN) => "(-2147483647 - 1)".into(),
            Op::I(k) if k < 0 => format!("({k})"),
            Op::I(k) => k.to_string(),
            Op::B(b) => b.to_string(),
            Op::Arg(k) => self.args[k as usize].clone(),
            Op::Dial(k) => (self.dial)(k)?,
            Op::Un(g, a) => {
                self.cut |= g == Un::ToI;
                let a = said(self, a);
                match g {
                    Un::Neg | Un::INeg => format!("(-{a})"),
                    Un::Abs | Un::IAbs => format!("abs({a})"),
                    Un::Floor => format!("floor({a})"),
                    Un::Ceil => format!("ceil({a})"),
                    Un::Fract => format!("({a} - floor({a}))"),
                    Un::Sqrt => format!("sqrt({a})"),
                    Un::Sin => format!("clamp(sin({a}), -1.0, 1.0)"),
                    Un::Cos => format!("clamp(cos({a}), -1.0, 1.0)"),
                    Un::Exp => format!("exp({a})"),
                    Un::Log => format!("log({a})"),
                    Un::Atan => format!("atan({a})"),
                    Un::Not => format!("(!{a})"),
                    Un::ToF => if self.wgsl() { format!("f32({a})") } else { format!("((float)({a}))") },
                    Un::Count => if self.wgsl() { format!("i32({a})") } else { format!("(({a}) ? 1 : 0)") },
                    Un::ToI => format!("ax_cut({a})"),
                }
            }
            Op::Bin(g, a_id, b_id) => {
                let power = if let (Bin::Pow, Op::F(by)) = (g, self.of.op(b_id)) { product(&said(self, a_id), f32::from_bits(by)) } else { None };
                self.whole |= matches!(g, Bin::IDiv | Bin::IRem);
                let (a, b) = (said(self, a_id), said(self, b_id));
                let infix = |w: &str| format!("({a} {w} {b})");
                match g {
                    Bin::Add | Bin::IAdd => infix("+"),
                    Bin::Sub | Bin::ISub => infix("-"),
                    Bin::Mul | Bin::IMul => infix("*"),
                    Bin::Div if self.counted[v as usize] => format!("{}({a}, {b})", self.word(Word::Over)),
                    Bin::Div => infix("/"),
                    Bin::Lt | Bin::ILt => infix("<"),
                    Bin::Le | Bin::ILe => infix("<="),
                    Bin::Gt => infix(">"),
                    Bin::Ge => infix(">="),
                    Bin::Eq if !self.wgsl() && a_id == b_id => format!("(!isnan({a}))"),
                    Bin::Ne if !self.wgsl() && a_id == b_id => format!("isnan({a})"),
                    Bin::Eq | Bin::IEq => infix("=="),
                    Bin::Ne | Bin::INe | Bin::Differ => infix("!="),
                    Bin::Both => infix("&&"),
                    Bin::Either => infix("||"),
                    Bin::Min | Bin::IMin => format!("min({a}, {b})"),
                    Bin::Max | Bin::IMax => format!("max({a}, {b})"),
                    Bin::Pow => match power {
                        Some(p) => p,
                        None => format!("{}({a}, {b})", self.word(Word::Pow)),
                    },
                    Bin::Atan2 => format!("{}({a}, {b})", self.word(Word::Atan2)),
                    Bin::Hash => format!("{}({a}, {b})", self.word(Word::Hash)),
                    Bin::IDiv => format!("ax_idiv({a}, {b})"),
                    Bin::IRem => format!("ax_irem({a}, {b})"),
                }
            }
            Op::Pick(c, a, b) => {
                if self.wgsl() {
                    format!("select({}, {}, {})", said(self, b), said(self, a), said(self, c))
                } else {
                    format!("(({}) ? ({}) : ({}))", said(self, c), said(self, a), said(self, b))
                }
            }
            Op::Noise([x, y, z]) => {
                let name = self.word(Word::Noise);
                format!("{name}({}, {}, {})", said(self, x), said(self, y), said(self, z))
            }
            Op::Dice(..) | Op::Cells(..) => unreachable!("handled in block() with scoped deduplication"),
            Op::Row | Op::Load { .. } => return Err("a function reads no rows".into()),
            Op::Var => return Err("a value nobody gives".into()),
        })
    }
    fn block(&mut self, code: &[Item]) -> Res<()> {
        for item in code {
            if self.out.len() > 8 << 20 {
                return Err("a program of more than 8 MB".into());
            }
            match item {
                Item::Do(v) => {
                    match self.of.op(*v) {
                        Op::Dice(lane, [x, y, z, own]) => {
                            let key = (true, [x, y, z, own]);
                            let first = match self.thrown.iter().rev().find_map(|m| m.get(&key).copied()) {
                                Some(id) => id,
                                None => {
                                    let w = self.word(Word::Dice);
                                    let (sx, sy, sz, so) = (self.said[x as usize].clone(), self.said[y as usize].clone(), self.said[z as usize].clone(), self.said[own as usize].clone());
                                    if self.wgsl() {
                                        self.line(format_args!("let c{v} = {w}(vec3<f32>({sx}, {sy}, {sz}), {so});"));
                                    } else {
                                        self.line(format_args!("float3 c{v} = {w}(float3({sx}, {sy}, {sz}), {so});"));
                                    }
                                    self.thrown.last_mut().unwrap().insert(key, *v);
                                    *v
                                }
                            };
                            self.said[*v as usize] = format!("c{first}.{}", ["x", "y", "z"][lane as usize]);
                            continue;
                        }
                        Op::Cells(lane, [x, y, z]) => {
                            let key = (false, [x, y, z, NONE]);
                            let first = match self.thrown.iter().rev().find_map(|m| m.get(&key).copied()) {
                                Some(id) => id,
                                None => {
                                    let w = self.word(Word::Cells);
                                    let (sx, sy, sz) = (self.said[x as usize].clone(), self.said[y as usize].clone(), self.said[z as usize].clone());
                                    if self.wgsl() {
                                        self.line(format_args!("let c{v} = {w}({sx}, {sy}, {sz});"));
                                    } else {
                                        self.line(format_args!("float3 c{v} = {w}({sx}, {sy}, {sz});"));
                                    }
                                    self.thrown.last_mut().unwrap().insert(key, *v);
                                    *v
                                }
                            };
                            self.said[*v as usize] = format!("c{first}.{}", ["x", "y", "z"][lane as usize]);
                            continue;
                        }
                        _ => (),
                    }
                    let text = self.op(*v)?;
                    if self.of.op(*v).fixed() || matches!(self.of.op(*v), Op::Arg(_)) {
                        self.said[*v as usize] = text;
                        continue;
                    }
                    self.decl_let(*v, &text);
                }
                Item::If(x) => {
                    for o in &x.outs {
                        let zero = self.zero(o[0]);
                        self.var(o[0], zero);
                    }
                    let test = self.said[x.test as usize].clone();
                    self.line(format_args!("if ({test}) {{"));
                    for (arm, k) in [(&x.yes, 1), (&x.no, 2)] {
                        self.deep += 1;
                        self.thrown.push(HashMap::new());
                        self.block(arm)?;
                        self.thrown.pop();
                        for o in &x.outs {
                            let from = self.said[o[k] as usize].clone();
                            self.line(format_args!("v{} = {from};", o[0]));
                        }
                        self.deep -= 1;
                        self.line(format_args!("{}", if k == 1 { "} else {" } else { "}" }));
                    }
                }
                Item::Loop(l) => {
                    for c in &l.carries {
                        let first = self.said[c.first as usize].clone();
                        let carry_rooted = !self.wgsl() && self.rooted[c.inside as usize];
                        self.var_precise(c.after, &first, carry_rooted);
                        self.said[c.inside as usize] = format!("v{}", c.after);
                    }
                    let from = self.said[l.from as usize].clone();
                    self.var(l.counter, &from);
                    let (k, n, to) = (format!("v{}", l.counter), format!("n{}", l.counter), self.said[l.to as usize].clone());
                    if self.wgsl() {
                        self.line(format_args!("for (var {n}: u32 = 0u; {n} < {}u && {k} < {to}; {n} = {n} + 1u) {{", l.most));
                    } else {
                        self.line(format_args!("[loop] for (uint {n} = 0u; {n} < {}u && {k} < {to}; {n}++) {{", l.most));
                    }
                    self.deep += 1;
                    self.thrown.push(HashMap::new());
                    self.block(&l.head)?;
                    if let Some(go) = l.go {
                        let go = self.said[go as usize].clone();
                        self.line(format_args!("if (!{go}) {{ break; }}"));
                    }
                    self.thrown.push(HashMap::new());
                    self.block(&l.body)?;
                    self.thrown.pop();
                    self.thrown.pop();
                    // Everything that comes next is read before any of it is written.
                    for c in &l.carries {
                        let (next, kt) = (self.said[c.next as usize].clone(), kind(self.tongue, self.of.kind(c.after)));
                        if self.wgsl() {
                            self.line(format_args!("let t{}: {kt} = {next};", c.after));
                        } else {
                            let p = if (self.rooted[c.after as usize] || self.rooted[c.inside as usize]) && self.of.kind(c.after) == Kind::F32 {
                                "precise "
                            } else {
                                ""
                            };
                            self.line(format_args!("{p}{kt} t{} = {next};", c.after));
                        }
                    }
                    for c in &l.carries {
                        self.line(format_args!("v{0} = t{0};", c.after));
                    }
                    self.line(format_args!("{k} = {k} + 1;"));
                    self.deep -= 1;
                    self.line(format_args!("}}"));
                }
            }
        }
        Ok(())
    }
}

/// How WGSL or HLSL writes a type of numbers.
fn name(t: Tongue, ty: &Ty) -> Option<String> {
    Some(match (t, ty) {
        (_, Ty::Plain(s)) if s.n == 1 => kind(t, s.kind).into(),
        (Tongue::Wgsl, Ty::Plain(s)) if s.matrix => format!("mat{0}x{0}<f32>", s.n.isqrt()),
        (Tongue::Wgsl, Ty::Plain(s)) => format!("vec{}<{}>", s.n, kind(t, s.kind)),
        (_, Ty::Plain(s)) if s.matrix => format!("float{0}x{0}", s.n.isqrt()),
        (_, Ty::Plain(s)) => format!("{}{}", kind(t, s.kind), s.n),
        (Tongue::Wgsl, Ty::Choice(_)) => "i32".into(),
        (_, Ty::Choice(_)) => "int".into(),
        _ => return None,
    })
}

/// A function in WGSL (`Tongue::Wgsl`) or HLSL (`Tongue::Hlsl`) with its loops, branches, `ax_noise` and `ax_cells` kept.
pub fn function_in(tongue: Tongue, f: &Function, types: &Types, called: &str, dial: &dyn Fn(u16) -> Res<String>) -> Res<String> {
    let bad = |e: String| format!("{}: {e}", f.name);
    let body = ease(&f.body, &Ease::default()).map_err(bad)?;
    let wgsl = tongue == Tongue::Wgsl;
    let (mut params, mut args) = (vec![], vec![]);
    for (k, (own, ty)) in f.params.iter().enumerate() {
        let word = name(tongue, ty).ok_or_else(|| bad(format!("`{own}` is a {}, which only functions of its module know", types.told(ty))))?;
        params.push(if wgsl { format!("a{k}: {word}") } else { format!("{word} a{k}") });
        match ty {
            // IR and WGSL address columns first; HLSL indexes and constructs by rows.
            Ty::Plain(s) if s.matrix => {
                let m = s.n.isqrt();
                args.extend((0..s.n).map(|c| if wgsl { format!("a{k}[{}][{}]", c / m, c % m) } else { format!("a{k}[{}][{}]", c % m, c / m) }));
            }
            Ty::Plain(s) if s.n > 1 => args.extend((0..s.n).map(|c| format!("a{k}.{}", ["x", "y", "z", "w"][c]))),
            _ => args.push(format!("a{k}")),
        }
    }
    let result = name(tongue, &f.result).ok_or_else(|| bad(format!("it gives a {}, which only functions of its module know", types.told(&f.result))))?;
    let mut w = Writer {
        tongue,
        of: &body,
        counted: counted(&body),
        rooted: if wgsl { vec![] } else { rooted(&body) },
        said: vec![String::new(); body.nodes.len()],
        out: String::new(),
        deep: 1,
        dial,
        args,
        used: vec![],
        thrown: vec![HashMap::new()],
        whole: false,
        cut: false,
    };
    w.block(&body.code).map_err(bad)?;
    let is_matrix = matches!(&f.result, Ty::Plain(s) if s.matrix);
    let many = body.outs.len();
    let outs: Vec<&str> = (0..many)
        .map(|i| {
            let idx = if !wgsl && is_matrix {
                let m = many.isqrt();
                (i % m) * m + (i / m)
            } else {
                i
            };
            w.said[body.outs[idx] as usize].as_str()
        })
        .collect();
    let last = if outs.len() == 1 { outs[0].to_string() } else { format!("{result}({})", outs.join(", ")) };
    let mut help = words(tongue, |k| w.used.contains(&k));
    if w.whole {
        if wgsl {
            help += "fn ax_idiv(a: i32, b: i32) -> i32 { if (b == 0) { return 0; } if (b == -1) { return -a; } let q = a / b; let r = a - q * b; if (r != 0 && (r < 0) != (b < 0)) { return q - 1; } return q; }\n";
            help += "fn ax_irem(a: i32, b: i32) -> i32 { if (b == 0 || b == -1) { return 0; } let r = a - (a / b) * b; if (r != 0 && (r < 0) != (b < 0)) { return r + b; } return r; }\n";
        } else {
            help += "#ifndef AX_FLOW_WHOLE\n#define AX_FLOW_WHOLE\n";
            help += "int ax_idiv(int a, int b) { if (b == 0) return 0; if (b == -1) return -a; int q = a / b; int r = a - q * b; if (r != 0 && (r < 0) != (b < 0)) return q - 1; return q; }\n";
            help += "int ax_irem(int a, int b) { if (b == 0 || b == -1) return 0; int r = a - (a / b) * b; if (r != 0 && (r < 0) != (b < 0)) return r + b; return r; }\n";
            help += "#endif\n";
        }
    }
    if w.cut {
        if wgsl {
            help += "fn ax_cut(a: f32) -> i32 { if (a != a) { return 0; } if (a >= 2147483648.0) { return 2147483647; } return i32(max(a, -2147483648.0)); }\n";
        } else {
            help += "#ifndef AX_FLOW_CUT\n#define AX_FLOW_CUT\n";
            help += "int ax_cut(float a) { if (isnan(a)) return 0; if (a >= 2147483648.0f) return 2147483647; return (int)max(a, -2147483648.0f); }\n";
            help += "#endif\n";
        }
    }
    if wgsl {
        Ok(format!("{help}fn {called}({}) -> {result} {{\n{}    return {last};\n}}\n", params.join(", "), w.out))
    } else {
        Ok(format!("{help}{result} {called}({}) {{\n{}    return {last};\n}}\n", params.join(", "), w.out))
    }
}

/// A function in WGSL to stand in somebody else's program, called `called`, after the words it uses. `dial` says where a dial is read from.
pub fn function(f: &Function, types: &Types, called: &str, dial: &dyn Fn(u16) -> Res<String>) -> Res<String> {
    function_in(Tongue::Wgsl, f, types, called, dial)
}

/// One function of a module in WGSL, its dials as `ax_dial_K`: whoever puts it into a program says what they are there.
pub fn alone(source: &Source, function: &str, called: &str) -> Res<String> {
    among(&Module::look(source).0, function, called)
}
/// The same in WGSL of a module that was looked at before.
pub fn among(m: &Module, function: &str, called: &str) -> Res<String> {
    self::function(m.function(function)?, &m.types, called, &|k| Ok(format!("ax_dial_{k}")))
}

/// One function of a module in HLSL, with loops, branches, `ax_noise` and `ax_cells` kept. `live`: read dials from `ax_dials[k/4][k%4]`.
pub fn alone_hlsl(source: &Source, function: &str, called: &str, live: bool) -> Res<String> {
    among_hlsl(&Module::look(source).0, function, called, live)
}
/// The same in HLSL of a module that was looked at before.
pub fn among_hlsl(m: &Module, function: &str, called: &str, live: bool) -> Res<String> {
    function_in(Tongue::Hlsl, m.function(function)?, &m.types, called, &|k| {
        if live && (k as usize) < DIALS {
            Ok(format!("ax_dials[{}][{}]", k / 4, k % 4))
        } else {
            let v = m.numbers.get(k as usize).copied().unwrap_or(0.);
            Ok(number(Tongue::Hlsl, v))
        }
    })
}
