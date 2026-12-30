//! A module read and checked, with everything that is wrong with it or only looks it; and the way back for hosts that know only the older words (`lend`).
use super::{
    bridge,
    check::{check, check_with, Function, Made, Shape, Ty, Types},
    read::{leaves, read, words, written, Does, Expr, Fault, Func, Is, Spot, Stmt, Tree, TypeName},
};
use crate::field::{
    kernel,
    pipeline,
    source::{Dial, Note, Source},
    Program,
};
use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    fmt::Write,
    sync::Arc,
};

type Res<T> = Result<T, String>;

#[derive(Clone, Debug, Default)]
pub struct Module {
    pub types: Types,
    pub functions: BTreeMap<String, Arc<Function>>,
    pub kernels: Vec<Made>,
    /// What every component of a dial stands at.
    pub numbers: Vec<f32>,
}

/// Between what a component of a dial goes, by its place among all of them.
fn spans(dials: &[Dial]) -> Vec<Option<[f32; 2]>> {
    dials.iter().flat_map(|d| vec![d.range; d.value.len()]).collect()
}

impl Module {
    /// A module as far as it can be read, and all there is to say of it.
    pub fn look(source: &Source) -> (Module, Vec<Note>) {
        let mut told = vec![];
        let (rest, steps) = pipeline::split_all(&source.text, &mut told);
        let mut notes: Vec<Note> = told.iter().map(|e| source.note(e)).collect();
        let mut faults: Vec<Fault> = vec![];
        let mut tree = read(&rest, &mut faults);
        if let Some(rich) = &source.rich {
            // What was written in the newer words is taken as it was written, and all that was made of it is left.
            let mut own = read(&shelled(rich), &mut faults);
            let has = |f: &Func| own.functions.iter().chain(&own.kernels).any(|o| o.name == f.name);
            tree.functions.retain(|f| !has(f) && !own.constants.iter().any(|c| c.name == f.name));
            tree.kernels.retain(|f| !has(f));
            tree.records.retain(|r| !own.records.iter().any(|o| o.name == r.name));
            own.functions.append(&mut tree.functions);
            own.kernels.append(&mut tree.kernels);
            own.records.append(&mut tree.records);
            own.dials.append(&mut tree.dials);
            own.broken.append(&mut tree.broken);
            tree = own;
        }
        let ranges = spans(&source.dials);
        let done = check(&tree, &|k: u16| ranges.get(k as usize).copied().flatten(), &mut faults);
        doubts(&tree, source, &mut faults);
        notes.extend(faults.iter().map(|f| source.shown(f)));
        if !notes.iter().any(|n| n.grave) {
            let plain: Vec<kernel::Kernel> = done.kernels.iter().map(|k| older(k, &done.types)).collect();
            notes.extend(pipeline::validate_all(&steps, &plain).iter().map(|e| source.note(e)));
        }
        let mut numbers: Vec<f32> = source.dials.iter().flat_map(|d| d.value.iter().copied()).collect();
        for (k, v) in &tree.dials {
            if *k as usize >= numbers.len() {
                numbers.resize(*k as usize + 1, 0.);
            }
            numbers[*k as usize] = *v;
        }
        (Module { types: done.types, functions: done.functions, kernels: done.kernels, numbers }, notes)
    }
    /// The module, or what is wrong with it.
    pub fn of(source: &Source) -> Res<Module> {
        let (module, notes) = Module::look(source);
        let grave: Vec<String> = notes.iter().filter(|n| n.grave).map(Note::to_string).collect();
        if grave.is_empty() { Ok(module) } else { Err(grave.join("\n")) }
    }
    /// A text that stands alone.
    pub fn plain(text: &str) -> Res<Module> {
        Module::of(&Source::plain(text)?)
    }
    pub fn function(&self, name: &str) -> Res<&Arc<Function>> {
        self.functions.get(name).ok_or_else(|| {
            let near = super::check::like(name, self.functions.keys().map(String::as_str));
            format!("no function {name}{}", near.map_or(String::new(), |n| format!("; did you mean {n}?")))
        })
    }
    /// A function written out as registers, for whoever takes a `Program`.
    pub fn program(&self, function: &str) -> Res<Program> {
        bridge::program(self.function(function)?, &self.types, &|k| self.numbers.get(k as usize).copied().unwrap_or(0.))
    }
}

/// Collect variable reads for diagnostics, or function references for the derivative pass.
/// An explicit call always names a function. A bare name can call one only outside local bindings.
struct References<'a> {
    found: HashSet<&'a str>,
    locals: Option<Vec<&'a str>>,
}
fn asked<'a>(e: &'a Expr, to: &mut References<'a>) {
    match &e.is {
        Is::Number(..) | Is::Truth(_) => (),
        Is::Name(n) => {
            if to.locals.as_ref().is_none_or(|bound| !bound.contains(&n.as_str())) {
                to.found.insert(n);
            }
        }
        Is::Unary(_, a) | Is::Member(a, _) => asked(a, to),
        Is::Binary(_, a, b) | Is::Index(a, b) => {
            asked(a, to);
            asked(b, to)
        }
        Is::Call(n, of) => {
            if to.locals.is_some() {
                to.found.insert(n);
            }
            of.iter().for_each(|e| asked(e, to))
        }
        Is::List(_, of, _) => of.iter().for_each(|e| asked(e, to)),
        Is::Record(_, of) => of.iter().for_each(|f| asked(&f.1, to)),
    }
}
/// The names a block asks for, and those it makes with where it does.
fn names<'a>(b: &'a [Stmt], asks: &mut References<'a>, makes: &mut Vec<(&'a str, Spot)>) {
    let start = asks.locals.as_ref().map_or(0, Vec::len);
    for s in b {
        match &s.does {
            Does::Let(n, _, e) => {
                e.iter().for_each(|e| asked(e, asks));
                if let Some(locals) = &mut asks.locals {
                    locals.push(n);
                } else {
                    makes.push((n, s.at));
                }
            }
            Does::Set(place, _, e) => {
                // Being written to is not being asked for, but which row is.
                let mut at = place;
                while let Is::Member(of, _) | Is::Index(of, _) = &at.is {
                    if let Is::Index(_, k) = &at.is {
                        asked(k, asks)
                    }
                    at = of
                }
                asked(e, asks)
            }
            Does::Return(e) => e.iter().for_each(|e| asked(e, asks)),
            Does::If(t, a, z) => {
                asked(t, asks);
                names(a, asks, makes);
                names(z, asks, makes)
            }
            Does::Count { name, from, to, most, body, .. } => {
                [from, to].into_iter().chain(most).for_each(|e| asked(e, asks));
                if let Some(locals) = &mut asks.locals {
                    locals.push(name);
                }
                names(body, asks, makes);
                if let Some(locals) = &mut asks.locals {
                    locals.pop();
                }
            }
            Does::While { test, most, body } => {
                asked(test, asks);
                asked(most, asks);
                names(body, asks, makes)
            }
            Does::Match { on, arms, other } => {
                asked(on, asks);
                for (of, body) in arms {
                    of.iter().for_each(|e| asked(e, asks));
                    names(body, asks, makes)
                }
                other.iter().for_each(|b| names(b, asks, makes))
            }
            Does::Break | Does::Continue => (),
        }
    }
    if let Some(locals) = &mut asks.locals {
        locals.truncate(start);
    }
}
/// What is not wrong but looks it: a dial that is turned for nothing, a name that hides one of the module's, a number nobody asks for.
fn doubts(tree: &Tree, source: &Source, faults: &mut Vec<Fault>) {
    let mut doubt = |at: Spot, says: String, help: &str| faults.push(Fault { grave: false, ..Fault::new(at, says).help(help) });
    let own = |f: &&Func| source.is_written(f.at.line as usize);
    let all = || tree.functions.iter().chain(&tree.kernels).filter(own);
    let dials: HashSet<&str> = source.dials.iter().map(|d| d.name.as_str()).collect();
    for (d, line) in source.dialled() {
        if !source.named(&d.name) && !all().any(|f| f.names.contains(&d.name)) {
            doubt(Spot { line: line as u32, column: 0 }, format!("nobody reads the dial `{}`", d.name), "turning it changes nothing");
        }
    }
    let bare: HashSet<&str> = tree.functions.iter().filter(|f| f.params.is_empty()).map(|f| f.name.as_str()).chain(tree.constants.iter().map(|c| c.name.as_str())).collect();
    for f in all() {
        let (mut asks, mut makes) = (References { found: HashSet::new(), locals: None }, vec![]);
        names(&f.body, &mut asks, &mut makes);
        for (n, at) in f.params.iter().map(|p| (p.name.as_str(), p.at)).chain(makes.iter().copied()) {
            if bare.contains(n) {
                doubt(at, format!("`{n}` hides the {} of that name in {}", if dials.contains(n) { "dial" } else { "number" }, f.name), "give it a name of its own");
            }
        }
        for (n, at) in makes {
            if !asks.found.contains(n) && !n.starts_with('_') {
                doubt(at, format!("nobody asks for `{n}`"), "");
            }
        }
    }
}

/// What the older checks of a pipeline want to know of a kernel.
fn older(k: &Made, types: &Types) -> kernel::Kernel {
    kernel::Kernel {
        name: k.kernel.name.clone(),
        buffers: k.kernel.ports.iter().zip(&k.holds).map(|(p, t)| kernel::Buffer { name: p.name.clone(), ty: bridge::lies(types, t), width: p.width, len: p.len, write: p.write }).collect(),
        ..kernel::Kernel::default()
    }
}

/// A module without the lines that are no declarations of functions, kernels, structs, enums and constants. Every line stays where it was.
fn shelled(text: &str) -> String {
    const STEPS: [&str; 8] = ["mesh", "buffer", "dispatch", "state", "places", "gather", "node", "module"];
    let mut out = String::with_capacity(text.len());
    let mut deep = 0i32;
    for raw in text.split_inclusive('\n') {
        let code = raw.split_once("//").map_or(raw, |(c, _)| c).trim();
        let word = code.split(char::is_whitespace).next().unwrap_or("");
        if deep == 0 && STEPS.contains(&word) {
            out.extend(raw.chars().map(|c| if matches!(c, '\n' | '\r') { c } else { ' ' }));
            continue;
        }
        deep += code.bytes().map(|c| (c == b'{') as i32 - (c == b'}') as i32).sum::<i32>();
        out += raw;
    }
    out
}

/// What `lend` makes of a module that is written in newer words.
pub struct Lent {
    /// The module without what the older readers do not know, every line where it was.
    pub text: String,
    /// The same said in the older words.
    pub added: String,
    /// What cannot be said in them, and why.
    pub refused: Vec<String>,
    pub constants: Vec<String>,
    /// Whether any function or kernel held back because it calls a derivative that was not expanded yet.
    pub waited: bool,
    /// Writes to parameters in the original functions, before lowering turns them into new registers.
    pub assigned: BTreeMap<String, Vec<String>>,
}

/// Say a module so that every host can read it that was there before this compiler. Nothing if it is in the older words already. `numbers`:
/// what the dials stand for, as `Source` writes it. `derived`: functions that `derive` is going to make. An error is everything that is wrong with it.
pub fn lend(text: &str, numbers: &str, dials: &[Dial], derived: &[String]) -> Result<Option<Lent>, Vec<Fault>> {
    let quiet = shelled(text);
    let mut faults = vec![];
    let mut tree = read(&format!("{}\n{numbers}", quiet.trim_end_matches('\n')), &mut faults);
    if !newer(&tree) && !(faults.iter().any(|f| f.grave) && hints(&quiet)) {
        return Ok(None);
    }
    // Before `derive::expand` runs, functions and kernels that call a not-yet-expanded derivative are held aside for a second pass.
    let initial_derived: BTreeSet<String> = derived.iter().flat_map(|d| [d.clone(), format!("{d}_ok")]).collect();
    let mut caller_waits: BTreeSet<String> = BTreeSet::new();
    let mut lent = Lent {
        text: String::new(), added: String::new(), refused: vec![], constants: tree.constants.iter().map(|c| c.name.clone()).collect(),
        waited: false, assigned: BTreeMap::new(),
    };
    let mut gone: Vec<String> = vec![];
    if !initial_derived.is_empty() {
        let mut callers: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for f in tree.functions.iter().chain(&tree.kernels) {
            let mut changes = vec![];
            written(&f.body, &mut changes);
            let params: Vec<_> = f.params.iter().filter(|p| changes.contains(&p.name.as_str())).map(|p| p.name.clone()).collect();
            if !params.is_empty() {
                lent.assigned.insert(f.name.clone(), params);
            }
            let bound = f.params.iter().map(|p| p.name.as_str()).chain(f.any.iter().map(String::as_str)).collect();
            let mut calls = References { found: HashSet::new(), locals: Some(bound) };
            names(&f.body, &mut calls, &mut vec![]);
            for callee in calls.found {
                callers.entry(callee).or_default().push(&f.name);
            }
        }
        let mut pending: Vec<_> = initial_derived.iter().map(String::as_str).collect();
        while let Some(name) = pending.pop() {
            for caller in callers.remove(name).unwrap_or_default() {
                if !initial_derived.contains(caller) && caller_waits.insert(caller.to_owned()) {
                    pending.push(caller);
                }
            }
        }
        lent.waited = !caller_waits.is_empty();
        gone.extend(caller_waits.iter().cloned());
        tree.functions.retain(|f| !caller_waits.contains(&f.name));
        tree.kernels.retain(|f| !caller_waits.contains(&f.name));
    }
    // Whatever names something new, or names something that does, is said anew.
    let mut fresh: BTreeSet<&str> = tree.constants.iter().map(|c| c.name.as_str()).chain(tree.choices.iter().map(|c| c.name.as_str())).collect();
    fresh.extend(tree.functions.iter().chain(&tree.kernels).filter(|f| new_function(f, &tree)).map(|f| f.name.as_str()));
    fresh.extend(tree.records.iter().filter(|r| r.fields.iter().any(|f| new_field(&f.ty))).map(|r| r.name.as_str()));
    loop {
        let was = fresh.len();
        for f in &tree.functions {
            let takes_records = |t: &TypeName| matches!(t, TypeName::Named(n, _) if tree.records.iter().any(|r| r.name == *n));
            if f.names.iter().any(|n| *n != f.name && fresh.contains(n.as_str())) || f.names.iter().any(|n| tree.records.iter().any(|r| r.name == *n)) || f.params.iter().any(|p| takes_records(&p.ty)) {
                fresh.insert(&f.name);
            }
        }
        for k in &tree.kernels {
            if k.names.iter().any(|n| *n != k.name && fresh.contains(n.as_str())) {
                fresh.insert(&k.name);
            }
        }
        if fresh.len() == was {
            break;
        }
    }
    // Only keep `noise`/`cells` calls in lent older-word output when `noise` and `cells` in the non-fresh module text actually have the canonical grain bodies.
    let probe_names = super::check::Names::of(&tree, &mut vec![]);
    let keep_grain = [("noise", super::check::Grain::Noise), ("cells", super::check::Grain::Cells)]
        .into_iter()
        .all(|(g, kind)| !fresh.contains(g) && tree.functions.iter().find(|f| f.name == g).and_then(|f| probe_names.grain_of(f)) == Some(kind));
    let ranges = spans(dials);
    let done = check_with(&tree, &|k: u16| ranges.get(k as usize).copied().flatten(), keep_grain, &mut faults);
    faults.retain(|f| f.grave);
    if !faults.is_empty() {
        return Err(faults);
    }
    let of: BTreeMap<u16, f32> = tree.dials.iter().copied().collect();
    let dial = |k: u16| of.get(&k).copied().unwrap_or(0.);
    for c in &tree.constants {
        let quiet = |_: u16| -> Option<[f32; 2]> { None };
        let names = super::check::Names::of(&tree, &mut vec![]);
        if let Ok(v) = super::check::Lower::new(&names, &quiet).worth(&c.value) {
            if let Some(x) = v.first().filter(|x| v.len() == 1 && x.is_finite()) {
                writeln!(lent.added, "func {}() float {{ return {x:?} }}", c.name).unwrap();
            }
        }
    }
    for (name, fields) in &done.types.records {
        // One that holds a list or another struct lies in no buffer.
        let own: Option<Vec<String>> = fields.iter().map(|(n, t)| matches!(t, Ty::Choice(_) | Ty::Plain(Shape { matrix: false, .. })).then(|| format!("{n} {}", bridge::lies(&done.types, t)))).collect();
        if let Some(f) = own {
            writeln!(lent.added, "struct {name} {{ {} }}", f.join(", ")).unwrap();
        }
    }
    // What the older compiler does not take, for its depth, words, rows or instructions, is not lent: one such would spoil all the others.
    const LONG: usize = 1 << 20;
    let grain_stub = if keep_grain { "func noise(p vec3) float { return p.x }\nfunc cells(p vec3) vec3 { return p }\n" } else { "" };
    let known = format!("{grain_stub}{}", lent.added);
    let taken = |text: &str| -> Res<()> {
        let m = kernel::Module::parse(&format!("{known}{text}"))?;
        let p = crate::field::graph::Plan::parse(&m.source)?;
        crate::field::Compiler::faults(&p.source).into_iter().next().map_or(Ok(()), Err)
    };
    for f in tree.functions.iter().filter(|f| fresh.contains(f.name.as_str())) {
        // One that takes a struct is written out in whoever calls it, and nobody else can.
        if let Some(Ok(text)) = done.functions.get(&f.name).map(|f| bridge::function(f, &done.types, &dial)) {
            match taken(&text) {
                Ok(()) if lent.added.len() + text.len() < LONG => lent.added += &text,
                no => {
                    lent.refused.push(format!("{}: {}", f.name, no.err().unwrap_or_else(|| "the module is too long".into())));
                }
            }
        }
    }
    for k in done.kernels.iter().filter(|k| fresh.contains(k.kernel.name.as_str())) {
        match bridge::kernel(&k.kernel, &done.types, &k.holds, &dial).and_then(|text| taken(&text).map(|()| text)) {
            Ok(text) if lent.added.len() + text.len() < LONG => lent.added += &text,
            Ok(_) => lent.refused.push(format!("kernel {}: the module is too long", k.kernel.name)),
            Err(e) => lent.refused.push(e),
        }
    }
    // Blank what was said anew.
    let gone: Vec<(Spot, Spot)> = tree
        .spans
        .iter()
        .filter(|(n, ..)| fresh.contains(n.as_str()) || gone.contains(n) || tree.records.iter().any(|r| r.name == *n))
        .map(|(_, a, z)| (*a, *z))
        .collect();
    for (k, raw) in text.split_inclusive('\n').enumerate() {
        let line = k as u32 + 1;
        let mut column = 0;
        lent.text.extend(raw.chars().map(|c| {
            // Columns count bytes, as the reader does.
            let at = Spot { line, column: column + 1 };
            column += c.len_utf8() as u32;
            if !matches!(c, '\n' | '\r') && gone.iter().any(|(a, z)| *a <= at && at < *z) { ' ' } else { c }
        }));
    }
    Ok(Some(lent))
}

/// `buffer all Fighter = ...` told with how many numbers a row is, where a row is a struct, an enum or a list. Nothing if no line needs it.
pub fn wide(text: &str, rich: Option<&str>) -> Option<String> {
    let plain = ["float", "f32", "vec2", "vec3", "vec4", "quat"];
    // `buffer NAME TYPE =`: the type, and where it ends in the line.
    let of = |raw: &str| -> Option<(String, usize)> {
        let code = raw.split_once("//").map_or(raw, |(c, _)| c);
        let head = code.trim_start().strip_prefix("buffer")?.split_once('=')?.0;
        let ty = head.trim().split_once(char::is_whitespace)?.1.trim().to_string();
        let end = code.find('=')? - (head.len() - head.trim_end().len());
        (!plain.contains(&ty.as_str()) && !ty.contains(':')).then_some((ty, end))
    };
    if !text.lines().any(|l| of(l).is_some()) {
        return None;
    }
    let tree = read(&shelled(rich.unwrap_or(text)), &mut vec![]);
    let names = super::check::Names::of(&tree, &mut vec![]);
    let quiet = |_: u16| -> Option<[f32; 2]> { None };
    let mut out = String::with_capacity(text.len() + 64);
    for raw in text.split_inclusive('\n') {
        let width = of(raw).and_then(|(ty, end)| super::check::Lower::new(&names, &quiet).width_of(&ty).map(|n| (ty, n, end)));
        match width {
            Some((ty, n, end)) => {
                // Only a struct keeps its name; a whole number or a word of an enum lies there as a float.
                out += &raw[..end - ty.len()];
                match n {
                    n if tree.records.iter().any(|r| r.name == ty) => write!(out, "{ty}:{n}").unwrap(),
                    1 => out += "float",
                    n => write!(out, "vec{n}").unwrap(),
                }
                out += &raw[end..];
            }
            None => out += raw,
        }
    }
    Some(out)
}

/// The dials that the lines of a module go by which are no formulas: how many rows, how fine a sheet, what is a solid.
pub fn shaping(text: &str, dials: &[Dial]) -> Vec<String> {
    let tree = read(&shelled(text), &mut vec![]);
    let mut left: Vec<String> = vec![];
    for raw in text.lines() {
        let code = raw.split_once("//").map_or(raw, |(c, _)| c).trim();
        let (word, rest) = code.split_once(char::is_whitespace).unwrap_or((code, ""));
        // Of a sheet, a warp and places the function is a formula like any other; only what counts is taken.
        let counts = match word {
            "dispatch" | "gather" | "places" => rest.rsplit_once(" over ").map_or("", |r| r.1),
            "buffer" => rest.split_once('=').map_or("", |r| r.1),
            "mesh" => match rest.split_once('=').map(|r| r.1.trim()) {
                Some(m) if m.starts_with("sheet") => m.split_once(',').map_or("", |r| r.1),
                Some(m) if m.starts_with("solid") => m.split_once('(').map_or("", |r| r.1),
                _ => "",
            },
            _ => "",
        };
        left.extend(counts.split(|c: char| !c.is_alphanumeric() && c != '_').filter(|w| !w.is_empty()).map(String::from));
    }
    let mut seen: BTreeSet<String> = BTreeSet::new();
    while let Some(w) = left.pop() {
        if !seen.insert(w.clone()) {
            continue;
        }
        if let Some(f) = tree.functions.iter().find(|f| f.name == w) {
            left.extend(f.names.iter().cloned());
        }
    }
    dials.iter().map(|d| d.name.clone()).filter(|n| seen.contains(n)).collect()
}

/// What a sum of constants and functions of nothing comes to: `dispatch k(...) over COUNT*2`.
pub fn worth(text: &str, sum: &str) -> Res<f32> {
    let mut faults = vec![];
    let whole = format!("{}\nconst _sum = {sum}\n", shelled(text));
    let tree = read(&whole, &mut faults);
    if let Some(f) = faults.iter().find(|f| f.grave) {
        return Err(f.says.clone());
    }
    let names = super::check::Names::of(&tree, &mut faults);
    let quiet = |_: u16| -> Option<[f32; 2]> { None };
    let last = tree.constants.last().ok_or("nothing to work out")?;
    match super::check::Lower::new(&names, &quiet).worth(&last.value).map_err(|f| f.says)?[..] {
        [x] => Ok(x),
        _ => Err("this is more than one number".into()),
    }
}

/// Words that begin something only the newer reader knows, where it could not be read to its end.
fn hints(text: &str) -> bool {
    let Ok(all) = words(text) else { return false };
    all.windows(2).any(|w| matches!(w[0].word, "enum" | "const" | "while" | "match" | "break" | "continue" | "var") && !matches!(w[1].word, ":=" | "=" | "." | "[" | ")" | "," | "+" | "-" | "*" | "/" | "%" | "<" | ">" | "<=" | ">=" | "==" | "!="))
}
fn newer(t: &Tree) -> bool {
    !t.constants.is_empty() || !t.choices.is_empty() || t.records.iter().any(|r| r.grouped || r.fields.iter().any(|f| new_field(&f.ty))) || t.functions.iter().chain(&t.kernels).any(|f| new_function(f, t))
}
fn new_type(t: &TypeName) -> bool {
    const OLD: [&str; 14] = ["float", "f32", "bool", "mm", "m", "s", "vec2", "vec3", "vec4", "quat", "mat2", "mat3", "mat4", "uint"];
    !matches!(t, TypeName::Named(n, _) if OLD.contains(&n.as_str()))
}
/// What a field of a struct could not be before.
fn new_field(t: &TypeName) -> bool {
    new_type(t) || matches!(t, TypeName::Named(n, _) if n == "bool" || n == "uint" || n.starts_with("mat"))
}
/// What a row of a buffer could not be before.
fn new_port(t: &TypeName, tree: &Tree) -> bool {
    let (of, many) = match t {
        TypeName::Buffer(of, many) => (&**of, many.as_deref()),
        TypeName::List(many, of) => (&**of, Some(&**many)),
        TypeName::Named(..) => return true,
    };
    let old = matches!(of, TypeName::Named(n, _) if ["float", "f32", "mm", "m", "s", "vec2", "vec3", "vec4", "quat"].contains(&n.as_str()) || tree.records.iter().any(|r| r.name == *n));
    !old || many.is_some_and(|e| !matches!(e.is, Is::Number(..)))
}
/// Where an expression stands: in a kernel or a function, of which module.
#[derive(Clone, Copy)]
struct In<'a> {
    kernel: bool,
    tree: &'a Tree,
}
fn new_function(f: &Func, tree: &Tree) -> bool {
    let kernel = f.result.is_none();
    // The buffers of a kernel hold structs since there were any; a function that takes one is new.
    let params = if kernel { f.params.first().is_some_and(|p| matches!(&p.ty, TypeName::Named(n, _) if n == "int")) || f.params.iter().skip(1).any(|p| new_port(&p.ty, tree)) } else { f.params.iter().any(|p| new_type(&p.ty)) };
    f.chained || !f.any.is_empty() || params || f.result.as_ref().is_some_and(new_type) || new_block(&f.body, In { kernel, tree })
}
fn new_block(b: &[Stmt], at: In) -> bool {
    b.iter().any(|s| match &s.does {
        Does::Let(_, ty, e) => ty.is_some() || e.as_ref().is_none_or(|e| !old_kernel_list(e, at) && new_expr(e, at)),
        Does::Set(place, op, e) => op.is_some() || !at.kernel && !matches!(place.is, Is::Name(_)) || new_expr(e, at),
        Does::Return(e) => at.kernel || e.as_ref().is_none_or(|e| new_expr(e, at)),
        Does::If(t, a, z) => at.kernel || new_expr(t, at) || new_block(a, at) || new_block(z, at) || matches!(z.as_slice(), [Stmt { does: Does::If(..), .. }]),
        Does::Count { from, to, most, whole, body, .. } => {
            // The compiler behind this takes no `return` out of a loop, and no more than 64 rounds of one in a kernel.
            let long = !matches!((&from.is, &to.is), (Is::Number(a, ..), Is::Number(b, ..)) if !at.kernel || (1. ..=64.).contains(&(b - a)));
            *whole || most.is_some() || long || leaves(body)[0] || new_block(body, at)
        }
        Does::While { .. } | Does::Match { .. } | Does::Break | Does::Continue => true,
    })
}
/// The sole array literal form the older kernel lifter accepts: `a := [N]T{...}` with literal `1..=64` and a plain element type.
fn old_kernel_list(e: &Expr, at: In) -> bool {
    if !at.kernel {
        return false;
    }
    let Is::List(TypeName::List(count, elem), of, false) = &e.is else { return false };
    let Is::Number(n, [0, 0], Some(_)) = count.is else { return false };
    let TypeName::Named(ty, _) = elem.as_ref() else { return false };
    let plain = ["float", "f32", "mm", "m", "s", "vec2", "vec3", "vec4", "quat"].contains(&ty.as_str());
    plain && (1. ..=64.).contains(&n) && !of.is_empty() && !of.iter().any(|e| new_expr(e, at))
}
fn new_expr(e: &Expr, at: In) -> bool {
    const LATER: [&str; 8] = ["sum", "int", "float", "ivec2", "ivec3", "ivec4", "len", "isnan"];
    match &e.is {
        Is::Number(..) | Is::Truth(_) | Is::Name(_) => false,
        Is::Unary(_, a) | Is::Member(a, _) => new_expr(a, at),
        Is::Binary(_, a, b) => new_expr(a, at) || new_expr(b, at),
        // Kernels have always read their buffers so, and small lists of numbers on a binding.
        Is::Index(a, b) => !at.kernel || new_expr(a, at) || new_expr(b, at),
        Is::List(..) => true,
        Is::Record(..) => true,
        // A module may have a function of its own by such a name.
        Is::Call(n, args) => LATER.contains(&n.as_str()) && !at.tree.functions.iter().any(|f| f.name == *n) || args.iter().any(|e| new_expr(e, at)),
    }
}
