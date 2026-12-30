//! A module as its author writes it, made into the plain text the other readers know: `use` brings functions from the shelf (names.rs keeps those of several modules apart),
//! `dial` names a number a stage may turn, `curve` draws a line through points (curve.rs), and `sheet`, `warp`, `places` and a `join` of many are said in kernels and dispatches.
//! Every line stays where it was, so an error can say its own file and line.
use super::{cpu::Machine, flow::{module, read::Fault}, Compiler};
use std::{collections::{BTreeMap, BTreeSet}, fmt::{self, Write}, sync::{Arc, Mutex}};

#[path = "curve.rs"]
mod curve;
#[path = "derive.rs"]
mod derive;
#[path = "diff.rs"]
pub mod diff;
#[path = "names.rs"]
mod names;
#[path = "tiles.rs"]
pub mod tiles;

type Res<T> = Result<T, String>;
/// Where modules lie, asked by name.
pub type Shelf<'a> = &'a dyn Fn(&str) -> Option<String>;

#[test]
fn host_lists_keep_their_slots_and_never_become_formula_vectors() {
    let file = "module settings\n// group weights\ndial mass = 1,1,1,1,1,1,1,1,1,1,1 in 0.3..8\ndial gain = 2\n";
    let read = |v| Source::compose("settings", file, &|_| None, &[("mass".to_string(), v)]);
    let s = read(vec![3.; 11]).unwrap();
    assert_eq!(s.dials[0].value, vec![3.; 11]);
    assert!(!s.text.contains("vec11") && s.text.contains("_axdial(11, 2.0)"));
    assert!(read(vec![3.; 10]).is_err());
    assert!(read(vec![9.; 11]).is_err());
    assert!(read(vec![f32::NAN; 11]).is_err());
    for line in ["func weight() float { return 1 }", "derive attr = grad(weight, x)", "kernel draw() {}"] {
        let err = Source::plain(&format!("{file}{line}")).err().unwrap();
        assert!(err.contains("module.ax:3: dial `mass`"), "{err}");
    }
    assert!(Source::compose("m", "use settings", &|_| Some(file.into()), &[]).is_err());
}

#[test]
fn a_bundled_module_keeps_dials_and_runs_without_its_shelf() {
    let shelf = |n: &str| match n {
        "helper" => Some("module helper\ndial scale = 2\nfunc helper_val(x float) float { return x * scale }\nfunc shared(x float) float { return x + 10 }\n".into()),
        _ => None,
    };
    let root = "module main\nuse helper\ndial scale = 3\nfunc shared(x float) float { return x * 100 }\nfunc out(x float) float { return helper_val(x) + shared(x) + helper.shared(x) + scale }\n";
    let (included, bundled) = Source::bundle("main", root, &shelf).unwrap();
    assert_eq!(included, vec!["main", "helper"]);
    assert!(!bundled.contains("use helper"), "{bundled}");
    let unpacked = Source::compose("main", root, &shelf, &[("scale".into(), vec![5.])]).unwrap();
    let repacked = Source::compose("main", &bundled, &|_| None, &[("scale".into(), vec![5.])]).unwrap();
    let f1 = unpacked.library().unwrap();
    let f2 = repacked.library().unwrap();
    let a = Machine::<1>::default().eval(f1.function("out").unwrap(), &[4.]).unwrap()[0];
    let b = Machine::<1>::default().eval(f2.function("out").unwrap(), &[4.]).unwrap()[0];
    assert_eq!(a, b);
}

#[test]
fn a_gathered_sheet_runs_again_without_its_shelf() {
    let file = "module tile\ndial wide = 2\nfunc flat(u, v float) vec3 { x := u*wide; return vec3(x, v, 0) }\nmesh skin = sheet(flat, wide, 1)\nfunc lift(p vec3) vec3 { return p + vec3(0, 0, 1) }\nmesh top = warp(lift, skin)\n";
    let saved = Source::gather("tile", &|_| Some(file.into()), &[("wide".into(), vec![4.])]).unwrap().text;
    let s = Source::plain(&saved).unwrap();
    assert!(s.library().unwrap().function("flat").is_some());
    let mut m = super::run::Module::of(&s, &Default::default(), None).unwrap();
    m.show().unwrap();
    let [points, faces] = m.shape("top").unwrap();
    assert_eq!((points.len(), faces.len()), (5 * 2 * 3, 4 * 2 * 3));
    assert_eq!(points[27..], [4., 1., 1.]);
}

#[test]
fn steps_on_one_line_keep_their_counts_and_fault_location() {
    let text = "module row\ndial many = 3\nbuffer a = fill(1, many); buffer b = fill(2, many+1); // ignored; dispatch bad";
    let m = super::run::Module::read(text).unwrap();
    assert_eq!(m.get("a"), [1.; 3]);
    assert_eq!(m.get("b"), [2.; 4]);
    let err = Source::plain(&text.replace("many+1", "0")).unwrap_err();
    assert!(err.starts_with("module.ax:3:") && err.contains("0, not 1 to"), "{err}");
}

#[test]
fn a_module_is_gathered_once_until_one_of_its_files_says_something_else() {
    use std::cell::{Cell, RefCell};
    let (inner, reads) = (RefCell::new("dial wide = 2\nfunc far(p vec3) float { return length(p) - wide }\n".to_string()), Cell::new(0));
    let shelf = |n: &str| { reads.set(reads.get() + 1); match n { "once" => Some("use twice\nfunc body(p vec3) float { return far(p) }\n".into()), "twice" => Some(inner.borrow().clone()), _ => None } };
    let ask = |v: f32| Source::gather("once", &shelf, &[("wide".into(), vec![v])]).unwrap();
    let plain = |v: f32| Source::compose("once", &shelf("once").unwrap(), &shelf, &[("wide".into(), vec![v])]).unwrap();
    let a = ask(3.);
    for (made, told) in [(&a, plain(3.)), (&ask(3.), plain(3.)), (&ask(4.), plain(4.)), (&ask(3.), plain(3.))] { assert_eq!(format!("{made:?}"), format!("{told:?}")) }
    // A file it uses is another one now, and then the old one again.
    let was = inner.replace("dial wide = 2\nfunc far(p vec3) float { return length(p) - wide*2 }\n".into());
    assert_eq!(format!("{:?}", ask(3.)), format!("{:?}", plain(3.)));
    assert_ne!(ask(3.).text, a.text);
    inner.replace(was);
    assert_eq!(ask(3.).text, a.text);
    // A fault is told again, and what was right before does not answer for it.
    inner.replace("dial wide = \n".into());
    assert!(Source::gather("once", &shelf, &[("wide".into(), vec![3.])]).is_err() && Source::gather("once", &shelf, &[("wide".into(), vec![3.])]).is_err());
}

#[test]
fn a_module_is_known_by_what_its_steps_hang_on() {
    let text = "module stone\ndial wide = 9\ndial fresh = 2\nfunc far(p vec3) float { return length(p) - wide }\nfunc body(p vec3) float { return far(p) }\nfunc body_far(p vec3) float { return p.x }\nfunc spots(p vec3) float { return dotted(p)*fresh }\nfunc dotted(p vec3) float { return p.y }\nkernel lay(i uint, to Buffer<float>) { to[i] = high(i) }\nfunc high(i float) float { return i }\nbuffer tall = fill(0, 4)\ndispatch lay(tall) over 4\nmesh result = solid(body, -9, -9, -9, 9, 9, 9)\n";
    let of = |t: &str| Source::plain(t).unwrap().needed();
    let was = of(text);
    // Patterns, what only they ask, their dials, and what is said to people.
    for (a, b) in [("p.y }", "p.y*2 }"), ("dotted(p)*fresh", "dotted(p)"), ("fresh = 2", "fresh = 3"), ("module stone", "module stone // of the brook")] { assert_eq!(of(&text.replace(a, b)), was, "{a}") }
    // The body, what it asks, what stands beside it, its dials, a kernel and what that asks, and the steps.
    for (a, b) in [("far(p) }", "far(p) + 1 }"), ("length(p) -", "length(p)*2 -"), ("return p.x", "return p.z"), ("wide = 9", "wide = 8"), ("= high(i)", "= high(i) + 1"), ("return i }", "return i*2 }"), ("9, 9, 9)", "9, 9, 8)")] { assert_ne!(of(&text.replace(a, b)), was, "{a}") }
}

/// A number or vector that a stage may turn. Settings files can also hold longer lists for the host.
/// `whole`: it counts something. One of a used module is called `wide_of_crag` where another module has a `wide` as well;
/// whoever turns it may say `crag.wide`.
#[derive(Clone, Debug, PartialEq)]
pub struct Dial { pub name: String, pub value: Vec<f32>, pub range: Option<[f32; 2]>, pub whole: bool, pub says: String }
impl Dial {
    pub(super) fn check(&self, v: &[f32]) -> Res<()> {
        if v.len() != self.value.len() || v.iter().any(|v| !v.is_finite()) { return Err(format!("is {} number{}", self.value.len(), if self.value.len() == 1 { "" } else { "s" })) }
        if let Some([lo, hi]) = self.range.filter(|[lo, hi]| v.iter().any(|v| !(lo..=hi).contains(&v))) { return Err(format!("goes from {lo} to {hi}")) }
        if let Some(v) = v.iter().find(|v| self.whole && v.fract() != 0.) { return Err(format!("is a whole number, not {v}")) }
        Ok(())
    }
    fn turn(&mut self, v: &[f32]) -> Res<()> {
        self.check(v)?;
        self.value = v.to_vec();
        Ok(())
    }
}
/// A mesh whose points lie in rows, `nu + 1` of `nv + 1`, `each` such grids one after another. `round`: its last row is its first.
#[derive(Clone, Debug, PartialEq)]
pub struct Chart { pub mesh: String, pub nu: usize, pub nv: usize, pub round: bool, pub each: usize }

/// Something that is wrong with a module or, where it is not `grave`, only looks so: where, what, what would help, and the line with a mark under the place.
#[derive(Clone, Debug, PartialEq)]
pub struct Note {
    /// `crag.ax`
    pub file: String,
    /// Both from 1; 0 where nobody can say.
    pub line: usize,
    pub column: usize,
    pub says: String,
    pub help: String,
    pub shown: String,
    pub grave: bool,
}
impl Note {
    /// In one line: `crag.ax:4:12: no function fbn (did you mean `fbm`?)`.
    pub fn short(&self) -> String { format!("{}{}", self.said(), if self.help.is_empty() { String::new() } else { format!(" ({})", self.help) }) }
    fn said(&self) -> String {
        let mut at = self.file.clone();
        for n in [self.line, self.column] { if n > 0 { write!(at, ":{n}").unwrap() } }
        format!("{at}: {}{}", if self.grave { "" } else { "note: " }, self.says)
    }
}
impl fmt::Display for Note {
    /// As a person wants it: with the line, and what would help on one of its own.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.said())?;
        if !self.shown.is_empty() {
            write!(f, "\n    {}", self.shown)?;
            if self.column > 0 { write!(f, "\n    {}^", self.shown.chars().take(self.column - 1).map(|c| if c == '\t' { '\t' } else { ' ' }).collect::<String>())? }
        }
        if !self.help.is_empty() { write!(f, "\n    {}", self.help)? }
        Ok(())
    }
}

#[derive(Clone, Debug, Default)]
pub struct Source {
    pub text: String,
    pub dials: Vec<Dial>,
    pub charts: Vec<Chart>,
    /// The files it was made of, its own first.
    pub files: Vec<String>,
    /// From which line on each file stands in `text`.
    begins: Vec<(usize, Arc<str>)>,
    /// For lines that were made here: from which on, and the line whose doing they are.
    origins: Vec<(usize, usize)>,
    /// Where each dial stands, and every name a step or a `derive` goes by.
    dialled: Vec<usize>,
    named: BTreeSet<String>,
    tail: String,
    /// The text as it was written, where it says something in newer words; `text` then says the same in older ones (flow/module.rs).
    pub rich: Option<String>,
    /// What cannot be said in them, and why.
    pub refused: Vec<String>,
    /// Names of constants, which count like dials where rows are counted.
    constants: Vec<String>,
    /// Dials that say how many rows there are or what a solid is: they are written into the steps, and turning one needs a new gathering.
    pub shaping: Vec<String>,
}

/// Modules at their dials, the one asked for last at the end: the words each was made of, and what came of them.
type Slot = Arc<Mutex<Option<(Vec<(String, String)>, Arc<Source>)>>>;
type Asked = (String, Vec<(String, Vec<u32>)>);
static GATHERED: Mutex<Vec<(Asked, Slot)>> = Mutex::new(vec![]);
/// A quarter of a megabyte each at most.
const MOST: usize = 160;

/// One row of what `places` makes: 8 numbers.
pub const SPOT: usize = 8;
const STEPS: [&str; 7] = ["mesh", "buffer", "dispatch", "state", "places", "gather", "node"];

fn ident(s: &str) -> bool { super::graph::ident(s) && !s.starts_with("_ax") }
/// `a, f(b, c), d` at its own commas.
fn listed(s: &str) -> Vec<&str> {
    let (mut deep, mut from, mut out) = (0, 0, vec![]);
    for (i, c) in s.bytes().enumerate() {
        match c { b'(' | b'[' => deep += 1, b')' | b']' => deep -= 1, b',' if deep == 0 => { out.push(s[from..i].trim()); from = i + 1 } _ => () }
    }
    out.push(s[from..].trim());
    out
}
/// `NAME(ARGS) rest`: the three of them.
fn called(s: &str) -> Option<(&str, &str, &str)> {
    let i = s.find('(')?;
    let mut deep = 0;
    let j = i + s[i..].bytes().position(|c| { deep += (c == b'(') as i32 - (c == b')') as i32; deep == 0 })?;
    Some((s[..i].trim(), &s[i + 1..j], s[j + 1..].trim()))
}
/// The lines of a file with how deep in braces each begins, and what stands before a `//`.
fn lines(text: &str) -> impl Iterator<Item = (&str, &str, i32)> {
    let mut depth = 0i32;
    text.split_inclusive('\n').map(move |raw| {
        let code = raw.split_once("//").map_or(raw, |(c, _)| c).trim();
        let was = depth;
        depth += code.bytes().map(|c| (c == b'{') as i32 - (c == b'}') as i32).sum::<i32>();
        (raw, code, was)
    })
}
fn first(code: &str) -> (&str, &str) { code.split_once(char::is_whitespace).unwrap_or((code, "")) }
/// What a file uses, each with the line that says so.
fn uses(name: &str, text: &str) -> Res<Vec<(String, usize)>> {
    let mut out = vec![];
    for (i, (_, code, depth)) in lines(text).enumerate() {
        let ("use", rest) = first(code) else { continue };
        if depth != 0 { continue }
        for used in rest.split(',').map(str::trim) {
            if used.is_empty() || !used.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-')) { return Err(format!("{name}.ax:{}: `use NAME`, a file beside it, not `{used}`", i + 1)) }
            out.push((used.to_string(), i + 1));
        }
    }
    Ok(out)
}

impl Source {
    /// A module by its name on the shelf. `given`: what its dials are told; one it does not have is an error.
    ///
    /// It hangs on nothing but the words of the files and the dials, so it is made once for both: a genome asks one module for twenty functions, a stage reads that genome for every
    /// part, and each time cost a sixth of a second. Whoever asks for the same meanwhile waits for it.
    pub fn gather(name: &str, shelf: Shelf, given: &[(String, Vec<f32>)]) -> Res<Source> {
        let text = shelf(name).ok_or_else(|| format!("no module {name}.ax"))?;
        let given_: Vec<(String, Vec<u32>)> = given.iter().map(|(k, v)| (k.clone(), v.iter().map(|v| v.to_bits()).collect())).collect();
        let slot = {
            let mut all = GATHERED.lock().unwrap_or_else(|e| e.into_inner());
            let had = all.iter().rposition(|(k, _)| k.0 == name && k.1 == given_).map(|i| all.remove(i));
            let had = had.unwrap_or_else(|| ((name.into(), given_), Default::default()));
            if all.len() >= MOST { all.remove(0); }
            all.push(had.clone());
            had.1
        };
        let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((files, made)) = &*slot {
            if files.iter().enumerate().all(|(i, (n, t))| if i == 0 { *t == text } else { shelf(n).as_ref() == Some(t) }) { return Ok(Source::clone(made)) }
        }
        // The words as they were read for it: a file that is written again meanwhile is another one.
        let read = std::cell::RefCell::new(vec![(name.to_string(), text.clone())]);
        let made = Source::compose(name, &text, &|n| { let t = shelf(n)?; read.borrow_mut().push((n.into(), t.clone())); Some(t) }, given)?;
        *slot = Some((read.into_inner(), Arc::new(made.clone())));
        Ok(made)
    }
    /// A text that stands alone.
    pub fn plain(text: &str) -> Res<Source> { Source::compose("module", text, &|_| None, &[]) }

    /// Bundle a module and all transitive `use` dependencies into one self-contained `.ax` file
    /// that compiles and runs without any external shelf while keeping dials and steps intact.
    pub fn bundle(name: &str, text: &str, shelf: Shelf) -> Res<(Vec<String>, String)> {
        let mut files = vec![(name.to_string(), text.trim_start_matches('\u{feff}').to_string())];
        let mut by: Vec<Vec<String>> = vec![];
        let mut asked: Vec<(String, usize, usize)> = vec![];
        loop {
            let k = files.len() - 1;
            let used = uses(&files[k].0, &files[k].1)?;
            by.push(used.iter().map(|u| u.0.clone()).collect());
            asked.extend(used.into_iter().map(|(n, line)| (n, k, line)));
            let Some((next, from, line)) = std::iter::from_fn(|| asked.pop()).find(|a| !files.iter().any(|f| f.0 == a.0)) else { break };
            let at = format!("{}.ax:{line}", files[from].0);
            if files.len() >= 64 { return Err(format!("{at}: too many files")) }
            let text = shelf(&next).ok_or_else(|| format!("{at}: no module {next}.ax to use"))?;
            files.push((next, text.trim_start_matches('\u{feff}').to_string()));
        }
        names::apart(&mut files, &by)?;
        let names_out: Vec<String> = files.iter().map(|(n, _)| n.clone()).collect();
        let mut out = String::new();
        for (k, (fname, body)) in files.iter().enumerate() {
            if k > 0 {
                if !out.ends_with('\n') { out.push('\n'); }
                writeln!(out, "\n// --- bundled from {fname}.ax ---").unwrap();
            }
            for (raw, code, depth) in lines(body) {
                let (word, _) = first(code);
                let skip = depth == 0 && (word == "use" || (k > 0 && (word == "module" || STEPS.contains(&word))));
                if !skip {
                    out += raw;
                }
            }
        }
        Source::compose(name, &out, &|_| None, &[])?;
        Ok((names_out, out))
    }

    pub fn compose(name: &str, text: &str, shelf: Shelf, given: &[(String, Vec<f32>)]) -> Res<Source> {
        let mut files = vec![(name.to_string(), text.trim_start_matches('\u{feff}').to_string())];
        let mut by: Vec<Vec<String>> = vec![];
        let mut asked: Vec<(String, usize, usize)> = vec![];
        loop {
            let k = files.len() - 1;
            let used = uses(&files[k].0, &files[k].1)?;
            by.push(used.iter().map(|u| u.0.clone()).collect());
            asked.extend(used.into_iter().map(|(n, line)| (n, k, line)));
            let Some((next, from, line)) = std::iter::from_fn(|| asked.pop()).find(|a| !files.iter().any(|f| f.0 == a.0)) else { break };
            let at = format!("{}.ax:{line}", files[from].0);
            if files.len() >= 64 { return Err(format!("{at}: too many files")) }
            let text = shelf(&next).ok_or_else(|| format!("{at}: no module {next}.ax to use"))?;
            files.push((next, text.trim_start_matches('\u{feff}').to_string()));
        }
        names::apart(&mut files, &by)?;
        let mut s = Source::default();
        let mut requests = vec![];
        for (k, (name, text)) in files.iter().enumerate() { s.file(name, text, k == 0, &mut requests)? }
        // A settings file is consumed through Source::dials. Its longer lists have
        // no vector representation in a formula, surface, derivative or import.
        if let Some((d, line)) = s.dialled().find(|(d, _)| d.value.len() > 4) {
            if files.len() != 1 || !requests.is_empty() || lines(&s.text).any(|(_, code, _)| {
                !code.is_empty() && !matches!(first(code), ("module", rest) if ident(rest.trim().trim_end_matches(';')))
            }) {
                let (file, at) = s.place(line);
                return Err(format!("{file}:{at}: dial `{}` has more than four numbers, allowed only in a standalone settings file", d.name))
            }
        }
        for (k, v) in given {
            let meant = s.meant(k);
            if meant.is_empty() {
                let known = s.dials.iter().map(|d| d.name.as_str()).collect::<Vec<_>>().join(", ");
                return Err(format!("{name}.ax has no dial `{k}`; {}", if known.is_empty() { "it has none".into() } else { format!("there are {known}") }));
            }
            for i in meant { s.dials[i].turn(v).map_err(|e| format!("{name}.ax: dial `{k}` {e}"))? }
        }
        let mut nth = 0;
        let numbers: String = s.dials.iter().map(|d| {
            if d.value.len() > 4 { nth += d.value.len(); return String::new() }
            let v = d.value.iter().map(|v| { nth += 1; format!("_axdial({}, {v:?})", nth - 1) }).collect::<Vec<_>>().join(", ");
            if d.value.len() == 1 { format!("func {}() float {{ return {v} }}\n", d.name) } else { format!("func {}() vec{} {{ return vec{}({v}) }}\n", d.name, d.value.len(), d.value.len()) }
        }).collect();
        let whole = s.text.clone();
        if let Some([text, made]) = curve::written(&whole, &mut |sum| sum.parse::<f32>().or_else(|_| module::worth(&whole, sum))).map_err(|e| s.note(&e).to_string())? {
            s.text = text;
            s.begin("the curves");
            s.text += &made;
        }
        s.shaping = module::shaping(&s.text, &s.dials);
        for (_, code, depth) in lines(&s.text) { if depth == 0 && STEPS.contains(&first(code).0) { s.named.extend(code.split(|c: char| !c.is_alphanumeric() && c != '_').map(String::from)) } }
        for (_, r) in &requests { s.named.extend(r.split(|c: char| !c.is_alphanumeric() && c != '_').map(String::from)) }
        let derived: Vec<String> = requests.iter().filter_map(|r| r.1.split_once('=')).map(|r| r.0.trim().to_string()).collect();
        let lent = module::lend(&s.text, &numbers, &s.dials, &derived).map_err(|all| all.iter().map(|f| s.shown(f).to_string()).collect::<Vec<_>>().join("\n"))?;
        let pre_derived = if let Some(lent1) = lent {
            let made = if !requests.is_empty() {
                let pass1_funcs = Self::only_functions(&format!("{}\n{}", lent1.text, lent1.added));
                Some(derive::expand(&s.dials, &numbers, &pass1_funcs, &requests, Some(&lent1))?)
            } else {
                None
            };
            let final_lent = match (&made, lent1.waited) {
                (Some(derived_funcs), true) => module::lend(&s.text, &format!("{numbers}\n{derived_funcs}"), &s.dials, &[])
                    .map_err(|all| all.iter().map(|f| s.shown(f).to_string()).collect::<Vec<_>>().join("\n"))?
                    .unwrap_or(lent1),
                _ => lent1,
            };
            s.rich = Some(std::mem::replace(&mut s.text, final_lent.text));
            s.begin("newer words said in older ones");
            s.text += &final_lent.added;
            s.refused = final_lent.refused;
            s.constants = final_lent.constants;
            made
        } else {
            None
        };
        if let Some(text) = module::wide(&s.text, s.rich.as_deref()) { s.text = text }
        s.sweeten(&numbers, &requests, pre_derived)?;
        let tail = std::mem::take(&mut s.tail);
        // A dial's name reaches kernels and functions as a function of nothing.
        s.begin("the dials");
        s.text += &numbers;
        s.begin("what sheet, warp and places stand for");
        let from = s.begins.last().map_or(1, |b| b.0);
        s.origins.iter_mut().for_each(|o| o.0 += from);
        s.text += &tail;
        Ok(s)
    }
    fn begin(&mut self, file: &str) {
        if !self.text.is_empty() && !self.text.ends_with('\n') { self.text.push('\n') }
        self.begins.push((self.text.bytes().filter(|b| *b == b'\n').count() + 1, file.into()));
    }
    /// Take a file in.
    fn file(&mut self, name: &str, text: &str, own: bool, requests: &mut Vec<(String, String)>) -> Res<()> {
        self.begin(name);
        self.files.push(name.into());
        let from = self.begins.last().map_or(1, |b| b.0);
        for (i, (raw, code, depth)) in lines(text).enumerate() {
            let (word, rest) = first(code);
            let at = |e: String| format!("{name}.ax:{}: {e}", i + 1);
            let blank = match word {
                _ if depth != 0 => false,
                "use" => true,
                "derive" => { requests.push((format!("{name}.ax:{}", i + 1), rest.trim_end_matches(';').trim().to_owned())); true }
                "dial" => {
                    let d = Source::dial(rest, raw.split_once("//").map_or("", |(_, s)| s.trim())).map_err(at)?;
                    if self.dials.iter().any(|o| o.name == d.name) { return Err(at(format!("dial `{}` is there already", d.name))) }
                    self.dials.push(d);
                    self.dialled.push(from + i);
                    true
                }
                // A file that is used lends its functions; what it makes itself is its own affair.
                _ => !own && (word == "module" || STEPS.contains(&word)),
            };
            if blank { self.text.extend(raw.chars().map(|c| if matches!(c, '\n' | '\r') { c } else { ' ' })) } else { self.text += raw }
        }
        Ok(())
    }
    /// `NAME = V[, V ...] [in LO..HI] [whole]`
    fn dial(rest: &str, says: &str) -> Res<Dial> {
        let (name, rest) = rest.split_once('=').map(|(a, b)| (a.trim(), b.trim())).filter(|(n, _)| ident(n)).ok_or("`dial NAME = NUMBER [in LO..HI] [whole]`")?;
        if super::lower::builtin(name) || super::Ty::parse(name).is_ok() { return Err(format!("`{name}` is a word of the language")) }
        let (rest, whole) = rest.strip_suffix("whole").filter(|r| r.ends_with(char::is_whitespace)).map_or((rest, false), |r| (r.trim_end(), true));
        let (value, range) = rest.split_once(" in ").map_or((rest, None), |(a, b)| (a, Some(b)));
        let number = |w: &str| w.trim().parse::<f32>().ok().filter(|v| v.is_finite()).ok_or_else(|| format!("`{}` is no number", w.trim()));
        let value: Vec<f32> = value.split(',').map(number).collect::<Res<_>>()?;
        let range = range.map(|r| -> Res<[f32; 2]> { let (a, b) = r.split_once("..").ok_or("a range is LO..HI")?; let r = [number(a)?, number(b)?]; if r[0] < r[1] { Ok(r) } else { Err("a range goes up".into()) } }).transpose()?;
        if range.is_some_and(|[lo, hi]| value.iter().any(|v| !(lo..=hi).contains(v))) { return Err(format!("{name} stands outside its own range")) }
        if whole && value.iter().any(|v| v.fract() != 0.) { return Err(format!("{name} is a whole number, and this is none")) }
        Ok(Dial { name: name.into(), value, range, whole, says: says.into() })
    }
    /// Which dials somebody means who turns one from outside: that of the module itself, `crag.wide` that of a module it uses, and a name only used modules have all of theirs.
    fn meant(&self, k: &str) -> Vec<usize> {
        let own = |n: &str| self.dials.iter().position(|d| d.name == n);
        if let Some((file, n)) = k.split_once('.') { return own(&names::of(file, n)).or_else(|| own(n).filter(|i| self.place(self.dialled[*i]).0 == format!("{file}.ax"))).into_iter().collect() }
        let many = names::of("", k);
        own(k).map_or_else(|| (0..self.dials.len()).filter(|i| self.dials[*i].name.starts_with(&many)).collect(), |i| vec![i])
    }
    /// Whether it can be told a dial of this name: `seed` also where only the modules it uses have one.
    pub fn has(&self, dial: &str) -> bool { !self.meant(dial).is_empty() }

    /// The words its steps hang on, whatever else stands in its files: the steps and kernels themselves, and every function they name, with all that those name in turn. Whoever keeps
    /// what a module made asks for these, and a word changed in a pattern no step asks for makes no body anew. Names are all that is looked at, so it is rather too much than too little.
    pub fn needed(&self) -> String {
        let mut all = String::new();
        for text in std::iter::once(&self.text).chain(&self.rich) {
            let bare: String = text.lines().map(|l| l.split_once("//").map_or(l, |l| l.0).trim_end()).collect::<Vec<_>>().join("\n");
            let (mut funcs, mut rest): (BTreeMap<&str, Vec<&str>>, String) = (BTreeMap::new(), String::new());
            let (mut at, mut from) = (0, 0);
            while let Some(i) = bare[at..].find("func ").map(|i| i + at) {
                at = i + 5;
                // (A word that only ends so, or one within a kernel, begins none.)
                if bare[..i].chars().next_back().is_some_and(|c| c.is_alphanumeric() || c == '_') || bare[from..i].matches('{').count() != bare[from..i].matches('}').count() { continue }
                let Some(open) = bare[i..].find('{').map(|k| k + i) else { break };
                let mut deep = 0;
                let Some(end) = bare[open..].char_indices().find_map(|(k, c)| { deep += (c == '{') as i32 - (c == '}') as i32; (deep == 0).then_some(open + k + 1) }) else { break };
                let name = bare[at..].trim_start().split(|c: char| !c.is_alphanumeric() && c != '_').next().unwrap_or("");
                rest += &bare[from..i];
                funcs.entry(name).or_default().push(&bare[i..end]);
                (at, from) = (end, end);
            }
            rest += &bare[from..];
            let names = |t: &str| t.split(|c: char| !c.is_alphanumeric() && c != '_').filter(|w| !w.is_empty()).map(String::from).collect::<Vec<_>>();
            let (mut open, mut taken) = (names(&rest), BTreeSet::new());
            while let Some(w) = open.pop() {
                // What a solid says of its skin stands beside its own function, under a name that begins with its.
                for (name, texts) in funcs.range::<str, _>((std::ops::Bound::Included(&w[..]), std::ops::Bound::Unbounded)).take_while(|f| f.0.starts_with(&w[..])).filter(|f| *f.0 == w || f.0.as_bytes()[w.len()] == b'_') {
                    if taken.insert(*name) { texts.iter().for_each(|t| open.extend(names(t))) }
                }
            }
            all += &rest;
            for name in taken { for t in &funcs[name] { all += t; all.push('\n') } }
        }
        all
    }

    /// Where a line of `text` was written: its file, or what was made there, and the line in it; 0 where that is nobody's.
    fn place(&self, line: usize) -> (String, usize) {
        let line = self.home(line);
        let (from, file) = self.begins.iter().rev().find(|b| b.0 <= line).map_or((1, "module"), |b| (b.0, &*b.1));
        if self.files.iter().any(|f| f == file) { (format!("{file}.ax"), line + 1 - from) } else { (file.into(), 0) }
    }
    /// The line whose doing a made one is, or itself.
    fn home(&self, line: usize) -> usize { self.origins.iter().rev().find(|o| o.0 <= line).map_or(line, |o| o.1) }
    /// A fault with its place.
    pub(crate) fn shown(&self, f: &Fault) -> Note {
        let (line, home) = (f.at.line as usize, self.home(f.at.line as usize));
        // A made text has no columns anybody knows.
        let mut n = self.note(&format!("line {line}: {}", f.says));
        if home == line && n.line > 0 { n.column = f.at.column as usize }
        Note { help: f.help.clone(), grave: f.grave, ..n }
    }
    /// An error that begins with `line N` of the made text, by the file and the line it comes from.
    pub(crate) fn note(&self, e: &str) -> Note {
        let none = |says: &str| Note { file: format!("{}.ax", self.files.first().map_or("module", |f| f)), line: 0, column: 0, says: says.into(), help: String::new(), shown: String::new(), grave: true };
        let Some((n, rest)) = e.strip_prefix("line ").and_then(|r| r.split_once(':')).and_then(|(n, r)| Some((n.parse::<usize>().ok()?, r.trim_start()))) else { return none(e) };
        let (file, line) = self.place(n);
        let home = self.home(n);
        // What was written, not what was made of it.
        let text = self.rich.as_deref().filter(|r| home <= r.lines().count()).unwrap_or(&self.text);
        let shown = if line > 0 { text.lines().nth(home - 1).unwrap_or("").trim_end().to_string() } else { String::new() };
        Note { file, line, shown, ..none(rest) }
    }
    /// What to say of an error somebody came upon who reads `text`: everything that is wrong with the module, as its reader tells it, or if there is nothing the error itself with
    /// its place.
    pub fn blame(&self, e: &str) -> String {
        let known: Vec<String> = module::Module::look(self).1.iter().filter(|n| n.grave).map(Note::to_string).collect();
        if !known.is_empty() { return known.join("\n") }
        // What is missing because it could not be said: that is the reason.
        let words = |s: &str| s.split(|c: char| !c.is_alphanumeric() && c != '_').map(String::from).collect::<Vec<_>>();
        let why = self.refused.iter().find(|r| words(r.strip_prefix("kernel ").unwrap_or(r)).first().is_some_and(|n| words(e).contains(n)));
        self.note(why.map_or(e, |w| w.as_str())).to_string()
    }

    /// Everything that is wrong with it, and what only looks so, by its place.
    pub fn told(&self) -> Vec<Note> {
        let mut all = module::Module::look(self).1;
        // What the reader takes and the compiler behind it does not. What was written in newer words was tried when it was said in older ones.
        if self.rich.is_none() && !all.iter().any(|n| n.grave) { all.extend(self.behind().iter().map(|e| self.note(e))) }
        all.extend(self.refused.iter().map(|e| self.note(e)));
        all
    }
    /// What is wrong, a line for each.
    pub fn faults(&self) -> Vec<String> { self.told().iter().filter(|n| n.grave).map(Note::short).collect() }
    /// What only looks wrong: a dial nobody reads, a name that hides another, a number nobody asks for.
    pub fn notes(&self) -> Vec<String> { self.told().iter().filter(|n| !n.grave).map(Note::short).collect() }
    fn behind(&self) -> Vec<String> {
        let mut all = vec![];
        let (text, steps) = match super::pipeline::split(&self.text) { Ok(v) => v, Err(e) => { all.push(e); (String::new(), vec![]) } };
        let mut kernels = vec![];
        if let Ok(m) = super::kernel::Module::parse_all(&text, &mut kernels).map_err(|e| all.push(e)) {
            // Of a step that names a kernel which is wrong nothing can be said yet.
            if kernels.is_empty() { all.extend(super::pipeline::validate(&steps, &m.kernels).err()) }
            match super::graph::Plan::parse(&m.source) { Ok(p) => all.extend(Compiler::faults(&p.source)), Err(e) => all.push(e) }
        }
        all.extend(kernels);
        all
    }
    /// The dials with the lines they stand in, and which names steps and derivatives go by: for whoever looks what nobody reads.
    pub(crate) fn dialled(&self) -> impl Iterator<Item = (&Dial, usize)> { self.dials.iter().zip(self.dialled.iter().copied()) }
    pub(crate) fn named(&self, name: &str) -> bool { self.named.contains(name) }
    /// Whether somebody wrote this line, or it was made here.
    pub(crate) fn is_written(&self, line: usize) -> bool { self.home(line) == line && self.place(line).1 > 0 }

    /// What a function takes, and what it gives.
    fn takes(&self, function: &str) -> Res<(Vec<String>, String)> {
        let bad = || format!("no function {function}");
        // One that cannot be said in older words stands only where it was written.
        for (text, i) in [Some(&self.text), self.rich.as_ref()].into_iter().flatten().flat_map(|t| t.match_indices("func").map(move |m| (t, m.0))) {
            let rest = text[i + 4..].trim_start();
            let line = text[..i].rsplit('\n').next().unwrap();
            if !rest.starts_with(function) || line.contains("//") || !rest[function.len()..].trim_start().starts_with('(') { continue }
            let (_, args, result) = called(rest).ok_or_else(bad)?;
            // `a, b vec3, c float`: a name without a type has that of the next.
            let mut out: Vec<String> = vec![];
            let mut last = String::new();
            for one in listed(args).into_iter().rev().filter(|a| !a.is_empty()) {
                if let Some((_, ty)) = one.split_once(char::is_whitespace) { last = ty.trim().into() }
                out.push(last.clone());
            }
            out.reverse();
            return Ok((out, result.split(|c: char| c.is_whitespace() || c == '{').next().unwrap_or_default().into()));
        }
        Err(bad())
    }
    /// That a function fits where a step asks it. `wants`: how it is written there.
    fn fits(&self, f: &str, takes: &[&str], gives: &str, wants: &str) -> Res<()> {
        let (has, result) = self.takes(f)?;
        if has.iter().ne(takes) { return Err(format!("{wants}; {f} takes {}", if has.is_empty() { "nothing".into() } else { has.join(", ") })) }
        if result != gives && !(gives == "float" && result == "f32") { return Err(format!("{wants}; {f} gives {result}")) }
        Ok(())
    }

    fn only_functions(text: &str) -> String {
        let mut functions = String::new();
        let mut within = false;
        for (raw, code, depth) in lines(text) {
            within |= depth == 0 && code.starts_with("func ");
            if within { functions += raw }
            if code.contains('}') && depth + code.bytes().map(|b| (b == b'{') as i32 - (b == b'}') as i32).sum::<i32>() == 0 { within = false }
        }
        functions
    }

    /// Say what is said shortly in the words of kernels, on the same line.
    fn sweeten(&mut self, numbers: &str, requests: &[(String, String)], pre_derived: Option<String>) -> Res<()> {
        let mut memo: BTreeMap<String, f32> = BTreeMap::new();
        let mut functions = Self::only_functions(&self.text);
        if !requests.is_empty() {
            let derived = match pre_derived {
                Some(made) => made,
                None => derive::expand(&self.dials, numbers, &functions, requests, None)?,
            };
            self.begin("derived functions");
            self.text += &derived;
            functions += &derived;
        }
        let mut c = Compiler::default();
        let mut worked = |sum: &str| -> Res<f32> {
            if let Ok(v) = sum.parse::<f32>() { return Ok(v) }
            if let Some(v) = memo.get(sum) { return Ok(*v) }
            // Any function may be asked, so all of them are there; those that did not change are not compiled again.
            c.update(&format!("{numbers}{functions}\nfunc _axsum() float {{ return {sum}\n}}"), "_axsum").map_err(|e| format!("`{sum}` is no number: {}", e.rsplit(": ").next().unwrap_or(&e)))?;
            let v = Machine::<1>::default().eval(c.program().unwrap(), &[])?[0];
            if !v.is_finite() { return Err(format!("`{sum}` is no number")) }
            memo.insert(sum.into(), v);
            Ok(v)
        };
        let text = std::mem::take(&mut self.text);
        // The functions are asked for by name while the lines are gone through.
        self.text.clone_from(&text);
        let (mut out, mut spots, mut origins) = (String::with_capacity(text.len()), false, vec![]);
        for (i, (raw, code, depth)) in lines(&text).enumerate() {
            let (word, _) = first(code.trim_end_matches(';').trim_end());
            if depth != 0 || !STEPS.contains(&word) || word == "node" { out += raw; continue }
            let before = self.tail.bytes().filter(|b| *b == b'\n').count();
            // A saved sheet or warp comes back as several steps on its original line, as in pipeline::split_all.
            let start = out.len();
            let mut changed = false;
            for step in code.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                let (word, rest) = first(step);
                let said = self.said(word, rest.trim(), &mut worked, &mut spots).map_err(|e| self.note(&format!("line {}: {e}", i + 1)).to_string())?;
                if out.len() > start { out += "; " }
                changed |= said.is_some();
                out += said.as_deref().unwrap_or(step);
            }
            if self.tail.bytes().filter(|b| *b == b'\n').count() > before { origins.push((before, i + 1)) }
            if !changed { out.truncate(start); out += raw } else if raw.ends_with('\n') { out.push('\n') }
        }
        // Counted from where the tail will begin.
        (self.text, self.origins) = (out, origins);
        Ok(())
    }
    fn said(&mut self, word: &str, rest: &str, worked: &mut dyn FnMut(&str) -> Res<f32>, spots: &mut bool) -> Res<Option<String>> {
        let mut whole = |sum: &str, most: f32| -> Res<usize> { let v = worked(sum)?.round(); if (1. ..=most).contains(&v) { Ok(v as usize) } else { Err(format!("`{sum}` is {v}, not 1 to {most}")) } };
        const MANY: f32 = 16_777_215.;
        let grid = |k: &str| k.split_once('.').is_some_and(|(_, f)| matches!(f, "vertices" | "triangles" | "position" | "normal" | "faces"));
        if word == "dispatch" {
            let (_, _, tail) = called(rest).ok_or("dispatch KERNEL(...) over COUNT")?;
            let count = tail.strip_prefix("over").ok_or("dispatch KERNEL(...) over COUNT")?.trim();
            // A buffer's own length stays its name, a sum of dials becomes a number.
            if grid(count) || super::graph::ident(count) && !self.dials.iter().map(|d| &d.name).chain(&self.constants).any(|n| n == count) { return Ok(None) }
            return Ok(Some(format!("dispatch {}over {}", &rest[..rest.len() - tail.len()], whole(count, MANY)?)));
        }
        let (name, made) = rest.split_once('=').map(|(a, b)| (a.trim(), b.trim())).ok_or("NAME = ...")?;
        if word == "buffer" {
            let Some(("fill", args, "")) = called(made) else { return Ok(None) };
            let [value, rows] = listed(args)[..] else { return Err("fill(VALUE, ROWS)".into()) };
            let rows = whole(rows, MANY)?;
            return Ok(Some(format!("buffer {name} = fill({:?}, {rows})", worked(value)?)));
        }
        if word == "gather" {
            let Some((how, args, tail)) = called(made) else { return Ok(None) };
            let Some(count) = tail.strip_prefix("over").map(str::trim) else { return Ok(None) };
            if grid(count) || super::graph::ident(count) && !self.dials.iter().map(|d| &d.name).chain(&self.constants).any(|n| n == count) { return Ok(None) }
            return Ok(Some(format!("gather {name} = {how}({args}) over {}", whole(count, MANY)?)));
        }
        if word == "places" {
            if !ident(name) { return Err(format!("`{name}` is no name")) }
            let (sum, count) = made.rsplit_once(" over ").ok_or("places NAME = at(FUNC) [turned(FUNC)] [size(FUNC)] [kind(FUNC)] over COUNT")?;
            let mut of: BTreeMap<&str, String> = BTreeMap::new();
            let mut left = sum.trim();
            while !left.is_empty() {
                let (k, f, more) = called(left).ok_or("at(FUNC), turned(FUNC), size(FUNC) or kind(FUNC)")?;
                if !["at", "turned", "size", "kind"].contains(&k) { return Err(format!("places know at, turned, size and kind, not `{k}`")) }
                let f = f.trim();
                self.fits(f, &["float"], if matches!(k, "at" | "turned") { "vec3" } else { "float" }, &format!("{k}(FUNC) asks FUNC(i float) {}, i counting the places from 0", if matches!(k, "at" | "turned") { "vec3" } else { "float" }))?;
                if of.insert(k, format!("{f}(i)")).is_some() { return Err(format!("`{k}` twice")) }
                left = more;
            }
            let of = |k: &str, d: &str| of.get(k).cloned().unwrap_or_else(|| d.into());
            if of("at", "").is_empty() { return Err("places need `at(FUNC)`".into()) }
            if !std::mem::replace(spots, true) { self.tail += "struct Spot { at vec3, turned vec3, size float, kind float }\n" }
            writeln!(self.tail, "kernel _at_{name}(i uint, _to Buffer<Spot>) {{ _to[i] = Spot({}, {}, {}, {}) }}", of("at", ""), of("turned", "vec3(0)"), of("size", "1"), of("kind", "-1")).unwrap();
            return Ok(Some(format!("dispatch _at_{name}({name}) over {}", whole(count.trim(), MANY)?)));
        }
        let Some((how, args, "")) = called(made).filter(|_| word == "mesh") else { return Ok(None) };
        let args = listed(args);
        if ["sheet", "warp", "solid", "spread"].contains(&how) && !ident(name) { return Err(format!("`{name}` is no name")) }
        match (how, &args[..]) {
            ("sheet", [f, nu, nv, more @ ..]) => {
                let (nu, nv) = (whole(nu, 8192.)?, whole(nv, 8192.)?);
                let (mut round, mut each) = (false, None);
                for m in more { match m.split_once(char::is_whitespace) { None if *m == "round" => round = true, Some(("each", k)) => each = Some(whole(k.trim(), 1e6)?), _ => return Err(format!("sheet(FUNC, NU, NV [, round] [, each K]), not `{m}`")) } }
                let (wide, one, quads, many) = (nv + 1, (nu + 1) * (nv + 1), nu * nv * 2, each.unwrap_or(1));
                if (one * many) as f32 > MANY || (quads * many) as f32 > MANY { return Err(format!("{} points are too many: 16 million", one * many)) }
                let wants = if each.is_some() { "FUNC(k, u, v float) vec3" } else { "FUNC(u, v float) vec3" };
                self.fits(f, &["float"; 3][each.is_none() as usize..], "vec3", &format!("a sheet asks {wants}, u and v from 0 to 1"))?;
                let k = if each.is_some() { "_k, " } else { "" };
                writeln!(self.tail, "kernel _sheet_{name}(i uint, _to Buffer<vec3>) {{\n_k := floor(i / {one})\n_j := i - _k * {one}\n_r := floor(_j / {wide})\n_to[i] = {f}({k}_r / {nu}, (_j - _r * {wide}) / {nv})\n}}").unwrap();
                // Corner by corner as a form has them: v x u looks out of it.
                let over = if round { format!("mod(_r + 1, {nu})") } else { "_r + 1".into() };
                writeln!(self.tail, "kernel _faces_{name}(i uint, _to Buffer<vec3>) {{\n_k := floor(i / {quads})\n_j := i - _k * {quads}\n_q := floor(_j / 2)\n_r := floor(_q / {nv})\n_c := _q - _r * {nv}\n_a := _k * {one} + _r * {wide} + _c\n_d := _k * {one} + ({over}) * {wide} + _c\n_to[i] = select(_j - 2 * _q < 0.5, vec3(_a, _a + 1, _d + 1), vec3(_a, _d + 1, _d))\n}}").unwrap();
                self.charts.push(Chart { mesh: name.into(), nu, nv, round, each: many });
                Ok(Some(format!("dispatch _sheet_{name}(_{name}_at) over {}; dispatch _faces_{name}(_{name}_faces) over {}; mesh {name} = mesh(_{name}_at, _{name}_faces)", one * many, quads * many)))
            }
            ("warp", [f, of]) => {
                let (extra, call) = match &self.takes(f)?.0.iter().map(String::as_str).collect::<Vec<_>>()[..] { ["vec3"] => ("", "_p[i]"), ["vec3", "vec3"] => (", _n Buffer<vec3>", "_p[i], _n[i]"), _ => return Err(format!("warp asks FUNC(p vec3) vec3 or FUNC(p, normal vec3) vec3; {f} takes other things")) };
                writeln!(self.tail, "kernel _warp_{name}(i uint, _p Buffer<vec3>{extra}, _to Buffer<vec3>) {{ _to[i] = {f}({call}) }}").unwrap();
                if let Some(c) = self.charts.iter().find(|c| c.mesh == *of).cloned() { self.charts.push(Chart { mesh: name.into(), ..c }) }
                let normals = if extra.is_empty() { String::new() } else { format!(" {of}.normal,") };
                Ok(Some(format!("dispatch _warp_{name}({of}.position,{normals} _{name}_at) over {of}.vertices; mesh {name} = mesh(_{name}_at, {of}.faces)")))
            }
            ("solid", [f, low @ .., _, _, _]) if low.len() == 3 => {
                self.fits(f, &["vec3"], "float", "a solid asks FUNC(p vec3) float, how far a place is from its skin and less than 0 inside")?;
                // Its box may be told in dials.
                let mut at = vec![];
                for v in &args[1..] { at.push(worked(v)?) }
                Ok(Some(format!("mesh {name} = solid({f}, {})", at.iter().map(|v| format!("{v:?}")).collect::<Vec<_>>().join(", "))))
            }
            ("join", many) if many.len() > 2 => {
                let mut last = many[0].to_string();
                let mut all = vec![];
                for (k, one) in many[1..].iter().enumerate() {
                    let to = if k + 2 == many.len() { name.to_string() } else { format!("_{name}_{k}") };
                    all.push(format!("mesh {to} = join({last}, {one})"));
                    last = to;
                }
                Ok(Some(all.join("; ")))
            }
            ("sheet", _) => Err("sheet(FUNC, NU, NV [, round] [, each K])".into()),
            ("warp", _) => Err("warp(FUNC, MESH)".into()),
            ("solid", _) => Err("solid(FUNC, X, Y, Z, X, Y, Z): the lower corner of its box, then the upper".into()),
            _ => Ok(None),
        }
    }
}
