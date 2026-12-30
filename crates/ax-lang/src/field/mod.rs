//! Compile typed functions into scalar register instructions shared by the CPU and shader emitters.
use std::{collections::HashMap, sync::Arc};
pub mod cpu;
pub mod dispatch;
pub mod edge;
pub mod flow;
pub mod grain;
pub mod graph;
pub mod kernel;
pub mod lower;
pub mod ops;
mod parser;
pub mod pipeline;
pub mod run;
pub mod rust;
pub mod shader;
pub mod source;
pub mod surface;
pub mod tape;
pub mod thrift;
#[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
mod native;
mod text;
pub mod wide;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Unary {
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
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Min,
    Max,
    Atan2,
    /// Two numbers into one of 0..1 that looks like chance, out of their bits: the same on every processor and card.
    Hash,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}
/// Register number equals instruction index. Each instruction reads earlier registers only.
/// Vectors and columns are packed consecutively. A predicate is 1.0 when true and 0.0 otherwise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    Input(usize),
    Const(f32),
    /// A dial: its place among them and what it stands at. A program for the card may be told it anew without being made again.
    Dial(u16, f32),
    Unary(Unary, usize),
    Binary(Binary, usize, usize),
    Select(usize, usize, usize),
    /// The first, second or third of three numbers of 0..1 by chance, out of a cell x, y, z and whose chance it is, all of them whole: the 3D cell `chance`.
    Dice(u8, [usize; 4]),
    /// `noise` of noise.ax at a place, which is a few hundred of the others (grain.rs).
    Noise([usize; 3]),
    /// How far the nearest seed is (0), the next (1), and what the nearest drew (2): `cells` of noise.ax.
    Cells(u8, [usize; 3]),
}
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Program {
    pub ops: Vec<Op>,
    pub outputs: Vec<usize>,
    pub inputs: Vec<(String, usize)>,
}

impl Program {
    // Pure SSA, with operands strictly before their users. One backwards walk
    // marks exactly the ancestors of the outputs. Compact in place in the
    // original order. Cached callees keep the positional input prefix.
    fn prune(&mut self, keep_inputs: bool) {
        let mut place = vec![usize::MAX; self.ops.len()];
        for &r in &self.outputs { place[r] = 0 }
        let mut first = self.ops.len();
        for (i, op) in self.ops.iter().enumerate().rev() {
            if place[i] != usize::MAX {
                for r in op.reads() { place[r] = 0 }
            } else if !keep_inputs || !matches!(op, Op::Input(_)) {
                first = i;
                continue;
            }
            place[i] = i;
        }
        let mut n = first;
        for i in first..self.ops.len() {
            if place[i] != usize::MAX {
                self.ops[n] = self.ops[i].moved(|r| place[r]);
                place[i] = n;
                n += 1;
            }
        }
        self.ops.truncate(n);
        // The cache budget counts surviving instructions. Do not retain
        // a large unrolled body for a function that now returns one value.
        if self.ops.capacity() > (2 * n).max(4) { self.ops.shrink_to_fit() }
        for r in &mut self.outputs { *r = place[*r] }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub parsed: usize,
    pub compiled: usize,
    pub reused: usize,
}

/// Return the first function in a module stripped of graph and pipeline declarations.
pub fn first_entry(source: &str) -> Option<&str> {
    parser::split(source).ok()?.first().map(|(name, _, _)| *name)
}

type Res<T> = Result<T, String>;
const MAX_FUNCTIONS: usize = 4096;
// Whoever writes this reads no listing line by line: the bounds keep a slip from eating the machine, and nothing else.
const MAX_OPS: usize = 1 << 17;
const MAX_TOTAL: usize = 1 << 22;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ty {
    n: usize,
    matrix: bool,
    pred: bool,
    unit: [i16; 2],
}

const FLOAT: Ty = Ty { n: 1, matrix: false, pred: false, unit: [0, 0] };
const BOOL: Ty = Ty { pred: true, ..FLOAT };
const LENGTH: Ty = Ty { unit: [1, 0], ..FLOAT };
const TIME: Ty = Ty { unit: [0, 1], ..FLOAT };

impl Ty {
    fn parse(s: &str) -> Res<Self> {
        Ok(match s {
            "float" | "f32" => FLOAT,
            "bool" => BOOL,
            "mm" | "m" => LENGTH,
            "s" => TIME,
            // Quaternion storage is xyzw, with the same ABI as vec4.
            "quat" => Self { n: 4, ..FLOAT },
            "vec2" | "vec3" | "vec4" => Self { n: (s.as_bytes()[3] - b'0') as usize, ..FLOAT },
            "mat2" | "mat3" | "mat4" => Self { n: ((s.as_bytes()[3] - b'0') as usize).pow(2), matrix: true, ..FLOAT },
            _ => return Err(format!("unknown type {s}")),
        })
    }
}

// Function bodies are cached independently of their position in the current revision.
fn diagnostic(name: &str, start: usize, relative: usize, message: impl std::fmt::Display) -> String {
    if let Some((kernel, slot)) = name.strip_prefix("_axk_").and_then(|s| s.rsplit_once('_')) {
        if slot.parse::<usize>().is_ok() {
            return format!("kernel {kernel}: {message}");
        }
    }
    let line = start + relative - 1;
    format!("line {line}: {name}: {message}")
}

struct Cached {
    syntax: Arc<parser::Function>,
    program: Program,
}
/// An update is transactional. A caller preparing a new GPU pipeline can cheaply clone this handle
/// and swap it into place only after the driver's own checks succeed.
#[derive(Default, Clone)]
pub struct Compiler {
    cache: HashMap<String, Arc<Cached>>,
    linking: bool,
    // Exact bytes of the last successful update, shared when a live compiler is cloned.
    source: Option<Arc<str>>,
    entry: String,
    changed: Vec<String>,
}

impl Compiler {
    pub fn program(&self) -> Option<&Program> {
        self.cache.get(&self.entry).map(|c| &c.program)
    }
    pub fn function(&self, name: &str) -> Option<&Program> {
        self.cache.get(name).map(|f| &f.program)
    }
    pub fn changed(&self) -> &[String] {
        &self.changed
    }
    pub fn dependents(&self, name: &str) -> Vec<String> {
        let mut reverse: HashMap<&str, Vec<&str>> = HashMap::new();
        for (key, f) in &self.cache {
            for called in &f.syntax.calls {
                reverse.entry(called).or_default().push(key);
            }
        }
        let mut names = std::collections::BTreeSet::new();
        let mut stack = vec![name];
        while let Some(k) = stack.pop() {
            if let Some(functions) = reverse.get(k) {
                for &f in functions {
                    if names.insert(f) {
                        stack.push(f);
                    }
                }
            }
        }
        names.into_iter().map(String::from).collect()
    }
    /// Everything that is wrong with these functions, not the first thing only. What is wrong because something it calls is wrong is not told again.
    pub fn faults(source: &str) -> Vec<String> {
        let split = match parser::split(source) {
            Ok(s) => s,
            Err(e) => return vec![e],
        };
        let (mut faults, mut functions, mut wrong) = (vec![], HashMap::new(), std::collections::HashSet::new());
        for (name, body, line) in split {
            if functions.contains_key(name) || wrong.contains(name) {
                faults.push(format!("line {line}: duplicate function {name}"));
                continue;
            }
            match parser::parse(body) {
                Ok(f) => _ = functions.insert(name.to_string(), (Arc::new(f), line)),
                Err((at, e)) => {
                    faults.push(diagnostic(name, line, at, e));
                    wrong.insert(name);
                }
            }
        }
        let old = HashMap::new();
        let mut b = Build { stats: Stats::default(), functions: &functions, old: &old, done: HashMap::new(), depths: HashMap::new(), stack: vec![], total: 0, trace: None, linking: false };
        let mut names: Vec<&String> = functions.keys().collect();
        names.sort_by_key(|n| functions[*n].1);
        for name in names {
            b.stack.clear();
            if let Err(e) = b.compile(name) {
                let follows = wrong.iter().any(|w| e.ends_with(&format!("no function {w}")));
                if !follows && !faults.contains(&e) {
                    faults.push(e)
                }
            }
        }
        faults
    }
    pub fn update(&mut self, source: &str, entry: &str) -> Res<Stats> {
        // Every function was compiled on the first visit. Switching entries in the
        // same module only needs its ABI check. Leave diagnostics to process().
        if self.source.as_deref() == Some(source) && self.cache.get(entry).is_some_and(|f| fits_entry(&f.syntax)) {
            self.changed.clear();
            entry.clone_into(&mut self.entry);
            return Ok(Stats { reused: self.cache.len(), ..Stats::default() });
        }
        self.process(source, Some(entry), None)
    }
    fn process(&mut self, source: &str, entry: Option<&str>, trace: Option<&mut ops::Trace>) -> Res<Stats> {
        self.process_for(source, entry, trace, false)
    }
    fn process_for(&mut self, source: &str, entry: Option<&str>, mut trace: Option<&mut ops::Trace>, linking: bool) -> Res<Stats> {
        let mut stats = Stats::default();
        let mut functions = HashMap::with_capacity(self.cache.len());
        for (name, body, line) in parser::split(source)? {
            if functions.contains_key(name) {
                return Err(format!("line {line}: duplicate function {name}"));
            }
            let syntax = match self.cache.get(name) {
                Some(c) if c.syntax.source == body => c.syntax.clone(),
                _ => {
                    stats.parsed += 1;
                    Arc::new(parser::parse(body).map_err(|(at, e)| diagnostic(name, line, at, e))?)
                }
            };
            if let Some(t) = trace.as_deref_mut() {
                t.declare(name, line);
            }
            functions.insert(name.to_string(), (syntax, line));
        }
        if let Some(entry) = entry {
            let (f, line) = functions.get(entry).ok_or_else(|| format!("no entry function {entry}"))?;
            if !fits_entry(f) {
                return Err(diagnostic(entry, *line, 1, "entry arguments and result must each fit four scalar lanes"));
            }
        }
        let empty = HashMap::new();
        let mut next = Build {
            linking,
            stats,
            functions: &functions,
            old: if linking == self.linking { &self.cache } else { &empty },
            done: HashMap::with_capacity(functions.len()),
            depths: HashMap::with_capacity(functions.len()),
            stack: Vec::new(),
            total: 0,
            trace,
        };
        for name in functions.keys() {
            next.compile(name)?;
        }
        self.changed.clear();
        for (name, f) in &next.done {
            if !self.cache.get(name).is_some_and(|old| Arc::ptr_eq(old, f)) {
                self.changed.push(name.clone())
            }
        }
        self.changed.extend(self.cache.keys().filter(|k| !next.done.contains_key(*k)).cloned());
        self.changed.sort_unstable();
        let Build { done, stats, .. } = next;
        self.linking = linking;
        self.cache = done;
        self.source = entry.map(|_| Arc::from(source));
        self.entry = entry.unwrap_or_default().into();
        Ok(stats)
    }
}

fn fits_entry(f: &parser::Function) -> bool {
    f.result.n <= 4 && f.params.iter().all(|(_, t)| t.n <= 4)
}

struct Build<'a, 't> {
    linking: bool,
    trace: Option<&'t mut ops::Trace>,
    stats: Stats,
    functions: &'a HashMap<String, (Arc<parser::Function>, usize)>,
    old: &'a HashMap<String, Arc<Cached>>,
    done: HashMap<String, Arc<Cached>>,
    // Longest path including this function. A visited callee still counts in full.
    depths: HashMap<&'a str, usize>,
    stack: Vec<&'a str>,
    total: usize,
}
impl<'a> Build<'a, '_> {
    fn compile(&mut self, name: &'a str) -> Res<()> {
        let prior = self.depths.get(name).copied();
        let too_deep = self.stack.len() + prior.unwrap_or(1) > 64;
        if prior.is_some() && !too_deep {
            return Ok(());
        }
        let (syntax, line) = &self.functions[name];
        if self.stack.contains(&name) || too_deep {
            let caller = self.stack.last().copied().unwrap_or(name);
            let (f, start) = &self.functions[caller];
            let at = f
                .terms
                .iter()
                .find_map(|term| match term {
                    parser::Term::Call(target, _, at) | parser::Term::Name(target, at) if target == name => Some(*at),
                    _ => None,
                })
                .unwrap_or(1);
            let message = if too_deep {
                "function call depth exceeds 64".to_owned()
            } else {
                format!("recursive call to {name}")
            };
            return Err(diagnostic(caller, *start, at, message));
        }
        self.stack.push(name);
        let mut depth = 1;
        let mut same = self.old.get(name).is_some_and(|c| Arc::ptr_eq(syntax, &c.syntax));
        for dep in &syntax.calls {
            if self.functions.contains_key(dep) {
                self.compile(dep)?;
                depth = depth.max(1 + self.depths[dep.as_str()]);
                same &= self.old.get(dep).is_some_and(|v| Arc::ptr_eq(&self.done[dep], v));
            } else if self.old.contains_key(dep) {
                same = false;
            }
        }
        self.stack.pop();
        let new = if same {
            self.stats.reused += 1;
            self.old[name].clone()
        } else {
            self.stats.compiled += 1;
            let trace = self.trace.as_deref_mut();
            let program = lower::compile(name, syntax, &self.done, trace).map_err(|(at, e)| diagnostic(name, *line, at, e))?;
            let mut program = grain::known(&program).unwrap_or(program);
            // A linked shader takes the first occurrence of a common
            // expression across several results. Deleting a locally dead
            // occurrence can move it past another multiply-add and change
            // driver contraction. In this case trim the joint program once.
            if !self.linking { program.prune(true) }
            Arc::new(Cached { syntax: syntax.clone(), program })
        };
        self.total += new.program.ops.len();
        if self.total > MAX_TOTAL {
            return Err(diagnostic(name, *line, 1, "program exceeds total instruction budget"));
        }
        self.done.insert(name.to_string(), new);
        self.depths.insert(name, depth);
        Ok(())
    }
}

#[cfg(test)]
mod update_tests {
    use super::{cpu::Machine, Compiler, Stats};

    #[test]
    fn bare_calls_follow_scopes_and_recompile_after_edits() {
        let callers = "func f(x float) float { if x > 0 { gain := 1 }; return gain }
            func g() float { gain := gain + 1; return gain }
            func h() float { for gain := 0; gain < 1; gain++ {}; return gain }
            func local(gain float) float { return gain }";
        let value = "func gain() float { return 3 }";
        for text in [format!("{callers}\n{value}"), format!("{value}\n{callers}")] {
            assert!(Compiler::faults(&text).is_empty());
            let mut c = Compiler::default();
            c.update(&text, "f").unwrap();
            assert_eq!(c.dependents("gain"), ["f", "g", "h"]);
            assert_eq!(Machine::default().eval(c.program().unwrap(), &[2.]).unwrap(), &[3.]);
            let changed = text.replace("return 3", "return 4");
            assert_eq!(c.update(&changed, "f").unwrap(), Stats { parsed: 1, compiled: 4, reused: 1 });
            assert_eq!(Machine::default().eval(c.program().unwrap(), &[2.]).unwrap(), &[4.]);
            assert_eq!(Machine::default().eval(c.function("g").unwrap(), &[]).unwrap(), &[5.]);
        }
    }

    #[test]
    fn depth_counts_cached_functions_in_both_declaration_orders() {
        let mut chain = vec!["func link0() float { return 0 }".to_owned()];
        for i in 1..=64 {
            chain.push(format!("func link{i}() float {{ return link{}() }}", i - 1));
        }
        for reverse in [false, true] {
            let source = |n: usize| {
                let mut functions = chain[..n].to_vec();
                if reverse { functions.reverse() }
                functions.join("\n")
            };
            let mut c = Compiler::default();
            assert_eq!(Compiler::faults(&source(64)), Vec::<String>::new());
            c.update(&source(64), "link63").unwrap();
            let error = "function call depth exceeds 64";
            assert!(Compiler::faults(&source(65)).iter().any(|e| e.contains(error)));
            assert!(c.update(&source(65), "link64").unwrap_err().contains(error));
            assert!(c.function("link64").is_none());
        }
    }

    #[test]
    fn switching_entries_reuses_the_module_and_checks_each_signature() {
        let text = "func a() float { return 1 }\nfunc b() float { return 2 }\nfunc big(x mat3) mat3 { return x }";
        let mut c = Compiler::default();
        c.update(text, "a").unwrap();
        let before = c.source.clone().unwrap();
        assert_eq!(c.update(text, "b").unwrap(), Stats { parsed: 0, compiled: 0, reused: 3 });
        assert!(std::sync::Arc::ptr_eq(&before, c.source.as_ref().unwrap()));
        assert!(c.changed().is_empty());
        assert!(c.update(text, "big").unwrap_err().starts_with("line 3: big:"));
        assert!(c.update(text, "missing").is_err());
        assert_eq!(Machine::default().eval(c.program().unwrap(), &[]).unwrap(), &[2.]);
    }
}
