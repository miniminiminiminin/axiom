//! Runs an `.ax` module on the processor, tick after tick: its dispatches in their order, buffers that stay, states that go over together. Out of the module's own
//! graph it knows which dispatches decide (a `state` comes of them) and which only show, so that what shows may wait and what decides never does.
use super::{cpu::Machine, dispatch, graph, kernel::{self, Kernel}, pipeline::{self, Step}, source::{Chart, Source}, tape::{self, Point, Tape}, Compiler};
use std::{collections::{BTreeSet, HashMap}, sync::Arc};

type Res<T> = Result<T, String>;

/// Points and corner triples of a mesh.
pub type Shape = [Vec<f32>; 2];
/// Makes the skin of a solid, by its name, out of how far it is from a place and its box.
pub type Skin<'a> = &'a dyn Fn(&str, Arc<Point>, [f32; 3], [f32; 3]) -> Res<Shape>;

struct Buffer { name: String, wide: usize, data: Vec<f32> }
enum Count { Rows(usize), Of(usize) }
/// How the rows of a buffer come together (`gather`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum How { Sum, Running, Least, Most, Onto }
enum Act {
    Launch { kernel: usize, binds: Vec<usize>, count: Count, /** Row count and binding lengths last validated. */ right: Option<(usize, Vec<usize>)> },
    Mesh { at: usize, normal: usize, faces: usize, from: [usize; 2] },
    Join { to: [usize; 3], left: [usize; 3], right: [usize; 3] },
    Spread { to: [usize; 3], mesh: [usize; 3], places: usize },
    Gather { to: usize, how: How, from: usize, rows: usize, count: Option<Count> },
    Nothing,
}
/// Which dispatches run: those a `state` comes of, the others, or all in their order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part { Decides, Shows, All }
/// What a dispatch comes to: instructions as the compiler gave them and as they run, for one row, and rows.
#[derive(Clone, Debug)]
pub struct Weight { pub kernel: String, pub rows: usize, pub given: usize, pub runs: usize, pub decides: bool }

pub struct Module {
    compiler: Compiler,
    pub charts: Vec<Chart>,
    /// Its meshes in the order they were made.
    pub meshes: Vec<String>,
    solids: HashMap<String, ([f32; 3], [f32; 3], Arc<Point>)>,
    kernels: Vec<(Kernel, Tape)>,
    bank: Vec<Buffer>,
    names: HashMap<String, usize>,
    acts: Vec<(Act, bool)>,
    states: Vec<(usize, usize)>,
    /// State transitions in two groups: snapshot sources still in use, then recycle private outputs.
    transfers: [Vec<(usize, usize)>; 2],
    /// A tick is done and its states have not gone over yet: who shows still sees both, the old and the new.
    done: bool,
    /// Threads a large dispatch may take.
    pub threads: usize,
    /// As the compiler gives it, without `Tape`: what everything here is held against.
    pub plainly: bool,
}

impl Source {
    /// Compile all functions once without binding a mesh, picking an entry or
    /// requiring every helper to fit an entry point's four-component ABI.
    pub fn library(&self) -> Res<Compiler> {
        self.prepare(false).map(|(compiler, _, _)| compiler).map_err(|e| self.blame(&e))
    }
    fn prepare(&self, require_entry: bool) -> Res<(Compiler, kernel::Module, Vec<Step>)> {
        if let Some(e) = self.refused.first() { return Err(e.clone()) }
        let (text, steps) = pipeline::split(&self.text)?;
        let module = kernel::Module::parse(&text)?;
        let plan = graph::Plan::parse(&module.source)?;
        pipeline::validate(&steps, &module.kernels)?;
        let mut compiler = Compiler::default();
        let entry = if require_entry {
            Some(module.kernels.iter().flat_map(|k| &k.stores).map(|s| s.function.as_str()).next().or_else(|| super::first_entry(&plan.source)).ok_or("neither a kernel nor a function")?)
        } else { None };
        // The module declares a shader that combines multiple return values.
        // Keep source order up to the joint CSE in hit::one.
        let linking = !require_entry && self.text.lines().any(|line| {
            line.trim().strip_prefix("//@ ").and_then(|s| s.split_once('='))
                .is_some_and(|(_, names)| names.contains(','))
        });
        compiler.process_for(&plan.source, entry, None, linking)?;
        plan.validate(&compiler)?;
        Ok((compiler, module, steps))
    }
}

#[test]
fn joint_outputs_keep_the_first_common_expression_until_link_time() {
    let src = "//@ both = a, b\nfunc a(x float) float { unused := sin(x); return cos(x) }\nfunc b(x float) float { return sin(x) }";
    let mut linked = Source::plain(src).unwrap().library().unwrap();
    let before = linked.function("a").unwrap();
    assert!(before.ops.iter().any(|op| matches!(op, super::Op::Unary(super::Unary::Sin, _))));
    let mut all = before.clone();
    let other = linked.function("b").unwrap();
    let base = all.ops.len();
    all.ops.extend(other.ops.iter().map(|op| op.moved(|r| r + base)));
    all.outputs.push(base + other.outputs[0]);
    let combined = super::tape::trim(&all);
    assert_eq!(combined.outputs, [2, 1]);
    linked.update(src, "a").unwrap();
    assert_eq!(linked.program().unwrap().ops.len(), 2);
}

#[test]
fn a_library_has_all_functions_but_no_implicit_entry() {
    let source = Source::plain("func twice(x float) float { return 2*x }\nfunc four(x float) float { return twice(twice(x)) }").unwrap();
    let c = source.library().unwrap();
    assert!(c.program().is_none());
    assert!(c.function("twice").is_some());
    assert_eq!(Machine::<1>::default().eval(c.function("four").unwrap(), &[2.]).unwrap(), &[8.]);
}

impl Module {
    pub fn read(source: &str) -> Res<Module> { Module::with(source, &HashMap::new()) }
    pub fn with(source: &str, meshes: &HashMap<String, Shape>) -> Res<Module> { Module::of(&Source::plain(source)?, meshes, None) }

    /// `meshes`: the points and corner triples of every mesh the module takes from outside, by the name it asks for.
    pub fn of(source: &Source, meshes: &HashMap<String, Shape>, skin: Option<Skin>) -> Res<Module> { Module::made(source, meshes, skin).map_err(|e| source.blame(&e)) }
    fn made(source: &Source, meshes: &HashMap<String, Shape>, skin: Option<Skin>) -> Res<Module> {
        let (compiler, module, steps) = source.prepare(true)?;
        let kernels = module.kernels.into_iter().map(|k| { let t = Tape::of(&compiler, &k).map_err(|e| format!("kernel {}: {e}", k.name))?; Ok((k, t)) }).collect::<Res<Vec<_>>>()?;
        let mut m = Module { compiler, charts: source.charts.clone(), meshes: vec![], solids: HashMap::new(), kernels, bank: vec![], names: HashMap::new(), acts: vec![], states: vec![], transfers: Default::default(), done: false, threads: 1, plainly: false };
        for s in &steps { m.bind(s, meshes, skin)? }
        m.sort_out();
        Ok(m)
    }
    fn hold(&mut self, name: String, wide: usize, data: Vec<f32>) -> usize {
        self.names.insert(name.clone(), self.bank.len());
        self.bank.push(Buffer { name, wide, data });
        self.bank.len() - 1
    }
    fn id(&self, name: &str) -> Res<usize> { self.names.get(name).copied().ok_or_else(|| format!("no buffer {name}")) }
    fn mesh(&mut self, name: &str, [at, faces]: Shape) -> Res<[usize; 3]> {
        let normal = normals(name, &at, &faces)?;
        self.meshes.push(name.into());
        Ok([self.hold(format!("{name}.position"), 3, at), self.hold(format!("{name}.normal"), 3, normal), self.hold(format!("{name}.faces"), 3, faces)])
    }
    fn count(&self, count: &str) -> Res<Count> { Ok(match count.split_once('.') { _ if count.bytes().all(|b| b.is_ascii_digit()) => Count::Rows(count.parse().map_err(|_| "a count")?), Some((m, "vertices")) => Count::Of(self.id(&format!("{m}.position"))?), Some((m, "triangles")) => Count::Of(self.id(&format!("{m}.faces"))?), _ => Count::Of(self.id(count)?) }) }
    fn parts(&self, name: &str) -> Res<[usize; 3]> { Ok([self.id(&format!("{name}.position"))?, self.id(&format!("{name}.normal"))?, self.id(&format!("{name}.faces"))?]) }
    fn bind(&mut self, s: &Step, meshes: &HashMap<String, Shape>, skin: Option<Skin>) -> Res<()> {
        let act = match s {
            Step::Input { name, part } => { let m = meshes.get(part).ok_or_else(|| format!("nobody gives the mesh {part}"))?; if m.iter().any(Vec::is_empty) { return Err(format!("the mesh {part} is no triples")) } self.mesh(name, m.clone())?; Act::Nothing }
            Step::Buffer { name, width, values, .. } => { self.hold(name.clone(), *width, values.clone()); Act::Nothing }
            Step::Begin { name, from } => {
                let i = self.id(from)?;
                self.reckon(i)?;
                let (wide, data) = (self.bank[i].wide, self.bank[i].data.clone());
                if data.is_empty() { return Err(format!("{name} begins as {from}, which has no rows")) }
                self.hold(name.clone(), wide, data);
                Act::Nothing
            }
            Step::Gather { name, how, from, count } => {
                let how = match &how[..] { "sum" => How::Sum, "running" => How::Running, "least" => How::Least, "most" => How::Most, _ => How::Onto };
                let (one, rows) = (self.id(&from[0])?, from.get(1).map_or(Ok(0), |r| self.id(r))?);
                let count = if how == How::Onto { Some(self.count(count)?) } else { None };
                Act::Gather { to: self.hold(name.clone(), self.bank[one].wide, vec![]), how, from: one, rows, count }
            }
            // Nothing a buffer holds goes into a solid, so it is made once.
            Step::Solid { name, function, low, high } => {
                let f = Arc::new(self.point(function, &[3], 1)?);
                let made = skin.ok_or("only the engine makes the skin of a `solid`: use it in a stage, or `axiom ax`")?(name, f.clone(), *low, *high).map_err(|e| format!("{name}: {e}"))?;
                self.solids.insert(name.clone(), (*low, *high, f));
                self.mesh(name, made)?;
                Act::Nothing
            }
            Step::Spread { name, mesh, places } => { let (mesh, places) = (self.parts(mesh)?, self.id(places)?); Act::Spread { to: self.mesh(name, [vec![], vec![]])?, mesh, places } }
            Step::Dispatch { kernel, args, count } => {
                let k = self.kernels.iter().position(|k| k.0.name == *kernel).ok_or_else(|| format!("no kernel {kernel}"))?;
                let count = self.count(count)?;
                let binds = (0..args.len()).map(|i| { let (write, wide) = { let b = &self.kernels[k].0.buffers[i]; (b.write, b.width) }; if write { Ok(self.hold(args[i].clone(), wide, vec![])) } else { self.id(&args[i]) } }).collect::<Res<Vec<_>>>()?;
                Act::Launch { kernel: k, binds, count, right: None }
            }
            Step::Mesh { name, positions, faces } => { let from = [self.id(positions)?, self.id(faces)?]; let [at, normal, faces] = self.mesh(name, [vec![], vec![]])?; Act::Mesh { at, normal, faces, from } }
            Step::Join { name, left, right } => { let (left, right) = (self.parts(left)?, self.parts(right)?); Act::Join { to: self.mesh(name, [vec![], vec![]])?, left, right } }
            Step::State { name, next } => { let s = (self.id(name)?, self.id(next)?); self.states.push(s); Act::Nothing }
        };
        self.acts.push((act, false));
        Ok(())
    }
    /// What a buffer comes to while the module is made: all it comes of, once and in order.
    fn reckon(&mut self, of: usize) -> Res<()> {
        let (mut asked, mut due) = (BTreeSet::from([of]), vec![]);
        for k in (0..self.acts.len()).rev() {
            let (reads, writes) = self.ends(&self.acts[k].0);
            if writes.iter().any(|w| asked.contains(w)) { due.push(k); asked.extend(reads) }
        }
        let mut acts = std::mem::take(&mut self.acts);
        let done = due.into_iter().rev().try_for_each(|k| self.act(&mut acts[k].0));
        self.acts = acts;
        done
    }
    /// What each act reads and writes.
    fn ends(&self, a: &Act) -> (Vec<usize>, Vec<usize>) {
        match a {
            Act::Launch { kernel, binds, count, .. } => {
                let b = &self.kernels[*kernel].0.buffers;
                let mut reads: Vec<usize> = binds.iter().zip(b).filter(|(_, b)| !b.write).map(|(i, _)| *i).collect();
                if let Count::Of(i) = count { reads.push(*i) }
                (reads, binds.iter().zip(b).filter(|(_, b)| b.write).map(|(i, _)| *i).collect())
            }
            Act::Mesh { at, normal, faces, from } => (from.to_vec(), vec![*at, *normal, *faces]),
            Act::Join { to, left, right } => ([left.as_slice(), right].concat(), to.to_vec()),
            Act::Spread { to, mesh, places } => ([mesh.as_slice(), &[*places]].concat(), to.to_vec()),
            Act::Gather { to, from, rows, count, how } => { let mut r = vec![*from]; if *how == How::Onto { r.push(*rows) } if let Some(Count::Of(i)) = count { r.push(*i) } (r, vec![*to]) }
            Act::Nothing => (vec![], vec![]),
        }
    }
    /// From every state back to all it comes of: that decides. The rest shows.
    fn sort_out(&mut self) {
        let mut asked: BTreeSet<usize> = self.states.iter().map(|s| s.1).collect();
        let mut produced = vec![false; self.bank.len()];
        for k in (0..self.acts.len()).rev() {
            let (reads, writes) = self.ends(&self.acts[k].0);
            if writes.iter().any(|w| asked.contains(w)) {
                self.acts[k].1 = true;
                asked.extend(reads);
                for w in writes { produced[w] = true }
            }
        }
        // Only a tick's computed outputs may trade places with an old state. If several
        // states want the same output, take every other copy before the one swap.
        let [copy, swap] = &mut self.transfers;
        for &(s, next) in &self.states {
            if s == next { continue }
            if std::mem::take(&mut produced[next]) { swap.push((s, next)) } else { copy.push((s, next)) }
        }
    }
    /// The states that would come out otherwise if one of `from` did: for a game that must not know who looks at it, none may be told the eye.
    pub fn leans_on(&self, from: &[&str]) -> Res<Vec<String>> {
        let mut told: BTreeSet<usize> = from.iter().map(|n| self.id(n)).collect::<Res<_>>()?;
        loop {
            let was = told.len();
            for (a, _) in &self.acts { let (r, w) = self.ends(a); if r.iter().any(|r| told.contains(r)) { told.extend(w) } }
            for (s, next) in &self.states { if told.contains(next) { told.insert(*s); } }
            if told.len() == was { break }
        }
        Ok(self.states.iter().filter(|s| told.contains(&s.0)).map(|s| self.bank[s.0].name.clone()).collect())
    }

    /// Another text of the same module while it runs: its states stay where their size is the same. If the text is wrong nothing has changed.
    pub fn edit(&mut self, source: &str, meshes: &HashMap<String, Shape>) -> Res<()> {
        let mut new = Module::with(source, meshes)?;
        self.settle();
        for &(s, _) in &self.states { let b = &self.bank[s]; if let Some(&i) = new.names.get(&b.name) { if new.states.iter().any(|n| n.0 == i) && new.bank[i].data.len() == b.data.len() { new.bank[i].data.clone_from(&b.data) } } }
        (new.threads, new.plainly) = (self.threads, self.plainly);
        *self = new;
        Ok(())
    }

    /// The host says what a buffer holds. It keeps its size.
    pub fn set(&mut self, name: &str, values: &[f32]) -> Res<()> {
        let i = self.id(name)?;
        let b = &self.bank[i];
        if b.data.len() != values.len() || values.iter().any(|v| !v.is_finite()) { return Err(format!("{name} holds {} finite numbers, not {}", b.data.len(), values.len())) }
        if self.done && self.states.iter().any(|s| s.0 == i || s.1 == i) { self.settle() }
        self.bank[i].data.copy_from_slice(values);
        Ok(())
    }
    /// A buffer as it is, numbers of a row side by side. A state after a tick is still the old one: ask `now`.
    pub fn get(&self, name: &str) -> &[f32] { self.names.get(name).map_or(&[], |i| &self.bank[*i].data) }
    /// A state as the last tick left it.
    pub fn now(&self, name: &str) -> &[f32] {
        let Some(&i) = self.names.get(name) else { return &[] };
        let i = if self.done { self.states.iter().find(|s| s.0 == i).map_or(i, |s| s.1) } else { i };
        &self.bank[i].data
    }
    /// One function of the module at one place.
    pub fn ask(&self, function: &str, args: &[f32]) -> Res<Vec<f32>> { Machine::<1>::default().eval(self.compiler.function(function).ok_or_else(|| format!("no function {function}"))?, args).map(<[f32]>::to_vec) }

    /// A function that takes arguments of these widths and gives so many numbers, to be asked anywhere.
    pub fn point(&self, function: &str, takes: &[usize], gives: usize) -> Res<Point> {
        let p = self.compiler.function(function).ok_or_else(|| format!("no function {function}"))?;
        if p.outputs.len() != gives || p.inputs.iter().map(|i| i.1).ne(takes.iter().copied()) { return Err(format!("{function} has to take {takes:?} numbers and give {gives}")) }
        let mut point = Point::of(p)?;
        point.text = self.compiler.hlsl(function, true);
        Ok(point)
    }
    pub fn compiler(&self) -> &Compiler { &self.compiler }
    /// The solid a mesh is the skin of: its box and how far it is from anywhere.
    pub fn solid(&self, mesh: &str) -> Option<([f32; 3], [f32; 3], Arc<Point>)> { self.solids.get(mesh).cloned() }
    /// The points and corner triples of a mesh as they are.
    pub fn shape(&self, mesh: &str) -> Option<[&[f32]; 2]> { self.names.contains_key(&format!("{mesh}.faces")).then(|| [self.get(&format!("{mesh}.position")), self.get(&format!("{mesh}.faces"))]) }

    /// The states of the last tick go over, all at once.
    pub fn settle(&mut self) {
        if !std::mem::take(&mut self.done) { return }
        let [copy, swap] = &self.transfers;
        if !copy.is_empty() {
            let new: Vec<_> = copy.iter().map(|&(_, next)| self.bank[next].data.clone()).collect();
            for (&(s, _), v) in copy.iter().zip(new) { self.bank[s].data = v }
        }
        for &(s, next) in swap { let v = std::mem::take(&mut self.bank[next].data); self.bank[next].data = std::mem::replace(&mut self.bank[s].data, v) }
    }
    /// One tick of what decides. What shows is left as it was.
    pub fn tick(&mut self) -> Res<()> {
        self.settle();
        self.run(Part::Decides)?;
        for &(s, next) in &self.states {
            let (from, to) = (&self.bank[next], &self.bank[s]);
            if from.data.len() != to.data.len() {
                return Err(format!("state {} expects {} rows, got {} from {}", to.name, to.data.len() / to.wide, from.data.len() / from.wide, from.name))
            }
            if from.data.iter().any(|v| !v.is_finite()) { return Err(format!("{} comes out as no number", to.name)) }
        }
        self.done = true;
        Ok(())
    }
    /// And what shows of the last tick, whenever somebody looks: it reads the same numbers as if it had run in its place.
    pub fn show(&mut self) -> Res<()> { self.run(Part::Shows) }

    /// Run a part of it once, states aside.
    pub fn run(&mut self, part: Part) -> Res<()> {
        let mut acts = std::mem::take(&mut self.acts);
        let done = acts.iter_mut().filter(|a| part == Part::All || a.1 == (part == Part::Decides)).try_for_each(|a| self.act(&mut a.0));
        self.acts = acts;
        done
    }
    fn act(&mut self, a: &mut Act) -> Res<()> {
        match a {
            Act::Nothing => Ok(()),
            Act::Launch { kernel, binds, count, right } => {
                let count = match count { Count::Rows(n) => *n, Count::Of(i) => self.bank[*i].data.len() / self.bank[*i].wide };
                let (k, tape) = &self.kernels[*kernel];
                for (i, b) in binds.iter().zip(&k.buffers) { if b.write { let d = &mut self.bank[*i].data; d.resize(b.len.unwrap_or(count) * b.width, 0.); let all = d.len(); d[(count * b.width).min(all)..].fill(0.) } }
                let lengths = binds.iter().map(|i| self.bank[*i].data.len());
                if right.as_ref().is_none_or(|(n, sizes)| *n != count || sizes.iter().copied().ne(lengths.clone())) {
                    let lengths: Vec<usize> = lengths.collect();
                    dispatch::validate(k, count, &lengths)?;
                    *right = Some((count, lengths));
                }
                if count == 0 { return Ok(()) }
                if self.plainly {
                    let mut all: Vec<Vec<f32>> = binds.iter().map(|i| self.bank[*i].data.clone()).collect();
                    dispatch::run(&self.compiler, k, count, &mut all)?;
                    for ((i, b), v) in binds.iter().zip(&k.buffers).zip(all) { if b.write { self.bank[*i].data = v } }
                    return Ok(());
                }
                let mut out: Vec<(usize, Vec<f32>)> = binds.iter().zip(&k.buffers).enumerate().filter(|(_, (_, b))| b.write).map(|(p, (i, _))| (p, std::mem::take(&mut self.bank[*i].data))).collect();
                let from: Vec<&[f32]> = binds.iter().map(|i| &self.bank[*i].data[..]).collect();
                // Threads are worth it only where each has a tenth of a millisecond to do.
                let threads = self.threads.min(count * tape.ops[1] / 400_000).max(1);
                let step = count.div_ceil(threads).next_multiple_of(tape::LANES);
                let mut parts: Vec<Vec<&mut [f32]>> = (0..count.div_ceil(step).max(1)).map(|_| binds.iter().map(|_| <&mut [f32]>::default()).collect()).collect();
                for (p, v) in &mut out { let wide = k.buffers[*p].width; for (part, rows) in parts.iter_mut().zip(v.chunks_mut(step * wide)) { part[*p] = rows } }
                let span = |t: usize| t * step..((t + 1) * step).min(count);
                if parts.len() == 1 { tape.run(span(0), &from, &mut parts[0]) } else {
                    let from = &from;
                    std::thread::scope(|s| for (t, mut part) in parts.into_iter().enumerate() { s.spawn(move || tape.run(span(t), from, &mut part)); });
                }
                for (p, v) in out { self.bank[binds[p]].data = v }
                Ok(())
            }
            Act::Mesh { at, normal, faces, from } => {
                let (p, f) = (self.bank[from[0]].data.clone(), self.bank[from[1]].data.clone());
                self.bank[*normal].data = normals(&self.bank[*at].name, &p, &f)?;
                (self.bank[*at].data, self.bank[*faces].data) = (p, f);
                Ok(())
            }
            Act::Gather { to, how, from, rows, count } => {
                let many = match count { Some(Count::Rows(n)) => *n, Some(Count::Of(i)) => self.bank[*i].data.len() / self.bank[*i].wide, None => 0 };
                self.bank[*to].data = gathered(*how, &self.bank[*from].data, self.bank[*from].wide, &self.bank[*rows].data, many)?;
                Ok(())
            }
            Act::Spread { to, mesh, places } => {
                let made = spread([0, 1, 2].map(|k| &self.bank[mesh[k]].data[..]), &self.bank[*places].data).map_err(|e| format!("{}: {e}", self.bank[to[0]].name))?;
                for (to, v) in to.iter().zip(made) { self.bank[*to].data = v }
                Ok(())
            }
            Act::Join { to, left, right } => {
                let made = joined([0, 1, 2].map(|k| &self.bank[left[k]].data[..]), [0, 1, 2].map(|k| &self.bank[right[k]].data[..]));
                for (to, v) in to.iter().zip(made) { self.bank[*to].data = v }
                Ok(())
            }
        }
    }
    /// What every dispatch comes to, for the sizes it ran with last.
    pub fn weights(&self) -> Vec<Weight> {
        self.acts.iter().filter_map(|(a, decides)| { let Act::Launch { kernel, count, .. } = a else { return None }; let (k, t) = &self.kernels[*kernel]; Some(Weight { kernel: k.name.clone(), rows: match count { Count::Rows(n) => *n, Count::Of(i) => self.bank[*i].data.len() / self.bank[*i].wide }, given: t.ops[0], runs: t.ops[1], decides: *decides }) }).collect()
    }
    /// Names of all buffers, for who compares two runs.
    pub fn buffers(&self) -> impl Iterator<Item = &str> { self.bank.iter().map(|b| b.name.as_str()) }
}

/// All rows of a buffer in one, each with all before it, or added up where `rows` says (`many` of them).
pub(super) fn gathered(how: How, data: &[f32], wide: usize, rows: &[f32], many: usize) -> Res<Vec<f32>> {
    Ok(match how {
        How::Running => { let mut sum = vec![0f64; wide]; data.iter().enumerate().map(|(i, v)| { sum[i % wide] += *v as f64; sum[i % wide] as f32 }).collect() }
        How::Sum => { let mut sum = vec![0f64; wide]; data.iter().enumerate().for_each(|(i, v)| sum[i % wide] += *v as f64); sum.into_iter().map(|v| v as f32).collect() }
        How::Least | How::Most => { let mut all = data.get(..wide).ok_or("nothing to gather")?.to_vec(); data.iter().enumerate().for_each(|(i, v)| { let a = &mut all[i % wide]; *a = if how == How::Least { a.min(*v) } else { a.max(*v) } }); all }
        How::Onto => {
            if rows.len() != data.len() / wide {
                return Err(format!("gather onto expects {} row indices, got {}", data.len() / wide, rows.len()))
            }
            let mut sum = vec![0f64; many * wide];
            for (v, r) in data.chunks_exact(wide).zip(rows) { if *r >= 0. && (*r as usize) < many { for (k, v) in v.iter().enumerate() { sum[*r as usize * wide + k] += *v as f64 } } }
            sum.into_iter().map(|v| v as f32).collect()
        }
    })
}
/// Points, normals and corners of a mesh, once for every place whose size is above 0.
pub(super) fn spread([at, normal, faces]: [&[f32]; 3], places: &[f32]) -> Res<[Vec<f32>; 3]> {
    let some: Vec<&[f32]> = places.chunks_exact(8).filter(|p| p[6] > 0.).collect();
    if some.len() * at.len() > 3 << 24 { return Err(format!("{} corners are too many", some.len() * at.len() / 3)) }
    let (mut a, mut n, mut f) = (Vec::with_capacity(some.len() * at.len()), Vec::with_capacity(some.len() * at.len()), Vec::with_capacity(some.len() * faces.len()));
    for p in some {
        // As a stage turns what it lays: about x, then y, then z.
        let [(sx, cx), (sy, cy), (sz, cz)] = [p[3], p[4], p[5]].map(|d| d.to_radians().sin_cos());
        let turned = |v: &[f32]| { let (y, z) = (cx * v[1] - sx * v[2], sx * v[1] + cx * v[2]); let (x, z) = (cy * v[0] + sy * z, cy * z - sy * v[0]); [cz * x - sz * y, sz * x + cz * y, z] };
        let first = (a.len() / 3) as f32;
        for v in at.chunks_exact(3) { let v = turned(v); a.extend([0, 1, 2].map(|k| v[k] * p[6] + p[k])) }
        for v in normal.chunks_exact(3) { n.extend(turned(v)) }
        f.extend(faces.iter().map(|i| i + first));
    }
    Ok([a, n, f])
}
/// Two meshes in one, the corners of the second counted on.
pub(super) fn joined(left: [&[f32]; 3], right: [&[f32]; 3]) -> [Vec<f32>; 3] {
    let first = (left[0].len() / 3) as f32;
    [0, 1, 2].map(|k| { let more = if k == 2 { first } else { 0. }; left[k].iter().copied().chain(right[k].iter().map(|v| v + more)).collect() })
}
/// Which way each point looks: the sum of the triangles about it, as the reference host has it.
fn normals(name: &str, p: &[f32], f: &[f32]) -> Res<Vec<f32>> {
    if p.len() % 3 != 0 || f.len() % 3 != 0 { return Err(format!("the mesh {name} is no triples")) }
    if f.iter().any(|i| *i < 0. || i.fract() != 0. || *i as usize >= p.len() / 3) { return Err(format!("a corner of {name} is not there")) }
    let mut n = vec![0f32; p.len()];
    for t in f.chunks_exact(3) {
        let c = |k: usize| -> [f32; 3] { let i = t[k] as usize * 3; [p[i], p[i + 1], p[i + 2]] };
        let ([a, b, c], sub) = ([c(0), c(1), c(2)], |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]]);
        let (u, v) = (sub(b, a), sub(c, a));
        let w = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        for i in t { for k in 0..3 { n[*i as usize * 3 + k] += w[k] } }
    }
    for v in n.chunks_exact_mut(3) { let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-7); v.iter_mut().for_each(|x| *x /= l) }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    const INPUT: &str = "func keep(x float) float { return x }\nmesh obj = input(\"part\")\n";

    fn triangle(corner: f32) -> HashMap<String, Shape> {
        HashMap::from([("part".into(), [vec![0., 0., 0., 1., 0., 0., 0., 1., 0.], vec![0., 1., corner]])])
    }

    #[test]
    fn input_corners_are_checked_before_computing_normals() {
        for bad in [3., -1., 1.5, f32::NAN, f32::INFINITY] {
            let e = Module::with(INPUT, &triangle(bad)).err().unwrap();
            assert!(e.contains("corner of obj"), "{e}");
        }
        let m = Module::with(INPUT, &triangle(2.)).unwrap();
        assert_eq!(m.get("obj.normal"), [0., 0., 1., 0., 0., 1., 0., 0., 1.]);
    }

    #[test]
    fn gather_onto_checks_dynamic_row_counts_in_both_directions() {
        let module = |ids: &str| Module::with(&format!("{INPUT}buffer ids = [{ids}]\ngather bins = onto(obj.position, ids) over 2"), &triangle(2.)).unwrap();
        for ids in ["0, 1", "0, 1, 0, 1"] {
            let e = module(ids).run(Part::All).unwrap_err();
            assert!(e.contains("expects 3 row indices"), "{e}");
        }
        let mut m = module("0, 1, 0");
        m.run(Part::All).unwrap();
        assert_eq!(m.get("bins"), [0., 1., 0., 1., 0., 0.]);
    }

    #[test]
    fn a_state_keeps_its_source_intact_across_ticks_and_host_updates() {
        let mut m = Module::read("func keep(x float) float { return x }
            buffer s = [1]
            buffer target = [9]
            state s = target").unwrap();
        for _ in 0..3 {
            m.tick().unwrap();
            assert_eq!(m.now("s"), [9.]);
            assert_eq!(m.get("target"), [9.]);
        }
        m.set("target", &[7.]).unwrap();
        assert_eq!(m.now("s"), [9.]);
        m.tick().unwrap();
        assert_eq!(m.now("s"), [7.]);
    }

    #[test]
    fn states_copy_old_sources_before_recycling_an_output() {
        let mut m = Module::read("kernel step(i uint, a Buffer<float>, b Buffer<float>) { b[i] = a[i]+1 }
            buffer first = [1]
            buffer second = [0]
            buffer prior = [0]
            dispatch step(first, next) over first
            state first = next
            state second = next
            state prior = first").unwrap();
        for n in 1..4 {
            m.tick().unwrap();
            m.settle();
            assert_eq!(m.get("first"), [(n+1) as f32]);
            assert_eq!(m.get("second"), m.get("first"));
            assert_eq!(m.get("prior"), [n as f32]);
        }
    }

    const SPREAD: &str = "func stand(i float) vec3 { return vec3(i, 0, 0) }
        func leaf(u, v float) vec3 { return vec3(u, 0, v) }
        places initial = at(stand) over 2
        buffer posts = initial
        mesh one = sheet(leaf, 1, 1)
        mesh all = spread(one, posts)\n";

    #[test]
    fn an_empty_spread_clears_both_fixed_and_variable_outputs() {
        let text = format!("{SPREAD}kernel mark(i uint, fixed Buffer<float,8>, each Buffer<float>) {{
            fixed[i] = i + 1
            each[i] = i + 2
        }}
        dispatch mark(a, b) over all.vertices");
        for plainly in [false, true] {
            let mut m = Module::read(&text).unwrap();
            m.plainly = plainly;
            m.run(Part::All).unwrap();
            assert_eq!(m.get("a")[7], 8.);
            assert_eq!(m.get("b")[7], 9.);
            m.set("posts", &[0.; 16]).unwrap();
            m.run(Part::All).unwrap();
            assert_eq!(m.get("a"), [0.; 8]);
            assert!(m.get("b").is_empty());
        }
    }

    #[test]
    fn a_new_dispatch_count_rechecks_fixed_output_capacity() {
        let mut m = Module::read(&format!("{SPREAD}kernel mark(i uint, out Buffer<float,4>) {{ out[i] = i }}
            dispatch mark(tag) over all.vertices")).unwrap();
        let both = m.get("posts").to_vec();
        let mut one = both.clone();
        one[14] = 0.;
        m.set("posts", &one).unwrap();
        m.run(Part::All).unwrap();
        assert_eq!(m.get("tag"), [0., 1., 2., 3.]);
        m.set("posts", &both).unwrap();
        let e = m.run(Part::All).unwrap_err();
        assert!(e.contains("expected at least 8"), "{e}");
    }

    #[test]
    fn a_dynamic_state_must_fit_before_any_state_advances() {
        let mut m = Module::read(&format!("{SPREAD}buffer s vec3 = fill(0, 8)
            buffer age = [0]
            buffer goal = [1]
            state age = goal
            state s = all.position")).unwrap();
        let full = m.get("posts").to_vec();
        m.set("posts", &[0.; 16]).unwrap();
        let e = m.tick().unwrap_err();
        assert!(e.contains("state s expects 8 rows, got 0"), "{e}");
        assert_eq!(m.now("age"), [0.]);
        assert_eq!(m.now("s"), [0.; 24]);
        m.set("posts", &full).unwrap();
        m.tick().unwrap();
        assert_eq!(m.now("age"), [1.]);
        assert_eq!(m.now("s"), m.get("all.position"));
    }
}
