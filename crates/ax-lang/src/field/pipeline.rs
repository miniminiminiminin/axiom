//! Bind mesh streams and frame state to ordered kernel dispatches in a field module.
use super::graph::ident;
use super::kernel::Kernel;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

type Result<T> = std::result::Result<T, String>;

#[derive(Debug)]
pub enum Step {
    Input { name: String, part: String },
    /// Numbers side by side, `width` of them a row.
    Buffer { name: String, ty: String, width: usize, values: Vec<f32> },
    /// A buffer that begins as what another is when the module is made: `buffer NAME = OTHER`, for a state that begins with a formula, places or a mesh.
    Begin { name: String, from: String },
    Dispatch { kernel: String, args: Vec<String>, count: String },
    Mesh { name: String, positions: String, faces: String },
    Join { name: String, left: String, right: String },
    /// The skin of all places where FUNC(p vec3) is below 0, within a box. Its mesh is made by whoever runs the module.
    Solid { name: String, function: String, low: [f32; 3], high: [f32; 3] },
    /// A mesh again and again, once for every row of `places` (source.rs `Spot`: at, turned, size, kind) whose size is above 0.
    Spread { name: String, mesh: String, places: String },
    /// All rows of a buffer in one (`sum`, `least`, `most`), each with all before it (`running`), or added up where another buffer says (`onto`).
    Gather { name: String, how: String, from: Vec<String>, count: String },
    State { name: String, next: String },
}

impl Step {
    /// What it makes, or the kernel it runs.
    pub fn name(&self) -> &str {
        match self {
            Step::Dispatch { kernel, .. } => kernel,
            Step::Input { name, .. } | Step::Buffer { name, .. } | Step::Begin { name, .. } | Step::Mesh { name, .. } | Step::Join { name, .. } | Step::Solid { name, .. } | Step::Spread { name, .. } | Step::Gather { name, .. } | Step::State { name, .. } => name,
        }
    }
}

fn stream(s: &str) -> bool {
    ident(s) || s.split_once('.').is_some_and(|(m, field)| ident(m) && matches!(field, "position" | "normal" | "faces"))
}

fn count_literal(s: &str) -> Option<usize> {
    s.bytes().all(|b| b.is_ascii_digit()).then(|| s.parse::<u32>().ok()).flatten().filter(|n| *n > 0).map(|n| n as usize)
}

fn parse(op: &str, s: &str) -> Result<Step> {
    if op == "dispatch" {
        let (kernel, rest) = s.split_once('(').ok_or("expected dispatch KERNEL(...) over COUNT")?;
        let (args, rest) = rest.split_once(')').ok_or("unclosed dispatch")?;
        let (over, count) = rest.trim().split_once(char::is_whitespace).ok_or("expected over COUNT")?;
        let (kernel, count) = (kernel.trim(), count.trim());
        let args: Vec<_> = args.split(',').map(|s| s.trim().to_string()).collect();
        if !ident(kernel) || !args.iter().all(|arg| stream(arg)) {
            return Err("expected a kernel and buffer names".into());
        }
        let mesh_count = count.split_once('.').is_some_and(|(m, field)| ident(m) && matches!(field, "vertices" | "triangles"));
        if over != "over" || !(mesh_count || stream(count) || count_literal(count).is_some()) {
            return Err("expected over followed by a positive count, buffer or mesh size".into());
        }
        return Ok(Step::Dispatch { kernel: kernel.into(), args, count: count.into() });
    }
    let (name, rhs) = s.split_once('=').ok_or("expected NAME = VALUE")?;
    let (mut name, rhs) = (name.trim(), rhs.trim());
    let (mut ty, mut width) = ("float".to_string(), 1);
    if let ("buffer", Some((n, t))) = (op, name.split_once(char::is_whitespace)) {
        (name, ty) = (n, t.trim().into());
        width = match &ty[..] {
            "float" | "f32" => 1,
            "vec2" => 2,
            "vec3" => 3,
            "vec4" | "quat" => 4,
            // A struct with how many numbers it is, as source.rs writes it: `Fighter:7`.
            _ => match ty.split_once(':').and_then(|(own, n)| Some((own.to_string(), n.parse::<usize>().ok().filter(|n| (1..=4096).contains(n))?))) {
                Some((own, n)) if ident(&own) => {
                    ty = own;
                    n
                }
                _ => return Err(format!("a buffer holds float, vec2, vec3, vec4 or quat, or a struct of the module, not {ty}")),
            },
        };
    }
    if !ident(name) {
        return Err(format!("invalid {op} name {name}"));
    }
    let name = name.to_string();
    match op {
        "gather" => {
            let bad = "gather NAME = sum(B), running(B), least(B), most(B) or onto(VALUES, ROWS) over COUNT";
            let (how, rest) = rhs.split_once('(').ok_or(bad)?;
            let (args, rest) = rest.split_once(')').ok_or(bad)?;
            let from: Vec<String> = args.split(',').map(|s| s.trim().to_string()).collect();
            let count = rest.trim().strip_prefix("over").map(str::trim).unwrap_or_default();
            let right = match how.trim() { "sum" | "running" | "least" | "most" => from.len() == 1 && rest.trim().is_empty(), "onto" => from.len() == 2 && (stream(count) || count_literal(count).is_some()), _ => false };
            if !right || !from.iter().all(|f| stream(f)) { return Err(bad.into()) }
            Ok(Step::Gather { name, how: how.trim().into(), from, count: count.into() })
        }
        "state" if stream(rhs) => Ok(Step::State { name, next: rhs.into() }),
        "buffer" if stream(rhs) => Ok(Step::Begin { name, from: rhs.into() }),
        "buffer" => {
            let number = |v: &str| v.trim().parse::<f32>().ok().filter(|n| n.is_finite()).ok_or("expected finite buffer values");
            let mut values = Vec::new();
            if let Some(args) = rhs.strip_prefix("fill(").and_then(|a| a.strip_suffix(')')) {
                let (value, rows) = args.split_once(',').ok_or("expected fill(VALUE, ROWS)")?;
                let rows = count_literal(rows.trim()).filter(|n| n * width <= 1 << 24).ok_or("fill needs a number of rows")?;
                values.resize(rows * width, number(value)?);
            } else {
                let array = rhs.strip_prefix('[').and_then(|a| a.strip_suffix(']')).ok_or("expected [values], fill(VALUE, ROWS) or the name of a buffer")?;
                for v in array.split(',') {
                    values.push(number(v)?);
                }
            }
            if values.len() % width != 0 {
                return Err(format!("{} values are no whole rows of {ty}", values.len()));
            }
            Ok(Step::Buffer { name, ty, width, values })
        }
        "mesh" => {
            let (call, args) = rhs.strip_suffix(')').and_then(|s| s.split_once('(')).ok_or("expected mesh constructor")?;
            let args: Vec<_> = args.split(',').map(str::trim).collect();
            match (call.trim(), args.as_slice()) {
                ("input", [part]) => {
                    let part = part.strip_prefix('"').and_then(|p| p.strip_suffix('"')).ok_or("expected quoted mesh part")?;
                    if part.split('.').any(str::is_empty) || !part.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.'))
                    {
                        return Err("invalid mesh part".into());
                    }
                    Ok(Step::Input { name, part: part.into() })
                }
                ("mesh", [a, b]) if stream(a) && stream(b) => Ok(Step::Mesh { name, positions: (*a).into(), faces: (*b).into() }),
                ("join", [a, b]) if ident(a) && ident(b) => Ok(Step::Join { name, left: (*a).into(), right: (*b).into() }),
                ("spread", [a, b]) if ident(a) && stream(b) => Ok(Step::Spread { name, mesh: (*a).into(), places: (*b).into() }),
                ("solid", [f, a, b, c, d, e, g]) if ident(f) => {
                    let mut at = [0f32; 6];
                    for (to, v) in at.iter_mut().zip([a, b, c, d, e, g]) {
                        *to = v.parse().ok().filter(|v: &f32| v.is_finite()).ok_or_else(|| format!("solid needs its box in numbers, not {v}"))?;
                    }
                    let (low, high) = ([at[0], at[1], at[2]], [at[3], at[4], at[5]]);
                    if low.iter().zip(&high).any(|(a, b)| a >= b) {
                        return Err("solid(FUNC, X,Y,Z, X,Y,Z): the lower corner of its box, then the upper".into());
                    }
                    Ok(Step::Solid { name, function: (*f).into(), low, high })
                }
                _ => Err("expected input(\"part\"), mesh(positions, faces), join(a, b), solid(FUNC, LOW, HIGH) or spread(mesh, places)".into()),
            }
        }
        _ => Err("expected a state source buffer".into()),
    }
}

/// Preserve byte offsets, line numbers and all non-pipeline source for the other parsers.
pub fn split(source: &str) -> Result<(String, Vec<Step>)> {
    let mut faults = vec![];
    let (rest, steps) = split_all(source, &mut faults);
    faults.into_iter().next().map_or_else(|| Ok((rest, steps.into_iter().map(|s| s.1).collect())), Err)
}
/// The same with the line of every step, and every step that is wrong.
pub fn split_all(source: &str, faults: &mut Vec<String>) -> (String, Vec<(usize, Step)>) {
    if source.len() > 2 << 20 {
        faults.push("source exceeds 2 MiB".into());
        return Default::default();
    }
    let mut rest = String::with_capacity(source.len());
    let mut steps = Vec::new();
    let mut depth = 0i32;
    for (i, raw) in source.split_inclusive('\n').enumerate() {
        let code = raw.split_once("//").map_or(raw, |(s, _)| s).trim_start_matches('\u{feff}').trim();
        let (op, _) = code.split_once(char::is_whitespace).unwrap_or((code, ""));
        if depth == 0 && matches!(op, "mesh" | "buffer" | "dispatch" | "state" | "gather") {
            // Several on one line are what source.rs made of one.
            for one in code.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                let (op, s) = one.split_once(char::is_whitespace).unwrap_or((one, ""));
                match parse(op, s.trim()) {
                    Ok(_) if steps.len() >= 4096 => faults.push(format!("line {}: too many pipeline steps", i + 1)),
                    Ok(s) => steps.push((i + 1, s)),
                    Err(e) => faults.push(format!("line {}: {e}", i + 1)),
                }
            }
            rest.extend(raw.bytes().map(|b| if matches!(b, b'\n' | b'\r') { b as char } else { ' ' }));
        } else {
            for b in code.bytes() {
                depth += i32::from(b == b'{') - i32::from(b == b'}');
            }
            rest.push_str(raw);
        }
    }
    (rest, steps)
}

// Lengths count elements, not scalar lanes. Input meshes acquire their actual sizes at execution.
type Len = Option<usize>;

#[derive(Clone, Copy)]
struct Slot<'a> {
    ty: &'a str,
    width: usize,
    len: Len,
}

fn compatible(a: &str, b: &str) -> bool {
    a == b || matches!((a, b), ("float", "f32") | ("f32", "float") | ("quat", "vec4") | ("vec4", "quat"))
}

fn check_len(name: &str, actual: Len, expected: Len) -> Result<()> {
    if let (Some(a), Some(b)) = (actual, expected) {
        if a != b {
            return Err(format!("{name} has {a} elements, expected {b}"));
        }
    }
    Ok(())
}

#[derive(Default)]
struct Bindings<'a> {
    buffers: BTreeMap<String, Slot<'a>>,
    meshes: BTreeSet<&'a str>,
    initial: BTreeSet<&'a str>,
    states: BTreeSet<&'a str>,
}

impl<'a> Bindings<'a> {
    fn fresh(&self, name: &str) -> Result<()> {
        if self.buffers.contains_key(name) || self.meshes.contains(name) {
            return Err(format!("duplicate binding {name}"));
        }
        Ok(())
    }

    fn read(&self, name: &str) -> Result<Slot<'a>> {
        self.buffers.get(name).copied().ok_or_else(|| format!("no buffer {name} by now{}", near(name, self.buffers.keys().map(String::as_str))))
    }

    fn count(&self, count: &str) -> Result<Len> {
        if let Some(n) = count_literal(count) {
            return Ok(Some(n));
        }
        let slot = match count.split_once('.') {
            Some((m, "vertices")) => self.read(&format!("{m}.position"))?,
            Some((m, "triangles")) => self.read(&format!("{m}.faces"))?,
            _ => self.read(count)?,
        };
        Ok(slot.len)
    }

    fn mesh(&mut self, name: &'a str, vertices: Len, faces: Len) -> Result<()> {
        self.fresh(name)?;
        self.meshes.insert(name);
        for (part, len) in [("position", vertices), ("normal", vertices), ("faces", faces)] {
            self.buffers.insert(format!("{name}.{part}"), Slot { ty: "vec3", width: 3, len });
        }
        Ok(())
    }

    fn dispatch(&mut self, k: &'a Kernel, args: &[String], count: Len) -> Result<()> {
        if args.len() != k.buffers.len() {
            return Err(format!("{} expects {} buffers, got {}", k.name, k.buffers.len(), args.len()));
        }
        // Publish outputs only after validating all reads against the previous step.
        let mut outputs = Vec::new();
        let mut written = BTreeSet::new();
        for (arg, b) in args.iter().zip(&k.buffers) {
            if b.write {
                self.fresh(arg)?;
                if !ident(arg) || !written.insert(arg) {
                    return Err(format!("expected a new output buffer, got {arg}"));
                }
                if count.zip(b.len).is_some_and(|(n, len)| n > len) {
                    return Err(format!("{} exceeds the output size of {arg}", k.name));
                }
                let len = b.len.or(count);
                if b.width == 0 || len.is_some_and(|n| n > i32::MAX as usize / b.width) {
                    return Err(format!("invalid output size for {arg}"));
                }
                outputs.push((arg.clone(), Slot { ty: &b.ty, width: b.width, len }));
            } else {
                let bound = self.read(arg)?;
                if !compatible(bound.ty, &b.ty) || bound.width != b.width {
                    return Err(format!("{}.{} expects {}, got {} from {arg}", k.name, b.name, b.ty, bound.ty));
                }
                check_len(arg, bound.len, b.len)?;
            }
        }
        self.buffers.extend(outputs);
        Ok(())
    }

    fn bind(&mut self, step: &'a Step, kernels: &BTreeMap<&str, &'a Kernel>) -> Result<()> {
        match step {
            Step::Input { name, .. } => self.mesh(name, None, None),
            Step::Buffer { name, ty, width, values } => {
                self.fresh(name)?;
                self.buffers.insert(name.clone(), Slot { ty, width: *width, len: Some(values.len() / width) });
                self.initial.insert(name);
                Ok(())
            }
            Step::Begin { name, from } => {
                self.fresh(name)?;
                let of = self.read(from)?;
                self.buffers.insert(name.clone(), of);
                self.initial.insert(name);
                Ok(())
            }
            Step::Dispatch { kernel, args, count } => {
                let k = kernels.get(kernel.as_str()).ok_or_else(|| format!("no kernel {kernel}{}", near(kernel, kernels.keys().copied())))?;
                self.dispatch(k, args, self.count(count)?)
            }
            Step::Mesh { name, positions, faces } => {
                let (p, f) = (self.read(positions)?, self.read(faces)?);
                if p.ty != "vec3" || f.ty != "vec3" {
                    return Err(format!("mesh {name} requires vec3 positions and faces"));
                }
                self.mesh(name, p.len, f.len)
            }
            Step::Join { name, left, right } => {
                let sum = |field: &str| -> Result<Len> {
                    let a = self.read(&format!("{left}.{field}"))?.len;
                    let b = self.read(&format!("{right}.{field}"))?.len;
                    match (a, b) {
                        (Some(a), Some(b)) => a
                            .checked_add(b)
                            .filter(|&n| n <= i32::MAX as usize / 3)
                            .map(Some)
                            .ok_or_else(|| format!("mesh {name} too large")),
                        _ => Ok(None),
                    }
                };
                let (vertices, faces) = (sum("position")?, sum("faces")?);
                self.mesh(name, vertices, faces)
            }
            Step::Gather { name, how, from, count } => {
                self.fresh(name)?;
                let of = self.read(&from[0])?;
                let len = match &how[..] { "running" => of.len, "onto" => { let to = self.read(&from[1])?; if to.width != 1 { return Err(format!("{} has to say a row for each", from[1])) } check_len(&from[1], to.len, of.len)?; self.count(count)? } _ => Some(1) };
                self.buffers.insert(name.clone(), Slot { len, ..of });
                Ok(())
            }
            Step::Solid { name, .. } => self.mesh(name, None, None),
            Step::Spread { name, mesh, places } => {
                self.read(&format!("{mesh}.position"))?;
                if self.read(places)?.width != 8 {
                    return Err(format!("{places} holds no places: at vec3, turned vec3, size float, kind float"));
                }
                self.mesh(name, None, None)
            }
            Step::State { name, next } => {
                if !self.initial.contains(name.as_str()) || !self.states.insert(name) {
                    return Err(format!("the state {name} needs a line of its own that says how it begins: `buffer {name} = [0, 0]`, `= fill(0, ROWS)` or the name of a buffer made before it"));
                }
                let (a, b) = (self.read(name)?, self.read(next)?);
                if !compatible(a.ty, b.ty) || a.width != b.width {
                    return Err(format!("state {name} expects {}, got {} from {next}", a.ty, b.ty));
                }
                check_len(next, b.len, a.len)
            }
        }
    }
}

fn near<'a>(name: &str, all: impl Iterator<Item = &'a str>) -> String {
    super::flow::check::like(name, all).map_or(String::new(), |n| format!("; did you mean {n}?"))
}

/// Bind in declaration order. Unknown mesh lengths are checked by the dispatcher after the mesh loads.
pub fn validate(steps: &[Step], kernels: &[Kernel]) -> Result<()> {
    let kernels = kernels.iter().map(|k| (k.name.as_str(), k)).collect();
    let mut bindings = Bindings::default();
    for step in steps {
        bindings.bind(step, &kernels).map_err(|e| format!("{}: {e}", step.name()))?;
    }
    Ok(())
}
/// The same of steps with their lines, and all that is wrong. What a step that is wrong would have made is missing to those after it, and is not told again.
pub fn validate_all(steps: &[(usize, Step)], kernels: &[Kernel]) -> Vec<String> {
    let kernels = kernels.iter().map(|k| (k.name.as_str(), k)).collect();
    let (mut bindings, mut faults, mut lost) = (Bindings::default(), vec![], BTreeSet::new());
    for (line, step) in steps {
        let Err(e) = bindings.bind(step, &kernels) else { continue };
        if !e.split(|c: char| !(c.is_alphanumeric() || matches!(c, '_'))).any(|w| lost.contains(w)) {
            faults.push(format!("line {line}: {e}"));
        }
        match step {
            Step::Dispatch { args, .. } => lost.extend(args.iter().filter(|a| !bindings.buffers.contains_key(*a)).map(String::as_str)),
            step => _ = lost.insert(step.name()),
        }
    }
    faults
}

pub fn json(steps: &[Step]) -> String {
    let mut out = String::from("[");
    for (i, step) in steps.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match step {
            Step::Input { name, part } => write!(out, r#"{{"op":"input","name":"{name}","part":"{part}"}}"#),
            Step::Gather { name, how, from, count } => write!(out, r#"{{"op":"gather","name":"{name}","how":"{how}","from":["{}"],"count":"{count}"}}"#, from.join("\",\"")),
            Step::Begin { name, from } => write!(out, r#"{{"op":"begin","name":"{name}","from":"{from}"}}"#),
            Step::Solid { name, function, .. } => write!(out, r#"{{"op":"solid","name":"{name}","function":"{function}"}}"#),
            Step::Spread { name, mesh, places } => write!(out, r#"{{"op":"spread","name":"{name}","mesh":"{mesh}","places":"{places}"}}"#),
            Step::Buffer { name, ty, width, values } => {
                write!(out, r#"{{"op":"buffer","name":"{name}","values":["#).unwrap();
                for (i, v) in values.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write!(out, "{v}").unwrap();
                }
                // As it was before there were others: plain floats say nothing of their type.
                if *width == 1 { out.write_str("]}") } else { write!(out, r#"],"type":"{ty}","width":{width}}}"#) }
            }
            Step::Dispatch { kernel, args, count } => {
                write!(out, r#"{{"op":"dispatch","kernel":"{kernel}","args":["{}"],"count":"{count}"}}"#, args.join("\",\""))
            }
            Step::Mesh { name, positions, faces } => {
                write!(out, r#"{{"op":"mesh","name":"{name}","positions":"{positions}","faces":"{faces}"}}"#)
            }
            Step::Join { name, left, right } => write!(out, r#"{{"op":"join","name":"{name}","left":"{left}","right":"{right}"}}"#),
            Step::State { name, next } => write!(out, r#"{{"op":"state","name":"{name}","next":"{next}"}}"#),
        }
        .unwrap();
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::super::kernel::Module;
    use super::*;

    const SOURCE: &str = r#"module ridge
mesh body = input("hide")
buffer shifts = [1, 2, 3]
kernel curl(i uint, p Buffer<vec3>, d [3]float, out Buffer<vec3>) {
    out[i] = p[i] + vec3(d[0], d[1], d[2])
}
dispatch curl(body.position, shifts, warped) over body.vertices
mesh result = mesh(warped, body.faces)
mesh both = join(body, result)
kernel tick(i uint, prev Buffer<float>, next Buffer<float>) { next[i] = prev[i]+1 }
dispatch tick(shifts, advanced) over shifts
state shifts = advanced
"#;

    #[test]
    fn mixed_module_preserves_offsets_and_exports_in_order() {
        let (rest, steps) = split(SOURCE).unwrap();
        assert_eq!(rest.len(), SOURCE.len());
        assert_eq!(rest.find("kernel tick"), SOURCE.find("kernel tick"));
        let module = Module::parse(&rest).unwrap();
        validate(&steps, &module.kernels).unwrap();
        assert_eq!(
            json(&steps),
            concat!(
                r#"[{"op":"input","name":"body","part":"hide"},"#,
                r#"{"op":"buffer","name":"shifts","values":[1,2,3]},"#,
                r#"{"op":"dispatch","kernel":"curl","args":["body.position","shifts","warped"],"count":"body.vertices"},"#,
                r#"{"op":"mesh","name":"result","positions":"warped","faces":"body.faces"},"#,
                r#"{"op":"join","name":"both","left":"body","right":"result"},"#,
                r#"{"op":"dispatch","kernel":"tick","args":["shifts","advanced"],"count":"shifts"},"#,
                r#"{"op":"state","name":"shifts","next":"advanced"}]"#
            )
        );
        for count in ["both.triangles", "body.normal", "warped", "42"] {
            let text = format!("{SOURCE}dispatch curl(both.normal, shifts, extra) over {count}");
            validate(&split(&text).unwrap().1, &module.kernels).unwrap();
        }
    }

    #[test]
    fn reject_missing_aliasing_or_incompatible_buffers() {
        let module = Module::parse(&split(SOURCE).unwrap().0).unwrap();
        for (before, after) in [
            ("curl(body.position", "curl(warped"),
            ("curl(body.position", "curl(shifts"),
            ("curl(body.position", "absent(body.position"),
            ("body.vertices", "other.triangles"),
            ("body.vertices", "warped"),
            ("[1, 2, 3]", "[1, 2]"),
            ("shifts, warped", "shifts"),
            ("shifts, advanced", "shifts, shifts"),
            ("mesh(warped", "mesh(shifts"),
            ("join(body, result)", "join(body, both)"),
            ("state shifts", "state missing"),
            ("over shifts", "over 2"),
            ("= advanced", "= body.normal"),
            ("= advanced", "= advanced\nstate shifts = advanced"),
        ] {
            let (_, steps) = split(&SOURCE.replace(before, after)).unwrap();
            assert!(validate(&steps, &module.kernels).is_err(), "{after}");
        }
    }

    #[test]
    fn only_top_level_declarations_and_finite_values() {
        let nested = "// mesh bad = input(1)\r\nfunc f() float {\r\n  buffer := 1\r\n  return buffer\r\n}\r\n";
        assert_eq!(split(nested).unwrap().0, nested);
        let (_, steps) = split("buffer x = [1e-2, -3.5]; // initial").unwrap();
        assert_eq!(json(&steps), r#"[{"op":"buffer","name":"x","values":[0.01,-3.5]}]"#);
        for s in [
            "buffer a = []",
            "buffer a = [1e90]",
            "buffer a = [NaN]",
            "buffer a = [1,]",
            "mesh x = input(\"../hide\")",
            "dispatch f(x) over 0",
            "dispatch f(x) over 2.5",
            "dispatch f(a..b) over 2",
        ] {
            assert!(split(s).is_err(), "{s}");
        }
    }
}
