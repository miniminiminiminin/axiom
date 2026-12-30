//! Bind the functions of one module to typed solver inputs in update order. A prev edge reads the last completed tick.
use std::collections::{BTreeMap, BTreeSet, VecDeque};

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Name(String),
    Function(String),
    Text(String),
    Number(f64),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub name: String,
    pub op: String,
    pub args: BTreeMap<String, Value>,
    pub deps: Vec<String>,
    pub prev: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub module: String,
    pub nodes: Vec<Node>,
    // Aligned with the execution order, separate from Node equality used for invalidation.
    node_lines: Vec<usize>,
    /// Declarations are replaced with spaces to preserve line and byte positions for diagnostics.
    pub source: String,
}

// Inputs named after operators are handles to those operators' outputs. A leading ? marks an optional port.
fn signature(op: &str) -> Result<&'static [(&'static str, &'static str)]> {
    Ok(match op {
        "beast" => &[("file", "asset")],
        "geometry" => &[("body", "beast"), ("fn", "func")],
        "skeleton" => &[("body", "shape")],
        "motion" => &[("rig", "skeleton"), ("fn", "func"), ("?bend", "angles"), ("?base", "motion")],
        "solver" => &[("pose", "motion"), ("kg", "positive"), ("hz", "positive"), ("?grid", "positive"), ("?prev", "solver")],
        "skin" => &[("body", "shape"), ("pose", "motion"), ("muscle", "solver")],
        "membrane" => &[("skin", "skin"), ("pose", "motion")],
        "material" => &[("file", "asset"), ("fn", "func"), ("pitch", "positive")],
        "socket" => &[("pose", "motion"), ("fn", "func")],
        "fire" => &[("origin", "socket"), ("fn", "func"), ("?density", "func"), ("start", "seconds"), ("duration", "positive")],
        "smoke" | "light" => &[("fire", "fire")],
        "sparks" => &[("fire", "fire"), ("file", "asset")],
        "stage" => &[
            ("file", "asset"),
            ("skin", "skin"),
            ("body", "material"),
            ("?face", "material"),
            ("?wing", "membrane"),
            ("?fire", "fire"),
            ("?smoke", "smoke"),
            ("?sparks", "sparks"),
            ("?light", "light"),
        ],
        _ => return Err(format!("unknown operator {op}")),
    })
}

pub fn ident(name: &str) -> bool {
    name.as_bytes().first().is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_')
        && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

fn angles(s: &str) -> bool {
    let mut names = BTreeSet::new();
    s.split(';').all(|item| {
        item.split_once('=').is_some_and(|(key, value)| {
            let joint = key.trim();
            joint.split('.').all(ident)
                && names.insert(joint)
                && value.trim().parse::<f64>().is_ok_and(|n| (-360.0..=360.0).contains(&n))
        })
    })
}

fn binding(s: &str) -> Result<Node> {
    let (name, call) = s.split_once('=').ok_or("expected node NAME = OP(...)")?;
    let (op, params) = call.trim().strip_suffix(')').and_then(|b| b.split_once('(')).ok_or("expected OP(...)")?;
    let (name, op) = (name.trim(), op.trim());
    if !ident(name) || !ident(op) {
        return Err("invalid node or operator name".into());
    }
    let ports = signature(op)?;
    let mut args = BTreeMap::new();
    for pair in params.split(',') {
        let (port, value) = pair.split_once('=').ok_or("expected PORT=VALUE")?;
        let (port, value) = (port.trim(), value.trim());
        let Some(&(_, ty)) = ports.iter().find(|(p, _)| p.trim_start_matches('?') == port) else {
            return Err(format!("{op} has no input {port}"));
        };
        let bad = || format!("{name}.{port} expects {ty}, got {value}");
        let arg = match ty {
            "asset" | "angles" => {
                let s = value.strip_prefix('"').and_then(|s| s.strip_suffix('"')).ok_or_else(bad)?;
                let valid = if ty == "angles" {
                    angles(s)
                } else {
                    !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-'))
                };
                if !valid || s.chars().any(char::is_control) {
                    return Err(bad());
                }
                Value::Text(s.to_string())
            }
            "seconds" | "positive" => {
                let number = value.parse::<f64>().map_err(|_| bad())?;
                // Both the solver and shader take f32. Reject values which would overflow or collapse to zero on transfer.
                let scalar = number as f32;
                if !scalar.is_finite() || number < 0. || (ty == "positive" && scalar == 0.) {
                    return Err(bad());
                }
                Value::Number(number)
            }
            "func" if ident(value) => Value::Function(value.into()),
            _ if ident(value) => Value::Name(value.into()),
            _ => return Err(bad()),
        };
        if args.insert(port.into(), arg).is_some() {
            return Err(format!("duplicate input {name}.{port}"));
        }
    }
    for &(port, _) in ports {
        if !port.starts_with('?') && !args.contains_key(port) {
            return Err(format!("missing input {name}.{port}"));
        }
    }
    Ok(Node { name: name.into(), op: op.into(), args, deps: vec![], prev: vec![] })
}

impl Plan {
    pub fn parse(text: &str) -> Result<Self> {
        if text.len() > 2 << 20 {
            return Err("source exceeds 2 MiB".into());
        }
        let text = text.trim_start_matches('\u{feff}');
        let mut plan = Self { source: String::with_capacity(text.len()), ..Self::default() };
        let mut inputs = Vec::new();
        let mut ids = BTreeMap::new();
        let mut depth = 0i32;
        for (line, raw) in text.split_inclusive('\n').enumerate() {
            let code = raw.split_once("//").map_or(raw, |(c, _)| c).trim();
            let (keyword, rest) = code.split_once(char::is_whitespace).unwrap_or((code, ""));
            if depth != 0 || !matches!(keyword, "node" | "module") {
                for c in code.bytes() {
                    depth += i32::from(c == b'{') - i32::from(c == b'}');
                }
                plan.source.push_str(raw);
                continue;
            }
            let line = line + 1;
            let rest = rest.trim().trim_end_matches(';').trim_end();
            if keyword == "module" {
                if !ident(rest) || !plan.module.is_empty() {
                    return Err(format!("line {line}: expected one module name"));
                }
                plan.module = rest.into();
            } else {
                if inputs.len() >= 4096 {
                    return Err(format!("line {line}: too many nodes"));
                }
                let node = binding(rest).map_err(|e| format!("line {line}: {e}"))?;
                if ids.insert(node.name.clone(), inputs.len()).is_some() {
                    return Err(format!("line {line}: duplicate node {}", node.name));
                }
                inputs.push((line, node));
            }
            plan.source.extend(raw.bytes().map(|c| if c == b'\n' { '\n' } else { ' ' }));
        }
        if inputs.is_empty() {
            return Ok(plan);
        }
        let functions: BTreeSet<_> = super::parser::split(&plan.source)?.into_iter().map(|(n, _, _)| n).collect();
        let mut edges = vec![Vec::new(); inputs.len()];
        let mut degree = vec![0; inputs.len()];
        let mut ready = VecDeque::new();
        for (i, (line, node)) in inputs.iter().enumerate() {
            for &(port, ty) in signature(&node.op)? {
                let port = port.trim_start_matches('?');
                let value = match node.args.get(port) {
                    Some(Value::Name(name)) => name,
                    Some(Value::Function(name)) => {
                        if !functions.contains(name.as_str()) {
                            return Err(format!("line {line}: {}.{port} names unknown function {name}", node.name));
                        }
                        continue;
                    }
                    _ => continue,
                };
                let j = *ids.get(value).ok_or_else(|| format!("line {line}: unknown node {value}"))?;
                let found = &inputs[j].1.op;
                if found != ty && !(ty == "shape" && matches!(found.as_str(), "beast" | "geometry")) {
                    return Err(format!("line {line}: {}.{port} expects {ty}, got {found}", node.name));
                }
                if port != "prev" {
                    edges[j].push(i);
                    degree[i] += 1;
                }
            }
            if degree[i] == 0 {
                ready.push_back(i)
            }
        }
        let mut nodes: Vec<_> = inputs.into_iter().map(Some).collect();
        while let Some(i) = ready.pop_front() {
            let (line, mut node) = nodes[i].take().unwrap();
            for (key, value) in &node.args {
                if let Value::Name(name) = value {
                    match key.as_str() {
                        "prev" => node.prev.push(name.clone()),
                        _ => node.deps.push(name.clone()),
                    }
                }
            }
            plan.node_lines.push(line);
            plan.nodes.push(node);
            for &j in &edges[i] {
                degree[j] -= 1;
                if degree[j] == 0 {
                    ready.push_back(j)
                }
            }
        }
        if let Some((_, n)) = nodes.into_iter().flatten().next() {
            return Err(format!("same-tick dependency cycle blocks {}", n.name));
        }
        Ok(plan)
    }

    /// Verify solver call sites against the typed functions of a candidate revision before accepting it.
    pub fn validate(&self, compiler: &super::Compiler) -> Result<()> {
        use super::{Ty, FLOAT, TIME};
        const VEC3: Ty = Ty { n: 3, ..FLOAT };
        const VEC4: Ty = Ty { n: 4, ..FLOAT };
        for node in &self.nodes {
            for (port, value) in &node.args {
                let Value::Function(name) = value else { continue };
                let syntax = &compiler.cache.get(name).ok_or_else(|| format!("unknown function {name}"))?.syntax;
                let params = &syntax.params;
                let (signature, expected, output): (&str, &[Ty], Ty) = match (node.op.as_str(), port.as_str()) {
                    ("geometry", "fn") => ("(vec3, float) vec3", &[VEC3, FLOAT], VEC3),
                    ("material", "fn") => ("(vec3, float, float) float", &[VEC3, FLOAT, FLOAT], FLOAT),
                    ("fire", "density") => ("(vec3, float, float) float", &[VEC3, TIME, FLOAT], FLOAT),
                    ("motion" | "fire", "fn") => ("(float) vec4", &[TIME], VEC4),
                    ("socket", "fn") => ("(float) vec3", &[TIME], VEC3),
                    _ => return Err(format!("no function signature for {}.{port}", node.op)),
                };
                // A time input can be declared in seconds, or as a scalar for sources written before units.
                let valid = params.len() == expected.len()
                    && syntax.result == output
                    && params.iter().zip(expected).all(|((_, t), want)| t == want || (*want == TIME && *t == FLOAT));
                if !valid {
                    return Err(format!("{}.{port} needs {name}{signature}", node.name));
                }
            }
        }
        Ok(())
    }

    /// Invalidate only bindings that changed, callers that were recompiled and their consumers.
    /// A delayed edge participates here because stale state must not be kept after changing its producer.
    pub fn affected(&self, old: Option<&Plan>, changed: &[String]) -> Vec<String> {
        let Some(old) = old.filter(|o| o.module == self.module) else { return self.nodes.iter().map(|n| n.name.clone()).collect() };
        let previous: BTreeMap<_, _> = old.nodes.iter().map(|n| (&n.name, n)).collect();
        let edited: BTreeSet<_> = changed.iter().collect();
        let mut users: BTreeMap<_, Vec<usize>> = BTreeMap::new();
        let mut dirty = vec![false; self.nodes.len()];
        let mut queue = VecDeque::new();
        for (i, node) in self.nodes.iter().enumerate() {
            for dep in node.deps.iter().chain(&node.prev) {
                users.entry(dep).or_default().push(i)
            }
            if previous.get(&node.name) != Some(&node)
                || node.args.values().any(|v| matches!(v, Value::Function(f) if edited.contains(f)))
            {
                dirty[i] = true;
                queue.push_back(i);
            }
        }
        while let Some(i) = queue.pop_front() {
            if let Some(next) = users.get(&self.nodes[i].name) {
                for &j in next {
                    if !dirty[j] {
                        dirty[j] = true;
                        queue.push_back(j)
                    }
                }
            }
        }
        self.nodes.iter().zip(dirty).filter(|(_, d)| *d).map(|(n, _)| n.name.clone()).collect()
    }

    /// AXOPS-V1 links from the checked bindings, including function ports and previous-tick reads.
    pub fn ops(&self) -> String {
        use std::fmt::Write;
        let mut out = String::from(r#"{"symbols":["#);
        let mut calls = String::new();
        for (i, (node, line)) in self.nodes.iter().zip(&self.node_lines).enumerate() {
            let name = &node.name;
            if i > 0 {
                out.push(',');
            }
            write!(out, r#"{{"id":"node:{name}","name":"{name}","kind":"node","line":{line}}}"#).unwrap();
            for value in node.args.values() {
                let (kind, target) = match value {
                    Value::Name(target) => ("node", target),
                    Value::Function(target) => ("function", target),
                    Value::Text(_) | Value::Number(_) => continue,
                };
                if !calls.is_empty() {
                    calls.push(',');
                }
                write!(calls, r#"{{"caller":"node:{name}","callee":"{kind}:{target}","line":{line}}}"#).unwrap();
            }
        }
        write!(out, r#"],"calls":[{calls}]}}"#).unwrap();
        out
    }

    pub fn json(&self) -> String {
        // Only identifiers, normalized numbers, asset stems and validated joint lists may reach here.
        let mut result = format!(r#"{{"module":"{}","nodes":["#, self.module);
        for (i, node) in self.nodes.iter().enumerate() {
            if i > 0 {
                result.push(',')
            }
            result.push_str(&format!(r#"{{"name":"{}","op":"{}","args":{{"#, node.name, node.op));
            for (j, (port, value)) in node.args.iter().enumerate() {
                if j > 0 {
                    result.push(',')
                }
                result.push_str(&format!("\"{port}\":"));
                match value {
                    Value::Name(s) | Value::Function(s) | Value::Text(s) => result.push_str(&format!("\"{s}\"")),
                    Value::Number(n) => result.push_str(&n.to_string()),
                }
            }
            result.push_str(&format!(r#"}},"deps":{:?},"prev":{:?}}}"#, node.deps, node.prev));
        }
        result.push_str("]}");
        result
    }
}

#[cfg(test)]
mod tests {
    use super::super::Compiler;
    use super::*;

    const BODY: &str = r#"module cliff
node shell = skin(body=body, pose=move, muscle=pull)
node pull = solver(pose=move, kg=750, grid=9, hz=120, prev=pull)
node move = motion(rig=rig, fn=poseAt, bend="left.wrist=-25;left.elbow=30")
node rig = skeleton(body=body)
node body = beast(file="dragon")
func poseAt(t float) vec4 { return vec4(t, t, t, t) }
"#;

    #[test]
    fn solver_plan_preserves_locations_and_distinguishes_previous_tick() {
        let p = Plan::parse(BODY).unwrap();
        assert_eq!(p.source.len(), BODY.len());
        assert_eq!(p.source.find("func"), BODY.find("func"));
        assert_eq!(p.module, "cliff");
        let names = p.nodes.iter().map(|n| &*n.name).collect::<Vec<_>>();
        assert_eq!(names, ["body", "rig", "move", "pull", "shell"]);
        assert_eq!(p.nodes[3].prev, ["pull"]);
        assert_eq!(p.nodes[3].deps, ["move"]);
        assert!(p.json().contains(r#""grid":9"#));
        let mut c = Compiler::default();
        c.update(&p.source, "poseAt").unwrap();
        p.validate(&c).unwrap();
        let old = p.clone();
        let p = Plan::parse(&BODY.replace("kg=750", "kg=780")).unwrap();
        assert_eq!(p.affected(Some(&old), &[]), ["pull", "shell"]);
        assert_eq!(p.affected(Some(&old), c.changed()), ["move", "pull", "shell"]);
        assert!(p.affected(Some(&p), &[]).is_empty());
    }

    #[test]
    fn ops_links_original_lines_without_invalidating_moved_nodes() {
        let old = Plan::parse(BODY).unwrap();
        let moved = Plan::parse(&format!("\u{feff}// heading\r\n\r\n{BODY}")).unwrap();
        assert!(moved.affected(Some(&old), &[]).is_empty());
        let ops = moved.ops();
        assert!(ops.contains(r#"{"id":"node:body","name":"body","kind":"node","line":8}"#));
        assert!(ops.contains(r#"{"caller":"node:move","callee":"function:poseAt","line":6}"#));
        assert!(ops.contains(r#"{"caller":"node:move","callee":"node:rig","line":6}"#));
        assert!(ops.contains(r#"{"caller":"node:pull","callee":"node:pull","line":5}"#));
        assert!(!ops.contains("dragon"));
        assert_eq!(Plan::parse("").unwrap().ops(), r#"{"symbols":[],"calls":[]}"#);
    }

    #[test]
    fn malformed_ports_and_instant_feedback_fail_before_solver_calls() {
        for (before, after) in [
            ("kg=750", "kg=0"),
            ("grid=9", "grid=1e-90"),
            ("hz=120", "hz=inf"),
            ("kg=750", "kg=1e200"),
            ("grid=9", "grid=NaN"),
            ("grid=9", "grid=-1"),
            ("grid=9", "kg=3"),
            ("grid=9", "fog=4"),
            ("prev=pull", "prev=move"),
            ("pose=move", "pose=rig"),
            ("rig=rig", "rig=missing"),
            ("fn=poseAt", "fn=absent"),
            ("fn=poseAt", "fn=poseAt,base=move"),
            ("left.wrist=-25", "left.wrist=-361"),
            ("left.wrist=-25", "left.wrist=NaN"),
            ("left.wrist=-25", "left.elbow=50"),
            ("left.wrist=-25", "left..wrist=2"),
            ("left.wrist=-25", "left.wrist=1|extra"),
            ("dragon", "../other"),
            ("dragon", "foo\\bar"),
            ("dragon", "bad\"asset"),
            ("node body", "node rig"),
            ("body=body", "missing=body"),
        ] {
            assert!(Plan::parse(&BODY.replace(before, after)).is_err(), "{after}");
        }
    }

    #[test]
    fn check_expression_types_at_the_solver_boundary() {
        let p = Plan::parse(&BODY.replace("vec4 { return vec4(t, t, t, t) }", "float { return t }")).unwrap();
        let mut c = Compiler::default();
        c.update(&p.source, "poseAt").unwrap();
        assert!(p.validate(&c).unwrap_err().contains("vec4"));
    }

    #[test]
    fn deformation_precedes_skeleton_and_skin() {
        let text = BODY.replace("body=body", "body=shape")
            + r#"node shape = geometry(body=body, fn=crest)
func crest(p vec3, mask float) vec3 { return p + vec3(mask, mask, mask) }
"#;
        let p = Plan::parse(&text).unwrap();
        let mut c = Compiler::default();
        c.update(&p.source, "crest").unwrap();
        p.validate(&c).unwrap();
        assert_eq!(p.nodes[1].deps, ["body"]);
        assert_eq!(p.affected(Some(&p), &["crest".into()]), ["shape", "rig", "move", "pull", "shell"]);
        assert!(Plan::parse(&text.replace("geometry(body=body", "geometry(body=move")).is_err());
        let wrong = Plan::parse(&text.replace("fn=crest", "fn=poseAt")).unwrap();
        assert!(wrong.validate(&c).unwrap_err().contains("shape.fn"));
    }

    #[test]
    fn density_function_is_checked_and_invalidated_through_its_callees() {
        let text = format!(
            "{BODY}{}",
            r#"node mouth = socket(pose=move, fn=mouthAt)
node jet = fire(origin=mouth, fn=poseAt, density=combust, start=2.35, duration=2)
node haze = smoke(fire=jet)
node glow = light(fire=jet)
func mouthAt(t float) vec3 { return vec3(t, t, t) }
func profile(x float) float { return x*x }
func combust(p vec3, t float, d float) float { return profile(p.x) + t + d }
"#
        );
        let p = Plan::parse(&text).unwrap();
        let mut c = Compiler::default();
        c.update(&p.source, "poseAt").unwrap();
        p.validate(&c).unwrap();
        assert_eq!(p.nodes.iter().find(|n| n.name == "jet").unwrap().deps, ["mouth"]);
        assert!(p.json().contains(r#""density":"combust""#));
        assert!(p.ops().contains(r#"{"caller":"node:jet","callee":"function:combust","line":9}"#));
        assert!(Plan::parse(&text.replace("density=combust", "density=unknown")).is_err());
        let wrong = Plan::parse(&text.replace("density=combust", "density=poseAt")).unwrap();
        assert!(wrong.validate(&c).unwrap_err().contains("jet.density"));
        let edited = Plan::parse(&text.replace("x*x", "x+x")).unwrap();
        c.update(&edited.source, "poseAt").unwrap();
        edited.validate(&c).unwrap();
        assert_eq!(edited.affected(Some(&p), c.changed()), ["jet", "haze", "glow"]);
    }

    #[test]
    fn changing_one_emitter_invalidates_only_its_consumers() {
        let text = format!(
            "{BODY}{}",
            r#"node mouth = socket(pose=move, fn=mouthAt)
node jet = fire(origin=mouth, fn=flow, start=2.35, duration=2)
node haze = smoke(fire=jet)
node glow = light(fire=jet)
node embers = sparks(fire=jet, file="sparks")
node hide = material(file="coat", fn=scales, pitch=52)
node shot = stage(file="cliff", skin=shell, body=hide, light=glow, sparks=embers, smoke=haze)
func mouthAt(t float) vec3 { return vec3(t, t, t) }
func flow(t float) vec4 { return poseAt(t) }
func scales(p vec3, pitch float, bend float) float { return p.x / pitch + bend }
"#
        );
        let p = Plan::parse(&text).unwrap();
        let mut c = Compiler::default();
        c.update(&p.source, "scales").unwrap();
        p.validate(&c).unwrap();
        let newer = Plan::parse(&text.replace("duration=2", "duration=1.5")).unwrap();
        assert_eq!(newer.affected(Some(&p), &[]), ["jet", "haze", "glow", "embers", "shot"]);
        assert_eq!(p.affected(Some(&p), &["scales".into()]), ["hide", "shot"]);
    }
}
