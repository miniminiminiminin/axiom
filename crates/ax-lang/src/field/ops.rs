//! Report resolved calls and the exact scalar operations emitted by the ordinary field compiler.
use super::{graph, kernel, pipeline, Compiler, Op, Res};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};

/// Rust-side portion of AXOPS-V1. Node bindings and implementation evidence are added by the host.
pub fn analyze(source: &str) -> Res<String> {
    let (source, steps) = pipeline::split(source)?;
    let module = kernel::Module::parse(&source)?;
    pipeline::validate(&steps, &module.kernels)?;
    let plan = graph::Plan::parse(&module.source)?;
    // Generated kernel functions follow all original lines. They do not have an original token location.
    let mut trace = Trace { source_lines: source.bytes().filter(|&b| b == b'\n').count() + 1, ..Default::default() };
    let mut compiler = Compiler::default();
    compiler.process(&plan.source, None, Some(&mut trace))?;
    plan.validate(&compiler)?;
    trace.json()
}

#[derive(Default)]
pub(super) struct Trace {
    source_lines: usize,
    symbols: BTreeMap<String, Option<usize>>,
    calls: BTreeSet<(String, String, Option<usize>)>,
    caller: String,
    base: Option<usize>,
}
impl Trace {
    pub(super) fn declare(&mut self, name: &str, line: usize) {
        self.symbols.insert(format!("function:{name}"), (line <= self.source_lines).then_some(line));
    }
    pub(super) fn enter(&mut self, name: &str) {
        self.caller = format!("function:{name}");
        self.base = self.symbols[&self.caller];
    }
    fn line(&self, relative: usize) -> Option<usize> {
        self.base.map(|n| n + relative - 1)
    }
    pub(super) fn user(&mut self, line: usize, name: &str) {
        self.calls.insert((self.caller.clone(), format!("function:{name}"), self.line(line)));
    }
    pub(super) fn builtin(&mut self, line: usize, name: &str, ops: &[Op]) {
        let id = format!("builtin:{name}");
        self.symbols.insert(id.clone(), None);
        self.calls.insert((self.caller.clone(), id.clone(), self.line(line)));
        // A builtin expansion belongs to the implementation. Do not invent .ax locations for it.
        self.operations(&id, None, ops);
    }
    pub(super) fn direct(&mut self, line: usize, ops: &[Op]) {
        self.operations(&self.caller.clone(), self.line(line), ops);
    }
    fn operations(&mut self, caller: &str, line: Option<usize>, ops: &[Op]) {
        for op in ops {
            let id = match op {
                Op::Input(_) | Op::Const(_) | Op::Dial(..) => continue,
                Op::Binary(kind, ..) => format!("operator:Binary::{kind:?}"),
                Op::Unary(kind, ..) => format!("operator:Unary::{kind:?}"),
                Op::Select(..) => "operator:Op::Select".to_owned(),
                Op::Dice(..) => "operator:Op::Dice".to_owned(),
                Op::Noise(..) => "operator:Op::Noise".to_owned(),
                Op::Cells(..) => "operator:Op::Cells".to_owned(),
            };
            self.symbols.insert(id.clone(), None);
            self.calls.insert((caller.into(), id, line));
        }
    }
    fn json(self) -> Res<String> {
        let number = |n: Option<usize>| n.map_or_else(|| "null".into(), |n| n.to_string());
        let mut out = String::from(r#"{"symbols":["#);
        // All names have passed the field identifier grammar or come from Rust enum variants.
        for (i, (id, line)) in self.symbols.into_iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let (kind, name) = id.split_once(':').ok_or("invalid symbol id")?;
            write!(out, r#"{{"id":"{id}","name":"{name}","kind":"{kind}","line":{}}}"#, number(line)).unwrap();
        }
        out.push_str(r#"],"calls":["#);
        for (i, (caller, callee, line)) in self.calls.into_iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            write!(out, r#"{{"caller":"{caller}","callee":"{callee}","line":{}}}"#, number(line)).unwrap();
            if out.len() > 64 << 20 {
                return Err("operation report exceeds 64 MiB".into());
            }
        }
        out.push_str("]}");
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_belong_to_their_token_and_inlined_ops_belong_to_the_callee() {
        let report = analyze(
            "module test
            // smoothstep(1, 2, 3)
            func shield(x float) float {
                return smoothstep(
                    0, 1, x)
            }
            func sample(y float) float {
                return (shield(y)
                      + y / 2)
            }",
        )
        .unwrap();
        assert!(report.contains(r#""id":"function:shield","name":"shield","kind":"function","line":3"#));
        assert!(report.contains(r#""caller":"function:shield","callee":"builtin:smoothstep","line":4"#));
        assert!(report.contains(r#""caller":"function:sample","callee":"function:shield","line":8"#));
        assert!(report.contains(r#""caller":"function:sample","callee":"operator:Binary::Add","line":9"#));
        assert!(report.contains(r#""caller":"function:sample","callee":"operator:Binary::Div","line":9"#));
        for op in ["Sub", "Div", "Max", "Min", "Mul"] {
            assert!(report.contains(&format!(r#""caller":"builtin:smoothstep","callee":"operator:Binary::{op}","line":null"#)));
        }
        assert!(!report.contains(r#""caller":"function:sample","callee":"operator:Binary::Mul""#));
        assert!(!report.contains(r#""caller":"function:shield","callee":"operator:Binary::Sub""#));
    }
    #[test]
    fn vector_and_scalar_expansions_are_not_interchangeable() {
        let f = "func magnitude(x float) float {return length(x)}";
        assert!(!analyze(f).unwrap().contains("Binary::Add"));
        assert!(analyze(&f.replace("x float", "x vec2")).unwrap().contains("Binary::Add"));
        assert!(analyze(&f.replace("length", "missing")).is_err());
    }
    #[test]
    fn generated_lines_are_not_claimed_as_original_source() {
        let report = analyze("kernel scale(i uint, src Buffer<float>, dst Buffer<float>) { dst[i] = sin(src[i]) }").unwrap();
        assert!(report.contains(r#""callee":"builtin:sin","line":null"#));
    }
}
