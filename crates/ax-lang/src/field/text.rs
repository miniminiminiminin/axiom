//! A function and all it calls as HLSL that a person might have written: loops stay loops, branches stay branches and a vector is one number wide. The scalar listing of shader.rs
//! says the same, but a pattern that looks round 27 cells in five sizes is tens of thousands of lines there, and compilers take seconds over them.
use super::{edge::{number, words, Tongue::Hlsl, Word}, lower::DIALS, parser::{Function, Stmt, Term}, Compiler, Ty, BOOL, FLOAT};
use std::{collections::{HashMap, HashSet}, fmt::Write};

const HELP: &str = "\
float2 ax_pow(float2 a, float2 b) { return float2(ax_pow(a.x, b.x), ax_pow(a.y, b.y)); }
float3 ax_pow(float3 a, float3 b) { return float3(ax_pow(a.xy, b.xy), ax_pow(a.z, b.z)); }
float4 ax_pow(float4 a, float4 b) { return float4(ax_pow(a.xy, b.xy), ax_pow(a.zw, b.zw)); }
float2 ax_atan2(float2 a, float2 b) { return float2(ax_atan2(a.x, b.x), ax_atan2(a.y, b.y)); }
float3 ax_atan2(float3 a, float3 b) { return float3(ax_atan2(a.xy, b.xy), ax_atan2(a.z, b.z)); }
float4 ax_atan2(float4 a, float4 b) { return float4(ax_atan2(a.xy, b.xy), ax_atan2(a.zw, b.zw)); }
float2 ax_over(float2 a, float2 b) { return float2(ax_over(a.x, b.x), ax_over(a.y, b.y)); }
float3 ax_over(float3 a, float3 b) { return float3(ax_over(a.xy, b.xy), ax_over(a.z, b.z)); }
float4 ax_over(float4 a, float4 b) { return float4(ax_over(a.xy, b.xy), ax_over(a.zw, b.zw)); }
template<typename T> T ax_same(T x) { precise T v = x; return v; }
template<typename T> T ax_fract(T x) { return x - floor(x); }
template<typename T> T ax_mod(T a, T b) { return a - floor(ax_over(a, b)) * b; }
template<typename T> T ax_asin(T x) { return ax_atan2(x, sqrt(max(1.0 - x * x, 0.0))); }
template<typename T> T ax_acos(T x) { return ax_atan2(sqrt(max(1.0 - x * x, 0.0)), x); }
template<typename T> T ax_clamp(T x, T lo, T hi) { return min(max(x, lo), hi); }
template<typename T> T ax_smooth(T lo, T hi, T x) { T t = saturate((x - lo) / (hi - lo)); return t * t * (3.0 - 2.0 * t); }
";

struct Writer<'a> { c: &'a Compiler, live: bool, env: HashMap<&'a str, Ty>, counted: Vec<bool> }
fn ty(t: Ty) -> Option<&'static str> { if t.matrix { None } else if t.pred { Some("bool") } else { ["", "float", "float2", "float3", "float4"].get(t.n).copied().filter(|s| !s.is_empty()) } }
fn plain(n: usize) -> Ty { Ty { n, ..FLOAT } }

impl Compiler {
    /// `ax_field`, taking what `entry` takes. `live`: dials are read from `float4 ax_dials[]`. Nothing where a matrix is used: rows and columns are another matter.
    pub fn hlsl(&self, entry: &str, live: bool) -> Option<String> {
        let (mut order, mut seen) = (vec![], HashSet::new());
        self.gather(entry, &mut seen, &mut order);
        let mut counted = self.counted(&order);
        let mut out = words(Hlsl, |w| !matches!(w, Word::Noise | Word::Cells)) + "#ifndef AX_HELP\n#define AX_HELP\n" + HELP + "#endif\n";
        for name in order {
            let f = &self.cache.get(name)?.syntax;
            let mut w = Writer { c: self, live, env: f.params.iter().map(|(k, t)| (k.as_str(), plain_unit(*t))).collect(), counted: counted.remove(name)? };
            let params: Vec<String> = f.params.iter().map(|(k, t)| Some(format!("{} v_{k}", ty(*t)?))).collect::<Option<_>>()?;
            write!(out, "{} f_{name}({}) ", ty(f.result)?, params.join(", ")).ok()?;
            w.block(f, &f.body, &mut out)?;
            out.push('\n');
        }
        let f = &self.cache.get(entry)?.syntax;
        let (params, args): (Vec<String>, Vec<String>) = f.params.iter().enumerate().map(|(i, (_, t))| Some((format!("{} a{i}", ty(*t)?), format!("a{i}")))).collect::<Option<Vec<_>>>()?.into_iter().unzip();
        writeln!(out, "{} ax_field({}) {{ return f_{entry}({}); }}", ty(f.result)?, params.join(", "), args.join(", ")).ok()?;
        Some(out)
    }
    /// What it calls before itself.
    fn gather<'a>(&'a self, name: &str, seen: &mut HashSet<&'a str>, order: &mut Vec<&'a str>) {
        let Some((key, f)) = self.cache.get_key_value(name) else { return };
        if !seen.insert(key) { return }
        f.syntax.calls.iter().for_each(|k| self.gather(k, seen, order));
        order.push(key);
    }
    /// edge.rs `counted` before unrolling. Follow a whole part or comparison back to its
    /// quotients, across calls and assignments. A loop may use any earlier iteration's
    /// value, so include every assignment to a name. The empty name means the return.
    fn counted<'a>(&'a self, order: &[&'a str]) -> HashMap<&'a str, Vec<bool>> {
        type Sources<'a> = HashMap<(&'a str, &'a str), Vec<(&'a str, usize)>>;
        fn assigned<'a>(from: &mut Sources<'a>, name: &'a str, body: &'a [Stmt]) {
            for s in body {
                match s {
                    Stmt::Assign(k, _, id, _) => from.entry((name, k)).or_default().push((name, *id)),
                    Stmt::Return(id, _) => from.entry((name, "")).or_default().push((name, *id)),
                    Stmt::If(_, yes, no, _) => { assigned(from, name, yes); assigned(from, name, no) }
                    Stmt::For(_, _, _, inner, _) => assigned(from, name, inner),
                }
            }
        }
        let (mut from, mut left, mut asked) = (Sources::new(), vec![], HashMap::new());
        for &name in order {
            let f = &self.cache[name].syntax;
            asked.insert(name, vec![false; f.terms.len()]);
            assigned(&mut from, name, &f.body);
            for term in &f.terms {
                match term {
                    Term::Binary(op, a, b, _) if matches!(&op[..], "%" | "<" | ">" | "<=" | ">=" | "==" | "!=") => left.extend([(name, *a), (name, *b)]),
                    Term::Call(k, args, _) if matches!(&k[..], "floor" | "ceil" | "fract" | "round" | "step" | "sign" | "mod" | "hash" | "dice") => left.extend(args.iter().map(|a| (name, *a))),
                    Term::Call(k, args, _) => if let Some(callee) = self.cache.get(k) {
                        for ((param, _), id) in callee.syntax.params.iter().zip(args) {
                            from.entry((k, param)).or_default().push((name, *id));
                        }
                    },
                    _ => (),
                }
            }
        }
        // Expand a shared variable's assignments once, however many times it is read.
        while let Some((name, id)) = left.pop() {
            if std::mem::replace(&mut asked.get_mut(name).unwrap()[id], true) { continue }
            match &self.cache[name].syntax.terms[id] {
                Term::Unary(_, a, _) | Term::Swizzle(a, ..) => left.push((name, *a)),
                Term::Binary(_, a, b, _) => left.extend([(name, *a), (name, *b)]),
                Term::Name(k, _) => {
                    for key in [(name, k.as_str()), (k.as_str(), "")] {
                        if let Some(ids) = from.remove(&key) { left.extend(ids) }
                    }
                }
                Term::Call(k, _, _) if self.cache.contains_key(k) => {
                    if let Some(ids) = from.remove(&(k.as_str(), "")) { left.extend(ids) }
                }
                Term::Call(k, args, _) if Ty::parse(k).is_ok() || matches!(&k[..], "min" | "max" | "abs" | "select" | "clamp" | "saturate" | "mix" | "lerp" | "smoothstep" | "dot" | "cross" | "reflect") => left.extend(args.iter().map(|a| (name, *a))),
                _ => (),
            }
        }
        asked
    }
}
fn plain_unit(t: Ty) -> Ty { Ty { unit: [0, 0], ..t } }

impl<'a> Writer<'a> {
    fn block(&mut self, f: &'a Function, body: &'a [Stmt], out: &mut String) -> Option<()> {
        out.push_str("{\n");
        let outer = self.env.clone();
        for s in body {
            match s {
                Stmt::Assign(k, declare, id, _) => {
                    let (e, t) = self.expr(f, *id)?;
                    if *declare { writeln!(out, "{} v_{k} = {e};", ty(t)?).ok()?; self.env.insert(k, t); } else { writeln!(out, "v_{k} = {e};").ok()? }
                }
                Stmt::Return(id, _) => writeln!(out, "return {};", self.expr(f, *id)?.0).ok()?,
                Stmt::If(p, yes, no, _) => {
                    write!(out, "if ({}) ", self.expr(f, *p)?.0).ok()?;
                    self.block(f, yes, out)?;
                    if !no.is_empty() { out.push_str("else "); self.block(f, no, out)? }
                }
                Stmt::For(k, a, b, inner, _) => {
                    write!(out, "[loop] for (int i_{k} = {a}; i_{k} < {b}; i_{k}++) {{ float v_{k} = i_{k}; ").ok()?;
                    self.env.insert(k, FLOAT);
                    self.block(f, inner, out)?;
                    self.env.remove(k.as_str());
                    out.push_str("}\n");
                }
            }
        }
        self.env = outer;
        out.push_str("}\n");
        Some(())
    }
    fn expr(&self, f: &'a Function, id: usize) -> Option<(String, Ty)> {
        Some(match &f.terms[id] {
            Term::Number(x, t, _) if t.pred => ((*x != 0.).to_string(), BOOL),
            Term::Number(x, ..) => (number(Hlsl, *x), FLOAT),
            Term::Name(k, _) => match self.env.get(k.as_str()) { Some(t) => (format!("v_{k}"), *t), None => (format!("f_{k}()"), plain_unit(self.c.cache.get(k)?.syntax.result)) },
            Term::Unary(op, a, _) => { let (e, t) = self.expr(f, *a)?; (if op == "+" { e } else { format!("({op}{e})") }, t) }
            Term::Binary(op, a, b, _) => {
                let (a, b) = (self.expr(f, *a)?, self.expr(f, *b)?);
                if a.1.matrix || b.1.matrix { return None }
                let n = a.1.n.max(b.1.n);
                match &op[..] {
                    "%" => (format!("ax_mod({}, {})", wide(&a, n), wide(&b, n)), plain(n)),
                    "/" if self.counted[id] => (format!("ax_over({}, {})", wide(&a, n), wide(&b, n)), plain(n)),
                    "+" | "-" | "*" | "/" => (format!("({} {op} {})", a.0, b.0), plain(n)),
                    _ => (format!("({} {op} {})", a.0, b.0), BOOL),
                }
            }
            Term::Swizzle(a, k, _) => (format!("{}.{k}", self.expr(f, *a)?.0), plain(k.len())),
            Term::Call(name, args, _) => {
                let v: Vec<(String, Ty)> = args.iter().map(|a| self.expr(f, *a)).collect::<Option<_>>()?;
                if v.iter().any(|v| v.1.matrix) { return None }
                if let Ok(t) = Ty::parse(name) {
                    if t.matrix { return None }
                    let all = v.iter().map(|v| v.0.as_str()).collect::<Vec<_>>().join(", ");
                    return Some((if v.len() == 1 { format!("(({})({all}))", ty(t)?) } else { format!("{}({all})", ty(t)?) }, t));
                }
                if super::lower::builtin(name) { return self.built_in(name, &v) }
                (format!("f_{name}({})", v.iter().map(|v| v.0.as_str()).collect::<Vec<_>>().join(", ")), plain_unit(self.c.cache.get(name)?.syntax.result))
            }
        })
    }
    fn built_in(&self, name: &str, v: &[(String, Ty)]) -> Option<(String, Ty)> {
        let n = v.iter().filter(|v| !v.1.pred).map(|v| v.1.n).max().unwrap_or(1);
        // All arguments as wide as the widest.
        let same = |name: &str| (format!("{name}({})", v.iter().map(|v| wide(v, n)).collect::<Vec<_>>().join(", ")), plain(n));
        let one = |name: &str| (format!("{name}({})", v.iter().map(|v| v.0.as_str()).collect::<Vec<_>>().join(", ")), FLOAT);
        Some(match name {
            "abs" | "floor" | "ceil" | "tan" | "exp" | "atan" | "saturate" | "min" | "max" | "step" | "normalize" | "cross" => same(name),
            "sin" | "cos" => (format!("clamp({name}({}), -1.0, 1.0)", v[0].0), plain(n)),
            // What is 0 on the processor must not come out a hair below it: nothing under these is fused.
            "sqrt" | "log" => (format!("{name}(ax_same({}))", v[0].0), plain(n)),
            "pow" => (format!("ax_pow(ax_same({}), {})", wide(&v[0], n), wide(&v[1], n)), plain(n)),
            "atan2" => same("ax_atan2"),
            "fract" => same("ax_fract"),
            "mix" | "lerp" => same("lerp"),
            "mod" => same("ax_mod"),
            "clamp" => same("ax_clamp"),
            "smoothstep" => same("ax_smooth"),
            "round" => (format!("floor({} + 0.5)", v[0].0), plain(n)),
            "sign" => (format!("(({})sign({}))", ty(plain(n))?, v[0].0), plain(n)),
            "asin" => same("ax_asin"),
            "acos" => same("ax_acos"),
            "dot" | "length" | "distance" => one(name),
            "reflect" => same("reflect"),
            "hash" => (format!("ax_hash({}, {})", v[0].0, v.get(1).map_or("0.0f", |v| &v.0)), FLOAT),
            "dice" => (format!("ax_dice({}, {})", v[0].0, v[1].0), plain(3)),
            "select" => (format!("({} ? {} : {})", v[0].0, v[1].0, v[2].0), v[1].1),
            "_axdial" => { let k: usize = v[0].0.trim_end_matches('f').parse::<f32>().ok()? as usize; (if self.live && k < DIALS { format!("ax_dials[{}][{}]", k / 4, k % 4) } else { v[1].0.clone() }, FLOAT) }
            _ => return None,
        })
    }
}
fn wide(v: &(String, Ty), n: usize) -> String { if v.1.n == n { v.0.clone() } else { format!("((float{n})({}))", v.0) } }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_quotients_survive_assignments_and_calls_on_a_card_that_multiplies_by_the_reciprocal() {
        use crate::field::{cpu::Machine, edge::paper::Card};
        let mut c = Compiler::default();
        c.update("func split(x float) float { return x/41 }
func row(q float) float { return floor(q) }
func test(x float) float {
    y := split(x)
    return floor(y) + row(x/47)
}", "test").unwrap();
        let h = c.hlsl("test", true).unwrap();
        // The paper evaluator handles scalar functions, so leave out the vector overloads and templates.
        let (words, rest) = h.split_once("#ifndef AX_HELP").unwrap();
        let (_, functions) = rest.split_once("#endif\n").unwrap();
        let card = Card::read(&format!("{words}{functions}"));
        for x in [41., 47., 82., 94., 0., -41., -47.] {
            let is = Machine::<1>::default().eval(c.program().unwrap(), &[x]).unwrap()[0];
            assert_eq!(card.call("ax_field", &[x]), is, "x={x}\n{h}");
        }
    }

    #[test]
    fn counts_follow_loops_and_vectors_but_leave_continuous_divisions_alone() {
        let mut c = Compiler::default();
        c.update("func test(p vec2, a float) vec2 {
    q := p
    for i := 0; i < 2; i++ { q = q/41 }
    return fract(q) + select(a/47 == 1, 0, 1) + a/55
}", "test").unwrap();
        let h = c.hlsl("test", true).unwrap();
        for piece in ["ax_over(v_q, ((float2)(41.0f)))", "ax_over(v_a, 47.0f)", "(v_a / 55.0f)"] {
            assert!(h.contains(piece), "{piece} in {h}");
        }
    }

    #[test]
    fn loops_and_branches_stay_and_every_call_is_there_before_it_is_used() {
        let mut c = Compiler::default();
        c.update("func far(p vec3, k float) float {\n t := 0\n for i := 0; i < 27; i++ { if i > k { t = t + near(p*i) } else { t = max(t, 1) } }\n return clamp(t, 0, wide) }\nfunc near(p vec3) float { return length(max(abs(p) - 1, 0)) + hash(p.x) + p.y % 3 }\nfunc wide() float { return _axdial(5, -2.5) }", "far").unwrap();
        let live = c.hlsl("far", true).unwrap();
        assert!(live.contains("[loop] for (int i_i = 0; i_i < 27; i_i++)") && live.contains("if ((v_i > v_k))"), "{live}");
        assert!(live.find("float f_near(").unwrap() < live.find("f_near((v_p * v_i))").unwrap());
        assert!(live.contains("ax_dials[1][1]") && live.contains("length(max((abs(v_p) - 1.0f), ((float3)(0.0f))))"), "{live}");
        assert!(c.hlsl("far", false).unwrap().contains("return (-2.5f);"));
        assert!(live.contains("float ax_field(float3 a0, float a1) { return f_far(a0, a1); }"));
        // At the edges a card says what the processor says, and an angle of three numbers is three.
        c.update("func edge(p vec3) vec3 { return acos(p) + asin(p.zyx) + pow(p, 2) + vec3(floor(p.x/41), atan2(p.y, p.x), sqrt(p.x*p.x - p.y*p.y)) }", "edge").unwrap();
        let edge = c.hlsl("edge", true).unwrap();
        for word in ["ax_acos(v_p)", "ax_asin(v_p.zyx)", "ax_pow(ax_same(v_p), ((float3)(2.0f)))", "floor(ax_over(v_p.x, 41.0f))", "ax_atan2(v_p.y, v_p.x)", "sqrt(ax_same("] { assert!(edge.contains(word), "{word} in {edge}") }
        // The side that was not chosen does not count: a root of less than 0 there is no fault on the processor either.
        c.update("func guarded(x float) float {\n y := 7\n if x > 0 { y = sqrt(x) }\n if x < -5 { return y }\n return y + log(max(x, 1)) }", "guarded").unwrap();
        for (x, is) in [(-9., 7.), (-1., 7.), (4., 2. + 4f32.ln())] { assert!((super::super::cpu::Machine::<1>::default().eval(c.program().unwrap(), &[x]).unwrap()[0] - is).abs() < 1e-6, "{x}") }
        c.update("func turn(p vec3) vec3 { return mat3(1)*p }", "turn").unwrap();
        assert!(c.hlsl("turn", true).is_none());
    }
}
