//! Turn a named AX derivative and its validity mask into ordinary functions before kernels and shaders see them.
use super::diff::{self, Var};
use super::{called, ident, listed, module::Lent, Dial, Res, Source};
use crate::field::{parser, Binary as B, Op, Program, Unary as U};
use std::{
    collections::{HashMap, HashSet},
    fmt::Write,
};

/// Only the original callee and its dependencies enter differentiation. A caller may
/// pass one value twice or call the derivative itself without changing this graph.
pub(super) fn expand(dials: &[Dial], numbers: &str, functions: &str, requests: &[(String, String)], lent: Option<&Lent>) -> Res<String> {
    let mut bodies = HashMap::new();
    for (name, body, _) in parser::split(functions)? {
        if bodies.insert(name, body).is_some() {
            return Err(format!("duplicate function {name}"));
        }
    }
    let mut taken: HashSet<_> = bodies.keys().copied().chain(dials.iter().map(|d| d.name.as_str())).map(str::to_owned).collect();
    let mut out = String::from("\n");
    for (place, request) in requests {
        let mut make = || -> Res<()> {
            let syntax = "derive NAME = grad(FUNCTION, VARIABLE), jacobian, hessian, laplacian or divergence of the same, jvp(..., DIRECTION) or vjp(..., WEIGHTS)";
            let (name, rhs) = request.split_once('=').ok_or(syntax)?;
            let name = name.trim();
            let ok = format!("{name}_ok");
            if !ident(name) || !taken.insert(name.into()) || !taken.insert(ok.clone()) {
                return Err(format!("invalid or duplicate derived function {name} or {ok}"));
            }
            let (how, args, "") = called(rhs).ok_or(syntax)? else { return Err(syntax.into()) };
            let args = listed(args);
            let &[entry, ref after_entry @ ..] = args.as_slice() else { return Err(syntax.into()) };
            if entry.is_empty() || after_entry.is_empty() {
                return Err(syntax.into());
            }
            let multi_var = matches!(how, "hessian" | "laplacian" | "divergence");
            let (var_names, rest) = if multi_var {
                (after_entry, &[][..])
            } else {
                (&after_entry[..1], &after_entry[1..])
            };
            for &v in var_names {
                if v.is_empty() {
                    return Err(syntax.into());
                }
                if multi_var && v.parse::<f32>().is_ok() {
                    return Err(format!("{how} takes no seed; expected variable or dial name, got `{v}`"));
                }
            }
            let mut source = Source { dials: dials.to_vec(), text: numbers.to_owned(), ..Source::default() };
            let mut stack = vec![entry];
            let mut seen = HashSet::new();
            while let Some(key) = stack.pop() {
                if !seen.insert(key) {
                    continue;
                }
                let body = bodies.get(key).ok_or_else(|| format!("expected an ordinary AX function `{key}`"))?;
                let f = parser::parse(body).map_err(|(_, e)| format!("{key}: {e}"))?;
                if key == entry
                    && f.params.iter().map(|(_, t)| t).chain([&f.result]).any(|t| t.matrix || t.pred || t.unit != [0, 0])
                {
                    return Err(format!("{entry} needs dimensionless scalar or vector inputs and result"));
                }
                if key == entry {
                    for &var in var_names {
                        if !var.starts_with("dial.") {
                            let base = var.split('.').next().unwrap();
                            let changed = lent.and_then(|l| l.assigned.get(entry)).is_some_and(|params| params.iter().any(|p| p == base));
                            if changed || assigned(&f.body, base) {
                                return Err(format!("`{base}` is assigned locally; use an unchanged parameter or an explicit dial"));
                            }
                        }
                    }
                }
                for dep in &f.calls {
                    if let Some((&other, _)) = bodies.get_key_value(dep.as_str()) {
                        stack.push(other)
                    }
                }
                source.text.push('\n');
                source.text.push_str(body);
            }
            let p = diff::compile(&source, entry)?;
            let mut wrt = Vec::new();
            for &var in var_names {
                for component in variables(&p, var, dials)? {
                    if wrt.contains(&component) {
                        return Err(format!("duplicate independent variable `{var}` in {how}"));
                    }
                    wrt.push(component);
                }
            }
            let seed = rest
                .iter()
                .map(|v| v.parse::<f32>().map_err(|_| format!("expected a numeric seed, got `{v}`")))
                .collect::<Res<Vec<_>>>()?;
            let rows = p.outputs.len();
            if multi_var {
                let n = wrt.len();
                if !seed.is_empty() {
                    return Err(format!("{how} takes no seed"));
                }
                // [what is asked][one validity bit], after the value and the slopes where they come along.
                let (q, skip, result) = match how {
                    "hessian" if rows == 1 && (2..=4).contains(&n) => (diff::hessian(&p, 0, &wrt)?, 1 + n, format!("mat{n}")),
                    "hessian" if rows == 1 && n == 1 => (diff::hessian(&p, 0, &wrt)?, 1 + n, ty(1)),
                    "hessian" if rows == 1 => return Err(format!("hessian supports 1 to 4 scalar components, got {n}")),
                    "laplacian" if rows == 1 => (diff::laplacian(&p, 0, &wrt)?, 1, ty(1)),
                    "divergence" if rows == n => (diff::divergence(&p, &wrt)?, 0, ty(1)),
                    "divergence" => return Err("divergence requires as many results as variables".into()),
                    _ => return Err(format!("{how} requires a scalar result")),
                };
                let (asked, mask) = q.outputs[skip..].split_at(q.outputs.len() - skip - 1);
                emit(&mut out, &q, dials, name, &result, asked)?;
                emit(&mut out, &q, dials, &ok, "bool", mask)?;
                if out.len() > 2 << 20 {
                    return Err("expanded derivatives exceed the AX source limit".into());
                }
                return Ok(());
            }
            let q = match how {
                "grad" if rows == 1 && seed.is_empty() => diff::grad(&p, 0, &wrt)?,
                "jacobian" if rows >= 2 && rows == wrt.len() && seed.is_empty() => diff::jacobian(&p, &wrt)?,
                "jvp" => diff::jvp(&p, &wrt, &seed)?,
                "vjp" => diff::vjp(&p, &wrt, &seed)?,
                "grad" => return Err("grad requires a scalar result and no seed".into()),
                "jacobian" => return Err("jacobian requires matching vector widths and no seed".into()),
                _ => return Err(syntax.into()),
            };
            let (derivative, mask) = q.outputs[rows..].split_at(q.outputs.len() - 2 * rows);
            let result = if how == "jacobian" { format!("mat{rows}") } else { ty(derivative.len()) };
            emit(&mut out, &q, dials, name, &result, derivative)?;
            emit(&mut out, &q, dials, &ok, "bool", mask)?;
            if out.len() > 2 << 20 {
                return Err("expanded derivatives exceed the AX source limit".into());
            }
            Ok(())
        };
        make().map_err(|e| format!("{place}: {e}"))?;
    }
    Ok(out)
}

fn assigned(body: &[parser::Stmt], name: &str) -> bool {
    use parser::Stmt::*;
    body.iter().any(|s| match s {
        Assign(k, ..) => k == name,
        For(k, _, _, inner, _) => k == name || assigned(inner, name),
        If(_, left, right, _) => assigned(left, name) || assigned(right, name),
        Return(..) => false,
    })
}

fn variables(p: &Program, variable: &str, dials: &[Dial]) -> Res<Vec<Var>> {
    let explicit = variable.strip_prefix("dial.");
    let key = explicit.unwrap_or(variable);
    let (name, part) = key.split_once('.').map_or((key, None), |(n, c)| (n, Some(c)));
    let range = |width: usize| -> Res<std::ops::Range<usize>> {
        if let Some(part) = part {
            if let Some(k) = ["x", "y", "z", "w"][..width].iter().position(|&c| c == part) {
                return Ok(k..k + 1);
            }
            return Err(format!("no component {variable}"));
        }
        Ok(0..width)
    };
    let mut offset = 0;
    if explicit.is_none() {
        for (n, w) in &p.inputs {
            if n == name {
                return Ok(range(*w)?.map(|i| Var::Input(offset + i)).collect());
            }
            offset += w;
        }
    }
    offset = 0;
    for d in dials {
        if d.name == name {
            return Ok(range(d.value.len())?.map(|i| Var::Dial((offset + i) as u16)).collect());
        }
        offset += d.value.len();
    }
    Err(format!("no variable {variable} in this function"))
}

fn ty(width: usize) -> String {
    if width == 1 {
        "float".into()
    } else {
        format!("vec{width}")
    }
}

fn components(name: &str, n: usize) -> impl Iterator<Item = String> + '_ {
    (0..n).map(move |i| if n == 1 { name.to_owned() } else { format!("{name}.{}", ["x", "y", "z", "w"][i]) })
}

// Keep the numeric 0/1 registers used by diff. AX comparisons produce a bool, so
// cross the type boundary explicitly in both directions. Dials remain live calls.
pub(super) fn emit(out: &mut String, p: &Program, dials: &[Dial], name: &str, result: &str, outputs: &[usize]) -> Res<()> {
    let args = p.inputs.iter().map(|(n, w)| format!("{n} {}", ty(*w))).collect::<Vec<_>>();
    let input = p.inputs.iter().flat_map(|(n, w)| components(n, *w)).collect::<Vec<_>>();
    let dial =
        dials.iter().flat_map(|d| components(&format!("{}()", d.name), d.value.len()).collect::<Vec<_>>()).collect::<Vec<_>>();
    if p.inputs.iter().any(|(n, _)| n.starts_with("_axr")) {
        return Err("parameter prefix _axr is reserved in derivatives".into());
    }
    let mut need = vec![false; p.ops.len()];
    for &k in outputs {
        need[k] = true
    }
    for (k, op) in p.ops.iter().enumerate().rev() {
        if !need[k] {
            continue;
        }
        let (from, n) = diff::reads(op)?;
        for &r in &from[..n] {
            need[r] = true;
        }
    }
    let mut body = format!("func {name}({}) {result} {{\n", args.join(", "));
    for (k, op) in p.ops.iter().enumerate() {
        if !need[k] {
            continue;
        }
        let rhs = match *op {
            Op::Input(i) => input[i].clone(),
            Op::Dial(i, _) => dial.get(i as usize).ok_or("dial outside this module")?.clone(),
            Op::Const(v) if v.is_nan() => "0/0".into(),
            Op::Const(v) if v.is_infinite() => format!("{}/0", v.signum()),
            Op::Const(v) => format!("{v:?}"),
            Op::Unary(U::Neg, a) => format!("-_axr{a}"),
            Op::Unary(f, a) => format!("{}(_axr{a})", format!("{f:?}").to_ascii_lowercase()),
            Op::Binary(f, a, b) => {
                let x = format!("_axr{a}");
                let y = format!("_axr{b}");
                match f {
                    B::Add => format!("{x}+{y}"),
                    B::Sub => format!("{x}-{y}"),
                    B::Mul => format!("{x}*{y}"),
                    B::Div => format!("{x}/{y}"),
                    B::Min | B::Max | B::Atan2 | B::Hash | B::Pow => {
                        format!("{}({x},{y})", format!("{f:?}").to_ascii_lowercase())
                    }
                    other => {
                        let cmp = match other {
                            B::Eq => "==",
                            B::Ne => "!=",
                            B::Ge => ">=",
                            B::Gt => ">",
                            B::Le => "<=",
                            B::Lt => "<",
                            _ => unreachable!(),
                        };
                        format!("select({x}{cmp}{y},1,0)")
                    }
                }
            }
            Op::Select(c, a, b) => format!("select(_axr{c}!=0,_axr{a},_axr{b})"),
            Op::Dice(k, [x, y, z, own]) => {
                format!("dice(vec3(_axr{x},_axr{y},_axr{z}),_axr{own}).{}", ["x", "y", "z"][k as usize])
            }
            #[allow(unreachable_patterns)]
            _ => return Err(format!("cannot emit {op:?} in a derived function")),
        };
        writeln!(body, "_axr{k} := {rhs}").unwrap();
    }
    let regs = outputs.iter().map(|i| format!("_axr{i}")).collect::<Vec<_>>();
    let value = match result {
        "float" => regs[0].clone(),
        "bool" => format!("{} != 0", regs.join("*")),
        _ => format!("{result}({})", regs.join(",")),
    };
    writeln!(body, "return {value}\n}}").unwrap();
    parser::parse(&body).map_err(|(_, e)| format!("{name}: {e}"))?;
    out.push_str(&body);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::run::Module;

    fn load(text: &str) -> Res<Module> {
        let s = Source::plain(text)?;
        Module::of(&s, &HashMap::new(), None)
    }

    #[test]
    fn same_surface_drives_cpu_tape_dial_fit_and_live_shader() -> Res<()> {
        let text = include_str!("../../../../stdlib/derivatives.ax");
        let field = load(text)?;
        let p = [21., 10., 0.];
        let point = field.point("distanceGradient", &[3], 4)?;
        assert_eq!(point.at::<4>(&p), [6., 1., 0., 0.]);
        let response = field.ask("response", &p)?;
        assert!((response[0] + 0.9).abs() < 1e-6 && (response[1] + 0.1).abs() < 1e-6);
        assert_eq!(field.ask("slope_ok", &[0., 10., 0.])?, [0.]);
        assert_eq!(field.ask("normal", &[0., 10., 0.])?, [0.; 3]);
        let (code, dials) = point.for_card();
        assert!(code.contains("ax_dials") && code.contains("ax_field"));
        assert_eq!(&dials[..3], &[15., 15., 100.]);
        let adjusted = Source::compose("taper", text, &|_| None, &[("radii".into(), vec![22., 12.])])?;
        let next = Module::of(&adjusted, &HashMap::new(), None)?;
        assert!(next.ask("surface", &p)?[0].abs() < 1e-5);
        assert!((next.ask("slope", &p)?[1] - 0.1).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn jacobian_columns_and_both_products_agree() -> Res<()> {
        let field = load(
            "module warp
func mapPoint(p vec2) vec2 {return vec2(p.x*p.y, p.x+3*p.y)}
derive jac = jacobian(mapPoint,p)
derive along = jvp(mapPoint,p,1,2)
derive back = vjp(mapPoint,p,1,2)
func columns(p vec2) vec2 { return jac(p)*vec2(1,2) }
",
        )?;
        let p = [2., 4.];
        assert_eq!(field.ask("jac", &p)?, [4., 1., 2., 3.]);
        assert_eq!(field.ask("along", &p)?, [8., 7.]);
        assert_eq!(field.ask("columns", &p)?, [8., 7.]);
        assert_eq!(field.ask("back", &p)?, [6., 8.]);
        assert_eq!(field.ask("back_ok", &p)?, [1.]);
        Ok(())
    }

    #[test]
    fn same_argument_twice_keeps_formal_identity_and_a_mask() -> Res<()> {
        let source = Source::gather(
            "main",
            &|name| match name {
                "main" => Some("module main\nuse shared\nfunc answer(t float) float { return part(t,t) }".into()),
                "shared" => Some("module shared\nfunc mul(a,b float) float {return a*b}\nderive part = grad(mul,a)".into()),
                _ => None,
            },
            &[],
        )?;
        let field = Module::of(&source, &HashMap::new(), None)?;
        assert_eq!(field.ask("answer", &[3.])?, [3.]);
        let kink = load("module kink\nfunc f(a float) float {return abs(a)}\nderive g = grad(f, a)")?;
        assert_eq!(kink.ask("g_ok", &[0.])?, [0.]);
        assert_eq!(kink.ask("g", &[-1.])?, [-1.]);
        Ok(())
    }

    #[test]
    fn second_derivatives_are_functions_like_any_other() -> Res<()> {
        let field = load(
            "module bent
func ball(p vec3) float { return length(p) - 2 }
func hill(p vec2) float { return p.x*p.x*p.y }
func flow(p vec2) vec2 { return vec2(p.x*p.y, 3*p.y) }
derive bends = hessian(hill, p)
derive curve = laplacian(ball, p)
derive swell = divergence(flow, p)
func turned(p vec2) vec2 { return bends(p)*vec2(1, 0) }
",
        )?;
        assert_eq!(field.ask("bends", &[3., 5.])?, [10., 6., 6., 0.]);
        assert_eq!(field.ask("turned", &[3., 5.])?, [10., 6.]);
        assert!((field.ask("curve", &[0., 4., 0.])?[0] - 0.5).abs() < 1e-6);
        assert_eq!([field.ask("curve_ok", &[0., 4., 0.])?, field.ask("curve_ok", &[0.; 3])?], [[1.], [0.]]);
        assert_eq!(field.ask("swell", &[2., 7.])?, [10.]);
        assert!(load("module a\nfunc f(p vec2) vec2 { return p }\nderive g = laplacian(f, p)").is_err());
        Ok(())
    }

    #[test]
    fn mistakes_point_to_the_request() {
        for instruction in ["grad(f, q)", "jvp(f, p, 1)", "jacobian(f,p)", "grad(f,p.z)", "grad(f, p + p)", "grad(unknown,p)"] {
            let err =
                Source::plain(&format!("module a\nfunc f(p vec2) float {{ return p.x }}\nderive g = {instruction}")).unwrap_err();
            assert!(err.starts_with("module.ax:3:"), "{err}");
        }
        assert!(Source::plain("module a\nfunc f(x mm) mm {return x}\nderive g = grad(f,x)").is_err());
        assert!(Source::plain("module a\nfunc f(x float) float {x=x+1; return x}\nderive g = grad(f,x)").is_err());
    }
}
