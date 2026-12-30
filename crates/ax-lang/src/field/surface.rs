//! Surfaces told by formula where a ray meets them, for any material. A module says on a line of its own which of its functions tell one:
//!
//! ```text
//! //@surface glaze = glaze_colour, glaze_lean, glaze_light
//! ```
//!
//! They take what they name, out of `TAKES`, all three the same: and give up to three times four numbers, in the order of `GIVES`. Dials of the module stay dials: the shader reads them,
//! so that a number is turned without a program being made anew. the surface shader hands over the one and lays out the other.
use super::{edge::Tongue, shader, source::Dial, tape, Compiler, Program};

/// What a place can be asked with: its name, how many numbers, and what the surface shader calls it.
pub const TAKES: [(&str, usize, &str); 11] = [
    ("p", 3, "i.p"),             // mm of the thing as it was made
    ("n", 3, "i.n"),             // its smooth normal there, outwards
    ("eye", 3, "i.eye"),         // the way to the eye
    ("uv", 2, "i.uv"),           // its chart
    ("wide", 1, "i.wide"),       // mm a ray is wide there: what is finer has to be left out by the formula
    ("carried", 4, "i.carried"), // what its corners carry (`NAME_carried` of the mesh)
    ("painted", 4, "i.painted"), // what its genes grew: colour, and how rough
    ("grown", 4, "i.grown"),     // metal, clear coat, height in mm, light that goes through
    ("own", 1, "i.own"),         // a number of 0..1 of the thing's own
    ("behind", 1, "i.behind"),   // 1 on the inner side
    ("time", 1, "i.time"),       // seconds
];
/// And what it answers: where fewer functions are named, the rest stays as the genes had it.
pub const GIVES: [&str; 3] = ["colour and roughness", "slope along x, y, z of the thing, and the variance of slope a ray no longer sees", "light that goes through, and metal"];
pub const DIALS: usize = 16;

pub struct Surface { pub name: String, pub module: String, pub functions: Vec<String>, pub dials: Vec<Dial> }

/// The surfaces a module tells of.
pub fn told(module: &str, text: &str) -> Result<Vec<Surface>, String> {
    text.lines().filter_map(|l| l.trim().strip_prefix("//@surface ")).map(|l| {
        let (name, of) = l.split_once('=').ok_or(format!("{module}.ax: a surface is told as `//@surface NAME = colour, lean, light`"))?;
        let functions: Vec<String> = of.split(',').map(|f| f.trim().to_owned()).filter(|f| !f.is_empty()).collect();
        if !(1..=GIVES.len()).contains(&functions.len()) { return Err(format!("{module}.ax: a surface has one to three functions: {}", GIVES.join("; "))) }
        Ok(Surface { name: format!("{module}.{}", name.trim()), module: module.into(), functions, dials: vec![] })
    }).collect()
}
fn program(c: &Compiler, s: &Surface) -> Result<Program, String> {
    let wrong = |e: String| format!("{}: {e}", s.name);
    let mut all = Program::default();
    for (k, f) in s.functions.iter().enumerate() {
        let p = c.function(f).ok_or_else(|| wrong(format!("no function {f}")))?;
        if k == 0 { all.inputs = p.inputs.clone() } else if all.inputs != p.inputs { return Err(wrong(format!("{f} and {} are asked the same, so they take the same", s.functions[0]))) }
        if p.outputs.len() != 4 { return Err(wrong(format!("{f} gives a vec4: {}", GIVES[k]))) }
        let base = all.ops.len();
        all.ops.extend(p.ops.iter().map(|op| op.moved(|r| r + base)));
        all.outputs.extend(p.outputs.iter().map(|o| o + base));
    }
    for (name, wide) in &all.inputs {
        match TAKES.iter().find(|t| t.0 == name) {
            Some(t) if t.1 == *wide => (),
            Some(t) => return Err(wrong(format!("`{name}` is {} numbers, not {wide}", t.1))),
            None => return Err(wrong(format!("nobody gives `{name}`; there are {}", TAKES.map(|t| t.0).join(", ")))),
        }
    }
    Ok(tape::trim_live(&all))
}
/// Every surface of these modules (name and text of each), compiled, in the order of their names: the place in it is the number a material knows one by.
pub fn read(modules: &[(String, String)], shelf: &dyn Fn(&str) -> Option<String>) -> Result<(Vec<Surface>, String), String> {
    let (mut all, mut words, mut bodies) = (vec![], vec![], String::new());
    let mut modules: Vec<&(String, String)> = modules.iter().filter(|m| m.1.contains("//@surface ")).collect();
    modules.sort();
    for (module, text) in modules {
        let source = super::source::Source::gather(module, shelf, &[])?;
        let c = source.library()?;
        let dials = source.dials;
        if dials.iter().map(|d| d.value.len()).sum::<usize>() > DIALS { return Err(format!("{module}.ax: a surface has {DIALS} numbers of dials at most")) }
        for mut s in told(module, text)? {
            let p = program(&c, &s)?;
            let mut parts = vec![];
            for (name, wide) in &p.inputs {
                let at = TAKES.iter().find(|t| t.0 == name).expect("looked up before").2;
                (0..*wide).for_each(|k| parts.push(if *wide == 1 { at.to_owned() } else { format!("{at}.{}", ["x", "y", "z", "w"][k]) }));
            }
            let l = shader::listing(&p, Tongue::Hlsl, &|n| parts[n].clone(), &|k, _| format!("i.dials[{}][{}]", k / 4, k % 4));
            if !words.contains(&l.words) { words.push(l.words) }
            bodies += &format!("void surface{}(SurfaceAsk i, inout float is[12])      // {}: {}\n{{\n{}", all.len(), s.name, s.functions.join(", "), l.lines);
            for (k, g) in l.gives.iter().enumerate() { bodies += &format!("    is[{k}] = {g};\n") }
            bodies += "}\n";
            s.dials = dials.clone();
            all.push(s);
        }
    }
    let ways: String = (0..all.len()).map(|k| format!("        case {k}: surface{k}(i, is); break;\n")).collect();
    let hlsl = format!("// Generated by ax-lang surface emitter.\n{}{bodies}void surfaceLaw(uint which, SurfaceAsk i, inout float is[12])\n{{\n    [call] switch (which)\n    {{\n{ways}        default: break;\n    }}\n}}\n", words.concat());
    Ok((all, hlsl))
}
impl Surface {
    /// Its dials as the shader reads them, with these turned: `("deep", [0.4])`.
    pub fn numbers(&self, turned: &[(String, Vec<f32>)]) -> Result<[f32; DIALS], String> {
        let mut out = [0.; DIALS];
        for (name, value) in turned {
            let d = self.dials.iter().find(|d| d.name == *name).ok_or_else(|| format!("{} has no dial `{name}`; there are {}", self.name, self.dials.iter().map(|d| &d.name[..]).collect::<Vec<_>>().join(", ")))?;
            d.check(value).map_err(|e| format!("{}: `{name}` {e}", self.name))?;
        }
        let mut at = 0;
        for d in &self.dials {
            let v = turned.iter().rev().find(|t| t.0 == d.name).map_or(&d.value, |t| &t.1);
            out[at..at + v.len()].copy_from_slice(v);
            at += v.len();
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const TEXT: &str = "module m\ndial deep = 0.5 in 0..1\ndial tint = 1, 0.5, 0.2\nfunc c(p vec3, painted vec4) vec4 { return vec4(painted.xyz*tint*deep, painted.w) }\nfunc l(p vec3, painted vec4) vec4 { return vec4(sin(p.x), 0, 0, 0) }\n//@surface glaze = c, l\n";

    #[test]
    fn surface_dials_use_the_module_limits_before_packing() {
        let text = TEXT.replace("deep = 0.5 in 0..1", "deep = 1 in 1..80 whole");
        let (all, _) = read(&[("m".into(), text.clone())], &|_| Some(text.clone())).unwrap();
        for v in [0., 81., 1.5, f32::INFINITY, f32::NAN] {
            assert!(all[0].numbers(&[("deep".into(), vec![v])]).is_err(), "{v}");
        }
        assert!(all[0].numbers(&[("tint".into(), vec![0., f32::NAN, 1.])]).is_err());
        assert!(all[0].numbers(&[("tint".into(), vec![0., 1.])]).is_err());
        assert_eq!(all[0].numbers(&[("deep".into(), vec![80.])]).unwrap()[0], 80.);
    }

    #[test]
    fn a_surface_keeps_its_dials_and_says_what_is_wrong() {
        let shelf = |n: &str| (n == "m").then(|| TEXT.to_owned());
        let (all, h) = read(&[("m".into(), TEXT.into())], &shelf).unwrap();
        assert!(all[0].name == "m.glaze" && h.contains("i.dials[0][0]") && h.contains("i.painted.w") && h.contains("case 0: surface0"), "{h}");
        assert_eq!(all[0].numbers(&[("tint".into(), vec![1., 2., 3.])]).unwrap()[..4], [0.5, 1., 2., 3.]);
        assert!(all[0].numbers(&[("dep".into(), vec![1.])]).is_err());
        for (from, to, says) in [("painted vec4)", "paint vec4)", "nobody gives"), ("vec3, painted vec4) vec4 { return vec4(sin", "vec3) vec4 { return vec4(sin", "the same"), ("= c, l", "= c, q", "no function q")] {
            let text = TEXT.replace(from, to).replace("(painted.xyz", if to.starts_with("paint ") { "(paint.xyz" } else { "(painted.xyz" }).replace(", painted.w)", if to.starts_with("paint ") { ", paint.w)" } else { ", painted.w)" });
            let e = read(&[("m".into(), text.clone())], &|_| Some(text.clone())).err().unwrap();
            assert!(e.contains(says), "{e}");
        }
    }
}
