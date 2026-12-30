//! Names of modules that are used together. A name that only one of them has is said as it is. One that several have is said with its module, `crag.wide`, and stands as
//! `wide_of_crag` in the text that is read from there on; the module at the top keeps its own as they are. So two rocks may both have a `body`, a `wide` and a `seed`.
use super::Res;
use crate::field::flow::{check::like, read::{words, Token}};
use std::collections::{BTreeMap, BTreeSet, HashSet};

/// What a name of a used module is called where another module has the same one.
pub(super) fn of(module: &str, name: &str) -> String { format!("{name}_of_{}", module.replace('-', "_")) }

/// What a file declares by its names: what may be named elsewhere, and whether it is a type; and the meshes, buffers and places its steps make.
#[derive(Default)]
struct Own<'a> { names: BTreeMap<&'a str, bool>, things: HashSet<&'a str> }
impl<'a> Own<'a> {
    fn read(all: &[Token<'a>]) -> Own<'a> {
        let (mut own, mut deep) = (Own::default(), 0i32);
        for (i, t) in all.iter().enumerate() {
            if deep == 0 && begins(all, i) {
                if let Some(n) = all.get(i + 1) {
                    match t.word {
                        "struct" | "enum" => _ = own.names.insert(n.word, true),
                        "func" | "kernel" | "const" | "dial" | "derive" => _ = own.names.insert(n.word, false),
                        "mesh" | "buffer" | "places" | "gather" | "state" => _ = own.things.insert(n.word),
                        _ => (),
                    }
                }
            }
            deep += (t.word == "{") as i32 - (t.word == "}") as i32;
        }
        own
    }
}
fn begins(all: &[Token], i: usize) -> bool { i == 0 || matches!(all[i - 1].word, ";" | "}") }

/// What a function or a kernel takes, and the names it makes itself. `all` begins with it.
fn bound<'a>(all: &[Token<'a>]) -> [HashSet<&'a str>; 2] {
    let [mut takes, mut makes] = [HashSet::new(), HashSet::new()];
    if !all.first().is_some_and(|t| matches!(t.word, "func" | "kernel")) { return [takes, makes] }
    let (mut deep, mut nest, mut angle, mut head) = (0i32, 0i32, 0i32, true);
    for (i, t) in all.iter().enumerate().skip(1) {
        let before = all[i - 1].word;
        match t.word {
            "(" | "[" => nest += 1,
            ")" | "]" => nest -= 1,
            "<" if head => angle += 1,
            ">" if head => angle -= 1,
            "{" => { deep += 1; head = false }
            "}" => { deep -= 1; if deep == 0 { break } }
            w if head && nest == 1 && angle == 0 && matches!(before, "(" | ",") => _ = takes.insert(w),
            w if !head && (matches!(before, "for" | "var") || all.get(i + 1).is_some_and(|n| n.word == ":=")) => _ = makes.insert(w),
            _ => (),
        }
    }
    [takes, makes]
}

struct Shelf<'a> { files: &'a [(String, String)], own: Vec<Own<'a>>, who: BTreeMap<&'a str, Vec<usize>>, /** All a file can see: what it uses, and what that uses. */ sees: Vec<BTreeSet<usize>> }
impl Shelf<'_> {
    /// The name a declaration goes by from now on.
    fn now(&self, k: usize, name: &str) -> String { if k > 0 && self.who.get(name).is_some_and(|w| w.len() > 1) { of(&self.files[k].0, name) } else { name.into() } }

    /// A file with every name that is another's, or is shared, said so that it means one thing. Nothing if there is none.
    fn said(&self, k: usize, all: &[Token]) -> Res<Option<String>> {
        let (name, text) = &self.files[k];
        let shared = self.who.values().any(|w| w.len() > 1);
        let word = |i: usize| all.get(i).map_or("", |t| t.word);
        let begin = |t: &Token| t.word.as_ptr() as usize - text.as_ptr() as usize;
        let (mut out, mut from, mut deep, mut head) = (String::new(), 0, 0i32, "");
        let [mut takes, mut makes] = [HashSet::new(), HashSet::new()];
        let mut skip = 0;
        for (i, t) in all.iter().enumerate() {
            if deep == 0 && begins(all, i) { head = t.word; [takes, makes] = bound(&all[i..]) }
            deep += (t.word == "{") as i32 - (t.word == "}") as i32;
            let letter = t.word.as_bytes().first().is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_');
            let call = word(i + 1) == "(" || i > 0 && matches!(word(i - 1), "func" | "kernel");
            // `grad(f, dial.wide)` asks for a dial by its name.
            let part = i > 0 && word(i - 1) == "." && !call && !(head == "derive" && i > 1 && word(i - 2) == "dial");
            if i < skip || !letter || part || matches!(head, "use" | "module" | "node") { continue }
            let at = |e: String| format!("{name}.ax:{}: {e}", t.at.line);
            let mine = takes.contains(t.word) || makes.contains(t.word);
            let mut put = |last: &Token, new: &str| { out.push_str(&text[from..begin(t)]); out.push_str(new); from = begin(last) + last.word.len() };
            // `rock.shape`: a module that is used, unless something here has that name.
            if word(i + 1) == "." && !mine && !self.own[k].things.contains(t.word) {
                if let Some(m) = self.files.iter().position(|f| f.0.replace('-', "_") == t.word).filter(|m| *m != k) {
                    let part = word(i + 2);
                    if self.own[m].names.contains_key(part) {
                        if !self.sees[k].contains(&m) { return Err(at(format!("{0} is not used here: say `use {0}`", t.word))) }
                        put(&all[i + 2], &self.now(m, part));
                        skip = i + 3;
                        continue;
                    }
                    if !self.who.contains_key(t.word) { return Err(at(format!("{} has no `{part}`{}", t.word, like(part, self.own[m].names.keys().copied()).map_or(String::new(), |n| format!("; did you mean `{n}`?"))))) }
                }
            }
            let Some(among) = self.who.get(t.word).filter(|w| shared && w.len() > 1) else { continue };
            // What a function takes by this name is another thing, and so are the fields of a struct and the words of an enum.
            // Calls (`f(...)` or `x.f(...)`) and function headers always name functions or types, never local variables.
            if !call && takes.contains(t.word) || word(i + 1) == ":" || head == "enum" && deep > 0 || head == "struct" && deep > 0 && !among.iter().any(|m| self.own[*m].names[t.word]) { continue }
            let m = if self.own[k].names.contains_key(t.word) { k } else {
                if !call && (mine || self.own[k].things.contains(t.word)) { continue }
                let near: Vec<usize> = among.iter().copied().filter(|m| self.sees[k].contains(m)).collect();
                match near[..] {
                    [] => continue,
                    [one] => one,
                    _ => return Err(at(format!("`{}` is in several of the modules that are used: say {}", t.word, near.iter().map(|m| format!("`{}.{}`", self.files[*m].0, t.word)).collect::<Vec<_>>().join(" or ")))),
                }
            };
            let new = self.now(m, t.word);
            if new != t.word { put(t, &new) }
        }
        if from == 0 { return Ok(None) }
        out.push_str(&text[from..]);
        Ok(Some(out))
    }
}

/// `files`: name and text, the module at the top first. `uses`: what each of them uses by itself.
pub(super) fn apart(files: &mut [(String, String)], uses: &[Vec<String>]) -> Res<()> {
    if files.len() < 2 { return Ok(()) }
    let done: Vec<Option<String>> = {
        let files: &[(String, String)] = files;
        // What cannot be cut into words is told by who reads it.
        let all: Vec<Vec<Token>> = files.iter().map(|f| words(&f.1).unwrap_or_default()).collect();
        let own: Vec<Own> = all.iter().map(|w| Own::read(w)).collect();
        let mut who: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        own.iter().enumerate().for_each(|(k, o)| o.names.keys().for_each(|n| who.entry(n).or_default().push(k)));
        let sees = (0..files.len()).map(|k| {
            let (mut seen, mut left) = (BTreeSet::new(), vec![k]);
            while let Some(f) = left.pop() { if seen.insert(f) { left.extend(uses[f].iter().filter_map(|u| files.iter().position(|f| f.0 == *u))) } }
            seen
        }).collect();
        let shelf = Shelf { files, own, who, sees };
        all.iter().enumerate().map(|(k, all)| shelf.said(k, all)).collect::<Res<_>>()?
    };
    for (f, d) in files.iter_mut().zip(done) { if let Some(t) = d { f.1 = t } }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::Source;
    use crate::field::run::Module;
    use std::collections::HashMap;

    fn shelf(name: &str) -> Option<String> {
        Some(match name {
            "crag" => "module crag\ndial wide = 10 in 1..99 // of the crag\ndial seed = 1\nstruct Bed { at vec3, wide float }\nfunc body(p vec3) float { return length(p) - half() }\nfunc half() float { return wide/2 + seed }\nfunc skin(wide, seed float) float { return wide*seed }\nmesh result = solid(body, -9,-9,-9, 9,9,9)\n",
            "basalt" => "module basalt\nuse crag\ndial wide = 4\nfunc body(p vec3) float { wide_ := wide + 1\n return p.x - wide_ - crag.wide }\nfunc alone(x float) float { return x + 1 }\n",
            _ => return None,
        }.into())
    }
    fn made(text: &str, given: &[(&str, f32)]) -> Result<Module, String> {
        let given: Vec<(String, Vec<f32>)> = given.iter().map(|(k, v)| (k.to_string(), vec![*v])).collect();
        Module::of(&Source::compose("two", text, &shelf, &given)?, &HashMap::new(), None)
    }

    #[test]
    fn a_receiver_uses_the_same_functions_as_an_ordinary_call() {
        let text = "module two\nuse crag, basalt\nfunc f(p vec3) float { return crag.body(p).alone().max(p.x) }";
        assert_eq!(made(text, &[]).unwrap().ask("f", &[3.,4.,0.]).unwrap(), [3.]);
        assert!(made(&text.replace("crag.body(p)", "p.body()"), &[]).err().unwrap().contains("several"));
        // A local variable or parameter with the same name as a shared function does not suppress call resolution.
        let shadowed = "module two\nuse crag, basalt\nfunc f(p vec3) float { body := 2; return body + p.body() }";
        assert!(made(shadowed, &[]).err().unwrap().contains("several"));
        let param_same = "module two\nuse crag, basalt\nfunc f(p vec3, body float) float { return body + crag.body(p) }";
        assert_eq!(made(param_same, &[]).unwrap().ask("f", &[3.,4.,0., 10.]).unwrap(), [9.]);
        let shelf_self = |name: &str| match name {
            "a" => Some("module a\nfunc scale(scale float) float { return scale*2 }\n".into()),
            "b" => Some("module b\ndial scale = 5\n".into()),
            _ => None,
        };
        let src = Source::compose("top", "module top\nuse a, b\nfunc f(scale float) float { return scale + a.scale(scale) }\n", &shelf_self, &[]).unwrap();
        let m = Module::of(&src, &HashMap::new(), None).unwrap();
        assert_eq!(m.ask("f", &[3.]).unwrap(), [9.]);
    }

    #[test]
    fn two_modules_keep_their_own_names() {
        let text = "module two\nuse crag, basalt\ndial wide = 100\nfunc f(p vec3) vec4 { return vec4(crag.body(p), basalt.body(p), wide, alone(p.y) + crag.skin(2, 3)) }\n";
        let at = |given: &[(&str, f32)]| made(text, given).unwrap().ask("f", &[3., 4., 0.]).unwrap();
        // 5 - (10/2 + 1), 3 - 5 - 10, its own, 4 + 1 + 6
        assert_eq!(at(&[]), [-1., -12., 100., 11.]);
        assert_eq!(at(&[("wide", 7.), ("crag.wide", 20.), ("basalt.wide", 0.), ("seed", 0.)]), [-5., -18., 7., 11.]);
        assert!(made(text, &[("crag.wide", 200.)]).err().unwrap().contains("from 1 to 99"));
        assert!(made(text, &[("crag.high", 2.)]).err().unwrap().contains("no dial"));
    }

    #[test]
    fn a_name_that_means_two_things_is_told_and_one_that_means_one_is_not_asked_about() {
        let e = made("module two\nuse crag, basalt\nfunc f(p vec3) float { return alone(1) }\nfunc g(p vec3) float { return body(p) }\n", &[]).err().unwrap();
        assert!(e.starts_with("two.ax:4: `body` is in several") && e.contains("`crag.body`") && e.contains(" or ") && e.contains("`basalt.body`"), "{e}");
        let e = made("module two\nuse crag\nfunc g(p vec3) float { return crag.bodi(p) }\n", &[]).err().unwrap();
        assert!(e.starts_with("two.ax:3: crag has no `bodi`; did you mean `body`?"), "{e}");
        // What is made here, or handed in, is not what a module calls so.
        let m = made("module two\nuse crag, basalt\nfunc g(p, wide vec3) float { body := p*2\n return body.x + wide.y }\n", &[]).unwrap();
        assert_eq!(m.ask("g", &[1., 0., 0., 0., 5., 0.]).unwrap(), [7.]);
        // One module by itself is read as it always was.
        let s = Source::compose("one", "module one\nuse crag\nfunc g(p vec3) float { return body(p) + crag.half }\n", &shelf, &[]).unwrap();
        assert!(!s.text.contains("_of_") && s.text.contains("body(p) + half"));
    }
}
