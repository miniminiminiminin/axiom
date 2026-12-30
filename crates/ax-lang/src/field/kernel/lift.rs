//! Lower buffer reads to distinct typed parameters and collect invocation-local field stores.
use super::*;
use std::{collections::HashMap, fmt::Write};

fn positive(n: &str) -> Res<usize> {
    n.parse().ok().filter(|v| (1..=16_777_216).contains(v)).ok_or_else(|| format!("expected integer 1..16777216, got {n}"))
}
/// None: a sum that has to be worked out in every invocation.
fn index(s: &[&str], id: &str) -> Res<Option<Index>> {
    Ok(Some(match s {
        [key] if *key == id => Index::Relative(0),
        [n] if n.as_bytes()[0].is_ascii_digit() => {
            Index::Absolute(n.parse::<usize>().ok().filter(|&n| n < 16_777_216).ok_or("expected constant or invocation index")?)
        }
        [key, op, n] if *key == id && n.bytes().all(|b| b.is_ascii_digit()) => {
            if matches!(*op, "+" | "-") && *n == "0" {
                return Ok(Some(Index::Relative(0)));
            }
            let n = positive(n)?;
            match *op {
                "+" => Index::Relative(n as i32),
                "-" => Index::Relative(-(n as i32)),
                "/" => Index::Div(n),
                "%" => Index::Mod(n),
                _ => return Ok(None),
            }
        }
        [] => return Err("a buffer needs an index".into()),
        _ => return Ok(None),
    }))
}

fn arguments<'a>(s: &'a [&'a str]) -> impl Iterator<Item = &'a [&'a str]> {
    let mut depth = 0i32;
    s.split(move |t| {
        match *t {
            "(" => depth += 1,
            ")" => depth -= 1,
            _ => (),
        }
        depth == 0 && *t == ","
    })
}

pub(super) fn kernel(tokens: &[&str], types: &[Struct], source: &mut String) -> Res<Kernel> {
    let close = pair(&tokens[2..], "(", ")")? + 2;
    let mut s = &tokens[3..close];
    let [id, "uint", rest @ ..] = s else { return Err("first parameter must be the invocation index (i uint)".into()) };
    let id = name(id)?;
    s = rest;
    let mut k = Kernel { name: tokens[1].into(), ..Kernel::default() };
    let mut layout = vec![];
    while !s.is_empty() {
        let [",", key, tail @ ..] = s else { return Err("expected a buffer parameter".into()) };
        let key = name(key)?;
        if k.buffers.len() >= 32 || key == id || k.buffers.iter().any(|b| b.name == key) {
            return Err(format!("duplicate or excessive buffer: {key}"));
        }
        let (ty, len, tail) = match tail {
            ["Buffer", "<", ty, ">", end @ ..] => (*ty, None, end),
            ["Buffer", "<", ty, ",", n, ">", end @ ..] | ["[", n, "]", ty, end @ ..] => (*ty, Some(positive(n)?), end),
            _ => return Err("expected Buffer<T>, Buffer<T,N> or [N]T".into()),
        };
        let fields = if let Some(record) = types.iter().find(|r| r.name == ty) {
            record.fields.clone()
        } else {
            vec![Field { name: String::new(), ty: ty.into(), width: width(ty)?, offset: 0 }]
        };
        k.buffers.push(Buffer {
            name: key.into(),
            ty: ty.into(),
            width: fields.iter().map(|f| f.width).sum(),
            len,
            write: false,
        });
        layout.push(fields);
        s = tail;
    }
    if tokens.get(close + 1) != Some(&"{") {
        return Err("expected kernel body".into());
    }
    let mut ctx = Lift {
        helpers: String::new(),
        known: vec![],
        k,
        id,
        layout,
        locals: HashMap::new(),
        inputs: format!("{id} float"),
        body: String::new(),
        results: vec![],
        budget: 32768,
        serial: 0,
    };
    ctx.block(&tokens[close + 2..tokens.len() - 1], 0)?;
    if ctx.k.stores.is_empty() {
        return Err("kernel must write an output".into());
    }
    if ctx.results.iter().all(|(_, end, _)| *end < ctx.body.len()) {
        return Err("kernel must end with an output assignment".into());
    }
    for (buffer, b) in ctx.k.buffers.iter().enumerate() {
        if b.write && ctx.k.loads.iter().any(|l| l.buffer == buffer) {
            return Err(format!("{} cannot be both an input and an output", b.name));
        }
        if b.write && ctx.k.stores.iter().filter(|st| st.buffer == buffer).count() != ctx.layout[buffer].len() {
            return Err(format!("{} must write every output field", b.name));
        }
    }
    if source.len() + ctx.helpers.len() > 2 << 20 {
        return Err("kernel expansion exceeds source limit".into());
    }
    source.push_str(&ctx.helpers);
    for (st, (ty, end, value)) in ctx.k.stores.iter().zip(ctx.results) {
        let prefix = &ctx.body[..end];
        if source.len() + ctx.inputs.len() + prefix.len() + value.len() + ty.len() + st.function.len() + 32 > 2 << 20 {
            return Err("kernel expansion exceeds source limit".into());
        }
        writeln!(source, "\nfunc {}({}) {ty} {{\n{prefix}return {value}\n}}", st.function, ctx.inputs).unwrap();
    }
    Ok(ctx.k)
}

struct Lift<'a> {
    helpers: String,
    // An index that was worked out before, by its words and what had been said until then.
    known: Vec<(String, usize, Index)>,
    k: Kernel,
    id: &'a str,
    layout: Vec<Vec<Field>>,
    // A record binding is lowered to one regular local per field. An empty key denotes a value.
    locals: HashMap<String, Vec<(String, String)>>,
    inputs: String,
    body: String,
    results: Vec<(String, usize, String)>,
    budget: usize,
    serial: usize,
}
impl Lift<'_> {
    fn buffer(&self, key: &str) -> Option<usize> {
        self.k.buffers.iter().position(|b| b.name == key)
    }
    fn load(&mut self, b: usize, idx: Index, f: usize) -> Res<String> {
        let field = &self.layout[b][f];
        if let (Index::Absolute(n), Some(len)) = (idx, self.k.buffers[b].len) {
            if n >= len {
                return Err(format!("constant index {n} outside [0,{len})"));
            }
        }
        let l = Load { buffer: b, index: idx, offset: field.offset, width: field.width };
        let mut n = self.k.loads.len();
        if let Some(i) = self.k.loads.iter().position(|v| v == &l) {
            n = i
        } else {
            if n >= 199 {
                return Err("too many distinct buffer reads".into());
            }
            self.k.loads.push(l);
            write!(self.inputs, ", _axk_r{n} {}", field.ty).unwrap();
        }
        Ok(format!("_axk_r{n}"))
    }
    fn row(&mut self, s: &[&str]) -> Res<Index> {
        if let Some(plain) = index(s, self.id)? {
            return Ok(plain);
        }
        let value = self.expr(s)?;
        if let Some((_, _, i)) = self.known.iter().find(|k| k.0 == value && k.1 == self.body.len()) {
            return Ok(*i);
        }
        let n = self.k.rows.len();
        if n >= 64 {
            return Err("more than 64 rows to work out".into());
        }
        let function = format!("_axk_{}_{}", self.k.name, 1000 + n);
        writeln!(self.helpers, "\nfunc {function}({}) float {{\n{}return {value}\n}}", self.inputs, self.body).unwrap();
        self.k.rows.push(Row { function, loads: self.k.loads.len() });
        self.known.push((value, self.body.len(), Index::At(n)));
        Ok(Index::At(n))
    }
    fn expr(&mut self, mut s: &[&str]) -> Res<String> {
        if s.is_empty() {
            return Err("missing expression".into());
        }
        let mut text = String::new();
        while let Some((&key, rest)) = s.split_first() {
            s = rest;
            if let Some(b) = self.buffer(key) {
                let end = pair(s, "[", "]")?;
                let idx = self.row(&s[1..end])?;
                s = &s[end + 1..];
                let f = if self.layout[b][0].name.is_empty() {
                    0
                } else {
                    let [".", field, rest @ ..] = s else { return Err(format!("{key} needs a field selection")) };
                    s = rest;
                    self.layout[b].iter().position(|f| f.name == *field).ok_or_else(|| format!("unknown field {field}"))?
                };
                text.push_str(&self.load(b, idx, f)?);
            } else if let Some(vars) = self.locals.get(key) {
                let field = if vars[0].0.is_empty() {
                    ""
                } else if vars[0].0 == "0" {
                    let ["[", n, "]", rest @ ..] = s else { return Err(format!("{key} expects a constant index")) };
                    s = rest;
                    *n
                } else {
                    let [".", field, rest @ ..] = s else { return Err(format!("{key} needs a field selection")) };
                    s = rest;
                    *field
                };
                text.push_str(&vars.iter().find(|(k, _)| k == field).ok_or_else(|| format!("unknown field {field}"))?.1);
            } else {
                if matches!(key, ";" | "{" | "}" | "return" | "=" | ":=" | "[" | "]") {
                    return Err(format!("unexpected token '{key}' in expression"));
                }
                text.push_str(key);
                // Swizzle names are not variable references.
                if key == "." {
                    let Some((&member, tail)) = s.split_first() else { return Err("missing component".into()) };
                    text.push_str(name(member)?);
                    s = tail;
                }
            }
            text.push(' ');
        }
        Ok(text)
    }
    fn value(&mut self, s: &[&str]) -> Res<Vec<(String, String)>> {
        if let [key] = s {
            if let Some(v) = self.locals.get(*key) {
                return Ok(v.clone());
            }
        }
        if let [key, "[", .., "]"] = s {
            if let Some(b) = self.buffer(key) {
                if pair(&s[1..], "[", "]")? + 2 == s.len() {
                    let idx = self.row(&s[2..s.len() - 1])?;
                    return (0..self.layout[b].len())
                        .map(|f| Ok((self.layout[b][f].name.clone(), self.load(b, idx, f)?)))
                        .collect();
                }
            }
        }
        Ok(vec![(String::new(), self.expr(s)?)])
    }
    fn output(&mut self, b: usize, lhs: &[&str], rhs: &[&str], in_loop: bool) -> Res<()> {
        let end = pair(lhs, "[", "]")?;
        if lhs[1..end] != [self.id] {
            return Err("scatter writes are forbidden: destination must use the invocation index".into());
        }
        self.k.buffers[b].write = true;
        let buf = &self.k.buffers[b];
        let fields = &self.layout[b];
        let (start, values) = match &lhs[end + 1..] {
            [".", key] => {
                let f = fields.iter().position(|f| f.name == *key).ok_or_else(|| format!("unknown output field {key}"))?;
                (f, vec![self.expr(rhs)?])
            }
            [] if fields[0].name.is_empty() => (0, vec![self.expr(rhs)?]),
            [] if rhs.first() == Some(&buf.ty.as_str()) => {
                if pair(&rhs[1..], "(", ")")? + 2 != rhs.len() {
                    return Err("invalid struct constructor".into());
                }
                let args = arguments(&rhs[2..rhs.len() - 1]);
                (0, args.map(|a| self.expr(a)).collect::<Res<Vec<_>>>()?)
            }
            [] => {
                let v = self.value(rhs)?;
                if !v.iter().map(|p| &p.0).eq(self.layout[b].iter().map(|f| &f.name)) {
                    return Err("incompatible record fields".into());
                }
                (0, v.into_iter().map(|(_, x)| x).collect())
            }
            _ => return Err("invalid store target".into()),
        };
        if lhs.len() == end + 1 && values.len() != self.layout[b].len() {
            return Err("wrong field count in struct constructor".into());
        }
        for (f, value) in values.into_iter().enumerate() {
            let field = &self.layout[b][start + f];
            // Consecutive iterations update a local. Only its final value crosses the buffer boundary.
            if let Some(slot) = self.k.stores.iter().position(|st| st.buffer == b && st.offset == field.offset) {
                let temp = format!("_axk_out{slot}");
                if !in_loop || self.results[slot].2 != temp {
                    return Err("duplicate field store".into());
                }
                writeln!(self.body, "{temp} = {value}").unwrap();
                self.results[slot].1 = self.body.len();
                continue;
            }
            let slot = self.k.stores.len();
            if slot >= 64 {
                return Err("too many output fields".into());
            }
            let function = format!("_axk_{}_{slot}", self.k.name);
            self.k.stores.push(Store { buffer: b, offset: field.offset, width: field.width, function });
            let value = if in_loop {
                let temp = format!("_axk_out{slot}");
                writeln!(self.body, "{temp} := {value}").unwrap();
                temp
            } else {
                value
            };
            self.results.push((field.ty.clone(), self.body.len(), value));
        }
        Ok(())
    }
    fn block(&mut self, mut s: &[&str], depth: usize) -> Res<()> {
        if depth > 8 || s.len() + 1 > self.budget {
            return Err("kernel loop expansion budget exceeded".into());
        }
        self.budget -= s.len() + 1;
        while let Some((&key, rest)) = s.split_first() {
            if key == ";" {
                s = rest;
                continue;
            }
            if key == "for" {
                let [var, ":=", lo, ";", a, "<", hi, ";", b, "++", tail @ ..] = rest else {
                    return Err("expected for j := 0; j < N; j++ { ... }".into());
                };
                let lo = lo.parse::<usize>().map_err(|_| "loop bounds must be integers")?;
                let hi = positive(hi)?;
                let end = pair(tail, "{", "}")?;
                if a != var
                    || b != var
                    || hi <= lo
                    || hi - lo > 64
                    || name(var)? == self.id
                    || self.buffer(var).is_some()
                    || self.locals.contains_key(*var)
                {
                    return Err("invalid loop variable or bounds (1..64 iterations)".into());
                }
                let scope = self.locals.clone();
                for n in lo..hi {
                    let numeral = n.to_string();
                    let body: Vec<_> = tail[1..end]
                        .iter()
                        .enumerate()
                        .map(|(i, &t)| if t == *var && tail[i] != "." { numeral.as_str() } else { t })
                        .collect();
                    self.block(&body, depth + 1)?;
                    self.locals.clone_from(&scope);
                }
                s = &tail[end + 1..];
                continue;
            }
            name(key)?;
            let end = s.iter().position(|t| *t == ";").unwrap_or(s.len());
            let stmt = &s[..end];
            s = &s[end..];
            let at = stmt.iter().position(|t| matches!(*t, ":=" | "=")).ok_or_else(|| format!("expected assignment to {key}"))?;
            let rhs = &stmt[at + 1..];
            let decl = stmt[at] == ":=";
            if let Some(b) = self.buffer(key) {
                if decl {
                    return Err("cannot redeclare a buffer".into());
                }
                self.output(b, &stmt[1..at], rhs, depth > 0)?;
            } else if decl {
                if at != 1 || key == self.id || self.locals.contains_key(key) {
                    return Err(format!("invalid or duplicate local {key}"));
                }
                let mut zero = None;
                let mut values = if let ["[", n, "]", ty, "{", args @ .., "}"] = rhs {
                    let n = positive(n)?;
                    if n > 64 {
                        return Err("local arrays cannot exceed 64 elements".into());
                    }
                    width(ty)?;
                    zero = Some(match *ty {
                        "m" | "mm" | "s" => format!("0{ty}"),
                        "float" | "f32" => "0".into(),
                        _ => format!("{ty}(0)"),
                    });
                    let args = args.strip_suffix(&[","]).unwrap_or(args);
                    let v = arguments(args)
                        .enumerate()
                        .map(|(i, expr)| Ok((i.to_string(), self.expr(expr)?)))
                        .collect::<Res<Vec<_>>>()?;
                    if v.len() != n {
                        return Err(format!("expected {n} elements for {key}"));
                    }
                    v
                } else {
                    self.value(rhs)?
                };
                for (_, v) in &mut values {
                    let var = format!("_axk_v{}", self.serial);
                    self.serial += 1;
                    if let Some(zero) = &zero {
                        writeln!(self.body, "{var} := {zero}\n{var} = {v}").unwrap();
                    } else {
                        writeln!(self.body, "{var} := {v}").unwrap();
                    }
                    *v = var;
                }
                self.locals.insert(key.into(), values);
            } else {
                let target = self.expr(&stmt[..at])?;
                if !target.trim().starts_with("_axk_v") || !target.trim().bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    return Err(format!("invalid assignment to {key}"));
                }
                let value = self.expr(rhs)?;
                writeln!(self.body, "{target} = {value}").unwrap();
            }
            if self.body.len() > 2 << 20 {
                return Err("kernel expansion exceeds source limit".into());
            }
        }
        Ok(())
    }
}
