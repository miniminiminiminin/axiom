//! Lift one-dimensional buffer kernels into typed pure functions, one per disjoint output field.
use super::{Res, Ty};
use std::collections::HashSet;
mod lift;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Module {
    /// Original non-kernel declarations and generated field functions, ready for graph parsing.
    pub source: String,
    pub structs: Vec<Struct>,
    pub kernels: Vec<Kernel>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Struct {
    pub name: String,
    pub fields: Vec<Field>,
    pub width: usize,
}
/// Widths and offsets count consecutive f32 values. No host or shader ABI padding.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub name: String,
    pub ty: String,
    pub offset: usize,
    pub width: usize,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Kernel {
    pub name: String,
    pub buffers: Vec<Buffer>,
    pub loads: Vec<Load>,
    pub stores: Vec<Store>,
    pub rows: Vec<Row>,
}
/// A row that has to be worked out, also from what other buffers hold: a function of the invocation ID and the first `loads` reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub function: String,
    pub loads: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Buffer {
    pub name: String,
    pub ty: String,
    pub width: usize,
    pub len: Option<usize>,
    pub write: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Index {
    Relative(i32),
    Absolute(usize),
    Div(usize),
    Mod(usize),
    /// Worked out by `Kernel::rows`; what lies outside the buffer means its nearest end.
    At(usize),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Load {
    pub buffer: usize,
    pub index: Index,
    pub offset: usize,
    pub width: usize,
}
/// Store function inputs are the invocation ID as float, followed by all Kernel::loads in order.
/// The write index is always the invocation ID. Aliasing between buffers is forbidden at binding.
#[derive(Clone, Debug, PartialEq)]
pub struct Store {
    pub buffer: usize,
    pub offset: usize,
    pub width: usize,
    pub function: String,
}

fn name(s: &str) -> Res<&str> {
    if s.len() <= 128
        && s.as_bytes().first().is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && !s.starts_with("_axk_")
        && !matches!(s, "true" | "false" | "return" | "for" | "if" | "else" | "func" | "kernel" | "struct")
    {
        Ok(s)
    } else {
        Err(format!("expected non-reserved name, got '{s}'"))
    }
}
fn width(ty: &str) -> Res<usize> {
    let t = Ty::parse(ty)?;
    if t.n > 4 || t.matrix || t.pred {
        return Err(format!("unsupported buffer element {ty}"));
    }
    Ok(t.n)
}

fn pair(s: &[&str], open: &str, close: &str) -> Res<usize> {
    if s.first().copied() != Some(open) {
        return Err(format!("expected {open}"));
    }
    let mut depth = 0;
    for (i, &t) in s.iter().enumerate() {
        if t == open {
            depth += 1;
        }
        if t == close {
            depth -= 1;
            if depth == 0 {
                return Ok(i);
            }
        }
    }
    Err(format!("missing {close}"))
}

fn fields(s: &[&str]) -> Res<Vec<Field>> {
    let mut out: Vec<Field> = Vec::new();
    let mut offset = 0;
    for field in s.split(|s| matches!(*s, "," | ";")).filter(|v| !v.is_empty()) {
        let &[key, ty] = field else { return Err("expected field name and type".into()) };
        name(key)?;
        if out.len() >= 32 || out.iter().any(|f| f.name == key) {
            return Err(format!("too many or duplicate fields: {key}"));
        }
        let width = width(ty)?;
        out.push(Field { name: key.into(), ty: ty.into(), offset, width });
        offset += width;
    }
    if out.is_empty() {
        return Err("empty struct".into());
    }
    Ok(out)
}

// The outer scan leaves functions, quoted asset paths, graph nodes and dispatch bindings untouched.
// Tokenize only the new declarations; numerical expressions still use the shared field parser.
fn declaration(raw: &str) -> Res<(Vec<&str>, usize)> {
    let bytes = raw.as_bytes();
    let (mut pos, mut braces, mut parens) = (0, 0i32, 0i32);
    let mut terms = vec![];
    let mut array_depth = None;
    while pos < bytes.len() {
        let start = pos;
        let b = bytes[pos];
        pos += 1;
        if b == b'/' && bytes.get(pos) == Some(&b'/') {
            while pos < bytes.len() && bytes[pos] != b'\n' {
                pos += 1
            }
            continue;
        }
        if b.is_ascii_whitespace() {
            if b == b'\n' && parens == 0 && braces > 0 && array_depth.is_none() && terms.last() != Some(&";") {
                terms.push(";");
            }
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            while pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
                pos += 1
            }
        } else if b.is_ascii_digit() || (b == b'.' && bytes.get(pos).is_some_and(u8::is_ascii_digit)) {
            while pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'.') {
                pos += 1
            }
            if matches!(bytes.get(pos), Some(b'e' | b'E')) {
                pos += 1;
                if matches!(bytes.get(pos), Some(b'+' | b'-')) {
                    pos += 1
                }
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1
                }
            }
            while pos < bytes.len() && bytes[pos].is_ascii_alphabetic() {
                pos += 1
            }
        } else if !b.is_ascii() {
            return Err("non-ASCII token in kernel".into());
        } else if pos < bytes.len()
            && matches!((b, bytes[pos]), (b':' | b'<' | b'>' | b'=' | b'!', b'=') | (b'+', b'+') | (b'&', b'&') | (b'|', b'|'))
        {
            pos += 1
        }
        let term = &raw[start..pos];
        if term.len() > 128 {
            return Err("kernel token longer than 128 bytes".into());
        }
        if term.starts_with("_axk_") {
            return Err("reserved kernel prefix _axk_".into());
        }
        terms.push(term);
        match b {
            b'(' => parens += 1,
            b')' => parens -= 1,
            b'{' => {
                braces += 1;
                if terms.len() >= 3 && terms[terms.len() - 3] == "]" {
                    array_depth = Some(braces);
                }
            }
            b'}' => {
                if array_depth == Some(braces) {
                    array_depth = None;
                }
                braces -= 1;
                if braces == 0 && parens == 0 {
                    return Ok((terms, pos));
                }
            }
            _ => (),
        }
        if terms.len() > 32768 || !(0..=64).contains(&braces) || !(0..=64).contains(&parens) {
            return Err("kernel token or nesting limit exceeded".into());
        }
    }
    Err("unterminated kernel or struct".into())
}

impl Module {
    pub fn parse(source: &str) -> Res<Self> {
        let mut faults = vec![];
        let m = Self::parse_all(source, &mut faults)?;
        faults.into_iter().next().map_or(Ok(m), Err)
    }
    /// Go on after a kernel that is wrong, and tell of all of them.
    pub fn parse_all(source: &str, faults: &mut Vec<String>) -> Res<Self> {
        if source.len() > 2 << 20 {
            return Err("source exceeds 2 MiB".into());
        }
        let source = source.trim_start_matches('\u{feff}');
        let mut module = Self::default();
        let mut kernels = vec![];
        let mut names = HashSet::new();
        let mut level = 0i32;
        let (mut pos, mut mark, mut line) = (0, 0, 1);
        let bytes = source.as_bytes();
        while pos < bytes.len() {
            match bytes[pos] {
                b'/' if bytes.get(pos + 1) == Some(&b'/') => {
                    while pos < bytes.len() && bytes[pos] != b'\n' {
                        pos += 1
                    }
                    continue;
                }
                b'"' => {
                    pos += 1;
                    while pos < bytes.len() && !matches!(bytes[pos], b'"' | b'\n') {
                        pos += 1
                    }
                    if bytes.get(pos) == Some(&b'"') {
                        pos += 1
                    }
                    continue;
                }
                b'{' => level += 1,
                b'}' => level -= 1,
                b'\n' => line += 1,
                b'k' | b's'
                    if level == 0
                        && (pos == 0 || bytes[pos - 1].is_ascii_whitespace() || bytes[pos - 1] == b'}')
                        && (bytes[pos..].starts_with(b"kernel") || bytes[pos..].starts_with(b"struct"))
                        && bytes.get(pos + 6).is_some_and(u8::is_ascii_whitespace) =>
                {
                    let (tokens, n) = declaration(&source[pos..]).map_err(|e| format!("line {line}: {e}"))?;
                    let key = name(tokens.get(1).ok_or("missing name")?)?;
                    if names.len() >= 1024 || !names.insert(key) {
                        return Err(format!("line {line}: too many or duplicate declarations: {key}"));
                    }
                    if tokens[0] == "struct" {
                        if tokens.get(2) != Some(&"{") || Ty::parse(key).is_ok() {
                            return Err(format!("line {line}: invalid struct {key}"));
                        }
                        let fields =
                            fields(&tokens[3..tokens.len() - 1]).map_err(|e| format!("struct {key} (line {line}): {e}"))?;
                        module.structs.push(Struct { name: key.into(), width: fields.iter().map(|f| f.width).sum(), fields });
                    } else {
                        kernels.push((line, tokens));
                    }
                    module.source.push_str(&source[mark..pos]);
                    for &b in &bytes[pos..pos + n] {
                        if b == b'\n' {
                            line += 1;
                            module.source.push('\n');
                        } else {
                            module.source.push(' ');
                        }
                    }
                    pos += n;
                    if bytes.get(pos) == Some(&b';') {
                        pos += 1;
                    }
                    mark = pos;
                    continue;
                }
                _ => (),
            }
            pos += 1;
        }
        module.source.push_str(&source[mark..]);
        for (line, tokens) in kernels {
            match lift::kernel(&tokens, &module.structs, &mut module.source) {
                Ok(k) => module.kernels.push(k),
                Err(e) => faults.push(format!("line {line}: kernel {}: {e}", tokens[1])),
            }
        }
        Ok(module)
    }
}

#[cfg(test)]
mod tests;
