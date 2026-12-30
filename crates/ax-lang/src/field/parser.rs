//! Index top-level functions, then parse only those whose source bytes have changed.
use super::{Res, Ty, MAX_FUNCTIONS};
use std::collections::HashSet;

/// A kernel's reads become parameters (kernel/lift.rs).
const MAX_PARAMS: usize = 200;

pub(super) struct Function {
    pub source: String,
    pub params: Vec<(String, Ty)>,
    pub result: Ty,
    pub terms: Vec<Term>,
    pub body: Vec<Stmt>,
    pub calls: Vec<String>,
}
pub(super) enum Term {
    Number(f32, Ty, usize),
    Name(String, usize),
    Unary(String, usize, usize),
    Binary(String, usize, usize, usize),
    Call(String, Vec<usize>, usize),
    Swizzle(usize, String, usize),
}
pub(super) enum Stmt {
    Assign(String, bool, usize, usize),
    Return(usize, usize),
    If(usize, Vec<Stmt>, Vec<Stmt>, usize),
    For(String, usize, usize, Vec<Stmt>, usize),
}

impl Stmt {
    pub(super) fn line(&self) -> usize {
        match self {
            Self::Assign(.., line) | Self::Return(.., line) | Self::If(.., line) | Self::For(.., line) => *line,
        }
    }
}

fn ident(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}
fn next(s: &[u8], mut p: usize, line: &mut usize) -> usize {
    while p < s.len() {
        if s[p].is_ascii_whitespace() {
            *line += (s[p] == b'\n') as usize;
            p += 1;
        } else if s[p..].starts_with(b"//") {
            while p < s.len() && s[p] != b'\n' {
                p += 1
            }
        } else {
            break;
        }
    }
    p
}
pub(super) fn split(source: &str) -> Res<Vec<(&str, &str, usize)>> {
    let source = source.trim_start_matches('\u{feff}');
    if source.len() > 2 << 20 {
        return Err("source exceeds 2 MiB".into());
    }
    let s = source.as_bytes();
    let (mut p, mut line) = (0, 1);
    let mut out = Vec::new();
    while p < s.len() {
        p = next(s, p, &mut line);
        if p == s.len() {
            break;
        }
        if out.len() >= MAX_FUNCTIONS {
            return Err(format!("line {line}: too many functions"));
        }
        let (start, at) = (p, line);
        if !s[p..].starts_with(b"func") || !s.get(p + 4).is_some_and(u8::is_ascii_whitespace) {
            return Err(format!("line {line}: expected func"));
        }
        p = next(s, p + 4, &mut line);
        let key = p;
        if p == s.len() || !ident(s[p]) {
            return Err(format!("line {line}: expected function name"));
        }
        while p < s.len() && (ident(s[p]) || s[p].is_ascii_digit()) {
            p += 1
        }
        let name = &source[key..p];
        let mut level = 0;
        loop {
            if p == s.len() {
                return Err(format!("line {at}: {name}: unclosed function"));
            }
            match s[p] {
                b'/' if s[p..].starts_with(b"//") => {
                    p = next(s, p, &mut line);
                    continue;
                }
                b'\n' => line += 1,
                b'{' => level += 1,
                b'}' if level == 0 => return Err(format!("line {line}: unexpected closing brace")),
                b'}' => {
                    level -= 1;
                    if level == 0 {
                        p += 1;
                        break;
                    }
                }
                _ => (),
            }
            p += 1;
        }
        out.push((name, &source[start..p], at));
    }
    Ok(out)
}

fn lex(source: &str) -> Result<Vec<(&str, usize)>, (usize, String)> {
    let s = source.as_bytes();
    let (mut p, mut at, mut nest) = (0, 1, 0);
    let mut out = vec![];
    while p < s.len() {
        let line = at;
        p = next(s, p, &mut at);
        if p == s.len() {
            break;
        }
        if at != line && nest == 0 {
            out.push((";", line));
        }
        let start = p;
        let c = s[p];
        p += 1;
        if ident(c) {
            while p < s.len() && (ident(s[p]) || s[p].is_ascii_digit()) {
                p += 1
            }
        } else if c.is_ascii_digit() || (c == b'.' && s.get(p).is_some_and(u8::is_ascii_digit)) {
            while p < s.len() && (s[p].is_ascii_digit() || s[p] == b'.') {
                p += 1
            }
            if s.get(p).is_some_and(|n| matches!(n, b'e' | b'E')) {
                p += 1;
                if s.get(p).is_some_and(|n| matches!(n, b'+' | b'-')) {
                    p += 1
                }
                while p < s.len() && s[p].is_ascii_digit() {
                    p += 1
                }
            }
            while p < s.len() && s[p].is_ascii_alphabetic() {
                p += 1
            }
        } else if !c.is_ascii() {
            return Err((at, "non-ASCII token".into()));
        } else if c == b'(' {
            nest += 1
        } else if c == b')' {
            nest -= 1
        } else if p < s.len()
            && matches!((c, s[p]), (b':' | b'<' | b'>' | b'!' | b'=', b'=') | (b'+', b'+') | (b'&', b'&') | (b'|', b'|'))
        {
            p += 1
        }
        out.push((&source[start..p], at));
        if out.len() > 32768 {
            return Err((at, "function exceeds token budget".into()));
        }
    }
    Ok(out)
}

struct Parser<'a> {
    tokens: Vec<(&'a str, usize)>,
    pos: usize,
    terms: Vec<Term>,
    calls: Vec<&'a str>,
    // A bare name calls a parameterless function only if no local is visible at that use.
    bound: HashSet<&'a str>,
    bare: Vec<&'a str>,
}
impl<'a> Parser<'a> {
    // Store lines relative to the function so unchanged cached syntax can move in the document.
    fn line(&self) -> usize {
        self.tokens.get(self.pos).map_or(1, |token| token.1)
    }
    fn peek(&self) -> &'a str {
        self.tokens.get(self.pos).map_or("", |v| v.0)
    }
    fn take(&mut self) -> &'a str {
        let w = self.peek();
        self.pos += 1;
        w
    }
    fn eat(&mut self, w: &str) -> bool {
        if w == self.peek() {
            self.pos += 1;
            true
        } else {
            false
        }
    }
    fn expect(&mut self, w: &str) -> Res<()> {
        if self.eat(w) {
            Ok(())
        } else {
            Err(format!("expected {w}, got '{}'", self.take()))
        }
    }
    fn name(&mut self) -> Res<&'a str> {
        let s = self.take();
        if !s.as_bytes().first().is_some_and(|b| ident(*b)) {
            Err(format!("expected a name, got '{s}'"))
        } else {
            Ok(s)
        }
    }
    fn emit(&mut self, term: Term) -> usize {
        self.terms.push(term);
        self.terms.len() - 1
    }
    fn expr(&mut self, prec: usize, d: usize) -> Res<usize> {
        if d > 48 {
            return Err("expression too deep".into());
        }
        let line = self.line();
        let w = self.take();
        let mut left = match w {
            "(" => {
                let a = self.expr(0, d + 1)?;
                self.expect(")")?;
                a
            }
            "-" | "+" | "!" => {
                let a = self.expr(7, d + 1)?;
                self.emit(Term::Unary(w.into(), a, line))
            }
            "true" | "false" => self.emit(Term::Number((w == "true") as i32 as f32, super::BOOL, line)),
            _ if w.as_bytes().first().is_some_and(|b| ident(*b)) => {
                if self.eat("(") {
                    let mut args = Vec::new();
                    if !self.eat(")") {
                        loop {
                            args.push(self.expr(0, d + 1)?);
                            if self.eat(")") {
                                break;
                            }
                            self.expect(",")?;
                        }
                    }
                    if Ty::parse(w).is_err() && !super::lower::builtin(w) {
                        self.calls.push(w)
                    }
                    self.emit(Term::Call(w.into(), args, line))
                } else {
                    if !self.bound.contains(w) {
                        self.bare.push(w);
                    }
                    self.emit(Term::Name(w.into(), line))
                }
            }
            _ => {
                let (raw, unit, scale) = if let Some(v) = w.strip_suffix("mm") {
                    (v, super::LENGTH, 1.)
                } else if let Some(v) = w.strip_suffix("m") {
                    (v, super::LENGTH, 1000.)
                } else if let Some(v) = w.strip_suffix("s") {
                    (v, super::TIME, 1.)
                } else {
                    (w, super::FLOAT, 1.)
                };
                let x = raw.parse::<f32>().map_err(|_| format!("expected expression, got '{w}'"))? * scale;
                if !x.is_finite() {
                    return Err("non-finite literal".into());
                }
                self.emit(Term::Number(x, unit, line))
            }
        };
        loop {
            if self.eat(".") {
                let line = self.line();
                let field = self.name()?;
                left = self.emit(Term::Swizzle(left, field.into(), line));
                continue;
            }
            let priority = match self.peek() {
                "||" => 1,
                "&&" => 2,
                "==" | "!=" => 3,
                "<" | ">" | "<=" | ">=" => 4,
                "+" | "-" => 5,
                "*" | "/" | "%" => 6,
                _ => break,
            };
            if priority < prec {
                break;
            }
            let line = self.line();
            let op = self.take();
            let right = self.expr(priority + 1, d + 1)?;
            left = self.emit(Term::Binary(op.into(), left, right, line));
        }
        Ok(left)
    }
    fn block(&mut self, d: usize) -> Res<Vec<Stmt>> {
        if d > 16 {
            return Err("block too deep".into());
        }
        self.expect("{")?;
        let mut body = Vec::new();
        let mut locals = Vec::new();
        loop {
            while self.eat(";") {}
            if self.eat("}") {
                break;
            }
            let line = self.line();
            let name = self.name()?;
            let stmt = match name {
                "return" => Stmt::Return(self.expr(0, 0)?, line),
                "if" => {
                    let pred = self.expr(0, 0)?;
                    let a = self.block(d + 1)?;
                    let b = if self.eat("else") { self.block(d + 1)? } else { vec![] };
                    Stmt::If(pred, a, b, line)
                }
                "for" => {
                    let key = self.name()?;
                    self.expect(":=")?;
                    let a = self.bound()?;
                    self.expect(";")?;
                    self.expect(key)?;
                    self.expect("<")?;
                    let b = self.bound()?;
                    self.expect(";")?;
                    self.expect(key)?;
                    self.expect("++")?;
                    if b.saturating_sub(a) > 4096 {
                        return Err("loop exceeds 4096 iterations".into());
                    }
                    let fresh = self.bound.insert(key);
                    let inner = self.block(d + 1)?;
                    if fresh {
                        self.bound.remove(key);
                    }
                    Stmt::For(key.into(), a, b, inner, line)
                }
                "true" | "false" | "func" | "else" => return Err(format!("reserved name {name}")),
                _ => {
                    let declare = self.eat(":=");
                    if !declare {
                        self.expect("=")?
                    }
                    let value = self.expr(0, 0)?;
                    if declare && self.bound.insert(name) {
                        locals.push(name);
                    }
                    Stmt::Assign(name.into(), declare, value, line)
                }
            };
            body.push(stmt);
            if !self.eat(";") && self.peek() != "}" {
                return Err(format!("expected newline or semicolon before '{}'", self.take()));
            }
        }
        for name in locals {
            self.bound.remove(name);
        }
        Ok(body)
    }
    fn bound(&mut self) -> Res<usize> {
        self.take().parse::<u16>().map(usize::from).map_err(|_| "loop bounds require nonnegative integer literals".into())
    }
    fn function(&mut self, source: &str) -> Res<Function> {
        self.expect("func")?;
        let name = self.name()?;
        if super::lower::builtin(name) || Ty::parse(name).is_ok() {
            return Err(format!("reserved function name {name}"));
        }
        self.expect("(")?;
        let mut params = Vec::new();
        if !self.eat(")") {
            loop {
                let mut group = vec![self.name()?];
                while self.eat(",") {
                    group.push(self.name()?)
                }
                let ty = Ty::parse(self.name()?)?;
                for key in group {
                    if params.iter().any(|(k, _)| k == key) {
                        return Err(format!("duplicate parameter {key}"));
                    }
                    if matches!(key, "true" | "false" | "return" | "for" | "if" | "else" | "func") {
                        return Err(format!("reserved parameter {key}"));
                    }
                    params.push((key.to_string(), ty));
                    self.bound.insert(key);
                    if params.len() > MAX_PARAMS {
                        return Err("too many parameters".into());
                    }
                }
                if self.eat(")") {
                    break;
                }
                self.expect(",")?;
            }
        }
        let result = Ty::parse(self.name()?)?;
        let body = self.block(0)?;
        // Keep the existing dependency order for the shader writer.
        let mut seen = HashSet::new();
        let calls = self.calls.drain(..).chain(self.bare.drain(..)).filter(|k| seen.insert(*k)).map(str::to_owned).collect();
        Ok(Function {
            source: source.into(),
            params,
            result,
            body,
            terms: std::mem::take(&mut self.terms),
            calls,
        })
    }
}

pub(super) fn parse(body: &str) -> Result<Function, (usize, String)> {
    let mut p = Parser { tokens: lex(body)?, pos: 0, terms: Vec::new(), calls: Vec::new(), bound: HashSet::new(), bare: Vec::new() };
    p.function(body).map_err(|e| {
        let token = p.tokens.get(p.pos.saturating_sub(1)).or_else(|| p.tokens.last());
        (token.map_or(1, |t| t.1), e)
    })
}
