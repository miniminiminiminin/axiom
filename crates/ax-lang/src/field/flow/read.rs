//! The words of a module as a tree. Everything the older readers take is taken here and means the same; what is new is `const`, `enum`,
//! structs and arrays as values, whole numbers, functions for any type, `while`, `match`, `break`, `continue` and branches in kernels.
use std::fmt::Write;

/// Line and column, both from 1.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct Spot {
    pub line: u32,
    pub column: u32,
}

/// Something that is wrong, or only looks it.
#[derive(Clone, Debug, PartialEq)]
pub struct Fault {
    pub at: Spot,
    pub says: String,
    pub help: String,
    pub grave: bool,
}
impl Fault {
    pub fn new(at: Spot, says: impl Into<String>) -> Fault {
        Fault { at, says: says.into(), help: String::new(), grave: true }
    }
    pub fn help(mut self, help: impl Into<String>) -> Fault {
        self.help = help.into();
        self
    }
    /// With the line it is on and a mark under the place. `place` gives the file and the line there of a line of `text`.
    pub fn told(&self, text: &str, place: &dyn Fn(u32) -> String) -> String {
        let mut out = format!("{}:{}: {}{}", place(self.at.line), self.at.column, if self.grave { "" } else { "note: " }, self.says);
        if let Some(line) = text.lines().nth(self.at.line.saturating_sub(1) as usize).filter(|l| !l.trim().is_empty()) {
            let before: String = line.chars().take(self.at.column.saturating_sub(1) as usize).map(|c| if c == '\t' { '\t' } else { ' ' }).collect();
            write!(out, "\n    {}\n    {before}^", line.trim_end()).unwrap();
        }
        if !self.help.is_empty() {
            write!(out, "\n    {}", self.help).unwrap();
        }
        out
    }
}
type Res<T> = Result<T, Fault>;

#[derive(Clone, Debug, PartialEq)]
pub enum TypeName {
    Named(String, Spot),
    List(Box<Expr>, Box<TypeName>),
    Buffer(Box<TypeName>, Option<Box<Expr>>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub at: Spot,
    pub is: Is,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Is {
    /// The number, its unit as the exponents of length and time, and whether it was written without a point.
    Number(f32, [i16; 2], Option<i64>),
    Truth(bool),
    Name(String),
    Unary(char, Box<Expr>),
    Binary(&'static str, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    /// `a.b`: a field, components of a vector, or a word of an enum.
    Member(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    /// `[4]float{...}` or `[]float{...}` (last flag marks an omitted outer length). Without anything in it, all is 0.
    List(TypeName, Vec<Expr>, bool),
    /// `Fighter{health: 100, at: p}`. What is not said is 0.
    Record(String, Vec<(String, Expr)>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Stmt {
    pub at: Spot,
    pub does: Does,
}
#[derive(Clone, Debug, PartialEq)]
pub enum Does {
    /// `x := e`, or `var x T = e`.
    Let(String, Option<TypeName>, Option<Expr>),
    /// `place = e`, or `place += e`.
    Set(Expr, Option<&'static str>, Expr),
    Return(Option<Expr>),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    /// `for i := a; i < b; i++`, whose i is a number, or `for i in a..b`, whose i is whole.
    Count { name: String, from: Expr, to: Expr, most: Option<Expr>, whole: bool, body: Vec<Stmt> },
    While { test: Expr, most: Expr, body: Vec<Stmt> },
    Match { on: Expr, arms: Vec<(Vec<Expr>, Vec<Stmt>)>, other: Option<Vec<Stmt>> },
    Break,
    Continue,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub at: Spot,
    pub name: String,
    pub ty: TypeName,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Func {
    pub at: Spot,
    pub name: String,
    pub any: Vec<String>,
    pub params: Vec<Param>,
    /// A kernel gives nothing.
    pub result: Option<TypeName>,
    pub body: Vec<Stmt>,
    /// Every name in it.
    pub names: Vec<String>,
    /// The older reader cannot read a call written with its first argument on the left.
    pub chained: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Record {
    pub at: Spot,
    pub name: String,
    pub fields: Vec<Param>,
    /// `a, b vec3` in one go, which the older reader does not know in a struct.
    pub grouped: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Choice {
    pub at: Spot,
    pub name: String,
    pub words: Vec<(String, Spot)>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Constant {
    pub at: Spot,
    pub name: String,
    pub value: Expr,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tree {
    pub functions: Vec<Func>,
    pub kernels: Vec<Func>,
    pub records: Vec<Record>,
    pub choices: Vec<Choice>,
    pub constants: Vec<Constant>,
    /// What each component of a dial stands at, by its place among all of them.
    pub dials: Vec<(u16, f32)>,
    /// Every declaration: its name, where it begins and where it ends.
    pub spans: Vec<(String, Spot, Spot)>,
    /// Names of declarations that could not be read: whoever calls one is not wrong for it.
    pub broken: Vec<String>,
}

/// The newer words (`var while match break continue in most enum const`) mean something only where they begin it, for modules had them as names before.
const RESERVED: [&str; 9] = ["true", "false", "return", "for", "if", "else", "func", "kernel", "struct"];
const SIGNS: [&str; 44] = [
    ":=", "<=", ">=", "==", "!=", "++", "&&", "||", "+=", "-=", "*=", "/=", "%=", "..", "+", "-", "*", "/", "%", "<", ">", "=", "!", "(", ")", "{", "}", "[", "]", ",", ";", ":", ".", "&", "|", "^", "~", "?", "@", "#", "$", "'", "\\", "`",
];
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Token<'a> {
    pub word: &'a str,
    pub at: Spot,
}

/// Words, numbers and signs. A line's end is a `;`, but not between brackets and not after a sign that waits for more.
pub fn words(text: &str) -> Res<Vec<Token<'_>>> {
    let s = text.as_bytes();
    let mut out: Vec<Token> = vec![];
    let (mut p, mut line, mut begins, mut nest) = (0, 1u32, 0, 0i32);
    while p < s.len() {
        let at = Spot { line, column: (p - begins) as u32 + 1 };
        let c = s[p];
        if c == b'\n' {
            let waits = |w: &str| matches!(w, ";" | "," | "=" | ":=" | "+" | "-" | "*" | "/" | "%" | "&&" | "||" | "==" | "!=" | "<" | "<=" | ">=");
            if nest <= 0 && out.last().is_some_and(|t| !waits(t.word)) {
                out.push(Token { word: ";", at });
            }
            line += 1;
            p += 1;
            begins = p;
            continue;
        }
        if c.is_ascii_whitespace() || text[p..].starts_with('\u{feff}') {
            p += if c.is_ascii() { 1 } else { 3 };
            continue;
        }
        if s[p..].starts_with(b"//") {
            p += s[p..].iter().position(|b| *b == b'\n').unwrap_or(s.len() - p);
            continue;
        }
        let from = p;
        let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
        if c == b'"' {
            // Graph arguments are single-line text. Their semicolons separate joint angles, not declarations.
            p += 1;
            while p < s.len() && !matches!(s[p], b'"' | b'\n' | b'\r') {
                p += 1;
            }
            if s.get(p) != Some(&b'"') {
                return Err(Fault::new(at, "unterminated quoted text"));
            }
            p += 1;
        } else if c.is_ascii_digit() || c == b'.' && s.get(p + 1).is_some_and(u8::is_ascii_digit) {
            // Keep 0..4, 2.max(x) and 1.5.max(x) separate, but permit 2. and 2.e3.
            while p < s.len() && (s[p].is_ascii_digit() || s[p] == b'.' && s.get(p + 1) != Some(&b'.')) {
                if s[p] == b'.' && s.get(p+1).is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_') {
                    let mut end = p+1;
                    while end < s.len() && ident(s[end]) { end+=1; }
                    if s.get(end) == Some(&b'(') { break; }
                }
                p += 1
            }
            if s.get(p).is_some_and(|c| matches!(c, b'e' | b'E')) && s.get(p + 1).is_some_and(|c| c.is_ascii_digit() || matches!(c, b'+' | b'-')) {
                p += 2;
                while p < s.len() && s[p].is_ascii_digit() {
                    p += 1
                }
            }
            while p < s.len() && s[p].is_ascii_alphabetic() {
                p += 1
            }
        } else if ident(c) {
            while p < s.len() && ident(s[p]) {
                p += 1
            }
        } else if !c.is_ascii() {
            return Err(Fault::new(at, "non-ASCII token").help("words outside a `//` note are written in plain letters"));
        } else {
            let sign = SIGNS.iter().find(|w| s[p..].starts_with(w.as_bytes())).ok_or_else(|| Fault::new(at, "a character that means nothing here"))?;
            p += sign.len();
            nest += matches!(*sign, "(" | "[") as i32 - matches!(*sign, ")" | "]") as i32;
        }
        if out.len() >= 1 << 20 {
            return Err(Fault::new(at, "more than a million words"));
        }
        out.push(Token { word: &text[from..p], at });
    }
    Ok(out)
}

struct Reader<'a> {
    of: Vec<Token<'a>>,
    at: usize,
    dials: Vec<(u16, f32)>,
}

/// Every function, kernel, struct, enum and constant there is. A declaration that is wrong does not hide the ones after it.
pub fn read(text: &str, faults: &mut Vec<Fault>) -> Tree {
    let mut tree = Tree::default();
    let of = match words(text) {
        Ok(w) => w,
        Err(e) => {
            faults.push(e);
            return tree;
        }
    };
    let mut r = Reader { of, at: 0, dials: vec![] };
    loop {
        while r.eat(";") {}
        if r.at >= r.of.len() {
            tree.dials = r.dials;
            return tree;
        }
        let from = r.at;
        if let Err(e) = r.declaration(&mut tree) {
            faults.push(e);
            tree.broken.extend(r.of.get(from + 1).map(|t| t.word.to_string()));
            r.skip(from);
        } else if let (Some(name), Some(last)) = (r.of.get(from + 1), r.of.get(r.at - 1)) {
            let end = Spot { column: last.at.column + last.word.len() as u32, ..last.at };
            tree.spans.push((name.word.into(), r.of[from].at, end));
        }
    }
}

fn starts_name(w: &str) -> bool {
    w.as_bytes().first().is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_')
}

impl<'a> Reader<'a> {
    fn spot(&self) -> Spot {
        self.of.get(self.at).or(self.of.last()).map_or(Spot { line: 1, column: 1 }, |t| t.at)
    }
    fn peek(&self) -> &'a str {
        self.word(0)
    }
    fn word(&self, k: usize) -> &'a str {
        self.of.get(self.at + k).map_or("", |t| t.word)
    }
    fn take(&mut self) -> &'a str {
        let w = self.peek();
        self.at += 1;
        w
    }
    fn eat(&mut self, w: &str) -> bool {
        let yes = self.at < self.of.len() && self.peek() == w;
        self.at += yes as usize;
        yes
    }
    fn expect(&mut self, w: &str) -> Res<()> {
        if self.eat(w) {
            return Ok(());
        }
        let got = if self.peek() == ";" { "the end of the line" } else if self.at >= self.of.len() { "the end of the file" } else { self.peek() };
        Err(Fault::new(self.spot(), format!("expected `{w}`, got {got}")))
    }
    fn name(&mut self) -> Res<String> {
        let (w, at) = (self.peek(), self.spot());
        if !starts_name(w) {
            return Err(Fault::new(at, format!("expected a name, got `{w}`")));
        }
        if RESERVED.contains(&w) {
            return Err(Fault::new(at, format!("`{w}` is a word of the language")));
        }
        self.at += 1;
        Ok(w.into())
    }
    fn lines(&mut self) {
        while self.eat(";") {}
    }
    /// Past a declaration that could not be read: to the brace that closes it, or the end of its line.
    fn skip(&mut self, from: usize) {
        self.at = from;
        let mut deep = 0i32;
        while self.at < self.of.len() {
            match self.take() {
                "{" => deep += 1,
                "}" => {
                    deep -= 1;
                    if deep <= 0 {
                        return;
                    }
                }
                ";" if deep == 0 => return,
                _ => (),
            }
        }
    }

    fn declaration(&mut self, tree: &mut Tree) -> Res<()> {
        let at = self.spot();
        match self.take() {
            "module" | "node" => {
                while self.at < self.of.len() && self.peek() != ";" {
                    self.at += 1
                }
            }
            "func" => tree.functions.push(self.function(at, false)?),
            "kernel" => tree.kernels.push(self.function(at, true)?),
            "const" => {
                let name = self.name()?;
                self.expect("=")?;
                tree.constants.push(Constant { at, name, value: self.expr(0, 0)? });
            }
            "struct" => {
                let name = self.name()?;
                self.expect("{")?;
                let mut fields: Vec<Param> = vec![];
                let mut grouped = false;
                loop {
                    while self.eat(";") || self.eat(",") {}
                    if self.eat("}") {
                        break;
                    }
                    let first = fields.len();
                    // `a, b vec3` or `a vec3, b vec3`: a name without a type has that of the next one.
                    loop {
                        let at = self.spot();
                        fields.push(Param { at, name: self.name()?, ty: TypeName::Named(String::new(), at) });
                        if !self.eat(",") {
                            break;
                        }
                    }
                    let ty = self.type_name(0)?;
                    grouped |= fields.len() > first + 1;
                    fields[first..].iter_mut().for_each(|f| f.ty = ty.clone());
                }
                if fields.is_empty() {
                    return Err(Fault::new(at, format!("struct {name} has no fields")));
                }
                tree.records.push(Record { at, name, fields, grouped });
            }
            "enum" => {
                let name = self.name()?;
                self.expect("{")?;
                let mut words = vec![];
                loop {
                    while self.eat(";") || self.eat(",") {}
                    if self.eat("}") {
                        break;
                    }
                    let at = self.spot();
                    words.push((self.name()?, at));
                }
                if words.is_empty() {
                    return Err(Fault::new(at, format!("enum {name} has no words")));
                }
                tree.choices.push(Choice { at, name, words });
            }
            w => return Err(Fault::new(at, format!("`{w}` begins nothing here")).help("a module is made of func, kernel, struct, enum, const, dial, buffer, dispatch, gather, state, mesh and places")),
        }
        Ok(())
    }
    fn function(&mut self, at: Spot, kernel: bool) -> Res<Func> {
        let begins = self.at;
        let name = self.name()?;
        let mut any = vec![];
        if self.eat("<") {
            loop {
                any.push(self.name()?);
                if self.eat(">") {
                    break;
                }
                self.expect(",")?;
            }
        }
        self.expect("(")?;
        let mut params: Vec<Param> = vec![];
        let mut open = 0;
        while !self.eat(")") {
            let at = self.spot();
            params.push(Param { at, name: self.name()?, ty: TypeName::Named(String::new(), at) });
            if self.peek() != "," && self.peek() != ")" {
                let ty = self.type_name(0)?;
                params[open..].iter_mut().for_each(|p| p.ty = ty.clone());
                open = params.len();
            }
            if self.peek() != ")" {
                self.expect(",")?;
            }
        }
        if let Some(p) = params.get(open) {
            return Err(Fault::new(p.at, format!("`{}` has no type", p.name)));
        }
        let result = if kernel { None } else { Some(self.type_name(0)?) };
        self.lines();
        let body = self.block(0)?;
        let mut names: Vec<String> = vec![];
        for t in &self.of[begins..self.at] {
            if starts_name(t.word) && !names.iter().any(|n| n == t.word) {
                names.push(t.word.into());
            }
        }
        let chained = self.of[begins..self.at].windows(3).any(|w| w[0].word == "." && w[2].word == "(" || w[0].word == ";" && w[1].word == ".");
        Ok(Func { at, name, any, params, result, body, names, chained })
    }
    fn type_name(&mut self, deep: usize) -> Res<TypeName> {
        if deep > 64 {
            return Err(Fault::new(self.spot(), "a type within a type within a type too often"));
        }
        if self.eat("[") {
            let many = self.expr(0, deep + 1)?;
            self.expect("]")?;
            return Ok(TypeName::List(Box::new(many), Box::new(self.type_name(deep + 1)?)));
        }
        let at = self.spot();
        let name = self.name()?;
        if name == "Buffer" {
            self.expect("<")?;
            let of = self.type_name(deep + 1)?;
            // Closed by `>` whatever the number is, so it is a plain one or a name.
            let many = if self.eat(",") { Some(Box::new(self.expr(7, deep + 1)?)) } else { None };
            self.expect(">")?;
            return Ok(TypeName::Buffer(Box::new(of), many));
        }
        Ok(TypeName::Named(name, at))
    }

    fn block(&mut self, deep: usize) -> Res<Vec<Stmt>> {
        if deep > 32 {
            return Err(Fault::new(self.spot(), "block too deep"));
        }
        self.expect("{")?;
        let mut out = vec![];
        loop {
            self.lines();
            if self.eat("}") {
                return Ok(out);
            }
            if self.at >= self.of.len() {
                return Err(Fault::new(self.spot(), "expected `}`, got the end of the file"));
            }
            out.push(self.statement(deep)?);
            if self.peek() != "}" && self.peek() != ";" {
                return Err(Fault::new(self.spot(), format!("expected newline or semicolon before '{}'", self.peek())));
            }
        }
    }
    fn statement(&mut self, deep: usize) -> Res<Stmt> {
        let at = self.spot();
        let new = !matches!(self.word(1), ":=" | "=" | "." | "[" | "+=" | "-=" | "*=" | "/=" | "%=");
        let does = match self.peek() {
            "return" => {
                self.at += 1;
                Does::Return(if matches!(self.peek(), ";" | "}") { None } else { Some(self.expr(0, 0)?) })
            }
            "break" if new => {
                self.at += 1;
                Does::Break
            }
            "continue" if new => {
                self.at += 1;
                Does::Continue
            }
            "if" => {
                self.at += 1;
                let test = self.expr(0, 0)?;
                let yes = self.block(deep + 1)?;
                let other = {
                    // `else` may stand on a line of its own.
                    let back = self.at;
                    self.lines();
                    let is = self.eat("else");
                    if !is {
                        self.at = back;
                    }
                    is
                };
                let no = if !other {
                    vec![]
                } else if self.peek() == "if" {
                    vec![self.statement(deep + 1)?]
                } else {
                    self.block(deep + 1)?
                };
                Does::If(test, yes, no)
            }
            "for" => {
                self.at += 1;
                let name = self.name()?;
                let (from, to, whole) = if self.eat("in") {
                    let from = self.expr(5, 0)?;
                    self.expect("..")?;
                    (from, self.expr(5, 0)?, true)
                } else {
                    self.expect(":=")?;
                    let from = self.expr(5, 0)?;
                    self.expect(";")?;
                    self.same(&name)?;
                    self.expect("<")?;
                    let to = self.expr(5, 0)?;
                    self.expect(";")?;
                    self.same(&name)?;
                    self.expect("++")?;
                    (from, to, false)
                };
                let most = if self.eat("most") { Some(self.expr(5, 0)?) } else { None };
                Does::Count { name, from, to, most, whole, body: self.block(deep + 1)? }
            }
            "while" if new => {
                self.at += 1;
                let test = self.expr(0, 0)?;
                if self.peek() != "most" {
                    return Err(Fault::new(self.spot(), "a `while` says how often at `most`").help("while far > 0.01 most 64 { ... }: a card takes itself back from a loop that never ends"));
                }
                self.at += 1;
                let most = self.expr(5, 0)?;
                Does::While { test, most, body: self.block(deep + 1)? }
            }
            "match" if new => {
                self.at += 1;
                let on = self.expr(0, 0)?;
                self.expect("{")?;
                let (mut arms, mut other) = (vec![], None);
                loop {
                    self.lines();
                    if self.eat("}") {
                        break;
                    }
                    if self.eat("else") {
                        if other.replace(self.block(deep + 1)?).is_some() {
                            return Err(Fault::new(at, "two `else` in one `match`"));
                        }
                        continue;
                    }
                    let mut of = vec![self.expr(0, 0)?];
                    while self.eat(",") {
                        of.push(self.expr(0, 0)?);
                    }
                    arms.push((of, self.block(deep + 1)?));
                }
                Does::Match { on, arms, other }
            }
            "var" if new => {
                self.at += 1;
                let name = self.name()?;
                let ty = if self.peek() == "=" { None } else { Some(self.type_name(0)?) };
                let value = if self.eat("=") { Some(self.expr(0, 0)?) } else { None };
                Does::Let(name, ty, value)
            }
            _ if self.word(1) == ":=" => {
                let name = self.name()?;
                self.at += 1;
                Does::Let(name, None, Some(self.expr(0, 0)?))
            }
            _ => {
                let place = self.expr(8, 0)?;
                let op = match self.take() {
                    "=" => None,
                    "+=" => Some("+"),
                    "-=" => Some("-"),
                    "*=" => Some("*"),
                    "/=" => Some("/"),
                    "%=" => Some("%"),
                    w => {
                        self.at -= 1;
                        return Err(Fault::new(self.spot(), format!("expected `=`, got `{w}`")).help("`x := value` makes a name, `x = value` changes it"));
                    }
                };
                Does::Set(place, op, self.expr(0, 0)?)
            }
        };
        Ok(Stmt { at, does })
    }
    fn same(&mut self, name: &str) -> Res<()> {
        if self.eat(name) { Ok(()) } else { Err(Fault::new(self.spot(), format!("this loop counts `{name}`"))) }
    }

    fn arguments(&mut self, first: Option<Expr>, deep: usize) -> Res<Vec<Expr>> {
        let mut args: Vec<_> = first.into_iter().collect();
        while !self.eat(")") {
            args.push(self.expr(0, deep + 1)?);
            if self.peek() != ")" {
                self.expect(",")?;
            }
        }
        Ok(args)
    }
    /// `least`: signs that bind no tighter than this end it. 8 is a place that can be written to: a name and what hangs on it.
    fn expr(&mut self, least: usize, deep: usize) -> Res<Expr> {
        if deep > 64 {
            return Err(Fault::new(self.spot(), "expression too deep"));
        }
        let at = self.spot();
        let mut left = self.first(least, deep)?;
        let mut calls = 0;
        loop {
            // Continue on a fresh line for a leading .name(...) or .field.
            if self.peek() == ";" && self.word(1) == "." && starts_name(self.word(2))
                && self.of[self.at + 1].at.line > self.spot().line {
                self.at += 1;
            }
            if self.eat(".") {
                let here = self.spot();
                let field = self.name()?;
                left = if self.eat("(") {
                    calls += 1;
                    if calls + deep > 64 {
                        return Err(Fault::new(here, "expression too deep"));
                    }
                    // Module qualifiers are resolved before this pass. A receiver
                    // is evaluated once, by the same call as f(value, args...).
                    Expr { at: here, is: Is::Call(field, self.arguments(Some(left), deep + calls - 1)?) }
                } else {
                    Expr { at, is: Is::Member(Box::new(left), field) }
                };
                continue;
            }
            if self.peek() == "[" {
                self.at += 1;
                let k = self.expr(0, deep + 1)?;
                self.expect("]")?;
                left = Expr { at, is: Is::Index(Box::new(left), Box::new(k)) };
                continue;
            }
            let (binds, sign) = match self.peek() {
                "||" => (1, "||"),
                "&&" => (2, "&&"),
                "==" => (3, "=="),
                "!=" => (3, "!="),
                "<" => (4, "<"),
                ">" => (4, ">"),
                "<=" => (4, "<="),
                ">=" => (4, ">="),
                "+" => (5, "+"),
                "-" => (5, "-"),
                "*" => (6, "*"),
                "/" => (6, "/"),
                "%" => (6, "%"),
                _ => return Ok(left),
            };
            if binds < least {
                return Ok(left);
            }
            let at = self.spot();
            self.at += 1;
            let right = self.expr(binds + 1, deep + 1)?;
            left = Expr { at, is: Is::Binary(sign, Box::new(left), Box::new(right)) };
        }
    }
    fn first(&mut self, least: usize, deep: usize) -> Res<Expr> {
        let at = self.spot();
        let w = self.peek();
        let is = match w {
            "(" => {
                self.at += 1;
                let inner = self.expr(0, deep + 1)?;
                self.expect(")")?;
                return Ok(inner);
            }
            "-" | "+" | "!" if least < 8 => {
                self.at += 1;
                Is::Unary(w.as_bytes()[0] as char, Box::new(self.expr(7, deep + 1)?))
            }
            "true" | "false" => {
                self.at += 1;
                Is::Truth(w == "true")
            }
            "[" => {
                // Only a literal can supply its own outer dimension. Keep the
                // same fixed-size type for checking, generics and all emitters.
                let inferred = self.word(1) == "]";
                if inferred { self.at += 2; }
                let mut ty = self.type_name(deep + 1)?;
                self.expect("{")?;
                let mut of = vec![];
                loop {
                    self.lines();
                    if self.eat("}") {
                        break;
                    }
                    of.push(self.expr(0, deep + 1)?);
                    self.lines();
                    if !self.eat(",") {
                        self.expect("}")?;
                        break;
                    }
                }
                if inferred {
                    if of.is_empty() {
                        return Err(Fault::new(at, "cannot infer length from an empty list").help("give the length, as in [3]float{}"));
                    }
                    let n = of.len();
                    let count = Expr { at, is: Is::Number(n as f32, [0, 0], Some(n as i64)) };
                    ty = TypeName::List(Box::new(count), Box::new(ty));
                }
                Is::List(ty, of, inferred)
            }
            _ if w.as_bytes().first().is_some_and(|b| b.is_ascii_digit() || *b == b'.' && w.len() > 1) => {
                self.at += 1;
                number(w).ok_or_else(|| Fault::new(at, format!("expected expression, got '{w}'")))?
            }
            _ if starts_name(w) => {
                let name = self.name()?;
                if self.eat("(") {
                    let args = self.arguments(None, deep)?;
                    if let ("_axdial", [k, v]) = (&name[..], &args[..]) {
                        let said = |e: &Expr| match &e.is {
                            Is::Number(x, ..) => Some(*x),
                            Is::Unary('-', e) => if let Is::Number(x, ..) = e.is { Some(-x) } else { None },
                            _ => None,
                        };
                        if let (Some(k), Some(v)) = (said(k), said(v)) {
                            self.dials.push((k as u16, v));
                        }
                    }
                    Is::Call(name, args)
                } else if self.record_begins() {
                    self.expect("{")?;
                    let mut of: Vec<(String, Expr)> = vec![];
                    loop {
                        self.lines();
                        if self.eat("}") {
                            break;
                        }
                        let field = self.name()?;
                        self.expect(":")?;
                        of.push((field, self.expr(0, deep + 1)?));
                        self.lines();
                        if !self.eat(",") {
                            self.expect("}")?;
                            break;
                        }
                    }
                    Is::Record(name, of)
                } else {
                    Is::Name(name)
                }
            }
            _ => return Err(Fault::new(at, format!("expected expression, got '{w}'"))),
        };
        Ok(Expr { at, is })
    }
    /// `{ field :` after a name is a struct; anything else there is the block of an `if`.
    fn record_begins(&self) -> bool {
        if self.peek() != "{" {
            return false;
        }
        let mut k = 1;
        while self.word(k) == ";" {
            k += 1
        }
        starts_name(self.word(k)) && self.word(k + 1) == ":"
    }
}

/// `12`, `1.5e-3`, `30mm`, `2m`, `0.5s`.
fn number(w: &str) -> Option<Is> {
    let (digits, unit, times) = if let Some(v) = w.strip_suffix("mm") {
        (v, [1, 0], 1.)
    } else if let Some(v) = w.strip_suffix('m') {
        (v, [1, 0], 1000.)
    } else if let Some(v) = w.strip_suffix('s') {
        (v, [0, 1], 1.)
    } else {
        (w, [0, 0], 1.)
    };
    let x = digits.parse::<f32>().ok()? * times;
    let whole = digits.bytes().all(|b| b.is_ascii_digit()).then(|| digits.parse::<i64>().ok()).flatten().filter(|_| unit == [0, 0]);
    x.is_finite().then_some(Is::Number(x, unit, whole))
}

/// Whether a statement always ends the block it stands in, by `return`, or in a loop by `break` or `continue`.
pub fn ends(s: &Stmt) -> bool {
    match &s.does {
        Does::Return(_) | Does::Break | Does::Continue => true,
        Does::If(_, a, b) => always(a) && always(b),
        Does::Match { arms, other, .. } => arms.iter().all(|a| always(&a.1)) && other.as_deref().is_some_and(always),
        _ => false,
    }
}
pub fn always(b: &[Stmt]) -> bool {
    b.iter().any(ends)
}
/// Whether every way through gives something back.
pub fn returns(b: &[Stmt]) -> bool {
    b.iter().any(|s| match &s.does {
        Does::Return(_) => true,
        Does::If(_, a, b) => returns(a) && returns(b),
        Does::Match { arms, other, .. } => arms.iter().all(|a| returns(&a.1)) && other.as_deref().is_some_and(returns),
        _ => false,
    })
}
/// Which of `return`, and of `break` and `continue` that belong to a loop outside, may happen in here.
pub fn leaves(b: &[Stmt]) -> [bool; 3] {
    let mut out = [false; 3];
    let mut add = |x: [bool; 3]| (0..3).for_each(|k| out[k] |= x[k]);
    for s in b {
        match &s.does {
            Does::Return(_) => add([true, false, false]),
            Does::Break => add([false, true, false]),
            Does::Continue => add([false, false, true]),
            Does::If(_, a, b) => {
                add(leaves(a));
                add(leaves(b))
            }
            Does::Match { arms, other, .. } => {
                arms.iter().for_each(|a| add(leaves(&a.1)));
                other.iter().for_each(|b| add(leaves(b)))
            }
            Does::Count { body, .. } | Does::While { body, .. } => add([leaves(body)[0], false, false]),
            _ => (),
        }
    }
    out
}
/// The names something in here is written to, those made in here among them.
pub fn written<'a>(b: &'a [Stmt], to: &mut Vec<&'a str>) {
    for s in b {
        match &s.does {
            Does::Set(place, ..) => {
                let mut e = place;
                while let Is::Member(of, _) | Is::Index(of, _) = &e.is {
                    e = of
                }
                if let Is::Name(n) = &e.is {
                    if !to.contains(&n.as_str()) {
                        to.push(n)
                    }
                }
            }
            Does::If(_, a, b) => {
                written(a, to);
                written(b, to)
            }
            Does::Match { arms, other, .. } => {
                arms.iter().for_each(|a| written(&a.1, to));
                other.iter().for_each(|b| written(b, to))
            }
            Does::Count { body, .. } | Does::While { body, .. } => written(body, to),
            _ => (),
        }
    }
}
