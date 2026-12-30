//! What every operation means where numbers end, told once. The processor means it already (cpu.rs) and is the measure. Cards leave some of it open and do some of it otherwise:
//! what they need to come to the same stands here as functions in their own words, and whoever writes a program takes them from here: shader.rs, text.rs, flow/shade.rs and
//! external shader hosts. the GPU VM holds them written out, and a test below holds it to them.
//!
//! | operation | at its edge |
//! |---|---|
//! | `pow(a, b)` | `b` 0 gives 1, also of 0. A number below 0 to a whole power keeps the sign it should have, to any other power it is no number |
//! | `atan2(0, 0)`, `asin`, `acos` | 0; beyond -1 and 1 as at -1 and 1 |
//! | `a/b` | by 0 without end, 0/0 no number. Cards may miss its last digit, but not where whole numbers below 2^24 divide without rest: `floor(i/3)` and `mod(i, 3)` count rows |
//! | `fract(x)`, `mod(a, b)`, `round(x)` | `x - floor(x)`, `a - floor(a/b)*b`, `floor(x + 0.5)`: up from 0 also for what is below 0, and 1 for the `fract` of what lies a hair below 0 |
//! | `min`, `max`, `clamp`, `saturate` | beside no number the other one counts; `clamp` asks its upper end last |
//! | `sqrt`, `log` | of less than 0 no number; `log(0)` is below everything. What is 0 on the processor must not come out a hair below it on a card: see products |
//! | `a*b - c*d` | a card may take a product and a sum in one, unrounded between, and its last digits are others. Under a root, a logarithm and a power HLSL and GLSL are told not to (`rooted`); WGSL has no word for it, so write `sqrt(max(x, 0))` where x can cancel |
//! | `if`, `select` | what was not chosen does not count, also where it is no number: `if x > 0 { y = sqrt(x) }` is safe everywhere, whether both sides are reckoned or one |
//! | `normalize(0)` | no number |
//! | `smoothstep(a, b, x)` | falls where `a` is above `b`; where they are one it is 0 up to there |
//! | `hash`, `dice` | the same bits everywhere, -0 as 0. `dice` cuts off what stands behind the point, and whose chance it is cannot be less than 0 |
//! | `sin`, `cos` | never beyond -1 and 1. Cards are right to about 1/1000 of a turn up to a hundred turns: take whole turns off a larger angle first |
//! | `noise`, `cells` of noise.ax | the draws of a cell are the same bits everywhere; between them it is near as any sum is |
//! | -0 | is 0. Which of the two comes out, and so on which side of its cut `atan2` stands, may differ |
//! | no number | goes on as none, and compared it is never so. A card may assume it does not happen: do not let it arise |
use super::{Binary, Op, Program, Unary};

/// The languages cards are told in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Tongue {
    Wgsl,
    Hlsl,
    /// OpenGL 4.3.
    Glsl,
}
use Tongue::*;

/// An operation that no card has a word for, or whose word means something else at its edges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Word { Hash, Dice, Noise, Cells, Pow, Atan2, /** A quotient that is asked for its whole part. */ Over }
/// In the order they have to stand in: some are made of the first.
pub const WORDS: [Word; 7] = [Word::Hash, Word::Dice, Word::Noise, Word::Cells, Word::Pow, Word::Atan2, Word::Over];

/// The words a program uses, with what those are made of.
pub fn words(t: Tongue, used: impl Fn(Word) -> bool) -> String {
    let drawn = used(Word::Noise) || used(Word::Cells);
    WORDS.into_iter().filter(|w| used(*w) || *w == Word::Hash && drawn).map(|w| w.text(t)).collect()
}

impl Word {
    /// What a program calls it by. All take numbers and give one, but `ax_dice`, which takes a cell and a number, and `ax_dice` and `ax_cells`, which give three.
    pub fn name(self) -> &'static str { ["ax_hash", "ax_dice", "ax_noise", "ax_cells", "ax_pow", "ax_atan2", "ax_over"][self as usize] }
    /// The function itself, once in a file however many formulas bring it along.
    pub fn text(self, t: Tongue) -> String {
        let told = match (self, t) {
            // PCG's output step, and pcg3d (Jarzynski and Olano 2020): cpu.rs `hash` and `dice`.
            (Word::Hash, Wgsl) => "fn ax_mix(v: u32) -> u32 { let s = v * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }\nfn ax_hash(a: f32, b: f32) -> f32 { let x = select(bitcast<u32>(a), 0u, a == 0.0); let y = select(bitcast<u32>(b), 0u, b == 0.0); return f32(ax_mix(x + ax_mix(y)) >> 8u) * (1.0 / 16777216.0); }".into(),
            (Word::Hash, _) => "uint ax_mix(uint v) { uint s = v * 747796405u + 2891336453u; uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }\nfloat ax_hash(float a, float b) { uint x = a == 0.0 ? 0u : BITS(a), y = b == 0.0 ? 0u : BITS(b); return float(ax_mix(x + ax_mix(y)) >> 8u) * (1.0 / 16777216.0); }".replace("BITS", if t == Hlsl { "asuint" } else { "floatBitsToUint" }),
            (Word::Dice, Wgsl) => "fn ax_dice(at: vec3<f32>, own: f32) -> vec3<f32> { var v = (bitcast<vec3<u32>>(vec3<i32>(at)) + u32(own) * vec3<u32>(7919u, 104729u, 1299709u)) * 1664525u + 1013904223u; v.x = v.x + v.y * v.z; v.y = v.y + v.z * v.x; v.z = v.z + v.x * v.y; v = v ^ (v >> vec3<u32>(16u)); v.x = v.x + v.y * v.z; v.y = v.y + v.z * v.x; v.z = v.z + v.x * v.y; return vec3<f32>(v >> vec3<u32>(8u)) * (1.0 / 16777216.0); }".into(),
            (Word::Dice, _) => {
                let [u, i, f] = if t == Hlsl { ["uint3", "int3", "float3"] } else { ["uvec3", "ivec3", "vec3"] };
                format!("{f} ax_dice({f} at, float own) {{ {u} v = ({u}({i}(at)) + uint(own) * {u}(7919u, 104729u, 1299709u)) * 1664525u + 1013904223u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v ^= v >> 16u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; return {f}(v >> 8u) * (1.0 / 16777216.0); }}")
            }
            // cpu.rs `noises` and `cellses`, step by step: what a corner draws, two corners, eight.
            (Word::Noise, _) => [
                says(t, "ax_lean", "x y z a b c", false, "LET h = ax_hash(ax_hash(x, y), z); SAME u = h * 61.0; SAME v = h * 1021.0; return a * ((u - floor(u)) * 2.0 - 1.0) + b * ((v - floor(v)) * 2.0 - 1.0) + c * (h * 2.0 - 1.0);"),
                says(t, "ax_pair", "x y z a b c much", false, "LET p = ax_lean(x, y, z, a, b, c); return p + (ax_lean(x + 1.0, y, z, a - 1.0, b, c) - p) * much;"),
                says(t, "ax_noise", "x y z", false, "LET i = floor(x); LET j = floor(y); LET k = floor(z); LET a = x - i; LET b = y - j; LET c = z - k; LET u = a * a * a * (a * (a * 6.0 - 15.0) + 10.0); LET v = b * b * b * (b * (b * 6.0 - 15.0) + 10.0); LET w = c * c * c * (c * (c * 6.0 - 15.0) + 10.0); LET p = ax_pair(i, j, k, a, b, c, u); LET q = ax_pair(i, j + 1.0, k, a, b - 1.0, c, u); LET r = ax_pair(i, j, k + 1.0, a, b, c - 1.0, u); LET s = ax_pair(i, j + 1.0, k + 1.0, a, b - 1.0, c - 1.0, u); LET e = p + (q - p) * v; return (e + (r + (s - r) * v - e) * w) * 1.4;"),
            ].join("\n"),
            (Word::Cells, _) => says(t, "ax_cells", "x y z", true, "LET i = floor(x); LET j = floor(y); LET k = floor(z); VAR first = 9.0; VAR second = 9.0; VAR drew = 0.0; VAR own = 0.0; LOOPfor (VAR c = -1.0; c < 2.0; c = c + 1.0) { LOOPfor (VAR b = -1.0; b < 2.0; b = b + 1.0) { LOOPfor (VAR a = -1.0; a < 2.0; a = a + 1.0) { LET h = ax_hash(ax_hash(i + a, j + b), k + c); SAME u = h * 61.0; SAME v = h * 1021.0; LET p = x - (i + a + 0.5 + 0.8 * (u - floor(u) - 0.5)); LET q = y - (j + b + 0.5 + 0.8 * (v - floor(v) - 0.5)); LET r = z - (k + c + 0.5 + 0.8 * (h - 0.5)); LET d = sqrt(p * p + q * q + r * r); if (d < first) { second = first; first = d; drew = h; } else { second = min(second, d); } } } } if (first < 9.0) { own = ax_hash(drew, 5.0); } return THREE(first, second, own);"),
            // Cards make a power out of a logarithm, and there is none of what is below 0.
            (Word::Pow, Wgsl) => "fn ax_pow(a: f32, b: f32) -> f32 { let p = pow(abs(a), b); let whole = select(p, -p, b - 2.0 * floor(b * 0.5) == 1.0); return select(select(p, select(sqrt(a), whole, b == floor(b)), a < 0.0), 1.0, b == 0.0); }".into(),
            (Word::Pow, _) => "float ax_pow(float a, float b) { float p = pow(abs(a), b); return b == 0.0 ? 1.0 : a < 0.0 ? (b != floor(b) ? sqrt(a) : b - 2.0 * floor(b * 0.5) == 1.0 ? -p : p) : p; }".into(),
            (Word::Atan2, Wgsl) => "fn ax_atan2(a: f32, b: f32) -> f32 { return atan2(a, select(b, 1.0, a == 0.0 && b == 0.0)); }".into(),
            (Word::Atan2, _) => format!("float ax_atan2(float a, float b) {{ return {}(a, a == 0.0 && b == 0.0 ? 1.0 : b); }}", if t == Hlsl { "atan2" } else { "atan" }),
            // Compilers write a/41 as a times the nearest number to 1/41, and drivers any quotient as a product: 41 of them make 0.99999994.
            (Word::Over, Wgsl) => "fn ax_over(a: f32, b: f32) -> f32 { let q = a / b; let k = floor(q + 0.5); return select(q, k, a == floor(a) && b == floor(b) && k * b == a); }".into(),
            (Word::Over, _) => "float ax_over(float a, float b) { precise float q = a / b; float k = floor(q + 0.5); return a == floor(a) && b == floor(b) && k * b == a ? k : q; }".into(),
        };
        if t == Wgsl { told + "\n" } else { let guard = self.name().to_ascii_uppercase(); format!("#ifndef {guard}\n#define {guard}\n{told}\n#endif\n") }
    }
}
/// A function of numbers that reads the same in every language but for how it names what it makes: `LET` once, `VAR` to be changed, `SAME` not to be fused with what follows.
fn says(t: Tongue, name: &str, takes: &str, three: bool, body: &str) -> String {
    let [set, var, same, vec, by] = match t { Wgsl => ["let", "var", "let", "vec3<f32>", ""], Hlsl => ["float", "float", "precise float", "float3", "[loop] "], Glsl => ["float", "float", "precise float", "vec3", ""] };
    let gives = if three { vec } else if t == Wgsl { "f32" } else { "float" };
    let takes: Vec<String> = takes.split(' ').map(|a| if t == Wgsl { format!("{a}: f32") } else { format!("float {a}") }).collect();
    let body = body.replace("LET ", &format!("{set} ")).replace("VAR ", &format!("{var} ")).replace("SAME ", &format!("{same} ")).replace("THREE(", &format!("{vec}(")).replace("LOOP", by);
    if t == Wgsl { format!("fn {name}({}) -> {gives} {{ {body} }}", takes.join(", ")) } else { format!("{gives} {name}({}) {{ {body} }}", takes.join(", ")) }
}

/// A number as it stands in a program. One that is none, or without end, is told by its bits, for no language has a word for it.
pub fn number(t: Tongue, x: f32) -> String {
    let f = if matches!(t, Wgsl | Hlsl) { "f" } else { "" };
    if !x.is_finite() { format!("{}({}u)", match t { Wgsl => "bitcast<f32>", Hlsl => "asfloat", _ => "uintBitsToFloat" }, x.to_bits()) }
    else if x.is_sign_negative() { format!("(-{:?}{f})", -x) } else { format!("{x:?}{f}") }
}
/// The powers that are products: cheaper than a logarithm on every card, nearer, and right below 0. `a` is a name: it is said more than once.
pub fn product(a: &str, b: f32) -> Option<String> {
    match b { 2. => Some(format!("({a} * {a})")), 3. => Some(format!("({a} * {a} * {a})")), 4. => Some(format!("(({a} * {a}) * ({a} * {a}))")), _ => None }
}

impl Op {
    /// The registers it reads.
    pub fn reads(&self) -> impl Iterator<Item = usize> {
        match *self {
            Op::Unary(_, a) => [Some(a), None, None, None],
            Op::Binary(_, a, b) => [Some(a), Some(b), None, None],
            Op::Select(c, a, b) => [Some(c), Some(a), Some(b), None],
            Op::Dice(_, of) => of.map(Some),
            Op::Noise([a, b, c]) | Op::Cells(_, [a, b, c]) => [Some(a), Some(b), Some(c), None],
            Op::Input(_) | Op::Const(_) | Op::Dial(..) => [None; 4],
        }.into_iter().flatten()
    }
}
impl Op {
    /// The same instruction reading other registers.
    pub fn moved(self, mut to: impl FnMut(usize) -> usize) -> Op {
        match self {
            Op::Unary(f, a) => Op::Unary(f, to(a)),
            Op::Binary(f, a, b) => Op::Binary(f, to(a), to(b)),
            Op::Select(c, a, b) => Op::Select(to(c), to(a), to(b)),
            Op::Dice(k, of) => Op::Dice(k, of.map(to)),
            Op::Noise(of) => Op::Noise(of.map(to)),
            Op::Cells(k, of) => Op::Cells(k, of.map(to)),
            Op::Input(_) | Op::Const(_) | Op::Dial(..) => self,
        }
    }
}
/// Which numbers are asked for their whole part, compared, or drawn by, also after a sum or a product: a quotient among them has to be `Word::Over`.
pub fn counted(p: &Program) -> Vec<bool> {
    use Binary::*;
    let mut asked = vec![false; p.ops.len()];
    for i in (0..p.ops.len()).rev() {
        match p.ops[i] {
            Op::Unary(Unary::Floor | Unary::Ceil | Unary::Fract, a) => asked[a] = true,
            Op::Binary(Lt | Le | Gt | Ge | Eq | Ne | Hash, a, b) => { asked[a] = true; asked[b] = true }
            Op::Dice(_, of) => of.iter().for_each(|r| asked[*r] = true),
            Op::Unary(Unary::Neg | Unary::Abs, a) if asked[i] => asked[a] = true,
            Op::Binary(Add | Sub | Mul | Div | Min | Max, a, b) | Op::Select(_, a, b) if asked[i] => { asked[a] = true; asked[b] = true }
            _ => ()
        }
    }
    asked
}
/// What stands under a root, a logarithm or a power and could be less than 0: there the last digit decides whether it is a number at all, so none of it may be fused.
pub fn rooted(p: &Program) -> Vec<bool> {
    use Binary::*;
    // Never less than 0, by how it is made.
    let mut above = vec![false; p.ops.len()];
    let mut under = vec![false; p.ops.len()];
    for (i, op) in p.ops.iter().enumerate() {
        above[i] = match *op {
            Op::Const(v) => v >= 0.,
            Op::Unary(Unary::Abs | Unary::Sqrt | Unary::Exp | Unary::Fract, _) | Op::Dice(..) | Op::Cells(..) | Op::Binary(Hash | Lt | Le | Gt | Ge | Eq | Ne, ..) => true,
            Op::Binary(Mul, a, b) if a == b => true,
            Op::Binary(Max, a, b) => above[a] || above[b],
            Op::Binary(Add | Mul | Div | Min | Pow, a, b) | Op::Select(_, a, b) => above[a] && above[b],
            _ => false,
        };
        if let Op::Unary(Unary::Sqrt | Unary::Log, a) | Op::Binary(Pow, a, _) = *op { under[a] |= !above[a] }
    }
    under
}

/// A card on paper: it reads the functions and lines above as text and does what cards do, not what the processor does. A power below 0 is no number, atan2(0, 0) a quarter turn,
/// a quotient a product with the reciprocal, a sine a hair above 1. So the words that are written for cards are held against the processor where there is none.
#[cfg(test)]
pub(crate) mod paper {
    use crate::field::cpu;
    use std::collections::HashMap;

    /// A number stands in the first; `.x`, `.y` and `.z` take one of three.
    type V = [f32; 3];
    pub struct Card { functions: HashMap<String, (Vec<String>, Vec<String>)> }
    fn tokens(text: &str) -> Vec<String> {
        let s = text.as_bytes();
        let (mut p, mut out) = (0, vec![]);
        while p < s.len() {
            let from = p;
            let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
            if s[p].is_ascii_whitespace() { p += 1; continue }
            if s[p] == b'#' { while p < s.len() && s[p] != b'\n' { p += 1 } continue }
            if s[p].is_ascii_digit() { while p < s.len() && (word(s[p]) || s[p] == b'.' || matches!(s[p], b'+' | b'-') && s[p - 1] == b'e') { p += 1 } }
            else if word(s[p]) { while p < s.len() && word(s[p]) { p += 1 } }
            else { p += if p + 1 < s.len() && ["==", "!=", "<=", ">=", "&&", "||", "->"].iter().any(|w| w.as_bytes() == &s[p..p + 2]) { 2 } else { 1 } }
            out.push(text[from..p].to_string());
        }
        out
    }
    impl Card {
        /// Every function of floats there is in a text; those of whole numbers it takes from the processor.
        pub fn read(text: &str) -> Card {
            let t = tokens(text);
            let (mut functions, mut i) = (HashMap::new(), 0);
            while i + 2 < t.len() {
                // `float NAME(` or `fn NAME(`, outside every other.
                if !(t[i + 2] == "(" && (t[i] == "fn" || t[i].starts_with("float") || t[i].starts_with("vec"))) { i += 1; continue }
                let name = t[i + 1].clone();
                let close = (i..).find(|k| t[*k] == ")").unwrap();
                let wgsl = t[i] == "fn";
                let args = t[i + 3..close].split(|w| w == ",").filter(|a| !a.is_empty()).map(|a| if wgsl { a[0].clone() } else { a[a.len() - 1].clone() }).collect();
                let open = (close..).find(|k| t[*k] == "{").unwrap();
                let (mut deep, mut end) = (0, open);
                loop { deep += (t[end] == "{") as i32 - (t[end] == "}") as i32; end += 1; if deep == 0 { break } }
                functions.insert(name, (args, t[open + 1..end - 1].to_vec()));
                i = end;
            }
            Card { functions }
        }
        pub fn call(&self, name: &str, args: &[f32]) -> f32 { self.ask(name, &args.iter().map(|v| [*v, 0., 0.]).collect::<Vec<_>>())[0] }
        pub fn ask(&self, name: &str, args: &[V]) -> V {
            let of = |k: usize| args.get(k).map_or(0., |v| v[0]);
            let (a, b) = (of(0), of(1));
            let one = |v: f32| [v, 0., 0.];
            match name {
                "floor" => one(a.floor()), "ceil" => one(a.ceil()), "abs" => one(a.abs()), "sqrt" => one(a.sqrt()), "exp" => one(a.exp()), "log" => one(a.ln()), "atan" if args.len() == 1 => one(a.atan()),
                "sin" => one(a.sin() * 1.0000002), "cos" => one(a.cos() * 1.0000002),
                "min" => one(a.min(b)), "max" => one(a.max(b)), "clamp" => one(a.max(b).min(of(2))),
                "pow" => one((b * a.log2()).exp2()),
                "atan2" | "atan" => one(if a == 0. && b == 0. { std::f32::consts::FRAC_PI_2 } else { a.atan2(b) }),
                "select" => if of(2) != 0. { args[1] } else { args[0] },
                "float3" | "vec3" => [a, b, of(2)],
                "i32" | "int" => one(a.trunc()), "f32" | "float" => one(a),
                "ax_hash" => one(cpu::hash(a, b)),
                "ax_dice" => cpu::dice(args[0], b),
                _ => {
                    let (names, body) = self.functions.get(name).unwrap_or_else(|| panic!("a card knows no `{name}`"));
                    let mut e = Eval { card: self, t: body, at: 0, known: names.iter().cloned().zip(args.iter().copied()).collect() };
                    e.run().unwrap_or_else(|| panic!("`{name}` gives nothing"))
                }
            }
        }
    }
    struct Eval<'a> { card: &'a Card, t: &'a [String], at: usize, known: HashMap<String, V> }
    impl Eval<'_> {
        fn peek(&self) -> &str { self.t.get(self.at).map_or("", String::as_str) }
        fn eat(&mut self, w: &str) -> bool { let yes = self.peek() == w; self.at += yes as usize; yes }
        fn must(&mut self, w: &str) { assert!(self.eat(w), "`{w}`, not `{}`", self.peek()) }
        /// All up to the `}` it stands in, or to the end: what it gives back, if it does.
        fn run(&mut self) -> Option<V> {
            while !matches!(self.peek(), "" | "}") {
                // `[loop]`
                if self.eat("[") { self.at += 2; continue }
                if self.eat("return") { let v = self.sum(0); self.must(";"); return Some(v) }
                if self.eat("if") {
                    self.must("(");
                    let yes = self.sum(0)[0] != 0.;
                    self.must(")");
                    let mut out = self.arm(yes);
                    if self.eat("else") { let other = self.arm(!yes && out.is_none()); out = out.or(other) }
                    if out.is_some() { return out }
                    continue;
                }
                if self.eat("for") {
                    self.must("(");
                    self.set();
                    self.must(";");
                    let test = self.at;
                    loop {
                        self.at = test;
                        let on = self.sum(0)[0] != 0.;
                        self.must(";");
                        let step = self.at;
                        while self.peek() != "{" { self.at += 1 }
                        let out = self.arm(on);
                        if out.is_some() { return out }
                        if !on { break }
                        self.at = step;
                        self.set();
                    }
                    continue;
                }
                self.set();
                self.must(";");
            }
            None
        }
        /// `{ ... }`, done or passed over.
        fn arm(&mut self, on: bool) -> Option<V> {
            if on {
                self.must("{");
                let out = self.run();
                if out.is_none() { self.must("}") }
                return out;
            }
            let mut deep = 0;
            loop { deep += (self.peek() == "{") as i32 - (self.peek() == "}") as i32; self.at += 1; if deep == 0 { return None } }
        }
        /// `precise float a = ...`, `let a: f32 = ...` or `a = ...`.
        fn set(&mut self) {
            while matches!(self.peek(), "precise" | "const" | "float" | "float3" | "vec3" | "bool" | "let" | "var") { self.at += 1 }
            let name = self.t[self.at].clone();
            self.at += 1;
            if self.eat(":") { self.at += 1 }
            self.must("=");
            let v = self.sum(0);
            self.known.insert(name, v);
        }
        fn sum(&mut self, least: u8) -> V {
            let mut a = self.one();
            loop {
                let binds = match self.peek() { "?" => 1, "||" => 2, "&&" => 3, "==" | "!=" => 4, "<" | "<=" | ">" | ">=" => 5, "+" | "-" => 6, "*" | "/" => 7, _ => return a };
                if binds < least { return a }
                let op = self.t[self.at].clone();
                self.at += 1;
                if op == "?" {
                    let yes = self.sum(1);
                    self.must(":");
                    let no = self.sum(1);
                    a = if a[0] != 0. { yes } else { no };
                    continue;
                }
                let (x, y) = (a[0], self.sum(binds + 1)[0]);
                let is = |c: bool| c as u8 as f32;
                let v = match &op[..] {
                    "||" => is(x != 0. || y != 0.), "&&" => is(x != 0. && y != 0.), "==" => is(x == y), "!=" => is(x != y), "<" => is(x < y), "<=" => is(x <= y), ">" => is(x > y), ">=" => is(x >= y),
                    "+" => x + y, "-" => x - y, "*" => x * y,
                    // Within a digit of the quotient, and not always on it.
                    _ => { let r = x * (1. / y); if r.is_nan() || y.abs() < 1e-30 { x / y } else { r } }
                };
                a = [v, 0., 0.];
            }
        }
        fn one(&mut self) -> V {
            if self.eat("-") { return [-self.sum(8)[0], 0., 0.] }
            if self.eat("!") { return [(self.sum(8)[0] == 0.) as u8 as f32, 0., 0.] }
            let mut v = if self.eat("(") { let v = self.sum(0); self.must(")"); v } else {
                let w = self.t[self.at].clone();
                self.at += 1;
                if w.as_bytes()[0].is_ascii_digit() { return [w.trim_end_matches('f').parse().unwrap(), 0., 0.] }
                // `vec3<f32>(`
                if w == "vec3" && self.eat("<") { self.at += 2 }
                if self.eat("(") {
                    let mut args = vec![];
                    while !self.eat(")") { args.push(self.sum(0)); self.eat(","); }
                    self.card.ask(&w, &args)
                } else { *self.known.get(&w).unwrap_or_else(|| panic!("nobody made `{w}`")) }
            };
            while self.eat(".") { v = [v["xyz".find(self.peek()).unwrap()], 0., 0.]; self.at += 1 }
            v
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{paper::Card, *};
    use crate::field::{cpu::{self, Machine}, flow, shader, tape::{Point, LANES}, Compiler};
    use std::f32::consts::{FRAC_PI_2, PI};

    /// What stands in the table at the head, as numbers.
    const SAID: &[(&str, [f32; 2], f32)] = &[
        ("pow(a, b)", [0., 0.], 1.), ("pow(a, b)", [-2., 2.], 4.), ("pow(a, b)", [-2., 3.], -8.), ("pow(a, b)", [-2., -1.], -0.5), ("pow(a, b)", [-2., 0.5], f32::NAN), ("pow(a, b)", [0., -1.], f32::INFINITY), ("pow(a, 2)", [-3., 0.], 9.), ("pow(a, 3)", [-3., 0.], -27.), ("pow(a, 4)", [-3., 0.], 81.),
        ("atan2(a, b)", [0., 0.], 0.), ("atan2(a, b)", [0., -1.], PI), ("atan2(a, b)", [-1., 0.], -FRAC_PI_2), ("asin(a)", [2., 0.], FRAC_PI_2), ("acos(a)", [-2., 0.], PI), ("acos(a)", [1., 0.], 0.),
        ("a/b", [1., 0.], f32::INFINITY), ("a/b", [0., 0.], f32::NAN), ("floor(a/b)", [41., 41.], 1.), ("floor(a/41)", [82., 0.], 2.), ("mod(a, b)", [82., 41.], 0.), ("a % 41", [41., 0.], 0.), ("floor(a/b + 1)", [-47., 47.], 0.), ("mod(a, b)", [-1., 5.], 4.), ("mod(a, b)", [3., -5.], -2.),
        ("fract(a)", [-0.25, 0.], 0.75), ("fract(a)", [-1e-9, 0.], 1.), ("round(a)", [2.5, 0.], 3.), ("round(a)", [-2.5, 0.], -2.),
        ("min(a/b, 1)", [0., 0.], 1.), ("max(1, a/b)", [0., 0.], 1.), ("clamp(a, b, 1)", [5., 3.], 1.), ("saturate(a/b)", [0., 0.], 0.),
        ("sqrt(a)", [-1., 0.], f32::NAN), ("log(a)", [0., 0.], f32::NEG_INFINITY), ("log(a)", [-1., 0.], f32::NAN), ("smoothstep(a, b, 0.25)", [1., 0.], 0.84375), ("smoothstep(a, b, 1)", [1., 1.], 0.), ("hash(a, b)", [-0., 1.], 0.),
        ("select(a/b > 0, 1, 2)", [0., 0.], 2.), ("select(a > 0, sqrt(a), b)", [-1., 7.], 7.), ("sign(a)", [0., 0.], 0.), ("step(a, b)", [1., 1.], 1.), ("1e30*a*1e30", [1., 0.], f32::INFINITY),
    ];
    /// One of every operation there is, asked where it may go wrong.
    const ALL: [&str; 37] = [
        "abs(a) + b", "floor(a)", "ceil(a)", "fract(a)", "round(a)", "sqrt(a)", "sin(a)", "cos(a)", "tan(a)*b", "exp(a)", "log(a)", "atan(a)", "asin(a)", "acos(a)", "sign(a) - b", "saturate(a)", "pow(a, b)", "pow(a, 3) + pow(b, 4)", "atan2(a, b)", "min(a, b)", "max(a, b)",
        "a/b", "mod(a, b)", "floor(a/b)", "floor(b - a/3)", "fract(a/41)", "step(a, b)", "select(a/3 == b, a, -b)", "clamp(a, b, 2)", "mix(a, b, 0.25)", "smoothstep(a, b, 0.5)", "hash(a, b)", "distance(vec2(a, b), vec2(b, 1))", "-a*b - 0.1",
        "select(a > 0, sqrt(a)*log(a), b)", "hash(a/41, b/3)", "dice(vec3(floor(a), floor(b), 1), 3).y",
    ];
    const EDGES: [f32; 25] = [0., -0., 1., -1., 0.5, -0.5, 2., -2., 2.5, 3., -3., 7.5, 41., -41., 82., 123., 1e-6, -1e-6, 0.3, -0.3, 1e5, -1e5, 123_456., 1e-30, 100_000.5];

    fn program(e: &str) -> (Compiler, Program) {
        let mut c = Compiler::default();
        c.update(&format!("func f(a, b float) float {{ return {e} }}"), "f").unwrap_or_else(|m| panic!("{e}: {m}"));
        let p = c.program().unwrap().clone();
        (c, p)
    }
    /// The same number, or none on both sides; `far`: how much of it may be lost.
    fn same(a: f32, b: f32, far: f32) -> bool {
        a == b || a.is_nan() && b.is_nan() || a.is_finite() && b.is_finite() && (a - b).abs() <= far * (1. + a.abs())
    }

    fn card_same(is: f32, got: f32, a: f32, b: f32) -> bool {
        same(is, got, 2e-4) || is.is_finite() && got.is_finite() && a.is_finite() && b.is_finite()
            && (is - got).abs() <= 1e-8 * a.abs() + 1e-8 * b.abs()
    }

    #[test]
    fn tolerances_cannot_hide_nonfinite_mismatches() {
        for x in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(same(x, x, 1e-6));
            for y in [1., f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
                if x == y || x.is_nan() && y.is_nan() { continue }
                assert!(!same(x, y, 1e-6) && !same(y, x, 1e-6));
                assert!(!card_same(x, y, f32::MAX, f32::MAX));
                assert!(!card_same(y, x, f32::INFINITY, 1.));
            }
        }
        assert!(!card_same(0., f32::MAX, f32::MAX, f32::MAX));
        assert!(card_same(0., 0.01, 1e6, 1e6));
    }

    #[test]
    fn the_processor_means_what_the_table_says() {
        for (e, [a, b], is) in SAID {
            let (_, p) = program(e);
            let is = if *e == "hash(a, b)" { cpu::hash(0., *b) } else { *is };
            let got = Machine::<1>::default().eval(&p, &[*a, *b]).unwrap()[0];
            assert!(same(got, is, 1e-6), "{e} at {a}, {b}: {got}, not {is}");
        }
    }

    /// Five ways to one number: plain, sixteen beside each other, a tape one by one and sixteen wide, and what the newer reader makes of the same words.
    #[test]
    fn every_way_on_the_processor_comes_to_the_same_bits() {
        let all: Vec<[f32; 2]> = EDGES.iter().flat_map(|a| EDGES.iter().map(move |b| [*a, *b])).collect();
        // One that is none has no bits of its own, and 0 has two that count as one.
        let bits = |v: f32| if v.is_nan() { f32::NAN.to_bits() } else if v == 0. { 0 } else { v.to_bits() };
        for e in ALL {
            let (_, p) = program(e);
            let other = flow::Module::plain(&format!("func f(a, b float) float {{ return {e} }}")).and_then(|m| m.program("f")).unwrap();
            let point = Point::of(&p).unwrap();
            for lot in all.chunks(LANES) {
                let column = |k: usize| std::array::from_fn::<f32, LANES, _>(|l| lot[l.min(lot.len() - 1)][k]);
                let (a, b) = (column(0), column(1));
                let (wide, tape) = (Machine::<LANES>::default().run(&p, &[a, b]).unwrap()[0], point.wide(&[a, b]));
                for l in 0..lot.len() {
                    let is = Machine::<1>::default().eval(&p, &[a[l], b[l]]).unwrap()[0];
                    for (who, v) in [("wide", wide[l]), ("wide tape", tape[l]), ("tape", point.at::<1>(&[a[l], b[l]])[0]), ("the newer reader", Machine::<1>::default().eval(&other, &[a[l], b[l]]).unwrap()[0])] { assert_eq!(bits(v), bits(is), "{e} at {}, {}: {who} {v}, not {is}", a[l], b[l]) }
                }
            }
        }
    }

    /// The listing in every language, and flow's own programs, done by a card on paper.
    #[test]
    fn what_cards_are_told_comes_to_the_same_at_the_edges() {
        let whole = |v: f32| v == v.floor();
        // A quotient that is whole but for its last digit, where not both are whole: nobody can say on which side of it a card comes out.
        let open = |a: f32, b: f32| { let q = a / b; !(whole(a) && whole(b)) && (q - q.round()).abs() <= 3e-7 * q.abs() };
        let edges: Vec<f32> = EDGES.into_iter().filter(|v| v.to_bits() != (-0f32).to_bits()).collect();
        for e in ALL {
            let (_, p) = program(e);
            let m = flow::Module::plain(&format!("func f(a, b float) float {{ return {e} }}")).unwrap();
            let parts = ["floor", "fract", "mod"].iter().any(|w| e.starts_with(w));
            // What is drawn by a number that is not whole goes by its last digit, and nobody promises that.
            let drawn = e.starts_with("hash(a/");
            let own = |t: Tongue| {
                let l = shader::listing(&p, t, &|k| ["a", "b"][k].into(), &|_, x| number(t, x));
                let head = if t == Wgsl { "fn f(a: f32, b: f32) -> f32" } else { "float f(float a, float b)" };
                Card::read(&format!("{}{head} {{\n{}return {};\n}}\n", l.words, l.lines, l.gives[0]))
            };
            let other = flow::shade::function(&m.functions["f"], &m.types, "f", &|_| Err("no dial".into())).unwrap();
            for (who, card) in [("the list in WGSL", own(Wgsl)), ("the list in HLSL", own(Hlsl)), ("the list in GLSL", own(Glsl)), ("the newer reader", Card::read(&other))] {
                for &a in &edges { for &b in &edges {
                    let is = Machine::<1>::default().eval(&p, &[a, b]).unwrap()[0];
                    if parts && (open(a, b) || open(a, 3.) || open(a, 41.)) || drawn && (open(a, 41.) || open(b, 3.) || a / 41. != (a / 41.).round() || b / 3. != (b / 3.).round()) { continue }
                    let v = card.call("f", &[a, b]);
                    // Whole parts and choices are right or wrong; the rest may differ behind the fourth digit, and what is left of a large number by what that lost.
                    assert!(card_same(is, v, a, b), "{e} at {a}, {b} by {who}: {v}, not {is}")
                } }
            }
        }
        // What the card itself does there, so that the paper is no better than it.
        let bare = Card::read("float f(float a, float b) { return pow(a, b); }\nfloat g(float a, float b) { return atan2(a, b); }\nfloat h(float a, float b) { return floor(a / b); }");
        assert!(bare.call("f", &[-2., 2.]).is_nan() && bare.call("g", &[0., 0.]) == FRAC_PI_2 && bare.call("h", &[41., 41.]) == 0.);
    }

    /// Noise and cells as cards are told them, held against the processor's own, which grain.rs holds against the lines of noise.ax.
    #[test]
    fn noise_and_cells_are_the_same_words_on_a_card() {
        for t in [Wgsl, Hlsl, Glsl] {
            let card = Card::read(&words(t, |w| matches!(w, Word::Noise | Word::Cells)));
            let mut own = 7f32;
            for k in 0..300 {
                let at: [f32; 3] = std::array::from_fn(|_| { own = cpu::hash(own, 3.) * 40. + 0.01; own - 20. });
                let at = if k % 7 == 0 { at.map(f32::floor) } else { at };
                let (n, c) = (card.call("ax_noise", &at), card.ask("ax_cells", &at.map(|v| [v, 0., 0.])));
                assert!((n - cpu::noise(at)).abs() < 1e-4, "{t:?} at {at:?}: {n}");
                // Two seeds as far as each other to the last digit may change places, and nothing else.
                let is = cpu::cells(at);
                for i in 0..2 { assert!((c[i] - is[i]).abs() < 1e-4, "{t:?} at {at:?}: {c:?}, not {is:?}") }
                assert!(c[2] == is[2] || is[1] - is[0] < 1e-4, "{t:?} at {at:?}: {c:?}, not {is:?}");
            }
        }
    }

    /// `sqrt(a*a - b*b)` is 0 where they are one, and a card that fuses the first product with the sum comes out a hair below: no number. What cannot be below 0 may be fused.
    #[test]
    fn only_what_could_fall_below_nothing_is_kept_from_being_fused() {
        for (e, kept) in [("sqrt(a*a - b*b)", 1), ("log(a - b)", 1), ("pow(a - b, 0.5)", 1), ("sqrt(max(a*a - b*b, 0))", 0), ("length(vec3(a, b, 1))", 0), ("a*a - b*b", 0), ("sqrt(a*a + 2*(b*b))", 0)] {
            let (_, p) = program(e);
            for (t, word) in [(Hlsl, "precise float ax_v"), (Glsl, "precise float ax_v"), (Wgsl, "precise")] {
                let l = shader::listing(&p, t, &|k| ["a", "b"][k].into(), &|_, x| number(t, x));
                assert_eq!(l.lines.matches(word).count(), if t == Wgsl { 0 } else { kept }, "{e} in {t:?}:\n{}", l.lines);
            }
        }
    }

}
