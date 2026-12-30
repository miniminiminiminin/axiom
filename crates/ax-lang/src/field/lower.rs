//! Type-check function bodies and lower vector and matrix operations to straight-line scalar bytecode.
use super::{
    parser::{Function, Stmt, Term},
    Arc, Binary as B, Cached, HashMap, Op, Program, Res, Ty, Unary as U, BOOL, FLOAT, MAX_OPS,
};
use std::collections::BTreeMap;

/// So many dials can be told a program that is made already.
pub const DIALS: usize = 64;

pub(super) fn builtin(name: &str) -> bool {
    matches!(
        name,
        "abs"
            | "floor"
            | "ceil"
            | "fract"
            | "sqrt"
            | "sin"
            | "cos"
            | "exp"
            | "log"
            | "atan"
            | "pow"
            | "min"
            | "max"
            | "atan2"
            | "dot"
            | "length"
            | "normalize"
            | "clamp"
            | "mix"
            | "smoothstep"
            | "step"
            | "select"
            | "mod"
            | "saturate"
            | "cross"
            | "distance"
            | "sign"
            | "round"
            | "tan"
            | "lerp"
            | "hash"
            | "dice"
            | "asin"
            | "acos"
            | "reflect"
            | "_axdial"
    )
}

#[derive(Clone, PartialEq)]
struct Value {
    ty: Ty,
    v: Vec<usize>,
}
type Env = BTreeMap<String, Value>;

impl Value {
    fn at(&self, i: usize) -> usize {
        self.v[if self.ty.n == 1 { 0 } else { i }]
    }
}

fn common(a: Ty, b: Ty) -> Res<Ty> {
    if a.n == 1 {
        return Ok(b);
    }
    if b.n == 1 || (a.n == b.n && a.matrix == b.matrix) {
        return Ok(a);
    }
    Err("incompatible dimensions".into())
}
fn units(a: Ty, b: Ty, divide: bool) -> Res<[i16; 2]> {
    let mut v = a.unit;
    for (k, r) in v.iter_mut().enumerate() {
        *r += if divide { -b.unit[k] } else { b.unit[k] };
        if r.abs() > 64 {
            return Err("unit exponent exceeds 64".into());
        }
    }
    Ok(v)
}
fn same(a: Ty, b: Ty) -> Res<()> {
    if a.unit != b.unit {
        return Err("unit mismatch".into());
    }
    if a != b {
        return Err(format!("type mismatch: expected {a:?}, got {b:?}"));
    }
    Ok(())
}
struct Lower<'a, 't> {
    // Relative line of the operation being checked, restored after checking nested operands.
    line: usize,
    trace: Option<&'t mut super::ops::Trace>,
    functions: &'a HashMap<String, Arc<Cached>>,
    program: Program,
    budget: usize,
}
impl Lower<'_, '_> {
    // Only observe instructions emitted by this expression after lowering its operands.
    fn direct(&mut self, line: usize, begin: usize, result: Value) -> Res<Value> {
        if let Some(trace) = self.trace.as_deref_mut() {
            trace.direct(line, &self.program.ops[begin..]);
        }
        Ok(result)
    }
    fn put(&mut self, op: Op) -> Res<usize> {
        let id = self.program.ops.len();
        if id >= MAX_OPS {
            return Err("expanded function exceeds instruction limit".into());
        }
        self.program.ops.push(op);
        Ok(id)
    }
    fn scalar(&mut self, x: f32) -> Res<Value> {
        Ok(Value { ty: FLOAT, v: vec![self.put(Op::Const(x))?] })
    }
    fn unary(&mut self, op: U, a: &Value) -> Res<Value> {
        let mut ty = a.ty;
        if ty.pred {
            return Err("expected numeric input".into());
        }
        match op {
            U::Neg | U::Abs => (),
            U::Sqrt => {
                if ty.unit.iter().any(|p| p % 2 != 0) {
                    return Err("sqrt needs even unit exponents".into());
                }
                ty.unit = ty.unit.map(|v| v / 2);
            }
            _ if ty.unit != [0, 0] => return Err("expected dimensionless input".into()),
            _ => (),
        }
        let v = a.v.iter().map(|i| self.put(Op::Unary(op, *i))).collect::<Res<_>>()?;
        Ok(Value { ty, v })
    }
    fn binary(&mut self, op: B, a: &Value, b: &Value) -> Res<Value> {
        if a.ty.pred || b.ty.pred {
            return Err("numeric operands required".into());
        }
        if op == B::Mul && (a.ty.matrix || b.ty.matrix) && a.ty.n > 1 && b.ty.n > 1 {
            return self.product(a, b);
        }
        let mut ty = common(a.ty, b.ty)?;
        match op {
            B::Mul | B::Div => ty.unit = units(a.ty, b.ty, op == B::Div)?,
            B::Pow if a.ty.unit != [0, 0] || b.ty.unit != [0, 0] => return Err("pow needs dimensionless operands".into()),
            _ if a.ty.unit != b.ty.unit => return Err("unit mismatch".into()),
            B::Atan2 => ty.unit = [0, 0],
            B::Lt | B::Le | B::Gt | B::Ge | B::Eq | B::Ne => {
                if ty.n != 1 {
                    return Err("comparison requires two scalars".into());
                }
                ty = BOOL;
            }
            _ => (),
        }
        let v = (0..ty.n).map(|i| self.put(Op::Binary(op, a.at(i), b.at(i)))).collect::<Res<_>>()?;
        Ok(Value { ty, v })
    }
    fn product(&mut self, a: &Value, b: &Value) -> Res<Value> {
        let side = |v: &Value| if v.ty.matrix { v.ty.n.isqrt() } else { v.ty.n };
        let n = side(a);
        if n != side(b) {
            return Err("matrix product dimensions disagree".into());
        }
        let rows = if a.ty.matrix { n } else { 1 };
        let cols = if b.ty.matrix { n } else { 1 };
        let ty = Ty { n: rows * cols, matrix: rows > 1 && cols > 1, unit: units(a.ty, b.ty, false)?, ..FLOAT };
        let mut v = Vec::with_capacity(ty.n);
        for col in 0..cols {
            for row in 0..rows {
                let mut total = self.put(Op::Binary(B::Mul, a.v[row], b.v[col * n]))?;
                for k in 1..n {
                    let p = self.put(Op::Binary(B::Mul, a.v[k * rows + row], b.v[col * n + k]))?;
                    total = self.put(Op::Binary(B::Add, total, p))?;
                }
                v.push(total);
            }
        }
        Ok(Value { ty, v })
    }
    fn select(&mut self, p: &Value, a: &Value, b: &Value) -> Res<Value> {
        same(BOOL, p.ty)?;
        same(a.ty, b.ty)?;
        if a == b {
            return Ok(a.clone());
        }
        let v = a.v.iter().zip(&b.v).map(|(x, y)| self.put(Op::Select(p.v[0], *x, *y))).collect::<Res<_>>()?;
        Ok(Value { ty: a.ty, v })
    }
    fn dot(&mut self, a: &Value, b: &Value) -> Res<Value> {
        if a.ty.n != b.ty.n || a.ty.matrix || b.ty.matrix {
            return Err("dot needs matching vectors".into());
        }
        let p = self.binary(B::Mul, a, b)?;
        let mut sum = p.v[0];
        for x in &p.v[1..] {
            sum = self.put(Op::Binary(B::Add, sum, *x))?
        }
        Ok(Value { ty: Ty { unit: p.ty.unit, ..FLOAT }, v: vec![sum] })
    }
    fn saturate(&mut self, a: &Value) -> Res<Value> {
        let lo = self.scalar(0.)?;
        let hi = self.scalar(1.)?;
        let lower = self.binary(B::Max, &lo, a)?;
        self.binary(B::Min, &hi, &lower)
    }
    fn construct(&mut self, mut ty: Ty, args: &[Value]) -> Res<Value> {
        if args.is_empty() || ty.n < 2 {
            return Err("expected a vector or matrix constructor".into());
        }
        ty.unit = args[0].ty.unit;
        if args.iter().any(|v| v.ty.pred || v.ty.unit != ty.unit) {
            return Err("incompatible vector component units".into());
        }
        let mut v: Vec<_> = args.iter().flat_map(|a| a.v.iter().copied()).collect();
        if v.len() == 1 {
            if ty.matrix {
                let zero = self.put(Op::Const(0.))?;
                v = (0..ty.n).map(|i| if i % (ty.n.isqrt() + 1) == 0 { v[0] } else { zero }).collect();
            } else {
                v.resize(ty.n, v[0]);
            }
        }
        if v.len() != ty.n {
            return Err(format!("expected {} components", ty.n));
        }
        Ok(Value { ty, v })
    }
    fn user(&mut self, name: &str, args: &[Value]) -> Res<Value> {
        let f = self.functions.get(name).ok_or_else(|| format!("no function {name}"))?;
        if args.len() != f.syntax.params.len() {
            return Err(format!("{name} takes {} arguments", f.syntax.params.len()));
        }
        for (v, (_, t)) in args.iter().zip(&f.syntax.params) {
            same(*t, v.ty)?
        }
        let inputs: Vec<_> = args.iter().flat_map(|a| a.v.iter().copied()).collect();
        let mut ids = Vec::with_capacity(f.program.ops.len());
        for op in &f.program.ops {
            let next = if let Op::Input(i) = *op { inputs[i] } else { self.put(op.moved(|r| ids[r]))? };
            ids.push(next);
        }
        Ok(Value { ty: f.syntax.result, v: f.program.outputs.iter().map(|k| ids[*k]).collect() })
    }
    fn call(&mut self, name: &str, args: &[Value], line: usize) -> Res<Value> {
        let begin = self.program.ops.len();
        let result = if let Ok(ty) = Ty::parse(name) {
            self.construct(ty, args)?
        } else if builtin(name) {
            self.intrinsic(name, args)?
        } else {
            // The copied callee registers belong to the callee, not to its caller.
            let out = self.user(name, args)?;
            if let Some(t) = self.trace.as_deref_mut() {
                t.user(line, name);
            }
            return Ok(out);
        };
        if let Some(t) = self.trace.as_deref_mut() {
            t.builtin(line, name, &self.program.ops[begin..]);
        }
        Ok(result)
    }
    fn intrinsic(&mut self, name: &str, args: &[Value]) -> Res<Value> {
        match (name, args) {
            ("select", [p, a, b]) => self.select(p, a, b),
            ("dot", [a, b]) => self.dot(a, b),
            ("cross", [a, b]) if a.ty.n == 3 && b.ty.n == 3 => {
                let spin = |x: &Value, n: usize| Value { ty: x.ty, v: (0..3).map(|i| x.v[(i + n) % 3]).collect() };
                let p = self.binary(B::Mul, &spin(a, 1), &spin(b, 2))?;
                let q = self.binary(B::Mul, &spin(a, 2), &spin(b, 1))?;
                self.binary(B::Sub, &p, &q)
            }
            ("distance", [a, b]) => {
                same(a.ty, b.ty)?;
                let d = self.binary(B::Sub, a, b)?;
                let p = self.dot(&d, &d)?;
                self.unary(U::Sqrt, &p)
            }
            ("length" | "normalize", [a]) => {
                let square = self.dot(a, a)?;
                let len = self.unary(U::Sqrt, &square)?;
                if name == "normalize" {
                    self.binary(B::Div, a, &len)
                } else {
                    Ok(len)
                }
            }
            ("saturate", [a]) => self.saturate(a),
            ("clamp", [a, b, c]) => {
                let x = self.binary(B::Max, a, b)?;
                self.binary(B::Min, &x, c)
            }
            ("mix" | "lerp", [a, b, t]) => {
                if t.ty.unit != [0, 0] {
                    return Err("mix weight must be dimensionless".into());
                }
                let dx = self.binary(B::Sub, b, a)?;
                let part = self.binary(B::Mul, &dx, t)?;
                self.binary(B::Add, a, &part)
            }
            ("smoothstep", [lo, hi, x]) => {
                let d = self.binary(B::Sub, x, lo)?;
                let w = self.binary(B::Sub, hi, lo)?;
                let ratio = self.binary(B::Div, &d, &w)?;
                let t = self.saturate(&ratio)?;
                let t2 = self.binary(B::Mul, &t, &t)?;
                let two = self.scalar(2.)?;
                let three = self.scalar(3.)?;
                let twice = self.binary(B::Mul, &t, &two)?;
                let slope = self.binary(B::Sub, &three, &twice)?;
                self.binary(B::Mul, &t2, &slope)
            }
            ("step", [a, b]) => {
                if a.ty.pred || b.ty.pred || a.ty.unit != b.ty.unit {
                    return Err("step needs matching units".into());
                }
                let ty = Ty { unit: [0, 0], ..common(a.ty, b.ty)? };
                let v = (0..ty.n).map(|i| self.put(Op::Binary(B::Ge, b.at(i), a.at(i)))).collect::<Res<_>>()?;
                Ok(Value { ty, v })
            }
            ("mod", [a, b]) => {
                let q = self.binary(B::Div, a, b)?;
                let f = self.unary(U::Floor, &q)?;
                let p = self.binary(B::Mul, &f, b)?;
                self.binary(B::Sub, a, &p)
            }
            ("hash", [a]) if a.ty.n == 1 => {
                let zero = self.scalar(0.)?;
                self.binary(B::Hash, a, &zero)
            }
            ("round", [a]) => {
                let h = self.scalar(0.5)?;
                let t = self.binary(B::Add, a, &h)?;
                self.unary(U::Floor, &t)
            }
            ("sign", [a]) => {
                if a.ty.pred {
                    return Err("sign expects a number".into());
                }
                let zero = self.put(Op::Const(0.))?;
                let mut v = Vec::new();
                for i in &a.v {
                    let pos = self.put(Op::Binary(B::Gt, *i, zero))?;
                    let neg = self.put(Op::Binary(B::Lt, *i, zero))?;
                    v.push(self.put(Op::Binary(B::Sub, pos, neg))?);
                }
                Ok(Value { ty: Ty { unit: [0, 0], ..a.ty }, v })
            }
            // What `dial` stands for (source.rs): its place and its number, both written there.
            ("_axdial", [k, v]) => {
                let said = |r: usize| match self.program.ops[r] { Op::Const(x) => x, Op::Unary(U::Neg, a) => match self.program.ops[a] { Op::Const(x) => -x, _ => f32::NAN }, _ => f32::NAN };
                let (k, x) = (said(k.v[0]), said(v.v[0]));
                Ok(Value { ty: FLOAT, v: vec![self.put(if k < DIALS as f32 { Op::Dial(k as u16, x) } else { Op::Const(x) })?] })
            }
            // One number, -1 to 1, into an angle.
            ("asin" | "acos", [a]) => {
                let one = self.scalar(1.)?;
                let square = self.binary(B::Mul, a, a)?;
                let rest = self.binary(B::Sub, &one, &square)?;
                let zero = self.scalar(0.)?;
                let rest = self.binary(B::Max, &rest, &zero)?;
                let other = self.unary(U::Sqrt, &rest)?;
                if name == "asin" { self.binary(B::Atan2, a, &other) } else { self.binary(B::Atan2, &other, a) }
            }
            // A way thrown back by a face that looks along `n`, one long.
            ("reflect", [v, n]) => {
                let d = self.dot(v, n)?;
                let two = self.scalar(2.)?;
                let twice = self.binary(B::Mul, &two, &d)?;
                let back = self.binary(B::Mul, n, &twice)?;
                self.binary(B::Sub, v, &back)
            }
            // Three numbers by chance for a cell and whose chance it is, as every process of a growing surface draws them.
            ("dice", [at, own]) => {
                if at.ty != (Ty { n: 3, ..FLOAT }) || own.ty != FLOAT {
                    return Err("dice takes a vec3 and a number, all of them whole".into());
                }
                let from = [at.v[0], at.v[1], at.v[2], own.v[0]];
                let v = (0..3).map(|k| self.put(Op::Dice(k, from))).collect::<Res<_>>()?;
                Ok(Value { ty: at.ty, v })
            }
            ("tan", [a]) => {
                let s = self.unary(U::Sin, a)?;
                let c = self.unary(U::Cos, a)?;
                self.binary(B::Div, &s, &c)
            }
            (_, [a]) => self.unary(
                match name {
                    "abs" => U::Abs,
                    "floor" => U::Floor,
                    "ceil" => U::Ceil,
                    "fract" => U::Fract,
                    "sin" => U::Sin,
                    "cos" => U::Cos,
                    "sqrt" => U::Sqrt,
                    "exp" => U::Exp,
                    "log" => U::Log,
                    "atan" => U::Atan,
                    _ => return Err(format!("wrong arguments for {name}")),
                },
                a,
            ),
            (_, [a, b]) => self.binary(
                match name {
                    "min" => B::Min,
                    "max" => B::Max,
                    "pow" => B::Pow,
                    "atan2" => B::Atan2,
                    "hash" if a.ty.n == 1 && b.ty.n == 1 && a.ty.unit == [0, 0] => B::Hash,
                    _ => return Err(format!("wrong arguments for {name}")),
                },
                a,
                b,
            ),
            _ => Err(format!("wrong arguments for {name}")),
        }
    }
    fn consume(&mut self) -> Res<()> {
        self.budget = self.budget.checked_sub(1).ok_or("function exceeds evaluation budget")?;
        Ok(())
    }
    fn expr(&mut self, f: &Function, env: &Env, id: usize, depth: usize) -> Res<Value> {
        self.consume()?;
        if depth > 64 {
            return Err("expression too deep".into());
        }
        let d = depth + 1;
        match &f.terms[id] {
            Term::Number(x, ty, line) => {
                self.line = *line;
                Ok(Value { ty: *ty, v: vec![self.put(Op::Const(*x))?] })
            }
            Term::Name(name, line) => {
                self.line = *line;
                if let Some(v) = env.get(name) {
                    return Ok(v.clone());
                }
                // A function of nothing is a number that goes by a name: `dial` makes one (source.rs).
                if self.functions.get(name).is_some_and(|f| f.syntax.params.is_empty()) {
                    return self.call(name, &[], *line);
                }
                Err(format!("unknown variable {name}"))
            }
            Term::Unary(op, a, line) => {
                let v = self.expr(f, env, *a, d)?;
                self.line = *line;
                let begin = self.program.ops.len();
                let result = match op.as_str() {
                    "-" => self.unary(U::Neg, &v),
                    "+" if !v.ty.pred => Ok(v),
                    "!" if v.ty.pred => {
                        let k = self.put(Op::Const(0.))?;
                        Ok(Value { ty: BOOL, v: vec![self.put(Op::Binary(B::Eq, v.v[0], k))?] })
                    }
                    _ => Err(format!("invalid operand to {op}")),
                }?;
                self.direct(*line, begin, result)
            }
            Term::Binary(op, a, b, line) => {
                let x = self.expr(f, env, *a, d)?;
                let y = self.expr(f, env, *b, d)?;
                self.line = *line;
                if op == "%" {
                    return self.call("mod", &[x, y], *line);
                }
                let begin = self.program.ops.len();
                let result = if op == "&&" || op == "||" || (x.ty.pred && (op == "==" || op == "!=")) {
                    same(BOOL, x.ty)?;
                    same(BOOL, y.ty)?;
                    let k = match op.as_str() {
                        "&&" => B::Min,
                        "||" => B::Max,
                        "==" => B::Eq,
                        _ => B::Ne,
                    };
                    Value { ty: BOOL, v: vec![self.put(Op::Binary(k, x.v[0], y.v[0]))?] }
                } else {
                    self.binary(
                        match op.as_str() {
                            "+" => B::Add,
                            "-" => B::Sub,
                            "*" => B::Mul,
                            "/" => B::Div,
                            ">" => B::Gt,
                            "<" => B::Lt,
                            ">=" => B::Ge,
                            "<=" => B::Le,
                            "==" => B::Eq,
                            "!=" => B::Ne,
                            _ => return Err("unknown operator".into()),
                        },
                        &x,
                        &y,
                    )?
                };
                self.direct(*line, begin, result)
            }
            Term::Call(name, args, line) => {
                let values = args.iter().map(|a| self.expr(f, env, *a, d)).collect::<Res<Vec<_>>>()?;
                self.line = *line;
                self.call(name, &values, *line)
            }
            Term::Swizzle(id, field, line) => {
                let x = self.expr(f, env, *id, d)?;
                self.line = *line;
                if x.ty.n == 1 || x.ty.matrix || field.len() > 4 {
                    return Err(format!("invalid vector selection .{field}"));
                }
                let mut v = Vec::new();
                for c in field.bytes() {
                    let n = match c {
                        b'x' | b'r' => 0,
                        b'y' | b'g' => 1,
                        b'z' | b'b' => 2,
                        b'w' | b'a' => 3,
                        _ => return Err(format!("bad swizzle .{field}")),
                    };
                    v.push(*x.v.get(n).ok_or_else(|| format!("component .{field} out of range"))?);
                }
                Ok(Value { ty: Ty { n: v.len(), ..x.ty }, v })
            }
        }
    }
    // Early exits become a chain of selects. A conditional that assigns variables keeps
    // only the incoming bindings and joins the two versions of each changed one.
    fn merge(&mut self, line: usize, p: &Value, a: &Value, b: &Value) -> Res<Value> {
        let begin = self.program.ops.len();
        self.line = line;
        let result = self.select(p, a, b)?;
        self.direct(line, begin, result)
    }
    fn returned(&mut self, mut out: Value, guards: Vec<(Value, bool, Value, usize)>) -> Res<Option<Value>> {
        for (p, when, v, line) in guards.into_iter().rev() {
            out = if when { self.merge(line, &p, &v, &out)? } else { self.merge(line, &p, &out, &v)? };
        }
        Ok(Some(out))
    }

    fn scope(&mut self, env: &Env) -> Res<Env> {
        self.budget = self.budget.checked_sub(env.len()).ok_or("function exceeds evaluation budget")?;
        Ok(env.clone())
    }

    fn block(&mut self, f: &Function, body: &[Stmt], env: &mut Env) -> Res<Option<Value>> {
        let mut guards = Vec::new();
        for (i, stmt) in body.iter().enumerate() {
            self.consume()?;
            match stmt {
                Stmt::Assign(name, declare, id, line) => {
                    let v = self.expr(f, env, *id, 0)?;
                    self.line = *line;
                    match (declare, env.get(name)) {
                        (true, Some(_)) => return Err(format!("{name} already declared")),
                        (false, None) => return Err(format!("undeclared variable {name}")),
                        (false, Some(old)) => same(old.ty, v.ty)?,
                        _ => (),
                    }
                    env.insert(name.clone(), v);
                }
                Stmt::Return(id, line) => {
                    if i + 1 < body.len() {
                        self.line = body[i + 1].line();
                        return Err("unreachable statement".into());
                    }
                    let out = self.expr(f, env, *id, 0)?;
                    self.line = *line;
                    same(f.result, out.ty)?;
                    return self.returned(out, guards);
                }
                Stmt::For(key, a, b, inner, line) => {
                    self.line = *line;
                    if env.contains_key(key) {
                        return Err(format!("{key} already declared"));
                    }
                    // A zero-trip loop must also type-check. Discard its instructions.
                    let mark = self.program.ops.len();
                    for n in *a..(*b).max(a + 1) {
                        self.consume()?;
                        let mut local = self.scope(env)?;
                        local.insert(key.clone(), self.scalar(n as f32)?);
                        if self.block(f, inner, &mut local)?.is_some() {
                            return Err("return inside loop".into());
                        }
                        if a >= b {
                            self.program.ops.truncate(mark)
                        } else {
                            for (k, x) in env.iter_mut() {
                                *x = local[k].clone()
                            }
                        }
                    }
                }
                Stmt::If(test, yes, no, line) => {
                    let p = self.expr(f, env, *test, 0)?;
                    self.line = *line;
                    same(BOOL, p.ty)?;
                    let (mut a, mut b) = (self.scope(env)?, self.scope(env)?);
                    let x = self.block(f, yes, &mut a)?;
                    let y = self.block(f, no, &mut b)?;
                    match (x, y) {
                        (Some(u), Some(v)) => {
                            if i + 1 < body.len() {
                                self.line = body[i + 1].line();
                                return Err("unreachable statement".into());
                            }
                            let out = self.merge(*line, &p, &u, &v)?;
                            return self.returned(out, guards);
                        }
                        (None, None) => {
                            for (k, cur) in env.iter_mut() {
                                *cur = self.merge(*line, &p, &a[k], &b[k])?
                            }
                        }
                        (Some(u), None) => {
                            guards.push((p, true, u, *line));
                            for (k, cur) in env.iter_mut() {
                                *cur = b[k].clone()
                            }
                        }
                        (None, Some(v)) => {
                            guards.push((p, false, v, *line));
                            for (k, cur) in env.iter_mut() {
                                *cur = a[k].clone()
                            }
                        }
                    }
                }
            }
        }
        if let Some((_, _, _, line)) = guards.first() {
            self.line = *line;
            return Err("not all paths return a value".into());
        }
        Ok(None)
    }
}

pub(super) fn compile(
    name: &str,
    f: &Function,
    functions: &HashMap<String, Arc<Cached>>,
    mut trace: Option<&mut super::ops::Trace>,
) -> Result<Program, (usize, String)> {
    if let Some(t) = trace.as_deref_mut() {
        t.enter(name);
    }
    let mut state = Lower { program: Program::default(), functions, budget: 1 << 20, trace, line: 1 };
    let mut env = Env::new();
    let mut input = 0;
    for (name, ty) in &f.params {
        let mut v = Vec::new();
        for _ in 0..ty.n {
            v.push(state.put(Op::Input(input)).map_err(|e| (1, e))?);
            input += 1;
        }
        env.insert(name.clone(), Value { ty: *ty, v });
        state.program.inputs.push((name.clone(), ty.n));
    }
    let result =
        state.block(f, &f.body, &mut env).map_err(|e| (state.line, e))?.ok_or_else(|| (1, "missing return".to_owned()))?;
    state.program.outputs = result.v;
    Ok(state.program)
}

#[test]
fn pruning_preserves_input_positions_duplicate_results_and_float_bits() {
    let mut p = Program {
        inputs: vec![("v".into(), 2)],
        ops: vec![Op::Input(0), Op::Input(1), Op::Noise([0, 0, 0]),
                  Op::Const(-0.), Op::Const(f32::from_bits(0xffc00001)),
                  Op::Select(1, 4, 3), Op::Select(0, 2, 3)],
        outputs: vec![5, 5, 1],
    };
    p.prune(true);
    assert_eq!(p.outputs, [4, 4, 1]);
    assert_eq!(&p.ops[..2], &[Op::Input(0), Op::Input(1)]);
    assert_eq!(p.ops.len(), 5);
    assert_eq!(p.ops[4], Op::Select(1, 3, 2));
    p.prune(false);
    assert_eq!(p.outputs, [3, 3, 0]);
    assert_eq!(p.ops[0], Op::Input(1));
    assert!(matches!(p.ops[1], Op::Const(x) if x.to_bits() == (-0.0f32).to_bits()));
    assert!(matches!(p.ops[2], Op::Const(x) if x.to_bits() == 0xffc00001));
}

#[test]
fn cached_callers_do_not_copy_or_retain_a_discarded_loop() {
    let mut c = super::Compiler::default();
    c.update("func f(x float) float { for i := 0; i < 256; i++ { y := sin(x+i) }; return x }
              func g(x float) float { return f(f(x)) }", "g").unwrap();
    for name in ["f", "g"] {
        let p = c.function(name).unwrap();
        assert_eq!(p.ops, [Op::Input(0)]);
        assert!(p.ops.capacity() <= 4);
    }
}
