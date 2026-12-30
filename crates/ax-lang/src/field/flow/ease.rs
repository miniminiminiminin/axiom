//! Say a body again in fewer instructions: nothing that nobody asks for, short loops written out, small branches as a choice of both. The
//! builder (ir.rs) works out what is constant, joins what is equal and moves out of loops what does not change in them.
use super::ir::{Block, Body, Builder, Item, Kind, Loop, Carry, Scope, Val, Bin, NONE, MAX_NODES};

type Res<T> = Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ease {
    /// A loop of known length is written out if that comes to no more instructions than this.
    pub unroll: usize,
    /// A branch becomes both its arms and a choice if they are no more instructions than this.
    pub both: usize,
    /// No loop and no branch may be left, whatever that costs.
    pub flat: bool,
}
impl Default for Ease {
    fn default() -> Self {
        Ease { unroll: 96, both: 10, flat: false }
    }
}
impl Ease {
    pub const FLAT: Ease = Ease { unroll: 1 << 17, both: 1 << 17, flat: true };
}

struct Graft<'a> {
    old: &'a Body,
    live: Vec<bool>,
    to: Vec<Val>,
    how: Ease,
}

/// The same body in fewer instructions.
pub fn ease(body: &Body, how: &Ease) -> Res<Body> {
    let mut now = once(body, how)?;
    for _ in 0..5 {
        let next = once(&now, how)?;
        if next.len() >= now.len() && next.nodes.len() >= now.nodes.len() {
            break;
        }
        now = next;
    }
    Ok(now)
}
fn once(body: &Body, how: &Ease) -> Res<Body> {
    let mut b = Builder::new();
    let mut g = Graft { old: body, live: body.live(), to: vec![NONE; body.nodes.len()], how: *how };
    g.block(&mut b, &body.code)?;
    let outs = body.outs.iter().map(|v| g.at(*v)).collect::<Res<Vec<_>>>()?;
    let made = b.finish(outs)?;
    Ok(swept(&made))
}

/// Only what is asked for, numbered without gaps.
pub fn swept(body: &Body) -> Body {
    fn walk(old: &Body, code: &[Item], live: &[bool], to: &mut Vec<Val>, new: &mut Body) -> Block {
        let mut out = vec![];
        let give = |v: Val, to: &mut Vec<Val>, new: &mut Body| {
            to[v as usize] = new.nodes.len() as Val;
            let node = old.nodes[v as usize];
            new.nodes.push(super::ir::Node { op: node.op.map(|a| to[a as usize]), kind: node.kind });
            to[v as usize]
        };
        for item in code {
            match item {
                Item::Do(v) if live[*v as usize] => out.push(Item::Do(give(*v, to, new))),
                Item::Do(_) => (),
                Item::If(x) => {
                    let outs: Vec<_> = x.outs.iter().filter(|o| live[o[0] as usize]).collect();
                    if outs.is_empty() {
                        continue;
                    }
                    let yes = walk(old, &x.yes, live, to, new);
                    let no = walk(old, &x.no, live, to, new);
                    let outs = outs.into_iter().map(|o| [give(o[0], to, new), to[o[1] as usize], to[o[2] as usize]]).collect();
                    out.push(Item::If(Box::new(super::ir::Branch { test: to[x.test as usize], yes, no, outs })));
                }
                Item::Loop(l) => {
                    let kept: Vec<&Carry> = l.carries.iter().filter(|c| live[c.inside as usize] || live[c.after as usize]).collect();
                    if !kept.iter().any(|c| live[c.after as usize]) {
                        continue;
                    }
                    let counter = give(l.counter, to, new);
                    kept.iter().for_each(|c| _ = give(c.inside, to, new));
                    let head = walk(old, &l.head, live, to, new);
                    let go = l.go.map(|g| to[g as usize]);
                    let body = walk(old, &l.body, live, to, new);
                    let carries = kept
                        .iter()
                        .map(|c| Carry { first: to[c.first as usize], inside: to[c.inside as usize], next: to[c.next as usize], after: give(c.after, to, new) })
                        .collect();
                    out.push(Item::Loop(Box::new(Loop { counter, from: to[l.from as usize], to: to[l.to as usize], most: l.most, carries, head, go, body })));
                }
            }
        }
        out
    }
    let live = body.live();
    let mut to = vec![NONE; body.nodes.len()];
    let mut new = Body::default();
    new.code = walk(body, &body.code, &live, &mut to, &mut new);
    new.outs = body.outs.iter().map(|v| to[*v as usize]).collect();
    new
}

impl Graft<'_> {
    fn at(&self, v: Val) -> Res<Val> {
        match self.to[v as usize] {
            NONE => Err(format!("%{v} was asked for before it was known")),
            n => Ok(n),
        }
    }
    fn block(&mut self, b: &mut Builder, code: &[Item]) -> Res<()> {
        for item in code {
            if b.overflow || b.nodes.len() >= MAX_NODES {
                return Err(format!("it comes to more than {MAX_NODES} instructions"));
            }
            match item {
                Item::Do(v) => {
                    if !self.live[*v as usize] {
                        continue;
                    }
                    let node = self.old.nodes[*v as usize];
                    let op = node.op.map(|a| self.to[a as usize]);
                    if op.reads().count() != node.op.reads().count() {
                        return Err(format!("%{v} reads what is not known yet"));
                    }
                    self.to[*v as usize] = b.emit(op, node.kind);
                }
                Item::If(x) => {
                    let outs: Vec<[Val; 3]> = x.outs.iter().copied().filter(|o| self.live[o[0] as usize]).collect();
                    if outs.is_empty() {
                        continue;
                    }
                    let test = self.at(x.test)?;
                    if let Some(yes) = b.as_b(test) {
                        self.block(b, if yes { &x.yes } else { &x.no })?;
                        for o in outs {
                            self.to[o[0] as usize] = self.at(o[if yes { 1 } else { 2 }])?;
                        }
                        continue;
                    }
                    b.open(Scope::Straight);
                    self.block(b, &x.yes)?;
                    let one = outs.iter().map(|o| self.at(o[1])).collect::<Res<Vec<_>>>()?;
                    let yes = b.close();
                    b.open(Scope::Straight);
                    self.block(b, &x.no)?;
                    let two = outs.iter().map(|o| self.at(o[2])).collect::<Res<Vec<_>>>()?;
                    let no = b.close();
                    let pairs: Vec<[Val; 2]> = one.into_iter().zip(two).map(|(a, b)| [a, b]).collect();
                    let given = b.branch(test, yes, no, &pairs, if self.how.flat { usize::MAX } else { self.how.both });
                    outs.iter().zip(given).for_each(|(o, v)| self.to[o[0] as usize] = v);
                }
                Item::Loop(l) => self.round(b, l)?,
            }
        }
        Ok(())
    }
    /// Instructions a block comes to when every loop in it of known length is written out.
    fn size(&self, code: &[Item]) -> usize {
        code.iter()
            .map(|i| match i {
                Item::Do(v) => (self.live[*v as usize] && !self.old.op(*v).fixed()) as usize,
                Item::If(x) => self.size(&x.yes).saturating_add(self.size(&x.no)).saturating_add(1),
                Item::Loop(l) => self.size(&l.head).saturating_add(self.size(&l.body)).saturating_add(1).saturating_mul(l.most as usize),
            })
            .fold(0, usize::saturating_add)
    }
    fn round(&mut self, b: &mut Builder, l: &Loop) -> Res<()> {
        let live = |g: &Self, v: Val| g.live[v as usize];
        let carries: Vec<Carry> = l.carries.iter().copied().filter(|c| live(self, c.inside) || live(self, c.after)).collect();
        if !carries.iter().any(|c| live(self, c.after)) {
            return Ok(());
        }
        let (from, to) = (self.at(l.from)?, self.at(l.to)?);
        let first = carries.iter().map(|c| self.at(c.first)).collect::<Res<Vec<_>>>()?;
        let times = match (b.as_i(from), b.as_i(to)) {
            (Some(a), Some(z)) => Some((z as i64 - a as i64).clamp(0, l.most as i64) as usize),
            _ => None,
        };
        if times == Some(0) {
            carries.iter().zip(&first).for_each(|(c, v)| self.to[c.after as usize] = *v);
            return Ok(());
        }
        let known = times.is_some_and(|n| l.go.is_none() && (n == 1 || self.size(&l.body).saturating_mul(n) <= self.how.unroll));
        if self.how.flat || known {
            return self.written_out(b, l, &carries, first, [from, to], times);
        }
        b.open(Scope::Head);
        let counter = b.var(Kind::I32);
        let [lo, hi] = [b.range(from)[0], b.range(to)[1] - 1];
        b.within(counter, lo, hi.max(lo).min(lo + l.most as i64 + b.range(from)[1] - lo));
        self.to[l.counter as usize] = counter;
        // What goes round unchanged is what it was before.
        let still: Vec<bool> = carries.iter().map(|c| c.next == c.inside || (c.next == c.first && self.old.op(c.first).fixed())).collect();
        let mut inside = vec![];
        for ((c, first), still) in carries.iter().zip(&first).zip(&still) {
            let v = if *still { *first } else { b.var(self.old.kind(c.inside)) };
            self.to[c.inside as usize] = v;
            inside.push(v);
        }
        self.block(b, &l.head)?;
        let go = l.go.map(|g| self.at(g)).transpose()?.filter(|g| b.as_b(*g) != Some(true));
        b.open(Scope::Body);
        self.block(b, &l.body)?;
        let next = carries.iter().map(|c| self.at(c.next)).collect::<Res<Vec<_>>>()?;
        let body = b.close();
        let head = b.close();
        let mut kept = vec![];
        for (k, c) in carries.iter().enumerate() {
            self.to[c.after as usize] = if still[k] {
                first[k]
            } else {
                let after = b.var(self.old.kind(c.inside));
                kept.push(Carry { first: first[k], inside: inside[k], next: next[k], after });
                after
            };
        }
        if !kept.is_empty() {
            b.push(Item::Loop(Box::new(Loop { counter, from, to, most: l.most, carries: kept, head, go, body })));
        }
        Ok(())
    }
    /// One time after the other. Where it cannot be known now how often that is, whoever is done keeps what they have.
    fn written_out(&mut self, b: &mut Builder, l: &Loop, carries: &[Carry], mut now: Vec<Val>, [from, to]: [Val; 2], times: Option<usize>) -> Res<()> {
        let mut on = b.truth(true);
        for k in 0..times.unwrap_or(l.most as usize) {
            let step = b.whole(k as i32);
            let counter = b.bin(Bin::IAdd, from, step);
            if times.is_none() {
                let more = b.bin(Bin::ILt, counter, to);
                on = b.bin(Bin::Both, on, more);
            }
            self.to[l.counter as usize] = counter;
            carries.iter().zip(&now).for_each(|(c, v)| self.to[c.inside as usize] = *v);
            self.block(b, &l.head)?;
            if let Some(go) = l.go {
                let go = self.at(go)?;
                on = b.bin(Bin::Both, on, go);
            }
            if b.as_b(on) == Some(false) {
                break;
            }
            self.block(b, &l.body)?;
            let next = carries.iter().map(|c| self.at(c.next)).collect::<Res<Vec<_>>>()?;
            for (v, n) in now.iter_mut().zip(next) {
                *v = b.pick(on, n, *v);
            }
            if b.overflow {
                return Err(format!("written out it comes to more than {MAX_NODES} instructions"));
            }
        }
        carries.iter().zip(now).for_each(|(c, v)| self.to[c.after as usize] = v);
        Ok(())
    }
}
