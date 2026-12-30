//! The skin out of its corners: round every smallest edge the skin cuts, the corners of the cells about that edge are one face. Each side two cells share is cut an even
//! number of times by what goes round it, so every seam has two sides, however large the one cell and however small the other. There is nothing to close afterwards.
use crate::{
    block::{others, sheets, Block, N, NONE},
    tree::{Node, Tree},
};
use glam::Vec3;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};

/// A corner by its block and its place there. The highest bit: the cell it belongs to has none of its own, and one is asked for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Name(u64);
impl Name {
    const WANTED: u64 = 1 << 63;
    fn corner(block: usize, corner: u16) -> Name {
        Name((block as u64) << 16 | corner as u64)
    }
    fn wanted(block: usize, cell: usize) -> Name {
        Name(Name::WANTED | (block as u64) << 16 | cell as u64)
    }
    pub(crate) fn is_wanted(self) -> bool {
        self.0 & Name::WANTED != 0
    }
    pub fn block(self) -> usize {
        ((self.0 & !Name::WANTED) >> 16) as usize
    }
    /// Its place in the block: which corner, or which cell asks for one.
    pub(crate) fn last(self) -> usize {
        (self.0 & 0xffff) as usize
    }
}

/// Three or four corners round an edge; of three the last is said twice.
pub type Face = [Name; 4];

/// The faces of one block, and what could not be made: edges cut at the very end of all space that was asked for, and edges that a neighbour knows nothing of.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Woven {
    pub faces: Vec<Face>,
    pub open: u32,
    pub torn: u32,
}

/// All faces round edges that belong to a block: of blocks as small as itself that share an edge, one speaks for it, and none where a smaller one does.
pub fn woven(t: &Tree, own: usize) -> Woven {
    let (key, block) = &t.blocks[own];
    let mut out = Woven::default();
    if !block.is_cut() { return out }
    let (low, _) = key.span();
    let wide = 1i32 << key.level;
    for axis in 0..3 {
        let (u, v) = others(axis);
        for c in 0..=N {
            for b in 0..=N {
                for a in 0..N {
                    let mut at = [0; 3];
                    (at[axis], at[u], at[v]) = (a, b, c);
                    let mut to = at;
                    to[axis] += 1;
                    let from = block.inside(at[0], at[1], at[2]);
                    if from == block.inside(to[0], to[1], to[2]) { continue }
                    if let Some(f) = round(t, own, block, at, axis, from, &mut out, low, wide) { out.faces.push(f) }
                }
            }
        }
    }
    out
}

/// The four cells round an edge, by which side of it they are on along the two other axes, going round it.
const ROUND: [[usize; 2]; 4] = [[0, 0], [1, 0], [1, 1], [0, 1]];
/// Who speaks first.
const FIRST: [usize; 4] = [2, 3, 1, 0];

#[allow(clippy::too_many_arguments)]
fn round(t: &Tree, own: usize, block: &Block, at: [usize; 3], axis: usize, from: bool, out: &mut Woven, low: [i32; 3], wide: i32) -> Option<Face> {
    let (u, v) = others(axis);
    let level = t.blocks[own].0.level;
    let beside = |[su, sv]: [usize; 2]| -> Option<[usize; 3]> {
        // The cell on that side, if it is one of this block.
        if at[u] + su == 0 || at[u] + su > N || at[v] + sv == 0 || at[v] + sv > N { return None }
        let mut c = at;
        c[u] = at[u] + su - 1;
        c[v] = at[v] + sv - 1;
        Some(c)
    };
    let mut names = [Name(0); 4];
    let mut speaks: [Option<usize>; 4] = [None; 4];
    for (i, side) in ROUND.into_iter().enumerate() {
        let (who, cell, same) = if let Some(c) = beside(side) { (own, c, true) } else {
            let mut place: [i32; 3] = std::array::from_fn(|k| low[k] + at[k] as i32 * wide);
            if side[0] == 0 { place[u] -= 1 }
            if side[1] == 0 { place[v] -= 1 }
            let Some((node, l)) = t.find(place) else { out.open += 1; return None };
            // Smaller ones there: the edge is theirs, piece by piece.
            if l < level { return None }
            let Node::Block(b) = node else { out.torn += 1; return None };
            let k = &t.blocks[b as usize].0;
            (b as usize, std::array::from_fn(|i| ((place[i] >> l) - k.at[i] * N as i32) as usize), l == level)
        };
        if same { speaks[i] = Some(who) }
        let b: &Block = if who == own { block } else { &t.blocks[who].1 };
        let first = b.first(cell);
        names[i] = if first == NONE { Name::wanted(who, cell[0] + N * (cell[1] + N * cell[2])) } else if same {
            // Several sheets may go through one cell: the one that cuts this edge.
            let s = sheets(b.mask(cell));
            Name::corner(who, first + if s.many > 1 { s.of[4 * axis + (1 - side[0]) + 2 * (1 - side[1])] as u16 } else { 0 })
        } else { Name::corner(who, first) };
    }
    if FIRST.into_iter().find_map(|i| speaks[i]) != Some(own) { return None }
    // Round x and z it goes with the axis, round y against it; and the skin looks from inside out.
    if (axis == 1) == from { names.reverse() }
    let mut face: Vec<Name> = vec![];
    for n in names { if face.last() != Some(&n) { face.push(n) } }
    while face.len() > 1 && face.first() == face.last() { face.pop(); }
    match face[..] {
        [a, b, c] => Some([a, b, c, c]),
        [a, b, c, d] => Some([a, b, c, d]),
        // The edge lies within one cell, or between two that were folded: nothing goes round it.
        _ => None,
    }
}

/// A net of corners and faces, not yet sorted out.
pub struct Cloth {
    pub at: Vec<Vec3>,
    pub normal: Vec<Vec3>,
    pub held: Vec<u8>,
    pub faces: Vec<[u32; 3]>,
    pub open: u32,
    pub torn: u32,
    /// Corners that were made for cells that had none.
    pub made: u32,
}

/// All blocks of a tree sewn together.
pub fn sewn(t: &Tree) -> Cloth {
    let woven: Vec<Woven> = (0..t.blocks.len()).into_par_iter().map(|b| woven(t, b)).collect();
    together(t, &woven)
}

/// Where each block's corners begin among all, and the corners that were asked for cells without one, in the middle of what stands round them.
pub(crate) struct Order {
    first: Vec<u32>,
    loose: HashMap<Name, u32>,
    pub more: Vec<(Vec3, Vec3)>,
}
impl Order {
    pub fn of(t: &Tree, woven: &[Woven]) -> Order {
        let mut first = Vec::with_capacity(t.blocks.len() + 1);
        let mut n = 0u32;
        for (_, b) in &t.blocks { first.push(n); n += b.corners.len() as u32 }
        first.push(n);
        let mut asked: BTreeMap<Name, (Vec3, Vec3, f32)> = BTreeMap::new();
        for f in woven.iter().flat_map(|w| &w.faces).filter(|f| f.iter().any(|n| n.is_wanted())) {
            let known: Vec<_> = f.iter().filter(|n| !n.is_wanted()).map(|n| &t.blocks[n.block()].1.corners[n.last()]).collect();
            for n in f.iter().filter(|n| n.is_wanted()) {
                let e = asked.entry(*n).or_default();
                for c in &known { *e = (e.0 + Vec3::from(c.at), e.1 + Vec3::from(c.normal), e.2 + 1.) }
            }
        }
        let (mut loose, mut more) = (HashMap::new(), vec![]);
        for (name, (at, way, many)) in asked {
            let (key, _) = &t.blocks[name.block()];
            let (cell, wide) = (name.last(), 1i32 << key.level);
            let c = [cell % N, cell / N % N, cell / N / N];
            let corner = |far: i32| Vec3::from(std::array::from_fn::<f32, 3, _>(|k| t.lattice.place(k, (key.at[k] * N as i32 + c[k] as i32 + far) * wide)));
            let (low, high) = (corner(0), corner(1));
            let at = if many > 0. { (at / many).clamp(low, high) } else { (low + high) * 0.5 };
            loose.insert(name, more.len() as u32);
            more.push((at, way.normalize_or(Vec3::Y)));
        }
        Order { first, loose, more }
    }
    /// Which of the corners that were made, if it is one.
    pub fn loose(&self, n: Name) -> Option<u32> {
        n.is_wanted().then(|| self.loose[&n])
    }
    pub fn number(&self, n: Name) -> u32 {
        match self.loose(n) { Some(k) => self.first[self.first.len() - 1] + k, None => self.first[n.block()] + n.last() as u32 }
    }
}

pub(crate) fn together(t: &Tree, woven: &[Woven]) -> Cloth {
    let order = Order::of(t, woven);
    let mut cloth = Cloth { at: vec![], normal: vec![], held: vec![], faces: vec![], open: woven.iter().map(|w| w.open).sum(), torn: woven.iter().map(|w| w.torn).sum(), made: order.more.len() as u32 };
    for c in t.blocks.iter().flat_map(|(_, b)| &b.corners) {
        cloth.at.push(Vec3::from(c.at));
        cloth.normal.push(Vec3::from(c.normal));
        cloth.held.push(c.held);
    }
    for (at, way) in &order.more { cloth.at.push(*at); cloth.normal.push(*way); cloth.held.push(1) }
    let (order, at, held) = (&order, &cloth.at[..], &cloth.held[..]);
    let faces = woven.par_iter().flat_map_iter(move |w| w.faces.iter().flat_map(move |f| cut(f.map(|n| order.number(n)), at, held))).collect();
    cloth.faces = faces;
    cloth
}

/// Four corners as two triangles: along an edge of the shape if two of them lie on one, or else over the shorter way.
pub(crate) fn cut(q: [u32; 4], at: &[Vec3], held: &[u8]) -> impl Iterator<Item = [u32; 3]> {
    let two = if q[2] == q[3] { [Some([q[0], q[1], q[2]]), None] } else {
        let (p, h) = (q.map(|i| at[i as usize]), q.map(|i| held[i as usize] > 1));
        let (one, other) = (h[0] && h[2], h[1] && h[3]);
        let first = if one != other { one } else { p[0].distance_squared(p[2]) <= p[1].distance_squared(p[3]) };
        if first {
            [Some([q[0], q[1], q[2]]), Some([q[0], q[2], q[3]])]
        } else {
            [Some([q[1], q[2], q[3]]), Some([q[1], q[3], q[0]])]
        }
    };
    two.into_iter().flatten()
}/// The middles of the seams that have no other side, where the shape itself has one: not those at the sides of a box that cuts it off.
pub(crate) fn gaps(t: &Tree, field: &crate::field::Field) -> Vec<glam::Vec3> {
    let c = sewn(t);
    let mut seams: Vec<(u32, u32, i32)> = c.faces.iter().filter(|f| f[0] != f[1] && f[1] != f[2] && f[2] != f[0]).flat_map(|f| (0..3).map(|k| { let (a, b) = (f[k], f[(k + 1) % 3]); if a < b { (a, b, 1) } else { (b, a, -1) } })).collect();
    seams.sort_unstable();
    let edge = if field.is_closed() { f32::MIN } else { 2. * t.detail.fine };
    seams.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)).filter(|s| s.iter().map(|e| e.2).sum::<i32>() != 0)
        .map(|s| (c.at[s[0].0 as usize] + c.at[s[0].1 as usize]) * 0.5)
        .filter(|p| edge == f32::MIN || (*p - field.low).min_element().min((field.high - *p).min_element()) > edge).collect()
}
