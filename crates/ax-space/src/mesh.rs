//! A skin as corners and triangles, with what can be said of it: whether it closes, how many pieces and how many holes through it there are, what it holds, how far off the
//! formula it lies; and how it goes on to who draws it.
use crate::{field::Field, tree::{Detail, Tally, Tree}, weave, Res};
use glam::{vec3, Vec3};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    /// mm.
    pub at: Vec<Vec3>,
    /// The way the skin looks there; on an edge the middle of what meets.
    pub normal: Vec<Vec3>,
    /// 1 on a face, 2 along an edge, 3 where edges meet.
    pub held: Vec<u8>,
    pub faces: Vec<[u32; 3]>,
    /// Which part of the shape each face belongs to; empty if it has none.
    pub part: Vec<u16>,
    pub tally: Tally,
    /// Edges cut at the end of the box, where the skin is open.
    pub open: u32,
}

/// What a skin is found to be.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Whole {
    /// Seams with one side only, with more than two, and with not as many sides that go the one way round as the other.
    pub open: usize,
    pub crowded: usize,
    pub turned: usize,
    /// Pieces that hang together, and holes one can put a string through, all pieces together. Holes only count where nothing is open or crowded.
    pub pieces: usize,
    pub holes: usize,
    /// mm2 and mm3.
    pub area: f64,
    pub volume: f64,
}
impl Whole {
    /// Every seam has two sides, and nowhere do more than two faces meet in one.
    pub fn closed(&self) -> bool {
        self.sewn() && self.crowded == 0
    }
    /// It lets nothing through: every face has another beside it at every seam, going the other way round. Two pairs of faces that share a seam (`crowded`) leave no hole either;
    /// `Mesh::parted` takes them apart wherever they can be told from each other.
    pub fn sewn(&self) -> bool {
        self.open == 0 && self.turned == 0
    }
}

/// How far a skin lies off its formula, mm: in the mean and at most, at its corners and in the middle of its faces.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Off {
    pub mean: f32,
    pub most: f32,
    pub at: Vec3,
}

/// Corners as a card draws them: one for each way a place looks.
#[derive(Clone, Debug, Default)]
pub struct Drawn {
    pub at: Vec<Vec3>,
    pub normal: Vec<Vec3>,
    pub part: Vec<u16>,
    pub faces: Vec<[u32; 3]>,
}

/// The seam of a face from its corner `k` on.
fn seam(f: &[u32; 3], k: usize) -> u64 {
    let (a, b) = (f[k], f[(k + 1) % 3]);
    (a.min(b) as u64) << 32 | (a.max(b) as u64) << 1 | (a < b) as u64
}
fn root(to: &mut [u32], mut i: u32) -> u32 {
    while to[i as usize] != i { to[i as usize] = to[to[i as usize] as usize]; i = to[i as usize] }
    i
}
fn join(to: &mut [u32], a: u32, b: u32) {
    let (a, b) = (root(to, a), root(to, b));
    to[a.max(b) as usize] = a.min(b);
}

impl Mesh {
    /// The skin of a shape, closed at the sides of its box. Where something thinner than a cell is found, or two skins face one another across less than one, cells are halved
    /// until they part it, unless `detail` says how often.
    pub fn of(field: &Field, detail: Detail) -> Res<Mesh> {
        let field = field.closed();
        let tree = Tree::of(&field, detail.careful())?;
        Ok(Mesh::from(&field, &tree))
    }
    pub fn from(field: &Field, tree: &Tree) -> Mesh {
        let c = weave::sewn(tree);
        let mut m = Mesh { at: c.at, normal: c.normal, held: c.held, faces: c.faces, part: vec![], tally: tree.tally, open: c.open + c.torn };
        m.faces.retain(|[a, b, c]| a != b && b != c && c != a);
        m.used();
        m.parted();
        if field.has_parts() {
            let mid: Vec<Vec3> = m.faces.par_iter().map(|f| f.iter().map(|i| m.at[*i as usize]).sum::<Vec3>() / 3.).collect();
            m.part = field.parts(&mid);
        }
        m
    }
    pub fn is_empty(&self) -> bool {
        self.faces.is_empty()
    }
    /// Let go of corners no face has.
    pub(crate) fn used(&mut self) {
        let mut to = vec![u32::MAX; self.at.len()];
        self.faces.iter().flatten().for_each(|i| to[*i as usize] = 0);
        let mut n = 0;
        for t in to.iter_mut().filter(|t| **t == 0) { *t = n; n += 1 }
        if n as usize == to.len() { return }
        fn left<T: Copy>(v: &mut Vec<T>, to: &[u32]) {
            let mut k = 0;
            v.retain(|_| { k += 1; to[k - 1] != u32::MAX });
        }
        left(&mut self.at, &to);
        left(&mut self.normal, &to);
        left(&mut self.held, &to);
        self.faces.iter_mut().flatten().for_each(|i| *i = to[*i as usize]);
    }

    /// Every seam as one number for each face at it, in order: the lower corner, the higher one, and by the last bit which way the face goes along it.
    fn seams(&self) -> Vec<u64> {
        let mut all: Vec<u64> = self.faces.par_iter().flat_map_iter(|f| [seam(f, 0), seam(f, 1), seam(f, 2)]).collect();
        all.par_sort_unstable();
        all
    }
    /// Where a skin touches itself along a seam, four faces meet in it: two cells that each bring one sheet to a side whose cuts go through it twice, or a large cell beside
    /// small ones. There it is taken apart: each pair of faces that hang together gets corners of its own, at the same place, and every seam has two sides again.
    pub(crate) fn parted(&mut self) {
        let mut doubt = vec![false; self.at.len()];
        let mut any = false;
        for s in self.seams().chunk_by(|a, b| a >> 1 == b >> 1).filter(|s| s.len() > 2) {
            any = true;
            (doubt[(s[0] >> 32) as usize], doubt[(s[0] as u32 >> 1) as usize]) = (true, true);
        }
        if !any { return }
        // Only faces at such corners are asked. A place in `fan` is one corner of one of them; those that hang together about their corner have one root.
        let near: Vec<u32> = (0..self.faces.len() as u32).filter(|f| self.faces[*f as usize].iter().any(|i| doubt[*i as usize])).collect();
        let mut fan: Vec<u32> = (0..near.len() as u32 * 3).collect();
        let mut seams: Vec<(u64, u32)> = vec![];
        for (n, f) in near.iter().enumerate() {
            let f = &self.faces[*f as usize];
            for k in 0..3 { if doubt[f[k] as usize] || doubt[f[(k + 1) % 3] as usize] { seams.push((seam(f, k), (n * 3 + k) as u32)) } }
        }
        seams.sort_unstable();
        // The places of a seam's lower and of its higher corner in the face that says it.
        let ends = |(way, at): (u64, u32)| -> [u32; 2] { let next = at - at % 3 + (at + 1) % 3; if way & 1 == 1 { [at, next] } else { [next, at] } };
        let mut crowded = vec![];
        for s in seams.chunk_by(|a, b| a.0 >> 1 == b.0 >> 1) {
            match s {
                [a, b] if a.0 != b.0 => (0..2).for_each(|e| join(&mut fan, ends(*a)[e], ends(*b)[e])),
                [_, _, _, ..] => crowded.push(s),
                _ => (),
            }
        }
        for s in crowded {
            let (down, up) = s.split_at(s.iter().take_while(|s| s.0 & 1 == 0).count());
            if down.len() != up.len() {
                // Something is missing there, and taking it apart would only hide that.
                for o in &s[1..] { for e in 0..2 { join(&mut fan, ends(s[0])[e], ends(*o)[e]) } }
                continue;
            }
            let mut pairs: Vec<(usize, usize)> = (0..up.len()).map(|i| (i, i)).collect();
            for e in 0..2 {
                // Which of those that go the other way hangs together with this one about that end, without the seam itself.
                let roots = |v: &[(u64, u32)], fan: &mut [u32]| -> Vec<u32> { v.iter().map(|s| root(fan, ends(*s)[e])).collect() };
                let (a, b) = (roots(up, &mut fan), roots(down, &mut fan));
                let found: Vec<(usize, usize)> = a.iter().enumerate().filter_map(|(i, r)| Some((i, b.iter().position(|o| o == r)?))).collect();
                let mut one: Vec<usize> = found.iter().map(|p| p.1).collect();
                one.sort_unstable();
                one.dedup();
                if one.len() == up.len() { pairs = found; break }
            }
            for (i, j) in pairs { for e in 0..2 { join(&mut fan, ends(up[i])[e], ends(down[j])[e]) } }
        }
        // The first fan about a corner keeps it.
        let (mut named, mut taken): (HashMap<u32, u32>, HashSet<u32>) = Default::default();
        for (n, f) in near.iter().enumerate() {
            for k in 0..3 {
                let i = self.faces[*f as usize][k];
                if !doubt[i as usize] { continue }
                let r = root(&mut fan, (n * 3 + k) as u32);
                let to = *named.entry(r).or_insert_with(|| {
                    if taken.insert(i) { return i }
                    let (at, normal, held) = (self.at[i as usize], self.normal[i as usize], self.held[i as usize]);
                    self.at.push(at);
                    self.normal.push(normal);
                    self.held.push(held);
                    self.at.len() as u32 - 1
                });
                self.faces[*f as usize][k] = to;
            }
        }
    }

    fn corners(&self, f: &[u32; 3]) -> [Vec3; 3] {
        f.map(|i| self.at[i as usize])
    }
    pub fn whole(&self) -> Whole {
        let mut w = Whole::default();
        for f in &self.faces {
            let [a, b, c] = self.corners(f).map(|v| v.as_dvec3());
            w.area += (b - a).cross(c - a).length() * 0.5;
            w.volume += a.dot(b.cross(c)) / 6.;
        }
        let seams = self.seams();
        let mut edges = 0usize;
        for s in seams.chunk_by(|a, b| a >> 1 == b >> 1) {
            edges += 1;
            match s {
                [_] => w.open += 1,
                [a, b] => w.turned += (a == b) as usize,
                // As many that go the one way as the other, or there is a gap somewhere about it.
                _ => { w.crowded += 1; w.turned += (s.iter().filter(|k| **k & 1 == 1).count() * 2 != s.len()) as usize }
            }
        }
        let mut to: Vec<u32> = (0..self.at.len() as u32).collect();
        for f in &self.faces { for k in 1..3 { join(&mut to, f[0], f[k]) } }
        w.pieces = (0..to.len()).filter(|i| to[*i] == *i as u32).count();
        if w.closed() {
            // Corners less seams plus faces are two for every piece, less two for every hole (Euler).
            let left = self.at.len() as i64 - edges as i64 + self.faces.len() as i64;
            w.holes = ((2 * w.pieces as i64 - left) / 2).max(0) as usize;
        }
        w
    }
    /// How far it lies off the formula it is of. A formula that is no distance is asked how steep it is there.
    pub fn off(&self, field: &Field) -> Off {
        let mut places = self.at.clone();
        places.extend(self.faces.iter().map(|f| self.corners(f).into_iter().sum::<Vec3>() / 3.));
        if places.is_empty() { return Off::default() }
        let all: Vec<f32> = field.slopes(&places).iter().map(|s| { let l = vec3(s[1], s[2], s[3]).length(); if l.is_finite() && l > 1e-9 { s[0].abs() / l } else { 0. } }).collect();
        let (at, most) = all.iter().enumerate().fold((0, 0.), |b, (i, v)| if *v > b.1 { (i, *v) } else { b });
        Off { mean: all.iter().sum::<f32>() / all.len() as f32, most, at: places[at] }
    }
    pub fn boxed(&self) -> Option<(Vec3, Vec3)> {
        (!self.at.is_empty()).then(|| self.at.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p))))
    }

    /// For who draws: a corner where faces look more than `degrees` apart, or belong to two parts, is one for each of them. Smooth ones keep the way the formula gave.
    pub fn drawn(&self, degrees: f32) -> Drawn {
        let edge = degrees.to_radians().cos();
        let way: Vec<Vec3> = self.faces.par_iter().map(|f| { let [a, b, c] = self.corners(f); (b - a).cross(c - a) }).collect();
        let part = |f: usize| self.part.get(f).copied().unwrap_or(0);
        let mut from = vec![0u32; self.at.len() + 1];
        self.faces.iter().flatten().for_each(|i| from[*i as usize + 1] += 1);
        (0..self.at.len()).for_each(|i| from[i + 1] += from[i]);
        let (mut next, mut round) = (from.clone(), vec![(0u32, 0u8); self.faces.len() * 3]);
        for (k, f) in self.faces.iter().enumerate() { for (j, i) in f.iter().enumerate() { round[next[*i as usize] as usize] = (k as u32, j as u8); next[*i as usize] += 1 } }
        let mut d = Drawn { faces: vec![[0; 3]; self.faces.len()], ..Drawn::default() };
        for i in 0..self.at.len() {
            let mine = &round[from[i] as usize..from[i + 1] as usize];
            // Heaps of faces that look one way. The largest speak first, so a sliver does not begin one.
            let mut order: Vec<usize> = (0..mine.len()).collect();
            order.sort_by(|a, b| way[mine[*b].0 as usize].length_squared().total_cmp(&way[mine[*a].0 as usize].length_squared()));
            let mut heaps: Vec<(Vec3, Vec3, u16, u32)> = vec![];
            for k in order {
                let (f, j) = (mine[k].0 as usize, mine[k].1 as usize);
                let look = way[f].normalize_or(self.normal[i]);
                let h = match heaps.iter().position(|h| h.2 == part(f) && h.0.dot(look) >= edge) {
                    Some(h) => h,
                    None => { heaps.push((look, Vec3::ZERO, part(f), (d.at.len() + heaps.len()) as u32)); heaps.len() - 1 }
                };
                heaps[h].1 += way[f];
                d.faces[f][j] = heaps[h].3;
            }
            for (look, sum, part, _) in &heaps {
                let mean = sum.normalize_or(*look);
                d.at.push(self.at[i]);
                d.normal.push(if self.held[i] == 1 && self.normal[i].dot(mean) > edge { self.normal[i] } else { mean });
                d.part.push(*part);
            }
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(body: &str, box_: &str) -> Field {
        Field::read(&format!("func body(p vec3) float {{ {body} }}\nmesh result = solid(body, {box_})\n")).unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn a_ball_a_ring_and_two_balls_are_told_apart() {
        for (body, pieces, holes, volume) in [
            ("return length(p) - 20", 1, 0, 33510.3),
            ("return length(vec2(length(p.xz) - 16, p.y)) - 6", 1, 1, 11369.8),
            ("return min(length(p - vec3(12, 0, 0)) - 9, length(p + vec3(12, 0, 0)) - 9)", 2, 0, 6107.3),
            // A ball with a hollow in it: two skins, the inner one takes away.
            ("return abs(length(p) - 17) - 3", 2, 0, 33510.3 - 11494.),
        ] {
            let f = field(body, "-25, -25, -25, 25, 25, 25");
            for detail in [Detail::even(1.1), Detail::within(1.1, 0.02), Detail::within(0.8, 0.1)] {
                let m = Mesh::of(&f, detail).unwrap();
                let w = m.whole();
                assert!(w.sewn() && m.open == 0 && (detail.within > 0. || w.closed()), "{body} {detail:?}: {w:?}");
                if w.closed() { assert_eq!((w.pieces, w.holes), (pieces, holes), "{body} {detail:?}: {w:?}") }
                assert!((w.volume / volume - 1.).abs() < 0.04, "{body} {detail:?}: {w:?}, not {volume}");
                assert!(m.off(&f).most < 0.2, "{body} {detail:?}: {:?}", m.off(&f));
            }
        }
    }

    #[test]
    fn a_gap_narrower_than_one_cell_does_not_weld_the_two_skins() {
        let f = field("return min(length(p - vec3(6.04, 0, 0)) - 6, length(p + vec3(6.04, 0, 0)) - 6)", "-14, -9, -9, 14, 9, 9");
        let m = Mesh::of(&f, Detail::even(0.5)).unwrap();
        let w = m.whole();
        assert!(w.closed() && w.pieces == 2, "{w:?}");
    }

    #[test]
    fn a_block_keeps_its_edges_and_needs_few_faces() {
        let f = field("q := abs(p) - vec3(20, 12, 7)\n return length(max(q, 0)) + min(max(q.x, max(q.y, q.z)), 0)", "-25, -25, -25, 25, 25, 25");
        let fine = Mesh::of(&f, Detail::even(1.3)).unwrap();
        let few = Mesh::of(&f, Detail::within(1.3, 0.01)).unwrap();
        // Each to what it was asked for: an even net has its corners where the formula has them, the other may leave it by a hundredth.
        for (m, off) in [(&fine, 1e-3), (&few, 0.01)] {
            let w = m.whole();
            assert!(w.closed() && w.pieces == 1 && w.holes == 0, "{w:?}");
            assert!((w.volume - 13440.).abs() < 2., "{w:?}");
            assert!((w.area - 2. * (40. * 24. + 40. * 14. + 24. * 14.)).abs() < 2., "{w:?}");
            let (low, high) = m.boxed().unwrap();
            assert!((low + vec3(20., 12., 7.)).abs().max_element() < off && (high - vec3(20., 12., 7.)).abs().max_element() < off, "off {off}: from {low} to {high}, {w:?}");
            assert_eq!(m.held.iter().filter(|h| **h == 3).count(), 8);
        }
        assert!(few.faces.len() * 4 < fine.faces.len(), "{} of {}", few.faces.len(), fine.faces.len());
        // Six flat sides, each with corners of its own.
        let d = few.drawn(30.);
        for n in &d.normal { assert!(n.abs().max_element() > 0.9999, "{n}") }
    }

    /// What is thinner than a cell is in the skin all the same, and looking for it never costs a coarse net more than a fine one.
    #[test]
    fn a_wire_is_not_lost_in_a_coarse_net_and_the_net_stays_a_small_one() {
        // A slab with four upright wires on it, 0.9 mm thick.
        let f = field("q := abs(p) - vec3(30, 4, 30)\n d := length(max(q, 0)) + min(max(q.x, max(q.y, q.z)), 0)\n s := vec2(abs(p.x) - 14.3, abs(p.z) - 9.1)\n return min(d, max(length(s) - 0.45, abs(p.y - 12) - 14))", "-32, -6, -32, 32, 28, 32");
        let mut first = 0;
        for fine in [1.4, 1.9, 2.6, 3.5, 4.6] {
            let m = Mesh::of(&f, Detail::even(fine)).unwrap();
            let (w, high) = (m.whole(), m.boxed().unwrap().1.y);
            assert!(w.closed() && w.pieces == 1 && (high - 26.).abs() < 0.05, "{fine}: up to {high}, {w:?} {:?}", m.tally);
            if first == 0 { first = m.faces.len() }
            assert!(m.faces.len() <= first + first / 4, "{fine}: {} faces, and {first} at 1.4", m.faces.len());
        }
        // Asked for no smaller cells it is told that there is something, and where.
        let t = Tree::of(&f.closed(), Detail::even(4.6)).unwrap();
        let at = t.tally.thin_at.unwrap();
        assert!(t.tally.thin > 0 && (at.x.abs() - 14.3).hypot(at.z.abs() - 9.1) < 0.46, "{:?}", t.tally);
    }

    /// Inside and outside by chance from cell to cell is the worst a skin can be: it touches itself along many seams.
    #[test]
    fn where_a_skin_touches_itself_it_is_taken_apart() {
        let f = field("return hash(floor(p.x), hash(floor(p.y), floor(p.z))) - 0.5", "-8, -8, -8, 8, 8, 8").closed();
        let t = Tree::of(&f, Detail::even(1.)).unwrap();
        let c = weave::sewn(&t);
        let raw = Mesh { at: c.at, normal: c.normal, held: c.held, faces: c.faces, ..Mesh::default() };
        let (a, m) = (raw.whole(), Mesh::from(&f, &t));
        assert!(a.sewn() && a.crowded > 0, "{a:?}");
        let b = m.whole();
        assert!(b.closed() && m.faces.len() == raw.faces.len() && m.at.len() > raw.at.len(), "{b:?}");
        assert!((a.volume - b.volume).abs() < 1e-6 * a.area && (a.area - b.area).abs() < 1e-6 * a.area);
    }

    #[test]
    fn a_shape_larger_than_its_box_is_closed_there() {
        let f = field("return length(p.xz) - 10", "-15, -20, -15, 15, 20, 15");
        let m = Mesh::of(&f, Detail::even(1.)).unwrap();
        let w = m.whole();
        assert!(w.closed() && w.pieces == 1, "{w:?}");
        assert!((w.volume / (std::f64::consts::PI * 100. * 40.) - 1.).abs() < 0.01, "{w:?}");
    }

    #[test]
    fn parts_go_with_their_faces() {
        let f = Field::read("func body(p vec3) float { return length(p) - 10 }\nfunc body_part(p vec3) float { return select(p.x > 0, 2, 1) }\nmesh result = solid(body, -12, -12, -12, 12, 12, 12)").unwrap();
        let m = Mesh::of(&f, Detail::even(1.)).unwrap();
        assert_eq!(m.part.len(), m.faces.len());
        let (a, b) = (m.part.iter().filter(|p| **p == 1).count(), m.part.iter().filter(|p| **p == 2).count());
        assert!(a + b == m.faces.len() && a * 10 > b * 8 && b * 10 > a * 8, "{a} {b}");
        // The seam between two parts belongs to both.
        assert!(m.drawn(80.).at.len() > m.at.len());
    }
}
