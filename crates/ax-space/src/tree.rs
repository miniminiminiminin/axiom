//! Space cut into boxes within boxes, as deep as the skin of a shape asks for. A box in which the formula provably comes to nothing nowhere is left at once, whatever lies in
//! it; one that is looked into further is asked with what is left of the formula there, its eight halves together. What cannot be proved is reckoned.
//! (Subdivision with a formula that gets shorter follows the idea of Keeter 2020; the proofs are region.rs, and the order in which they are tried is this file.)
use crate::{
    beside::Sides,
    block::{self, Ask, Block, Count, Key, Lattice, N},
    field::{desk, Field},
    law::{On, Range, Ready, Slope, EIGHT},
    Res,
};
use glam::Vec3;
use rayon::prelude::*;
use std::{
    array::from_fn,
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
        Arc, Mutex,
    },
};

/// How closely a shape is looked at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detail {
    /// mm along a cell where the skin bends, and everywhere if `within` is 0.
    pub fine: f32,
    /// mm the skin may lie off where larger cells stand for smaller ones, in the middle of a face and not in the mean. Where it bends with a radius r, a cell of c mm
    /// lies c*c/(4 r) off.
    pub within: f32,
    /// How often a cell of `fine` may be halved where something thinner was found between its corners, or where two skins face one another across a gap within one cell. Only
    /// there, and less often the more of it there is: a wood of needles would fill the memory.
    pub deeper: u8,
    /// Blocks there may be at most: a slip in `fine` ends in a word and not in all memory.
    pub most: usize,
}
impl Detail {
    /// The same cells everywhere.
    pub fn even(fine: f32) -> Detail {
        Detail { fine, within: 0., deeper: 0, most: 1 << 20 }
    }
    /// Cells of `fine` where it is needed, and larger ones where the skin stays within so many mm.
    pub fn within(fine: f32, off: f32) -> Detail {
        Detail { within: off, ..Detail::even(fine) }
    }
    pub fn deeper(self, deeper: u8) -> Detail {
        Detail { deeper, ..self }
    }
    /// With thin things looked for, unless somebody said how.
    pub fn careful(self) -> Detail {
        if self.deeper == 0 { self.deeper(4) } else { self }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Node {
    Outside,
    Inside,
    /// Which of the blocks.
    Block(u32),
    /// Where the first of its eight stands.
    Split(u32),
}

/// What it took to find a shape: of everything a full grid of the same cells would ask, how much was asked.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tally {
    /// Boxes looked at, and how many of them were left at once.
    pub boxes: u64,
    pub empty: u64,
    /// Blocks that were looked into, those the skin goes through, and those that were there from before.
    pub asked: u64,
    pub blocks: u64,
    pub kept: u64,
    /// Blocks that were made and then found too coarse.
    pub again: u64,
    pub count: Count,
    /// Instructions whose range was worked out, for eight boxes or for one.
    pub proving: u64,
    /// Places of the full grid over the same box, and instructions of the whole formula.
    pub full: u64,
    pub ops: u64,
    /// Blocks in which something thinner than a cell was found and is not in the skin, or two skins that no cell parts; and one place of it.
    pub thin: u64,
    pub thin_at: Option<Vec3>,
    /// Edges of the net that end where the formula is no number, and one such place.
    pub nowhere: u64,
    pub nowhere_at: Option<Vec3>,
}

pub struct Tree {
    pub lattice: Lattice,
    pub detail: Detail,
    /// Doublings of the largest boxes, where the first of them stands and how many there are along each axis.
    pub top: u8,
    pub first: [i32; 3],
    pub many: [i32; 3],
    nodes: Vec<Node>,
    /// Of a box that was proved to lie on one side: the least its formula comes to there, whichever side. Nothing for all others.
    clear: Vec<f32>,
    pub blocks: Vec<(Key, Arc<Block>)>,
    /// Blocks that were found empty, or too coarse: the next tree need not make them again to find the same. Only where somebody means to grow one.
    tried: Vec<(Key, Arc<Block>)>,
    pub tally: Tally,
}

/// Blocks of an earlier tree, by where they stand, which formula they were asked and how closely.
pub type Kept = HashMap<(Key, [u64; 2]), Arc<Block>>;

enum Grown {
    Side(bool, f32),
    Block(Key, Arc<Block>),
    Split(Vec<Grown>),
}
enum Seen {
    Side(bool, f32),
    Open(Arc<Ready>),
}

struct Grower<'a> {
    lattice: Lattice,
    detail: Detail,
    /// Doublings of the cells of `fine`.
    base: u8,
    /// Outside this there is nothing, whatever the formula says there or fails to say: the shape was closed at its box.
    room: Option<(Vec3, Vec3)>,
    sides: &'a Sides,
    kept: Option<&'a Kept>,
    /// Blocks that are halved because finer ones beside them know of a skin they do not.
    also: &'a HashSet<Key>,
    stop: AtomicBool,
    fault: Mutex<Option<String>>,
    boxes: AtomicU64,
    empty: AtomicU64,
    made: AtomicU64,
    reused: AtomicU64,
    again: AtomicU64,
    tried: Mutex<Vec<(Key, Arc<Block>)>>,
    count: Mutex<Count>,
    proving: AtomicU64,
}

/// The side a box lies on, and how near to nothing the formula comes there.
fn off(r: Range) -> Option<(bool, f32)> {
    match r {
        Some([a, _]) if a > 0. => Some((false, a)),
        Some([_, b]) if b < 0. => Some((true, -b)),
        _ => None,
    }
}

impl Grower<'_> {
    fn beyond(&self, low: [f32; 3], high: [f32; 3]) -> bool {
        // (By a cell and more: right at the side a last digit may still say otherwise, and there the formula is asked.)
        let cell = self.lattice.fine;
        self.room.is_some_and(|(a, b)| Vec3::from(high).cmplt(a - cell).any() || Vec3::from(low).cmpgt(b + cell).any())
    }
    /// One box by itself, out of the whole formula.
    fn root(&self, key: Key, ready: &Arc<Ready>, down: u8) -> Grown {
        let (low, high) = self.lattice.corners(key);
        self.boxes.fetch_add(1, Relaxed);
        if self.beyond(low, high) { return Grown::Side(false, 0.) }
        match self.alone(key, ready, 1) {
            Seen::Side(s, v) => { self.empty.fetch_add(1, Relaxed); Grown::Side(s, v) }
            Seen::Open(now) => self.open(key, &now, down),
        }
    }
    fn alone(&self, key: Key, ready: &Arc<Ready>, least: usize) -> Seen {
        let (low, high) = self.lattice.corners(key);
        desk(|d| {
            let was = d.work.asked;
            self.sides.boxed(low, high, &mut d.work);
            let seen = match off(ready.bound(low, high, On::Processor, &mut d.work)) {
                Some((s, v)) => Seen::Side(s, v),
                None => Seen::Open(ready.shorten(&mut d.work, least).map_or_else(|| ready.clone(), Arc::new)),
            };
            self.proving.fetch_add(d.work.asked - was, Relaxed);
            seen
        })
    }
    /// The eight halves of a box, out of what is left of the formula in it.
    fn look(&self, kids: &[Key; EIGHT], ready: &Arc<Ready>) -> [Seen; EIGHT] {
        let ends = kids.map(|k| self.lattice.corners(k));
        let (low, high) = (ends.map(|e| e.0), ends.map(|e| e.1));
        // Where a block is made all that can go goes, so that its print tells of nothing it does not read. Above, a copy has to pay.
        let least = if kids[0].level <= self.base { 1 } else { (ready.len() / 16).max(4) };
        let mut empty = 0;
        let seen = desk(|d| {
            let was = d.work.asked;
            self.sides.eight(&low, &high, &mut d.work);
            let ranges = ready.bounds(&low, &high, On::Processor, &mut d.work);
            self.proving.fetch_add(d.work.asked - was, Relaxed);
            from_fn(|c| {
                if self.beyond(low[c], high[c]) { empty += 1; return Seen::Side(false, 0.) }
                if let Some((s, v)) = off(ranges[c]) { empty += 1; return Seen::Side(s, v) }
                ready.choose(c, &mut d.work);
                Seen::Open(ready.shorten(&mut d.work, least).map_or_else(|| ready.clone(), Arc::new))
            })
        });
        self.boxes.fetch_add(EIGHT as u64, Relaxed);
        self.empty.fetch_add(empty, Relaxed);
        seen
    }
    fn block(&self, key: Key, ready: &Ready) -> Option<Arc<Block>> {
        // What is left of the formula and, if that still asks for them, which things stand beside it.
        let mut print = [0; 2];
        if let Some(kept) = self.kept {
            print = ready.print();
            if (0..self.sides.0.len()).any(|k| ready.reads(3 + k)) {
                let s = self.sides.print();
                print = [print[0] ^ s, print[1].wrapping_add(s.rotate_left(17))];
            }
            // And how it is looked at: the same place in another grid, or folded otherwise, is another block.
            let how = [self.lattice.fine.to_bits() as u64, self.detail.within.to_bits() as u64].into_iter().fold(0x9E37_79B9_7F4A_7C15u64, |h, v| (h ^ v).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(29));
            print = [print[0] ^ how, print[1].wrapping_add(how.rotate_left(31))];
            if let Some(b) = kept.get(&(key, print)) {
                self.reused.fetch_add(1, Relaxed);
                return Some(b.clone());
            }
        }
        if self.made.fetch_add(1, Relaxed) as usize >= self.detail.most {
            self.fail(format!("more than {} blocks of 8x8x8 cells: `fine` is too small for its box", self.detail.most));
            return None;
        }
        let made = desk(|d| {
            let was = d.work.asked;
            let b = block::make(&Ask { ready, sides: self.sides, print, lattice: self.lattice, key, within: self.detail.within }, d);
            self.proving.fetch_add(d.work.asked - was, Relaxed);
            b
        });
        match made {
            Ok(b) => { *self.count.lock().unwrap_or_else(|e| e.into_inner()) += b.count; Some(Arc::new(b)) }
            Err(e) => { self.fail(e); None }
        }
    }
    /// One that is not in the skin, for the next tree.
    fn keep(&self, key: Key, b: Arc<Block>) {
        if self.kept.is_some() { self.tried.lock().unwrap_or_else(|e| e.into_inner()).push((key, b)) }
    }
    fn fail(&self, e: String) {
        self.stop.store(true, Relaxed);
        self.fault.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(e);
    }

    /// A box that is on neither side, and what is left of the formula in it. `down`: doublings the smallest cells may be left with, where something is thinner than those of `fine`.
    fn open(&self, key: Key, now: &Arc<Ready>, down: u8) -> Grown {
        if self.stop.load(Relaxed) { return Grown::Side(false, 0.) }
        if key.level > self.base {
            // A large cell may stand for small ones where the skin is one sheet there, nearly flat, and nothing can hide.
            if self.detail.within <= 0. || !self.nearly_flat(key, now) { return self.split(key, now, down) }
            let Some(b) = self.block(key, now) else { return Grown::Side(false, 0.) };
            if b.off <= self.detail.within && !b.twice && !b.is_thin() { return self.found(key, b) }
            self.again.fetch_add(1, Relaxed);
            self.keep(key, b);
            return self.split(key, now, down);
        }
        let Some(b) = self.block(key, now) else { return Grown::Side(false, 0.) };
        if key.level > down && (b.is_thin() || self.also.contains(&key)) {
            self.again.fetch_add(1, Relaxed);
            self.keep(key, b);
            return self.split(key, now, down);
        }
        self.found(key, b)
    }
    /// A block that no skin goes through is a side, whether that was proved or only seen.
    fn found(&self, key: Key, b: Arc<Block>) -> Grown {
        if b.is_cut() || b.is_thin() { return Grown::Block(key, b) }
        let inside = b.inside(0, 0, 0);
        self.keep(key, b);
        Grown::Side(inside, 0.)
    }
    fn split(&self, key: Key, now: &Arc<Ready>, down: u8) -> Grown {
        let kids: [Key; EIGHT] = from_fn(|c| key.child(c));
        let one = |(k, s): (Key, Seen)| match s { Seen::Side(s, v) => Grown::Side(s, v), Seen::Open(r) => self.open(k, &r, down) };
        let seen: Vec<(Key, Seen)> = kids.into_iter().zip(self.look(&kids, now)).collect();
        // Threads are worth it where each has more than a block to do.
        let all: Vec<Grown> = if key.level > self.base + 1 { seen.into_par_iter().map(one).collect() } else { seen.into_iter().map(one).collect() };
        let first = if let Grown::Side(s, _) = &all[0] { Some(*s) } else { None };
        match first {
            Some(s) if all.iter().all(|g| matches!(g, Grown::Side(o, _) if *o == s)) => Grown::Side(s, all.iter().map(|g| if let Grown::Side(_, v) = g { *v } else { 0. }).fold(f32::MAX, f32::min)),
            _ => Grown::Split(all),
        }
    }
    /// Whether it is worth trying: how much its slope turns from one side of the block to the other, for one of its cells, lets the skin lie off by less than a few times
    /// what may be.
    fn nearly_flat(&self, key: Key, now: &Arc<Ready>) -> bool {
        let (low, high) = self.lattice.corners(key);
        let slope = desk(|d| {
            let was = d.work.asked;
            self.sides.boxed(low, high, &mut d.work);
            now.bound(low, high, On::Processor, &mut d.work);
            let s = if now.leans(&mut d.work) { now.slope(low, high, On::Processor, &mut d.work) } else { Slope::default() };
            self.proving.fetch_add(d.work.asked - was, Relaxed);
            s
        });
        let (Some(lean), Some(_)) = (slope.lean, slope.one_way()) else { return false };
        let turn = lean.iter().map(|[a, b]| (b - a).powi(2)).sum::<f32>().sqrt();
        let least = lean.iter().map(|[a, b]| if *a <= 0. && *b >= 0. { 0. } else { a.abs().min(b.abs()).powi(2) }).sum::<f32>().sqrt();
        let cell = self.lattice.fine * (1u32 << key.level) as f32;
        turn / least.max(1e-6) / N as f32 * cell / 8. <= 4. * self.detail.within
    }
    /// The same, with every block looked into again in which something thin was found.
    fn mended(&self, g: Grown, key: Key, ready: &Arc<Ready>, down: u8) -> Grown {
        match g {
            Grown::Split(all) if key.level > self.base => Grown::Split(all.into_par_iter().enumerate().map(|(c, g)| self.mended(g, key.child(c), ready, down)).collect()),
            Grown::Split(all) => Grown::Split(all.into_iter().enumerate().map(|(c, g)| self.mended(g, key.child(c), ready, down)).collect()),
            Grown::Side(..) if key.level > down && key.level <= self.base && self.also.contains(&key) => {
                self.again.fetch_add(1, Relaxed);
                match self.alone(key, ready, 1) { Seen::Side(s, v) => Grown::Side(s, v), Seen::Open(now) => self.split(key, &now, down) }
            }
            Grown::Block(k, b) if (b.is_thin() || self.also.contains(&k)) && k.level > down && k.level <= self.base => {
                self.again.fetch_add(1, Relaxed);
                self.keep(k, b);
                match self.alone(k, ready, 1) { Seen::Side(s, v) => Grown::Side(s, v), Seen::Open(now) => self.split(k, &now, down) }
            }
            g => g,
        }
    }
}
/// Blocks in which something thin was found, and all blocks the skin goes through.
fn thin(g: &Grown) -> [usize; 2] {
    match g {
        Grown::Side(..) => [0; 2],
        Grown::Block(_, b) => [b.is_thin() as usize, 1],
        Grown::Split(all) => all.iter().map(thin).fold([0; 2], |a, b| [a[0] + b[0], a[1] + b[1]]),
    }
}
/// How often cells may be halved where something is thin, if that is so in `thin` blocks of `all`.
fn halved(thin: usize, all: usize, most: u8) -> u8 {
    match thin {
        0 => 0,
        1..=64 => most,
        65..=4000 => most.min(2),
        _ if thin * 8 <= all => most.min(1),
        _ => 0,
    }
}

impl Tree {
    /// All of a shape within its box. Whoever wants its skin closed at the sides of the box asks `field.closed()`.
    pub fn of(field: &Field, detail: Detail) -> Res<Tree> {
        Tree::grown(field, detail, &Kept::new())
    }
    /// The same, taking over every block that would come out as it was before, and ready to be taken over from (`keep`).
    pub fn from(field: &Field, detail: Detail, kept: &Kept) -> Res<Tree> {
        Tree::grown(field, detail, kept)
    }
    /// Where small cells lie beside large ones the small may see a skin the large do not, and the seam between them gapes. Those large ones are halved too, until nothing does. If that
    /// does not end soon, all cells are as large as was asked for: a thin thing may then be lost, but nothing is torn.
    fn grown(field: &Field, detail: Detail, kept: &Kept) -> Res<Tree> {
        let mut also = HashSet::new();
        let mut t = Tree::once(field, detail, Some(kept), &also)?;
        let (mut least, mut idle) = (usize::MAX, 0);
        while t.blocks.iter().any(|b| b.0.level < detail.deeper) {
            let gaps = crate::weave::gaps(&t, field);
            idle = if gaps.len() < least { 0 } else { idle + 1 };
            // What does not close by halving what lies beside it is no seam: the thing touches itself there. More rounds would ask it all again for nothing.
            if gaps.is_empty() || idle > 1 { break }
            least = least.min(gaps.len());
            for p in &gaps {
                for k in 0..27 {
                    let at = t.lattice.cell((*p + Vec3::new((k % 3) as f32 - 1., (k / 3 % 3) as f32 - 1., (k / 9) as f32 - 1.) * detail.fine * 0.5).to_array());
                    also.extend((1..=detail.deeper).map(|level| Key { level, at: at.map(|v| v >> (3 + level)) }));
                }
            }
            t = Tree::once(field, detail, Some(&t.keep()), &also)?;
        }
        Ok(t)
    }
    fn once(field: &Field, detail: Detail, kept: Option<&Kept>, also: &HashSet<Key>) -> Res<Tree> {
        if !(detail.fine.is_finite() && detail.fine > 0. && detail.within >= 0. && detail.within.is_finite()) || detail.deeper > 6 {
            return Err(format!("cells of {} mm, within {} mm, halved {} times", detail.fine, detail.within, detail.deeper));
        }
        let lattice = Lattice { fine: detail.fine / (1u32 << detail.deeper) as f32 };
        let size = (field.high - field.low).max_element() + 2. * detail.fine;
        if size / lattice.fine > 4e6 || field.low.abs().max(field.high.abs()).max_element() / lattice.fine > 4e6 {
            return Err(format!("cells of {} mm are too small for {size} mm", detail.fine));
        }
        let mut top = detail.deeper;
        while ((N as u64) << top) as f32 * lattice.fine * 2. < size { top += 1 }
        let ends = [field.low - detail.fine, field.high + detail.fine].map(|p| lattice.cell(p.to_array()));
        let first: [i32; 3] = from_fn(|k| ends[0][k] >> (3 + top));
        let many: [i32; 3] = from_fn(|k| (ends[1][k] >> (3 + top)) - first[k] + 1);
        let g = Grower {
            lattice, detail, base: detail.deeper, room: field.is_closed().then_some((field.low, field.high)), sides: field.sides(), kept, also, stop: AtomicBool::new(false), fault: Mutex::new(None),
            boxes: AtomicU64::new(0), empty: AtomicU64::new(0), made: AtomicU64::new(0), reused: AtomicU64::new(0), again: AtomicU64::new(0), tried: Default::default(), count: Default::default(), proving: AtomicU64::new(0),
        };
        let key = |i: i32| Key { level: top, at: [first[0] + i % many[0], first[1] + i / many[0] % many[1], first[2] + i / many[0] / many[1]] };
        let mut roots: Vec<Grown> = (0..many[0] * many[1] * many[2]).into_par_iter().map(|i| g.root(key(i), field.ready(), detail.deeper)).collect();
        let [some, all] = roots.iter().map(thin).fold([0; 2], |a, b| [a[0] + b[0], a[1] + b[1]]);
        let down = detail.deeper - halved(some, all, detail.deeper);
        if down < detail.deeper { roots = roots.into_par_iter().enumerate().map(|(i, r)| g.mended(r, key(i as i32), field.ready(), down)).collect() }
        if let Some(e) = g.fault.lock().unwrap_or_else(|e| e.into_inner()).take() { return Err(e) }
        let mut t = Tree {
            lattice, detail, top, first, many, nodes: vec![Node::Outside; roots.len()], clear: vec![0.; roots.len()], blocks: vec![], tried: g.tried.into_inner().unwrap_or_else(|e| e.into_inner()), tally: Tally::default(),
        };
        for (i, r) in roots.into_iter().enumerate() { t.put(i, r) }
        let full = (field.high - field.low) / detail.fine;
        t.tally = Tally {
            boxes: g.boxes.into_inner(), empty: g.empty.into_inner(), asked: g.made.into_inner(), blocks: t.blocks.len() as u64, kept: g.reused.into_inner(), again: g.again.into_inner(), proving: g.proving.into_inner(),
            count: g.count.into_inner().unwrap_or_else(|e| e.into_inner()), full: full.to_array().iter().map(|v| v.ceil() as u64 + 1).product(), ops: field.ops() as u64, ..Tally::default()
        };
        for (_, b) in &t.blocks {
            t.tally.thin += b.is_thin() as u64;
            if t.tally.thin_at.is_none() { t.tally.thin_at = b.thin.map(Vec3::from) }
            t.tally.nowhere += b.nowhere.0 as u64;
            if t.tally.nowhere_at.is_none() { t.tally.nowhere_at = b.nowhere.1.map(Vec3::from) }
        }
        Ok(t)
    }
    fn put(&mut self, at: usize, g: Grown) {
        self.nodes[at] = match g {
            Grown::Side(inside, clear) => {
                self.clear[at] = clear;
                if inside { Node::Inside } else { Node::Outside }
            }
            Grown::Block(key, b) => {
                self.blocks.push((key, b));
                Node::Block(self.blocks.len() as u32 - 1)
            }
            Grown::Split(all) => {
                let first = self.nodes.len();
                self.nodes.resize(first + 8, Node::Outside);
                self.clear.resize(first + 8, 0.);
                for (c, g) in all.into_iter().enumerate() { self.put(first + c, g) }
                Node::Split(first as u32)
            }
        };
    }
    pub fn node(&self, at: u32) -> Node {
        self.nodes[at as usize]
    }
    /// The largest boxes, each with where it stands.
    pub fn roots(&self) -> impl Iterator<Item = (Key, Node)> + '_ {
        let [a, b, _] = self.many;
        self.nodes[..(self.many[0] * self.many[1] * self.many[2]) as usize].iter().enumerate().map(move |(i, n)| {
            let i = i as i32;
            (Key { level: self.top, at: [self.first[0] + i % a, self.first[1] + i / a % b, self.first[2] + i / a / b] }, *n)
        })
    }
    /// What the finest cell `at` lies in, and how large that is. None: outside all it was asked for.
    #[inline]
    pub fn find(&self, at: [i32; 3]) -> Option<(Node, u8)> {
        self.seek(at).map(|(i, level)| (self.nodes[i], level))
    }
    fn seek(&self, at: [i32; 3]) -> Option<(usize, u8)> {
        let mut level = self.top;
        let r: [i32; 3] = from_fn(|k| (at[k] >> (3 + level)) - self.first[k]);
        if (0..3).any(|k| r[k] < 0 || r[k] >= self.many[k]) { return None }
        let mut i = (r[0] + self.many[0] * (r[1] + self.many[1] * r[2])) as usize;
        while let Node::Split(first) = self.nodes[i] {
            level -= 1;
            let bit = |k: usize| (at[k] >> (3 + level) & 1) as u32;
            i = (first + bit(0) + 2 * bit(1) + 4 * bit(2)) as usize;
        }
        Some((i, level))
    }
    /// How far from nothing the formula provably stays all about a place, less than nothing inside. Nothing where that was not proved, and beyond the box.
    pub fn clear(&self, p: Vec3) -> f32 {
        let Some((i, _)) = self.seek(self.lattice.cell(p.to_array())) else { return 0. };
        if self.nodes[i] == Node::Inside { -self.clear[i] } else { self.clear[i] }
    }
    /// Which side a place is on, told by the nearest corner that was asked. None outside the box.
    pub fn inside(&self, p: Vec3) -> Option<bool> {
        let at = self.lattice.cell(p.to_array());
        let (node, level) = self.find(at)?;
        Some(match node {
            Node::Outside => false,
            Node::Inside => true,
            Node::Block(b) => {
                let (key, b) = &self.blocks[b as usize];
                let i: [usize; 3] = std::array::from_fn(|k| {
                    let (a, c) = ((at[k] >> level) - key.at[k] * N as i32, |i: i32| self.lattice.place(k, (key.at[k] * N as i32 + i) << level));
                    (a + (p[k] - c(a) > c(a + 1) - p[k]) as i32) as usize
                });
                b.inside(i[0], i[1], i[2])
            }
            Node::Split(_) => unreachable!("find goes to the end"),
        })
    }
    /// Its blocks for the next tree of a shape that has changed.
    pub fn keep(&self) -> Kept {
        self.blocks.iter().chain(&self.tried).map(|(k, b)| ((*k, b.print), b.clone())).collect()
    }
}
