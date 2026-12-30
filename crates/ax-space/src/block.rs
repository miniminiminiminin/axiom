//! Eight by eight by eight cells of space: which of their corners lie inside, where the skin cuts between them, and one corner of the skin in every cell it goes through.
//! Halves that provably lie on one side are not asked, and what is thinner than a cell is looked for where the places say that something is near. Cells that together are as flat as is wanted are folded into one, unless that would change how the skin hangs together.
use crate::{
    beside::Sides,
    field::Desk,
    law::{Code, On, Ready, EIGHT, FAR},
    qef::{Met, Qef},
    Res,
};
use std::{cell::RefCell, sync::OnceLock};

type V = [f32; 3];
/// Cells along a side.
pub const N: usize = 8;
const P: usize = N + 1;
const POINTS: usize = P * P * P;
const CELLS: usize = N * N * N;
/// No corner of the skin.
pub const NONE: u16 = u16::MAX;
/// Places of a block from which something thin is looked for at most: as many as are reckoned at once.
const NEAREST: usize = 16;
/// How far beyond where the skin should be one looks for the other side, in cells: nothing thinner than the first is found.
const BEYOND: [f32; 3] = [0.004, 0.05, 0.25];
/// A cell that cannot be folded further.
const FIXED: u16 = u16::MAX - 1;

/// How far the middle of a face lies off a skin that bends evenly, over what the planes of its cell miss their corner by in the mean: k c²/4 across a cell c wide where the
/// skin bends by k, and k c²/18. What is said to be off is what one would measure, not the mean.
const BENT: f32 = 4.5;

/// Where a block stands: how often its cells were doubled, and which of the blocks of that size it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key {
    pub level: u8,
    pub at: [i32; 3],
}
impl Key {
    pub fn child(self, c: usize) -> Key {
        Key { level: self.level - 1, at: std::array::from_fn(|k| self.at[k] * 2 + (c >> k & 1) as i32) }
    }
    /// The finest cell in its lower corner, and how many of them it is wide.
    pub fn span(self) -> ([i32; 3], i32) {
        let wide = (N as i32) << self.level;
        (self.at.map(|v| v * wide), wide)
    }
}

/// The places all blocks share, whatever shape they are asked for: whole steps of `fine` mm, a little beside the origin, for shapes like to have their flat sides on whole
/// numbers, and a skin that lies in the grid itself is found on both sides of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lattice {
    pub fine: f32,
}
const BESIDE: [f32; 3] = [0.381_966, 0.276_393, 0.436_07];
impl Lattice {
    pub fn place(&self, axis: usize, i: i32) -> f32 {
        (i as f32 + BESIDE[axis]) * self.fine
    }
    pub fn corners(&self, key: Key) -> (V, V) {
        let (at, wide) = key.span();
        (std::array::from_fn(|k| self.place(k, at[k])), std::array::from_fn(|k| self.place(k, at[k] + wide)))
    }
    /// The finest cell a place is in.
    pub fn cell(&self, p: V) -> [i32; 3] {
        std::array::from_fn(|k| (p[k] / self.fine - BESIDE[k]).floor() as i32)
    }
}

/// A corner of the skin.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Corner {
    pub at: V,
    pub normal: V,
    /// 1 on a face, 2 on an edge, 3 at a point.
    pub held: u8,
}

/// What it took.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    /// Places asked which side they are on, and places it has.
    pub asked: u64,
    pub places: u64,
    /// Edges the skin cuts, how often a cell speaks of one, and places asked to find the cut and to stand on the skin.
    pub cuts: u64,
    pub spoken: u64,
    pub finding: u64,
    /// Instructions gone through, for one place each. A place with its slopes counts as four.
    pub steps: u64,
}
impl std::ops::AddAssign for Count {
    fn add_assign(&mut self, o: Count) {
        self.asked += o.asked;
        self.places += o.places;
        self.cuts += o.cuts;
        self.spoken += o.spoken;
        self.finding += o.finding;
        self.steps += o.steps;
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    /// A bit for each of its 9x9x9 places, x first.
    inside: [u64; 12],
    /// For every cell the first corner of the skin in the cell it was folded into; empty if there is no skin.
    first: Vec<u16>,
    pub corners: Vec<Corner>,
    /// mm its faces lie off the skin at most, as far as its corners can tell.
    pub off: f32,
    /// A place that lies on the other side than all corners of the cell it is in: something thinner than the cell.
    pub thin: Option<V>,
    /// Edges of the grid the skin cuts for no other reason than that the formula is no number at one end, and one such end.
    pub nowhere: (u32, Option<V>),
    /// The skin goes through a cell more than once.
    pub twice: bool,
    /// Two cuts of one apparent sheet face one another. A gap can be narrower than a cell.
    pub opposed: bool,
    /// The formula that was asked (`Ready::print`).
    pub print: [u64; 2],
    pub count: Count,
}

/// Edge `e` of a cell goes along axis e/4, beside the other two by its last two bits. The corner of a cell with bit k set lies on the far side of axis k.
#[inline]
pub const fn others(axis: usize) -> (usize, usize) {
    match axis { 0 => (1, 2), 1 => (0, 2), _ => (0, 1) }
}
#[inline]
fn ends(e: usize) -> (usize, usize) {
    let (axis, (u, v)) = (e / 4, others(e / 4));
    let a = (e & 1) << u | (e >> 1 & 1) << v;
    (a, a | 1 << axis)
}
#[inline]
fn edge(axis: usize, corner: usize) -> usize {
    let (u, v) = others(axis);
    4 * axis + (corner >> u & 1) + 2 * (corner >> v & 1)
}

/// How many sheets of skin go through a cell whose corners lie so, and which of them cuts each edge. Two cells that share a side see the same pairs of cuts on it, for of
/// four corners by turns inside and outside it is always the inside ones that are kept apart; so sheets go on from cell to cell. Where on both sides of such a side all four
/// cuts belong to one sheet, it touches itself along the way from corner to corner: `Mesh::parted` takes that apart.
pub struct Sheets {
    pub of: [u8; 12],
    pub many: u8,
}
pub fn sheets(mask: u8) -> &'static Sheets {
    static ALL: OnceLock<Vec<Sheets>> = OnceLock::new();
    &ALL.get_or_init(|| (0..=255u8).map(sheets_of).collect())[mask as usize]
}
fn sheets_of(mask: u8) -> Sheets {
    let inside = |c: usize| mask >> c & 1 == 1;
    let mut to: [usize; 12] = std::array::from_fn(|e| e);
    fn root(to: &[usize; 12], mut e: usize) -> usize {
        while to[e] != e { e = to[e] }
        e
    }
    for axis in 0..3 {
        let (u, v) = others(axis);
        for side in 0..2 {
            let a = side << axis;
            let round = [a, a | 1 << u, a | 1 << u | 1 << v, a | 1 << v];
            let cuts = [edge(u, a), edge(v, round[1]), edge(u, round[3]), edge(v, a)];
            let cut: Vec<usize> = (0..4).filter(|i| inside(round[*i]) != inside(round[(i + 1) % 4])).map(|i| cuts[i]).collect();
            let mut join = |p: usize, q: usize| { let (p, q) = (root(&to, p), root(&to, q)); to[p.max(q)] = p.min(q) };
            match cut[..] {
                [p, q] => join(p, q),
                [_, _, _, _] => (0..4).filter(|i| inside(round[*i])).for_each(|i| join(cuts[(i + 3) % 4], cuts[i])),
                _ => (),
            }
        }
    }
    let (mut of, mut names) = ([0; 12], vec![]);
    for e in 0..12 {
        let (a, b) = ends(e);
        if inside(a) == inside(b) { continue }
        let r = root(&to, e);
        of[e] = names.iter().position(|n| *n == r).unwrap_or_else(|| { names.push(r); names.len() - 1 }) as u8;
    }
    Sheets { of, many: names.len() as u8 }
}

#[inline]
fn point(i: usize, j: usize, k: usize) -> usize {
    i + P * (j + P * k)
}
/// Nine places in a row as bits.
#[inline]
fn row(inside: &[u64; 12], j: usize, k: usize) -> u32 {
    let at = point(0, j, k);
    let (w, s) = (at / 64, at % 64);
    let mut v = inside[w] >> s;
    if s > 64 - P { v |= inside[w + 1] << (64 - s) }
    (v & 0x1ff) as u32
}

impl Block {
    /// Whether its place (i, j, k), each 0 to 8, lies inside.
    #[inline]
    pub fn inside(&self, i: usize, j: usize, k: usize) -> bool {
        let at = point(i, j, k);
        self.inside[at / 64] >> (at % 64) & 1 == 1
    }
    /// Which corners of a cell lie inside.
    #[inline]
    pub fn mask(&self, [i, j, k]: [usize; 3]) -> u8 {
        (0..8).map(|c| (self.inside(i + (c & 1), j + (c >> 1 & 1), k + (c >> 2)) as u8) << c).sum()
    }
    /// The first corner of the skin in the cell, or NONE.
    #[inline]
    pub fn first(&self, [i, j, k]: [usize; 3]) -> u16 {
        self.first.get(i + N * (j + N * k)).copied().unwrap_or(NONE)
    }
    /// Whether any of it lies inside and any outside.
    pub fn is_cut(&self) -> bool {
        !self.corners.is_empty()
    }
    /// Bytes it takes in memory.
    pub fn held(&self) -> usize {
        std::mem::size_of::<Block>() + self.first.len() * std::mem::size_of::<u16>() + self.corners.len() * std::mem::size_of::<Corner>()
    }
    /// Whether smaller cells would show something these do not.
    pub fn is_thin(&self) -> bool {
        self.thin.is_some() || self.opposed
    }
}

/// What is asked of a block.
pub struct Ask<'a> {
    pub ready: &'a Ready,
    pub sides: &'a Sides,
    /// What the block is known by, beside where it stands.
    pub print: [u64; 2],
    pub lattice: Lattice,
    pub key: Key,
    /// mm the skin may lie off where cells are folded; 0: none is.
    pub within: f32,
}

#[derive(Clone, Copy)]
struct Cut {
    at: V,
    way: V,
}
#[derive(Clone, Copy)]
struct Pending {
    cell: [u8; 3],
    size: u8,
    qef: Qef,
    met: Met,
    stays: bool,
    /// Its cuts among those of all (`Room::mine`), while it is one cell.
    cuts: (u32, u8),
}
/// The two sides between which a cut lies, how far along the edge and how much there.
#[derive(Clone, Copy)]
struct Between {
    place: u16,
    axis: u8,
    a: (f32, f32),
    b: (f32, f32),
    was: i8,
    t: f32,
}

/// Room for one block, one for each thread.
#[derive(Default)]
struct Room {
    value: Vec<f32>,
    known: Vec<bool>,
    ids: Vec<u16>,
    near: Vec<(f32, u16)>,
    at: Vec<V>,
    out: Vec<f32>,
    lean: Vec<[f32; 4]>,
    cells: Vec<(u16, u8)>,
    edge: Vec<u16>,
    between: Vec<Between>,
    live: Vec<u16>,
    sharp: Vec<u16>,
    cuts: Vec<Cut>,
    mine: Vec<u16>,
    pending: Vec<Pending>,
}
thread_local!(static ROOM: RefCell<Room> = RefCell::default());

pub(crate) fn make(a: &Ask, d: &mut Desk) -> Res<Block> {
    ROOM.with_borrow_mut(|room| made(a, d, room))
}

fn less(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn length(a: V) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn made(a: &Ask, d: &mut Desk, room: &mut Room) -> Res<Block> {
    let wide = 1i32 << a.key.level;
    let line: [[f32; P]; 3] = std::array::from_fn(|k| std::array::from_fn(|i| a.lattice.place(k, (a.key.at[k] * N as i32 + i as i32) * wide)));
    let place = |i: usize| -> V { [line[0][i % P], line[1][i / P % P], line[2][i / P / P]] };
    let cell = a.lattice.fine * wide as f32;
    let mut count = Count { places: POINTS as u64, ..Count::default() };

    // Which side every place is on. The halves of the block are bounded first, all together: where one provably lies on one side, all its places do. A place on the border of
    // one that does not is asked, so beside a cut both ends are the numbers themselves.
    const H: usize = N / 2;
    let corner = |c: usize, far: usize| -> V { std::array::from_fn(|k| line[k][(c >> k & 1) * H + far]) };
    let (low, high): ([V; EIGHT], [V; EIGHT]) = (std::array::from_fn(|c| corner(c, 0)), std::array::from_fn(|c| corner(c, H)));
    a.sides.eight(&low, &high, &mut d.work);
    let side = a.ready.bounds(&low, &high, On::Processor, &mut d.work).map(|r| match r { Some([a, _]) if a > 0. => Some(FAR), Some([_, b]) if b < 0. => Some(-FAR), _ => None });
    if side.iter().all(|s| s.is_some()) {
        // Two halves share a side, so all of them lie where the first does.
        let mut inside = [0u64; 12];
        if side[0] == Some(-FAR) { (0..POINTS).for_each(|i| inside[i / 64] |= 1 << (i % 64)) }
        return Ok(Block { inside, first: vec![], corners: vec![], off: 0., thin: None, nowhere: (0, None), twice: false, opposed: false, print: a.print, count });
    }
    let code = Code::of(a.ready)?;
    let ops = code.len() as u64;
    let of_half = |c: usize| { let first = point((c & 1) * H, (c >> 1 & 1) * H, (c >> 2) * H); (0..(H + 1).pow(3)).map(move |i| first + point(i % (H + 1), i / (H + 1) % (H + 1), i / (H + 1) / (H + 1))) };
    room.value.clear();
    room.value.resize(POINTS, FAR);
    room.known.clear();
    room.known.resize(POINTS, false);
    for (c, s) in side.iter().enumerate() {
        match s { Some(v) => for i in of_half(c) { room.value[i] = *v }, None => for i in of_half(c) { room.known[i] = true } }
    }
    room.ids.clear();
    room.ids.extend((0..POINTS as u16).filter(|i| room.known[*i as usize]));
    room.at.clear();
    room.at.extend(room.ids.iter().map(|i| place(*i as usize)));
    room.out.clear();
    room.out.resize(room.at.len(), 0.);
    a.sides.many(&room.at, &mut d.regs);
    code.many(&room.at, &mut room.out, &mut d.regs);
    count.asked += room.at.len() as u64;
    for (i, v) in room.ids.iter().zip(&room.out) { room.value[*i as usize] = *v }
    let mut inside = [0u64; 12];
    for (i, v) in room.value.iter().enumerate() { if *v < 0. { inside[i / 64] |= 1 << (i % 64) } }

    // The cells the skin goes through, eight at a time.
    room.cells.clear();
    for k in 0..N {
        for j in 0..N {
            let r = [row(&inside, j, k), row(&inside, j + 1, k), row(&inside, j, k + 1), row(&inside, j + 1, k + 1)];
            let (any, all) = (r[0] | r[1] | r[2] | r[3], r[0] & r[1] & r[2] & r[3]);
            let mut on = (any | any >> 1) & !(all & all >> 1) & 0xff;
            while on != 0 {
                let i = on.trailing_zeros();
                on &= on - 1;
                let two = |r: u32| (r >> i & 3) as u8;
                room.cells.push(((i as usize + N * (j + N * k)) as u16, two(r[0]) | two(r[1]) << 2 | two(r[2]) << 4 | two(r[3]) << 6));
            }
        }
    }

    // What hides between places that all lie on one side. From those that are nearer to it than all about them the way down the slope is gone as far as the skin should be, and a
    // little beyond: if that lies on the other side, and in a cell none of whose corners does, there is something no cell knows of.
    let mut thin = None;
    room.near.clear();
    for i in &room.ids {
        let (i, v) = (*i as usize, room.value[*i as usize]);
        if v.abs() > 2. * cell { continue }
        let at = [i % P, i / P % P, i / P / P];
        let least = (0..3).all(|k| {
            let step = [1, P, P * P][k];
            let further = |o: usize| (room.value[o] < 0.) == (v < 0.) && room.value[o].abs() >= v.abs();
            (at[k] == 0 || further(i - step)) && (at[k] == P - 1 || further(i + step))
        });
        if least { room.near.push((v.abs(), i as u16)) }
    }
    if !room.near.is_empty() {
        room.near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        room.near.truncate(NEAREST);
        room.at.clear();
        room.at.extend(room.near.iter().map(|n| place(n.1 as usize)));
        room.lean.clear();
        room.lean.resize(room.at.len(), [0.; 4]);
        a.sides.leans(&room.at, &mut d.regs);
        code.slopes(&room.at, &mut room.lean, &mut d.regs);
        count.finding += room.at.len() as u64;
        count.steps += room.at.len() as u64 * ops * 4;
        let from = std::mem::take(&mut room.at);
        for (p, s) in from.iter().zip(&room.lean) {
            let steep = length([s[1], s[2], s[3]]);
            let far = s[0].abs() / steep;
            // Further than half across a cell another corner would be the nearer one.
            if !(far <= cell * 0.9) { continue }
            for more in BEYOND {
                let step = (far + more * cell) * s[0].signum() / steep;
                let q: V = std::array::from_fn(|k| p[k] - s[k + 1] * step);
                // What lies in the next block is that one's to find.
                if (0..3).all(|k| q[k] >= line[k][0] && q[k] <= line[k][N]) { room.at.push(q) }
            }
        }
        room.out.clear();
        room.out.resize(room.at.len(), 0.);
        a.sides.many(&room.at, &mut d.regs);
        code.many(&room.at, &mut room.out, &mut d.regs);
        count.finding += room.at.len() as u64;
        count.steps += room.at.len() as u64 * ops;
        thin = room.at.iter().zip(&room.out).find(|(q, v)| {
            let c: [usize; 3] = std::array::from_fn(|k| line[k][1..N].iter().filter(|l| q[k] >= **l).count());
            let first = point(c[0], c[1], c[2]);
            (0..8).all(|i| (room.value[first + (i & 1) + P * (i >> 1 & 1) + P * P * (i >> 2)] < 0.) != (**v < 0.))
        }).map(|(q, _)| *q);
        room.at = from;
    }

    // Every edge the skin cuts, once for all cells of the block that share it.
    room.edge.clear();
    room.edge.resize(3 * POINTS, NONE);
    room.between.clear();
    for (c, mask) in &room.cells {
        let c = *c as usize;
        let p = point(c % N, c / N % N, c / N / N);
        for e in 0..12 {
            let (s, t) = ends(e);
            if (mask >> s ^ mask >> t) & 1 == 0 { continue }
            count.spoken += 1;
            let from = p + (s & 1) + P * (s >> 1 & 1) + P * P * (s >> 2);
            let slot = &mut room.edge[e / 4 * POINTS + from];
            if *slot != NONE { continue }
            *slot = room.between.len() as u16;
            let to = from + [1, P, P * P][e / 4];
            room.between.push(Between { place: from as u16, axis: (e / 4) as u8, a: (0., room.value[from]), b: (1., room.value[to]), was: 0, t: 0.5 });
        }
    }
    count.cuts = room.between.len() as u64;
    // (Beside a cut both ends were asked, so it is the formula that says so.)
    let mut nowhere = (0, None);
    for b in &room.between {
        let from = b.place as usize;
        for (i, v) in [(from, b.a.1), (from + [1, P, P * P][b.axis as usize], b.b.1)] {
            if v == FAR { nowhere = (nowhere.0 + 1, nowhere.1.or(Some(place(i)))) }
        }
    }
    let along = |b: &Between, t: f32| {
        let (mut p, k) = (place(b.place as usize), b.axis as usize);
        let i = [b.place as usize % P, b.place as usize / P % P, b.place as usize / P / P][k];
        p[k] = (line[k][i] + (line[k][i + 1] - line[k][i]) * t).clamp(line[k][i], line[k][i + 1]);
        p
    };
    // From both ends towards the cut, each time the straight way between them; an end that stays twice counts for half (the Illinois rule), and one that is hopeless is halved.
    room.live.clear();
    room.live.extend(0..room.between.len() as u16);
    let first: Vec<f32> = room.between.iter().map(|b| b.a.1.abs().min(b.b.1.abs()) * 2e-4).collect();
    for turn in 0..24 {
        if room.live.is_empty() { break }
        room.at.clear();
        for i in &room.live {
            let b = &mut room.between[*i as usize];
            let straight = b.a.0 + (b.b.0 - b.a.0) * (b.a.1 / (b.a.1 - b.b.1));
            // Where the formula is all but nothing on one side, as right along an edge, the straight way creeps: an end that stays a third time is halved.
            b.t = if straight.is_finite() && b.was.abs() < 3 && !(turn > 1 && b.b.0 - b.a.0 > 0.4) { straight.clamp(b.a.0, b.b.0) } else { (b.a.0 + b.b.0) * 0.5 };
        }
        room.at.extend(room.live.iter().map(|i| { let b = &room.between[*i as usize]; along(b, b.t) }));
        room.out.clear();
        room.out.resize(room.at.len(), 0.);
        a.sides.many(&room.at, &mut d.regs);
        code.many(&room.at, &mut room.out, &mut d.regs);
        count.finding += room.at.len() as u64;
        count.steps += room.at.len() as u64 * ops;
        let (between, out) = (&mut room.between, &room.out);
        let mut n = 0;
        room.live.retain(|i| {
            let (b, m) = (&mut between[*i as usize], out[n]);
            n += 1;
            if (m < 0.) == (b.a.1 < 0.) {
                b.a = (b.t, m);
                if b.was >= 1 { b.b.1 *= 0.5 }
                b.was = if b.was >= 3 { 0 } else { b.was.max(0) + 1 };
            } else {
                b.b = (b.t, m);
                if b.was <= -1 { b.a.1 *= 0.5 }
                b.was = if b.was <= -3 { 0 } else { b.was.min(0) - 1 };
            }
            m.abs() > first[*i as usize] && b.b.0 - b.a.0 > 1e-5
        });
    }
    room.at.clear();
    room.at.extend(room.between.iter().map(|b| along(b, b.t)));
    room.lean.clear();
    room.lean.resize(room.at.len(), [0.; 4]);
    a.sides.leans(&room.at, &mut d.regs);
    code.slopes(&room.at, &mut room.lean, &mut d.regs);
    count.finding += room.at.len() as u64;
    count.steps += room.at.len() as u64 * ops * 4;
    room.cuts.clear();
    for ((b, at), s) in room.between.iter().zip(&room.at).zip(&room.lean) {
        // Outwards along the edge, for where the formula has no slope to tell, or one that contradicts what was seen.
        let mut way = [0.; 3];
        way[b.axis as usize] = if room.value[b.place as usize] < 0. { 1. } else { -1. };
        let (g, l) = ([s[1], s[2], s[3]], length([s[1], s[2], s[3]]));
        if l.is_finite() && l > 1e-12 && g[b.axis as usize] * way[b.axis as usize] >= -1e-3 * l { way = g.map(|v| v / l) }
        // The last secant can still be a little off at an edge of two flat faces. Use the slope
        // we have already paid for, but neither leave the edge nor jump across another cut.
        let mut at = *at;
        let k = b.axis as usize;
        let shift = s[0] / g[k];
        if shift.is_finite() && shift.abs() < cell * 0.001 {
            let j = [b.place as usize % P, b.place as usize / P % P, b.place as usize / P / P][k];
            at[k] = (at[k] - shift).clamp(line[k][j], line[k][j + 1]);
        }
        room.cuts.push(Cut { at, way });
    }

    // One corner of the skin in every cell for each sheet that goes through it. All sums are taken from the block's own corner, where numbers are small.
    let own = place(0);
    let boxed = |cell: [u8; 3], size: u8| -> (V, V) { (std::array::from_fn(|k| line[k][cell[k] as usize] - own[k]), std::array::from_fn(|k| line[k][cell[k] as usize + size as usize] - own[k])) };
    room.pending.clear();
    room.mine.clear();
    let dot = |u: V, v: V| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let mut small = vec![NONE; if room.cells.is_empty() { 0 } else { CELLS }];
    let (mut twice, mut opposed, mut off) = (false, false, 0f32);
    for (c, mask) in &room.cells {
        let (id, c) = (*c as usize, [(*c as usize % N) as u8, (*c as usize / N % N) as u8, (*c as usize / N / N) as u8]);
        let s = sheets(*mask);
        let p = point(c[0] as usize, c[1] as usize, c[2] as usize);
        twice |= s.many > 1;
        small[id] = if s.many > 1 { FIXED } else { room.pending.len() as u16 };
        for sheet in 0..s.many {
            let mut qef = Qef::default();
            let begin = room.mine.len();
            for e in 0..12 {
                let (u, v) = ends(e);
                if (mask >> u ^ mask >> v) & 1 == 0 || s.of[e] != sheet { continue }
                let from = p + (u & 1) + P * (u >> 1 & 1) + P * P * (u >> 2);
                let i = room.edge[e / 4 * POINTS + from];
                let cut = &room.cuts[i as usize];
                // Two that look at one another with nothing between them are two skins, and the cell takes them for one.
                for o in &room.mine[begin..] {
                    let other = &room.cuts[*o as usize];
                    if dot(other.way, cut.way) < -0.75 {
                        let across = less(cut.at, other.at);
                        opposed |= dot(other.way, across) > 0. && dot(cut.way, across) < 0.;
                    }
                }
                room.mine.push(i);
                qef.plane(less(cut.at, own), cut.way);
            }
            let cuts = (begin as u32, (room.mine.len() - begin) as u8);
            let (low, high) = boxed(c, 1);
            room.pending.push(Pending { cell: c, size: 1, qef, met: qef.meet(low, high), stays: true, cuts });
        }
    }
    if a.within > 0. && !room.cells.is_empty() {
        for s in 1..=3 {
            let (n, wide) = (N >> s, 1usize << s);
            let mut next = vec![NONE; n * n * n];
            for (g, next) in next.iter_mut().enumerate() {
                let at = [g % n, g / n % n, g / n / n];
                let kids: [u16; 8] = std::array::from_fn(|c| small[at[0] * 2 + (c & 1) + 2 * n * (at[1] * 2 + (c >> 1 & 1) + 2 * n * (at[2] * 2 + (c >> 2)))]);
                if kids.iter().all(|k| *k == NONE) { continue }
                *next = FIXED;
                if kids.contains(&FIXED) || !folds(&inside, at.map(|v| v * wide), wide / 2) { continue }
                let mut qef = Qef::default();
                kids.iter().filter(|k| **k != NONE).for_each(|k| qef.add(&room.pending[*k as usize].qef));
                let cell = at.map(|v| (v * wide) as u8);
                let (low, high) = boxed(cell, wide as u8);
                let met = qef.meet(low, high);
                if met.off * BENT > a.within { continue }
                kids.iter().filter(|k| **k != NONE).for_each(|k| room.pending[*k as usize].stays = false);
                *next = room.pending.len() as u16;
                room.pending.push(Pending { cell, size: wide as u8, qef, met, stays: true, cuts: (0, 0) });
            }
            small = next;
        }
    }

    // Onto the skin itself: where the planes met is off it by as much as it bends within the cell.
    room.pending.retain(|p| p.stays);
    room.at.clear();
    room.at.extend(room.pending.iter().map(|p| -> V { std::array::from_fn(|k| own[k] + p.met.at[k]) }));
    room.lean.clear();
    room.lean.resize(room.at.len(), [0.; 4]);
    a.sides.leans(&room.at, &mut d.regs);
    code.slopes(&room.at, &mut room.lean, &mut d.regs);
    count.finding += room.at.len() as u64;
    count.steps += (count.asked + room.at.len() as u64 * 4) * ops;
    let mut corners = Vec::with_capacity(room.pending.len());
    let mut firsts = vec![NONE; if room.pending.is_empty() { 0 } else { CELLS }];
    room.live.clear();
    room.sharp.clear();
    for ((p, at), s) in room.pending.iter().zip(&room.at).zip(&room.lean) {
        let (g, mut at) = ([s[1], s[2], s[3]], *at);
        let l = length(g);
        let good = l.is_finite() && l > 1e-12;
        let far = if good { s[0].abs() / l } else { 0. };
        // (On an edge the slope is that of one of its faces, and down it the corner would leave the other: those are found below.)
        let edge = p.met.held > 1 && p.size == 1;
        if good && s[0].is_finite() && !edge && (p.met.held == 1 || far > 1e-3 * cell) {
            let reach = 0.5 * cell * p.size as f32;
            let step = (s[0] / l).clamp(-reach, reach);
            for k in 0..3 { at[k] -= g[k] / l * step }
        }
        // Never out of its own cell, not by a last digit either: faces of neighbours count on it.
        for k in 0..3 { let c = p.cell[k] as usize; at[k] = at[k].clamp(line[k][c], line[k][c + p.size as usize]) }
        // A few planes all round meet in one place even where the skin bends; how far that place was off the skin says as much.
        off = off.max(p.met.off * BENT).max(far);
        let id = corners.len() as u16;
        corners.push(Corner { at, normal: if good && p.met.held == 1 { g.map(|v| v / l) } else { p.qef.way() }, held: p.met.held });
        if edge && far > cell * 1e-3 { room.sharp.push(id) } else if far > cell * 0.01 && at != room.at[id as usize] { room.live.push(id) }
        let [x, y, z] = p.cell.map(usize::from);
        // Several sheets of one cell stand one after another: the first is told.
        if p.size == 1 && firsts[x + N * (y + N * z)] != NONE { continue }
        for k in z..z + p.size as usize { for j in y..y + p.size as usize { firsts[x + N * (j + N * k)..][..p.size as usize].fill(id) } }
    }
    // Where one tangent step moved the corner appreciably, the slope at the old location can
    // point elsewhere. Ask only those places again, retaining the cell bounds at every step.
    for turn in 0..3 {
        if room.live.is_empty() { break }
        room.at.clear();
        room.at.extend(room.live.iter().map(|i| corners[*i as usize].at));
        room.lean.resize(room.at.len(), [0.; 4]);
        a.sides.leans(&room.at, &mut d.regs);
        code.slopes(&room.at, &mut room.lean, &mut d.regs);
        count.finding += room.at.len() as u64;
        count.steps += room.at.len() as u64 * ops * 4;
        let mut more = 0;
        for (i, s) in room.lean.iter().enumerate() {
            let id = room.live[i];
            let p = &room.pending[id as usize];
            let c = &mut corners[id as usize];
            let g = [s[1], s[2], s[3]];
            let l = length(g);
            if !(l.is_finite() && l > 1e-12 && s[0].is_finite()) { continue }
            let n = g.map(|v| v / l);
            if c.held == 1 { c.normal = n }
            let far = s[0] / l;
            if turn == 2 || far.abs() <= cell * 0.001 { continue }
            let reach = 0.25 * cell * p.size as f32;
            let before = c.at;
            for k in 0..3 {
                let j = p.cell[k] as usize;
                c.at[k] = (before[k] - n[k] * far.clamp(-reach, reach)).clamp(line[k][j], line[k][j + p.size as usize]);
            }
            if c.at != before { room.live[more] = id; more += 1 }
        }
        room.live.truncate(more);
    }
    // Where faces that bend, or whose numbers are no distances, meet in an edge or a point, the planes at the cuts meet a little beside it. Half way from every cut to where they met
    // each face is asked once more, then a quarter of the way off, then an eighth: each time its plane is four times nearer to the face there, and so is where they meet.
    for turn in 1..4 {
        if room.sharp.is_empty() { break }
        let share = 0.5f32.powi(turn);
        room.at.clear();
        for id in &room.sharp {
            let (p, c) = (&room.pending[*id as usize], &corners[*id as usize]);
            room.at.extend(room.mine[p.cuts.0 as usize..][..p.cuts.1 as usize].iter().map(|i| -> V { let cut = &room.cuts[*i as usize]; std::array::from_fn(|k| c.at[k] + (cut.at[k] - c.at[k]) * share) }));
        }
        room.lean.clear();
        room.lean.resize(room.at.len(), [0.; 4]);
        a.sides.leans(&room.at, &mut d.regs);
        code.slopes(&room.at, &mut room.lean, &mut d.regs);
        count.finding += room.at.len() as u64;
        count.steps += room.at.len() as u64 * ops * 4;
        let (mut n, mut more) = (0, 0);
        for j in 0..room.sharp.len() {
            let id = room.sharp[j];
            let (p, c) = (&room.pending[id as usize], &mut corners[id as usize]);
            let mut qef = Qef::default();
            for i in &room.mine[p.cuts.0 as usize..][..p.cuts.1 as usize] {
                let (cut, at, s) = (&room.cuts[*i as usize], room.at[n], room.lean[n]);
                n += 1;
                let g = [s[1], s[2], s[3]];
                let l = length(g);
                // Another face than the one that was cut there answers, or none: then what was known has to do.
                if l.is_finite() && l > 1e-12 && s[0].is_finite() && dot(g, cut.way) > 0.9 * l {
                    let way = g.map(|v| v / l);
                    let on: V = std::array::from_fn(|k| at[k] - way[k] * s[0] / l);
                    qef.plane(less(on, own), way);
                } else { qef.plane(less(cut.at, own), cut.way) }
            }
            let (low, high) = boxed(p.cell, 1);
            let met = qef.meet(low, high);
            if met.held < p.met.held { continue }
            let at: V = std::array::from_fn(|k| (own[k] + met.at[k]).clamp(line[k][p.cell[k] as usize], line[k][p.cell[k] as usize + 1]));
            let moved = length(less(at, c.at));
            (c.at, c.normal) = (at, qef.way());
            if moved > cell * 1e-3 { room.sharp[more] = id; more += 1 }
        }
        room.sharp.truncate(more);
    }
    Ok(Block { inside, first: firsts, corners, off, thin, nowhere, twice: twice || opposed, opposed, print: a.print, count })
}

/// Whether cells of `half` round the place at + half may become one: its corners tell of one sheet, and what is lost between them, the middle of each edge and of each side,
/// lies on a side one of the corners beside it is on (Ju et al. 2002, 4.1).
fn folds(inside: &[u64; 12], at: [usize; 3], half: usize) -> bool {
    let is = |i: usize, j: usize, k: usize| { let p = point(at[0] + i * half, at[1] + j * half, at[2] + k * half); inside[p / 64] >> (p % 64) & 1 == 1 };
    let corner = |c: usize| is(2 * (c & 1), 2 * (c >> 1 & 1), 2 * (c >> 2));
    let mask: u8 = (0..8).map(|c| (corner(c) as u8) << c).sum();
    if sheets(mask).many != 1 { return false }
    for e in 0..12 {
        let (a, b) = ends(e);
        let mut m = [2 * (a & 1), 2 * (a >> 1 & 1), 2 * (a >> 2)];
        m[e / 4] = 1;
        let mid = is(m[0], m[1], m[2]);
        if mid != corner(a) && mid != corner(b) { return false }
    }
    for axis in 0..3 {
        let (u, v) = others(axis);
        for side in 0..2 {
            let mut m = [1; 3];
            m[axis] = 2 * side;
            let (mid, a) = (is(m[0], m[1], m[2]), side << axis);
            if [a, a | 1 << u, a | 1 << v, a | 1 << u | 1 << v].iter().all(|c| corner(*c) != mid) { return false }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sheets_go_on_from_cell_to_cell() {
        let all: Vec<&Sheets> = (0..=255).map(sheets).collect();
        assert_eq!((all[0].many, all[255].many), (0, 0));
        // One corner, one half, two corners over a side and two over the whole cell.
        assert_eq!((all[1].many, all[0b0000_1111].many, all[0b0000_1001].many, all[0b1000_0001].many), (1, 1, 2, 2));
        // Two outside over a side: the inside ones are kept apart, and hang together round the rest of the cell.
        assert_eq!(all[!0b0000_1001 & 255].many, 1);
        for (mask, s) in all.iter().enumerate() {
            for e in 0..12 {
                let (a, b) = ends(e);
                assert_eq!(edge(e / 4, a), e);
                assert_eq!(b, a | 1 << (e / 4));
                if (mask >> a ^ mask >> b) & 1 == 1 { assert!(s.of[e] < s.many) }
            }
            // Every sheet is a closed ring: on each side of the cell it cuts an even number of edges, and it has three or more.
            for sheet in 0..s.many {
                let mine: Vec<usize> = (0..12).filter(|e| { let (a, b) = ends(*e); (mask >> a ^ mask >> b) & 1 == 1 && s.of[*e] == sheet }).collect();
                assert!(mine.len() >= 3, "{mask:08b}");
                for axis in 0..3 { for side in 0..2 {
                    let on = mine.iter().filter(|e| { let (a, b) = ends(**e); a >> axis & 1 == side && b >> axis & 1 == side }).count();
                    assert_eq!(on % 2, 0, "{mask:08b}");
                } }
            }
        }
    }

    #[test]
    fn blocks_that_touch_ask_the_same_places() {
        let l = Lattice { fine: 0.37 };
        for level in 0..5 {
            let (a, b) = (Key { level, at: [-3, 2, 7] }, Key { level, at: [-2, 2, 7] });
            assert_eq!(l.corners(a).1[0].to_bits(), l.corners(b).0[0].to_bits());
            let parent = Key { level: level + 1, at: [-2, 1, 3] };
            assert_eq!(l.corners(parent).0.map(f32::to_bits), l.corners(parent.child(0)).0.map(f32::to_bits));
            assert_eq!(l.corners(parent).1.map(f32::to_bits), l.corners(parent.child(7)).1.map(f32::to_bits));
        }
        let c = l.cell([5., -3., 0.1]);
        for k in 0..3 { assert!(l.place(k, c[k]) <= [5., -3., 0.1][k] && l.place(k, c[k] + 1) > [5., -3., 0.1][k]) }
    }
}
