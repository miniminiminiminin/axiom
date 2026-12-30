//! What a formula of a shape may be told besides its place: how far something is that is no formula, a sheet drawn point by point, a mesh out of a file. It is one more number
//! the formula reads, `func body_on(p vec3, vanes float) float`, so a drawn thing is thickened, carved, filleted and proved like any other: a distance changes by no more
//! than a mm over a mm, and that is all the proofs need to know of it.
use crate::{law::{Registers, Work, EIGHT}, faces::Near};
use glam::Vec3;
use std::{collections::HashMap, sync::Arc};

type V = [f32; 3];

pub trait Beside: Send + Sync {
    /// How far it is from each place, less than 0 inside if it has an inside. It never changes by more than a mm over a mm.
    fn far(&self, at: &[V], out: &mut [f32]);
    /// The same with the way it grows there behind it.
    fn lean(&self, at: &[V], out: &mut [[f32; 4]]) {
        const E: f32 = 1e-2;
        let mut near = vec![0.; at.len()];
        self.far(at, &mut near);
        out.iter_mut().zip(&near).for_each(|(o, v)| o[0] = *v);
        for k in 0..3 {
            let step = |s: f32| -> Vec<V> { at.iter().map(|p| { let mut q = *p; q[k] += s; q }).collect() };
            let (mut a, mut b) = (vec![0.; at.len()], vec![0.; at.len()]);
            self.far(&step(-E), &mut a);
            self.far(&step(E), &mut b);
            for (i, o) in out.iter_mut().enumerate() { o[k + 1] = (b[i] - a[i]) / (2. * E) }
        }
    }
    /// Another number for another thing: what was made beside the one is not taken for what is made beside the other.
    fn print(&self) -> u64;
}

/// All that a formula is told besides, in the order it names it.
#[derive(Clone, Default)]
pub struct Sides(pub Vec<Arc<dyn Beside>>);

/// What a distance of `v` in the middle of a box comes to anywhere in it, and how far off that may be reckoned.
fn about(v: f32, low: V, high: V, mid: V) -> [f32; 3] {
    let half = Vec3::from(std::array::from_fn::<f32, 3, _>(|k| (high[k] - mid[k]).max(mid[k] - low[k]))).length();
    let large = mid.iter().fold(half, |a, v| a.max(v.abs()));
    let off = 4e-6 * (large + v.abs()) + 1e-6;
    [v - half - off, v + half + off, off]
}

impl Sides {
    /// What each of them can come to in a box, told to whoever is asked about the box next.
    pub(crate) fn boxed(&self, low: V, high: V, w: &mut Work) {
        w.more.clear();
        if self.0.is_empty() { return }
        let mid: V = std::array::from_fn(|k| low[k] + (high[k] - low[k]) * 0.5);
        for s in &self.0 {
            let mut v = [0.];
            s.far(&[mid], &mut v);
            w.more.push(about(v[0], low, high, mid));
        }
    }
    /// The same for eight boxes at once (`Ready::bounds`).
    pub(crate) fn eight(&self, low: &[V; EIGHT], high: &[V; EIGHT], w: &mut Work) {
        w.mores.clear();
        if self.0.is_empty() { return }
        let mid: [V; EIGHT] = std::array::from_fn(|l| std::array::from_fn(|k| low[l][k] + (high[l][k] - low[l][k]) * 0.5));
        for s in &self.0 {
            let mut v = [0.; EIGHT];
            s.far(&mid, &mut v);
            w.mores.push(std::array::from_fn(|l| about(v[l], low[l], high[l], mid[l])));
        }
    }
    /// What they come to at many places, for `Code::many`.
    pub(crate) fn many(&self, at: &[V], r: &mut Registers) {
        r.more.resize_with(self.0.len(), Vec::new);
        for (s, m) in self.0.iter().zip(&mut r.more) {
            m.clear();
            m.resize(at.len(), 0.);
            s.far(at, m);
        }
    }
    /// And with their slopes, for `Code::slopes`.
    pub(crate) fn leans(&self, at: &[V], r: &mut Registers) {
        r.leans.resize_with(self.0.len(), Vec::new);
        for (s, m) in self.0.iter().zip(&mut r.leans) {
            m.clear();
            m.resize(at.len(), [0.; 4]);
            s.lean(at, m);
        }
    }
    pub(crate) fn print(&self) -> u64 {
        self.0.iter().fold(0, |h, s| (h ^ s.print()).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(31))
    }
}

/// Triangles as something to stand beside: a sheet with two sides and nothing within, or, if every seam has two faces, a body with an inside.
pub struct Sheet {
    near: Near,
    /// The way out at each corner, along each seam and on each face, for a closed one: of all that meets there, by the angle it takes (Baerentzen and Aanaes 2005).
    ways: Option<Ways>,
    print: u64,
}
struct Ways {
    corners: Vec<Vec3>,
    seams: HashMap<(u32, u32), Vec3>,
    faces: Vec<Vec3>,
}

impl Sheet {
    /// `at` and `faces` as a module of the language gives them: numbers side by side. Corners that lie at one place are one.
    pub fn of(at: &[f32], faces: &[f32]) -> Result<Sheet, String> {
        let points: Vec<Vec3> = at.chunks_exact(3).map(Vec3::from_slice).collect();
        if points.is_empty() || points.iter().any(|p| !p.is_finite()) { return Err("a sheet of no points, or of some that are nowhere".into()) }
        let mut there: HashMap<[u32; 3], u32> = HashMap::new();
        let mut own: Vec<Vec3> = vec![];
        let one: Vec<u32> = points.iter().map(|p| *there.entry((*p + 0.).to_array().map(f32::to_bits)).or_insert_with(|| { own.push(*p); own.len() as u32 - 1 })).collect();
        let mut tris = vec![];
        for f in faces.chunks_exact(3) {
            let i = [f[0] as usize, f[1] as usize, f[2] as usize];
            if i.iter().any(|i| *i >= one.len()) { return Err("a face of a corner that is not there".into()) }
            let t = i.map(|i| one[i]);
            if t[0] != t[1] && t[1] != t[2] && t[2] != t[0] { tris.push(t) }
        }
        if tris.is_empty() { return Err("a sheet without faces".into()) }
        let print = own.iter().flat_map(|p| p.to_array()).map(f32::to_bits).chain(tris.iter().flatten().copied()).fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ v as u64).wrapping_mul(0x0100_0000_01b3).rotate_left(17));
        let ways = Ways::of(&own, &tris);
        Ok(Sheet { near: Near::with(own, tris), ways, print })
    }
    pub fn closed(&self) -> bool {
        self.ways.is_some()
    }
    fn told(&self, p: Vec3) -> (f32, Vec3) {
        let Some(f) = self.near.find(p, f32::MAX) else { return (f32::MAX, Vec3::Y) };
        let out = p - f.at;
        let side = match &self.ways {
            None => 1.,
            Some(w) => {
                let t = self.near.faces()[f.face];
                let seam = |a: usize, b: usize| w.seams.get(&(t[a].min(t[b]), t[a].max(t[b]))).copied().unwrap_or(w.faces[f.face]);
                let way = match f.on { 0..=2 => w.corners[t[f.on as usize] as usize], 3 => seam(0, 1), 4 => seam(1, 2), 5 => seam(2, 0), _ => w.faces[f.face] };
                if out.dot(way) < 0. { -1. } else { 1. }
            }
        };
        let way = if f.far > 1e-6 { out / f.far * side } else { self.ways.as_ref().map_or(Vec3::ZERO, |w| w.faces[f.face]) };
        (f.far * side, way)
    }
}
impl Ways {
    /// None if a seam has not two faces that go it against each other, or if there is nothing inside.
    fn of(at: &[Vec3], tris: &[[u32; 3]]) -> Option<Ways> {
        let mut seen: HashMap<(u32, u32), (i32, i32)> = HashMap::new();
        for t in tris { for k in 0..3 { let (a, b) = (t[k], t[(k + 1) % 3]); let e = seen.entry((a.min(b), a.max(b))).or_default(); e.0 += 1; e.1 += if a < b { 1 } else { -1 } } }
        if seen.values().any(|s| *s != (2, 0)) { return None }
        let holds: f64 = tris.iter().map(|t| { let [a, b, c] = t.map(|i| at[i as usize].as_dvec3()); a.dot(b.cross(c)) }).sum();
        // One that was drawn inside out looks the other way.
        let out = if holds < 0. { -1. } else { 1. };
        let mut w = Ways { corners: vec![Vec3::ZERO; at.len()], seams: HashMap::with_capacity(seen.len()), faces: Vec::with_capacity(tris.len()) };
        for t in tris {
            let p = t.map(|i| at[i as usize]);
            let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero() * out;
            w.faces.push(n);
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *w.seams.entry((a.min(b), a.max(b))).or_default() += n;
                let (u, v) = ((p[(k + 1) % 3] - p[k]).normalize_or_zero(), (p[(k + 2) % 3] - p[k]).normalize_or_zero());
                w.corners[t[k] as usize] += n * u.dot(v).clamp(-1., 1.).acos();
            }
        }
        Some(w)
    }
}
impl Beside for Sheet {
    fn far(&self, at: &[V], out: &mut [f32]) {
        at.iter().zip(out).for_each(|(p, o)| *o = self.told(Vec3::from(*p)).0);
    }
    fn lean(&self, at: &[V], out: &mut [[f32; 4]]) {
        for (p, o) in at.iter().zip(out) { let (d, w) = self.told(Vec3::from(*p)); *o = [d, w.x, w.y, w.z] }
    }
    fn print(&self) -> u64 {
        self.print
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{mesh::Mesh, tree::Detail, Field};
    use glam::vec3;

    fn flat(m: &Mesh) -> (Vec<f32>, Vec<f32>) {
        (m.at.iter().flat_map(|p| p.to_array()).collect(), m.faces.iter().flatten().map(|i| *i as f32).collect())
    }

    #[test]
    fn a_closed_mesh_has_an_inside_and_a_sheet_has_none() {
        let f = Field::read("func body(p vec3) float { q := abs(p) - vec3(9, 6, 4)\n return max(q.x, max(q.y, q.z)) }\nmesh result = solid(body, -12, -12, -12, 12, 12, 12)").unwrap();
        let m = Mesh::of(&f, Detail::within(1., 0.001)).unwrap();
        let (at, faces) = flat(&m);
        let s = Sheet::of(&at, &faces).unwrap();
        assert!(s.closed());
        for k in 0..3000 {
            let p = vec3((k as f32 * 0.7548777).fract() * 24. - 12., (k as f32 * 0.5698403).fract() * 20. - 10., (k as f32 * 0.381966).fract() * 16. - 8.);
            let q = p.abs() - vec3(9., 6., 4.);
            let is = q.max(Vec3::ZERO).length() + q.max_element().min(0.);
            let mut out = [[0.; 4]];
            s.lean(&[p.to_array()], &mut out);
            assert!((out[0][0] - is).abs() < 2e-3, "{p}: {} not {is}", out[0][0]);
            // It grows by a mm over a mm, and that way.
            let way = vec3(out[0][1], out[0][2], out[0][3]);
            assert!((way.length() - 1.).abs() < 1e-3);
            let mut on = [0.];
            s.far(&[(p + way * 0.01).to_array()], &mut on);
            if is.abs() > 0.05 { assert!((on[0] - out[0][0] - 0.01).abs() < 4e-3, "{p}") }
        }
        let open = Sheet::of(&[0., 0., 0., 9., 0., 0., 0., 0., 9.], &[0., 1., 2.]).unwrap();
        assert!(!open.closed());
        let mut out = [0.; 2];
        open.far(&[[1., 2., 1.], [1., -2., 1.]], &mut out);
        assert_eq!(out, [2., 2.]);
        assert!(Sheet::of(&[0., 0., 0.], &[0., 1., 2.]).is_err());
    }
}
