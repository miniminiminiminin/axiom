//! The faces of a mesh by where they are: which is the nearest to a place, and on which of its corners, on which side or where within it.
use crate::Mesh;
use glam::{IVec3, Vec3};

/// The faces of a mesh by where they are, for whoever asks which is the nearest.
pub struct Near {
    at: Vec<Vec3>,
    faces: Vec<[u32; 3]>,
    low: Vec3,
    cell: f32,
    size: IVec3,
    from: Vec<u32>,
    which: Vec<u32>,
}
/// The nearest place of all faces: how far it is, where, on which face, and whether on one of its corners (0 to 2), on a side (3 to 5, from corner 0, 1 and 2 on) or within (6).
#[derive(Clone, Copy, Debug)]
pub struct Found {
    pub far: f32,
    pub at: Vec3,
    pub face: usize,
    pub on: u8,
}
impl Near {
    pub fn of(mesh: &Mesh) -> Near {
        Near::with(mesh.at.clone(), mesh.faces.clone())
    }
    pub fn with(at: Vec<Vec3>, faces: Vec<[u32; 3]>) -> Near {
        let (low, high) = if at.is_empty() { (Vec3::ZERO, Vec3::ONE) } else { at.iter().fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(*p), b.max(*p))) };
        let long = faces.iter().map(|f| at[f[0] as usize].distance(at[f[1] as usize])).sum::<f32>() / faces.len().max(1) as f32;
        let span = (high - low).max(Vec3::splat(1e-3));
        let cell = (long * 1.5).max(span.max_element() / 200.).max((span.x * span.y * span.z / 4e6).cbrt());
        let size = (span / cell).ceil().as_ivec3().max(IVec3::ONE);
        let place = |c: IVec3| (c.x + size.x * (c.y + size.y * c.z)) as usize;
        let boxed = |f: &[u32; 3]| {
            let p = f.map(|i| at[i as usize]);
            let to = |v: Vec3| ((v - low) / cell).floor().as_ivec3().clamp(IVec3::ZERO, size - 1);
            (to(p[0].min(p[1]).min(p[2])), to(p[0].max(p[1]).max(p[2])))
        };
        let each = |f: &[u32; 3], g: &mut dyn FnMut(usize)| {
            let (a, b) = boxed(f);
            for z in a.z..=b.z { for y in a.y..=b.y { for x in a.x..=b.x { g(place(IVec3::new(x, y, z))) } } }
        };
        let mut from = vec![0u32; (size.x * size.y * size.z) as usize + 1];
        for f in &faces { each(f, &mut |i| from[i + 1] += 1) }
        for i in 1..from.len() { from[i] += from[i - 1] }
        let (mut next, mut which) = (from.clone(), vec![0u32; *from.last().unwrap() as usize]);
        for (k, f) in faces.iter().enumerate() { each(f, &mut |i| { which[next[i] as usize] = k as u32; next[i] += 1 }) }
        Near { at, faces, low, cell, size, from, which }
    }
    /// How far the nearest face within `far` is, where on it, and which.
    pub fn nearest(&self, p: Vec3, far: f32) -> Option<(f32, Vec3, usize)> {
        self.find(p, far).map(|f| (f.far, f.at, f.face))
    }
    pub fn faces(&self) -> &[[u32; 3]] {
        &self.faces
    }
    pub fn find(&self, p: Vec3, far: f32) -> Option<Found> {
        let at = ((p - self.low) / self.cell).floor().as_ivec3();
        let into = at.clamp(IVec3::ZERO, self.size - 1);
        // Rings of cells about the one it is in, or that is nearest to it, until none further out can be nearer.
        let mut best: Option<Found> = None;
        let beyond = p.distance(p.clamp(self.low, self.low + self.size.as_vec3() * self.cell));
        for ring in 0..=self.size.max_element() {
            let least = ((ring - 1).max(0) as f32 * self.cell).max(beyond);
            if least > far || best.is_some_and(|b| b.far <= least) { break }
            let (a, b) = ((into - ring).max(IVec3::ZERO), (into + ring).min(self.size - 1));
            for z in a.z..=b.z { for y in a.y..=b.y {
                let whole = (z - into.z).abs() == ring || (y - into.y).abs() == ring;
                let mut x = a.x;
                while x <= b.x {
                    if whole || (x - into.x).abs() == ring {
                        let c = (x + self.size.x * (y + self.size.y * z)) as usize;
                        for f in &self.which[self.from[c] as usize..self.from[c + 1] as usize] {
                            let [i, j, k] = self.faces[*f as usize].map(|i| self.at[i as usize]);
                            let (q, on) = on_face(p, i, j, k);
                            let d = q.distance(p);
                            if d <= far && best.is_none_or(|b| d < b.far) { best = Some(Found { far: d, at: q, face: *f as usize, on }) }
                        }
                        x += 1;
                    } else {
                        // Over the inside of the ring to its other side.
                        x = (into.x + ring).max(x + 1);
                    }
                }
            } }
        }
        best
    }
}

/// The nearest place of a triangle, and which of the seven places it can be in: its corners, its sides or the face.
fn on_face(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, u8) {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0. && d2 <= 0. { return (a, 0) }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0. && d4 <= d3 { return (b, 1) }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0. && d1 >= 0. && d3 <= 0. { return (a + ab * (d1 / (d1 - d3).max(1e-30)), 3) }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0. && d5 <= d6 { return (c, 2) }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0. && d2 >= 0. && d6 <= 0. { return (a + ac * (d2 / (d2 - d6).max(1e-30)), 5) }
    let va = d3 * d6 - d5 * d4;
    if va <= 0. && d4 - d3 >= 0. && d5 - d6 >= 0. { return (b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)).max(1e-30)), 4) }
    let sum = va + vb + vc;
    if sum <= 0. { return (a, 0) }
    (a + ab * (vb / sum) + ac * (vc / sum), 6)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Detail, Field};
    use glam::vec3;

    #[test]
    fn the_nearest_face_is_the_nearest_of_all() {
        let f = Field::read("func body(p vec3) float { return min(length(p) - 10, length(p - vec3(24, 3, 0)) - 6) }\nmesh result = solid(body, -12, -12, -12, 32, 12, 12)").unwrap();
        let m = Mesh::of(&f, Detail::even(1.4)).unwrap();
        let n = Near::of(&m);
        for k in 0..400 {
            let p = vec3((k as f32 * 0.37).sin() * 40., (k as f32 * 0.91).cos() * 25., (k as f32 * 1.7).sin() * 25.);
            let plain = m.faces.iter().map(|t| { let [a, b, c] = t.map(|i| m.at[i as usize]); on_face(p, a, b, c).0.distance(p) }).fold(f32::MAX, f32::min);
            let found = n.nearest(p, 200.).unwrap();
            assert!((found.0 - plain).abs() < 1e-4, "at {p}: {} not {plain}", found.0);
            assert_eq!(n.nearest(p, plain * 0.9 - 1e-3).map(|f| f.2), None);
        }
    }
}
