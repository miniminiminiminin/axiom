//! Where the planes meet that cut the edges of a cell: the place whose distances to all of them, squared, are least together (Ju, Losasso, Schaefer and Warren 2002).
//! What is known of a cell adds up, so eight cells folded into one are asked as one, and what is left over says how much was lost by it.

/// Planes gathered about one origin, near enough that nothing is lost in the sums.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Qef {
    a: [f64; 6], // xx xy xz yy yz zz
    b: [f64; 3],
    c: f64,
    mid: [f64; 3],
    way: [f64; 3],
    pub many: f64,
}

/// What it came to: the place, how many ways it is held in (1 on a face, 2 along an edge, 3 at a point), and how far the planes lie from it, in the mean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Met {
    pub at: [f32; 3],
    pub held: u8,
    pub off: f32,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Planes that differ by less than this share of all of them are one face: a crease of about 16 degrees and more is an edge.
const CREASE: f64 = 0.02;

impl Qef {
    /// A plane through `at` that looks `way`, a mm long.
    pub fn plane(&mut self, at: [f32; 3], way: [f32; 3]) {
        let (q, n) = (at.map(f64::from), way.map(f64::from));
        let d = dot(q, n);
        let more = [n[0] * n[0], n[0] * n[1], n[0] * n[2], n[1] * n[1], n[1] * n[2], n[2] * n[2]];
        for (a, m) in self.a.iter_mut().zip(more) { *a += m }
        for k in 0..3 {
            self.b[k] += n[k] * d;
            self.mid[k] += q[k];
            self.way[k] += n[k];
        }
        self.c += d * d;
        self.many += 1.;
    }
    pub fn add(&mut self, o: &Qef) {
        for (a, m) in self.a.iter_mut().zip(o.a) { *a += m }
        for k in 0..3 {
            self.b[k] += o.b[k];
            self.mid[k] += o.mid[k];
            self.way[k] += o.way[k];
        }
        self.c += o.c;
        self.many += o.many;
    }
    /// The way all its planes look together, one long.
    pub fn way(&self) -> [f32; 3] {
        let l = dot(self.way, self.way).sqrt();
        if l > 1e-12 { self.way.map(|v| (v / l) as f32) } else { [0., 1., 0.] }
    }
    /// How far apart its planes look: 1 where all look one way, 0 where they cancel each other.
    pub fn agree(&self) -> f32 {
        if self.many > 0. { (dot(self.way, self.way).sqrt() / self.many) as f32 } else { 0. }
    }

    /// The meeting within the box from `low` to `high`. If the planes meet outside it, the weakest hold is let go until they meet inside.
    pub fn meet(&self, low: [f32; 3], high: [f32; 3]) -> Met {
        if self.many <= 0. {
            return Met { at: std::array::from_fn(|k| (low[k] + high[k]) * 0.5), held: 0, off: 0. };
        }
        let mid = self.mid.map(|v| v / self.many);
        let row = [[self.a[0], self.a[1], self.a[2]], [self.a[1], self.a[3], self.a[4]], [self.a[2], self.a[4], self.a[5]]];
        let at_mid = row.map(|r| dot(r, mid));
        // About their middle: what is still wrong there, and how much that is.
        let r: [f64; 3] = std::array::from_fn(|k| self.b[k] - at_mid[k]);
        let wrong = (dot(mid, at_mid) - 2. * dot(mid, self.b) + self.c).max(0.);
        let (strong, axes) = axes(row);
        let strong = strong.map(|s| s.max(0.));
        let mut held = strong.iter().filter(|s| **s > CREASE * self.many).count().max(1);
        loop {
            let mut step = [0.; 3];
            let mut mended = 0.;
            for i in 0..held {
                let along = dot(axes[i], r);
                (0..3).for_each(|k| step[k] += axes[i][k] * along / strong[i].max(1e-30));
                mended += along * along / strong[i].max(1e-30);
            }
            let p: [f64; 3] = std::array::from_fn(|k| mid[k] + step[k]);
            // A hair beyond the wall is still the wall.
            let inside = (0..3).all(|k| { let more = (high[k] - low[k]) as f64 * 1e-3; p[k] >= low[k] as f64 - more && p[k] <= high[k] as f64 + more });
            if inside || held == 1 {
                let kept: [f32; 3] = std::array::from_fn(|k| (p[k] as f32).clamp(low[k], high[k]));
                let off = if inside { (wrong - mended).max(0.) } else { self.at(kept.map(f64::from)) };
                return Met { at: kept, held: held as u8, off: (off / self.many).sqrt() as f32 };
            }
            held -= 1;
        }
    }
    /// All squared distances from a place together.
    fn at(&self, p: [f64; 3]) -> f64 {
        let [xx, xy, xz, yy, yz, zz] = self.a;
        let a = [xx * p[0] + xy * p[1] + xz * p[2], xy * p[0] + yy * p[1] + yz * p[2], xz * p[0] + yz * p[1] + zz * p[2]];
        (dot(p, a) - 2. * dot(p, self.b) + self.c).max(0.)
    }
}

/// The axes of a matrix that is the same across its diagonal, the strongest first (Jacobi 1846: turn the largest number off the diagonal to nothing, again and again).
pub fn axes(mut m: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]; // rows are axes
    for _ in 0..24 {
        let (p, q) = [(0, 1), (0, 2), (1, 2)].into_iter().max_by(|a, b| m[a.0][a.1].abs().total_cmp(&m[b.0][b.1].abs())).unwrap();
        let off = m[p][q];
        if off.abs() <= 1e-15 * (m[0][0].abs() + m[1][1].abs() + m[2][2].abs()) { break }
        let theta = (m[q][q] - m[p][p]) / (2. * off);
        let t = if theta >= 0. { 1. / (theta + (1. + theta * theta).sqrt()) } else { -1. / (-theta + (1. + theta * theta).sqrt()) };
        let c = 1. / (1. + t * t).sqrt();
        let s = t * c;
        for k in 0..3 {
            let (a, b) = (m[k][p], m[k][q]);
            m[k][p] = c * a - s * b;
            m[k][q] = s * a + c * b;
        }
        for k in 0..3 {
            let (a, b) = (m[p][k], m[q][k]);
            m[p][k] = c * a - s * b;
            m[q][k] = s * a + c * b;
            let (a, b) = (v[p][k], v[q][k]);
            v[p][k] = c * a - s * b;
            v[q][k] = s * a + c * b;
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|a, b| m[*b][*b].total_cmp(&m[*a][*a]));
    (order.map(|i| m[i][i]), order.map(|i| v[i]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planes_meet_on_a_face_along_an_edge_and_at_a_point() {
        let (low, high) = ([0.; 3], [1.; 3]);
        let mut face = Qef::default();
        for q in [[0.1, 0.3, 0.2], [0.9, 0.3, 0.1], [0.4, 0.3, 0.8]] { face.plane(q, [0., 1., 0.]) }
        let m = face.meet(low, high);
        assert_eq!(m.held, 1);
        assert!((m.at[1] - 0.3).abs() < 1e-6 && m.off < 1e-6, "{m:?}");
        // The rest of it stays where its cuts are, and does not run off along the face.
        assert!((m.at[0] - 1.4 / 3.).abs() < 1e-6);
        let mut edge = face;
        for q in [[0.7, 0.1, 0.2], [0.7, 0.2, 0.9]] { edge.plane(q, [1., 0., 0.]) }
        let m = edge.meet(low, high);
        assert_eq!(m.held, 2);
        assert!((m.at[0] - 0.7).abs() < 1e-6 && (m.at[1] - 0.3).abs() < 1e-6 && m.off < 1e-6, "{m:?}");
        let mut point = edge;
        point.plane([0.7, 0.1, 0.55], [0., 0., 1.]);
        let m = point.meet(low, high);
        assert_eq!(m.held, 3);
        for (a, b) in m.at.iter().zip([0.7, 0.3, 0.55]) { assert!((a - b).abs() < 1e-6) }
    }

    #[test]
    fn what_was_gathered_in_two_heaps_is_one_heap() {
        let planes = [([0.2, 0.3, 0.9], [0.6, 0.8, 0.]), ([0.5, 0.1, 0.4], [0., 0.6, -0.8]), ([0.8, 0.7, 0.3], [1., 0., 0.]), ([0.1, 0.9, 0.6], [0., 1., 0.])];
        let (mut one, mut two, mut all) = (Qef::default(), Qef::default(), Qef::default());
        for (i, (q, n)) in planes.into_iter().enumerate() {
            if i % 2 == 0 { one.plane(q, n) } else { two.plane(q, n) }
            all.plane(q, n);
        }
        one.add(&two);
        let (a, b) = (one.meet([0.; 3], [1.; 3]), all.meet([0.; 3], [1.; 3]));
        for k in 0..3 { assert!((a.at[k] - b.at[k]).abs() < 1e-6) }
        assert!((a.off - b.off).abs() < 1e-6 && a.held == b.held);
    }

    #[test]
    fn a_meeting_outside_the_cell_is_let_go() {
        let mut q = Qef::default();
        // Two faces that nearly agree meet far away.
        q.plane([0.5, 0.5, 0.5], [0., 1., 0.]);
        q.plane([0.6, 0.9, 0.5], [0.45, 0.893, 0.]);
        let m = q.meet([0.; 3], [1.; 3]);
        assert!(m.at.iter().all(|v| (0. ..=1.).contains(v)), "{m:?}");
        assert!(m.off > 0.);
    }

    #[test]
    fn the_axes_of_a_matrix_put_it_together_again() {
        let m = [[4., 1., -2.], [1., 3., 0.5], [-2., 0.5, 5.]];
        let (s, v) = axes(m);
        assert!(s[0] >= s[1] && s[1] >= s[2]);
        for i in 0..3 {
            for j in 0..3 {
                let back: f64 = (0..3).map(|k| s[k] * v[k][i] * v[k][j]).sum();
                assert!((back - m[i][j]).abs() < 1e-9);
                assert!((dot(v[i], v[j]) - (i == j) as u8 as f64).abs() < 1e-9);
            }
        }
    }
}
