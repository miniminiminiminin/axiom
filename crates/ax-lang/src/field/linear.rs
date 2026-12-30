//! Small dense algebra in double precision: least squares that says what it could not decide, a positive
//! definite solve, the axes of a symmetric matrix.

/// Rows one after another.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.; rows * cols] }
    }
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.data[i * self.cols + j]
    }
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.cols + j] = v;
    }
    pub fn add(&mut self, i: usize, j: usize, v: f64) {
        self.data[i * self.cols + j] += v;
    }
    pub fn times(&self, x: &[f64]) -> Vec<f64> {
        (0..self.rows).map(|i| dot(&self.data[i * self.cols..(i + 1) * self.cols], x)).collect()
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[derive(Clone, Debug)]
pub struct Solved {
    pub x: Vec<f64>,
    /// Columns the rows could not tell from the others. Their numbers are 0 and mean nothing.
    pub loose: Vec<usize>,
    /// Sum of squares left over.
    pub left: f64,
}

/// `min |A x - b|` by Householder reflections with the largest remaining column first. A column whose part
/// not already explained is below `tolerance` of its own length is reported loose instead of being given a number.
pub fn least_squares(a: &Matrix, b: &[f64], tolerance: f64) -> Solved {
    let (m, n) = (a.rows, a.cols);
    // Columns side by side, each one long.
    let mut q: Vec<Vec<f64>> = (0..n).map(|j| (0..m).map(|i| a.at(i, j)).collect()).collect();
    let long: Vec<f64> = q.iter().map(|c| dot(c, c).sqrt()).collect();
    for (c, l) in q.iter_mut().zip(&long) {
        if *l > 0. {
            c.iter_mut().for_each(|v| *v /= l);
        }
    }
    let mut b = b.to_vec();
    let mut order: Vec<usize> = (0..n).collect();
    let mut rank = 0;
    let mut diagonal = vec![];
    while rank < n.min(m) {
        let rest = |j: usize| dot(&q[j][rank..], &q[j][rank..]);
        let best = (rank..n).max_by(|&i, &j| rest(order[i]).total_cmp(&rest(order[j]))).unwrap();
        order.swap(rank, best);
        let j = order[rank];
        let size = rest(j).sqrt();
        if size.is_nan() || size <= tolerance {
            break;
        }
        // The reflection that takes what is left of this column onto its first row.
        let head = q[j][rank];
        let to = if head > 0. { -size } else { size };
        let mut v = q[j][rank..].to_vec();
        v[0] -= to;
        let vv = dot(&v, &v);
        let turn = |c: &mut [f64]| {
            let s = 2. * dot(&v, c) / vv;
            c.iter_mut().zip(&v).for_each(|(c, v)| *c -= s * v);
        };
        for &k in &order[rank + 1..] {
            turn(&mut q[k][rank..]);
        }
        turn(&mut b[rank..]);
        diagonal.push(to);
        rank += 1;
    }
    let mut x = vec![0.; n];
    for r in (0..rank).rev() {
        let known: f64 = (r + 1..rank).map(|k| q[order[k]][r] * x[order[k]]).sum();
        x[order[r]] = (b[r] - known) / diagonal[r];
    }
    for (x, l) in x.iter_mut().zip(&long) {
        if *l > 0. {
            *x /= l;
        }
    }
    let mut loose = order[rank..].to_vec();
    loose.sort_unstable();
    Solved { x, loose, left: dot(&b[rank..], &b[rank..]) }
}

/// `A x = b` for a symmetric positive definite `A`. Nothing if it is not.
pub fn positive(a: &Matrix, b: &[f64]) -> Option<Vec<f64>> {
    let n = a.rows;
    let mut l = Matrix::new(n, n);
    for i in 0..n {
        for j in 0..=i {
            let mut s = a.at(i, j);
            for k in 0..j {
                s -= l.at(i, k) * l.at(j, k);
            }
            if i == j {
                if !s.is_finite() || s <= 0. {
                    return None;
                }
                l.set(i, i, s.sqrt());
            } else {
                l.set(i, j, s / l.at(j, j));
            }
        }
    }
    let mut x = b.to_vec();
    for i in 0..n {
        for k in 0..i {
            x[i] -= l.at(i, k) * x[k];
        }
        x[i] /= l.at(i, i);
    }
    for i in (0..n).rev() {
        for k in i + 1..n {
            x[i] -= l.at(k, i) * x[k];
        }
        x[i] /= l.at(i, i);
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// The axes of a symmetric matrix by Jacobi's turns: lengths from the largest, and in the columns of the
/// second the axes that belong to them.
pub fn axes(a: &Matrix) -> (Vec<f64>, Matrix) {
    let n = a.rows;
    let mut a = a.clone();
    let mut v = Matrix::new(n, n);
    for i in 0..n {
        v.set(i, i, 1.);
    }
    let size = a.data.iter().map(|x| x * x).sum::<f64>();
    for _ in 0..64 {
        let off: f64 =
            (0..n).flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| a.at(i, j).powi(2)).sum();
        if off <= size * 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a.at(p, q) == 0. {
                    continue;
                }
                let theta = (a.at(q, q) - a.at(p, p)) / (2. * a.at(p, q));
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.).sqrt());
                let c = 1. / (t * t + 1.).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (x, y) = (a.at(k, p), a.at(k, q));
                    a.set(k, p, c * x - s * y);
                    a.set(k, q, s * x + c * y);
                }
                for k in 0..n {
                    let (x, y) = (a.at(p, k), a.at(q, k));
                    a.set(p, k, c * x - s * y);
                    a.set(q, k, s * x + c * y);
                }
                for k in 0..n {
                    let (x, y) = (v.at(k, p), v.at(k, q));
                    v.set(k, p, c * x - s * y);
                    v.set(k, q, s * x + c * y);
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a.at(j, j).total_cmp(&a.at(i, i)));
    let mut sorted = Matrix::new(n, n);
    for (to, &from) in order.iter().enumerate() {
        for k in 0..n {
            sorted.set(k, to, v.at(k, from));
        }
    }
    (order.iter().map(|&i| a.at(i, i)).collect(), sorted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dependent_columns_are_named_and_the_rest_is_still_solved() {
        // y = 3 + 2 x, with x told twice.
        let mut a = Matrix::new(5, 3);
        let mut b = vec![];
        for i in 0..5 {
            let x = i as f64;
            a.set(i, 0, 1.);
            a.set(i, 1, x);
            a.set(i, 2, 7. * x);
            b.push(3. + 2. * x);
        }
        let s = least_squares(&a, &b, 1e-10);
        assert_eq!(s.loose.len(), 1);
        assert!(s.left < 1e-20 && (s.x[0] - 3.).abs() < 1e-12);
        assert!((s.x[1] + 7. * s.x[2] - 2.).abs() < 1e-12);
        let line = Matrix { rows: 5, cols: 2, data: (0..5).flat_map(|i| [1., i as f64]).collect() };
        let s = least_squares(&line, &b, 1e-10);
        assert!(s.loose.is_empty() && (s.x[1] - 2.).abs() < 1e-12);
        // Fewer rows than columns, and a column of nothing.
        assert_eq!(least_squares(&Matrix { rows: 1, cols: 2, data: vec![1., 0.] }, &[4.], 1e-10).loose, [1]);
    }

    #[test]
    fn axes_and_solves_agree() {
        let a = Matrix { rows: 3, cols: 3, data: vec![4., 1., 0.5, 1., 3., -1., 0.5, -1., 2.] };
        let (long, way) = axes(&a);
        assert!(long[0] >= long[1] && long[1] >= long[2]);
        for k in 0..3 {
            let v: Vec<f64> = (0..3).map(|i| way.at(i, k)).collect();
            let av = a.times(&v);
            assert!(av.iter().zip(&v).all(|(x, y)| (x - long[k] * y).abs() < 1e-12));
        }
        let b = [1., -2., 0.25];
        let x = positive(&a, &b).unwrap();
        assert!(a.times(&x).iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12));
        assert!(positive(&Matrix { rows: 2, cols: 2, data: vec![1., 2., 2., 1.] }, &[1., 1.]).is_none());
    }
}
