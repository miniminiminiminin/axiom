//! Go downhill where there are no rows to square: a picture, the statistics of a pattern, a whole run of a simulation.
//! With a slope (diff.rs) each number is led by an AX rule, `adam` of stdlib/fit.ax or one of your own.
//! Without one, as with patterns drawn by hash, a cloud of tries learns the scale of each number.
//! Both keep to a box, forget steps that end in no number and return the best place they saw.
use super::{double::Columns, Program, Res};

/// Numbers by chance that are the same on every machine (Steele, Lea and Flood 2014).
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// 0 up to 1, never 1.
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// One of `n`.
    pub fn below(&mut self, n: usize) -> usize {
        ((self.unit() * n as f64) as usize).min(n.saturating_sub(1))
    }
    pub fn normal(&mut self) -> f64 {
        let r = (-2. * (1. - self.unit()).ln()).sqrt();
        r * (std::f64::consts::TAU * self.unit()).cos()
    }
}

#[derive(Clone, Debug)]
pub struct Walk {
    pub x: Vec<f64>,
    pub loss: f64,
    pub before: f64,
    /// Times the loss was asked for.
    pub calls: usize,
    /// Tries that gave no number.
    pub lost: usize,
}

fn boxed(range: &[[f64; 2]], x: &[f64]) -> Res<()> {
    if x.is_empty()
        || x.len() != range.len()
        || range.iter().zip(x).any(|([lo, hi], x)| !(lo < hi && lo.is_finite() && hi.is_finite() && (lo..=hi).contains(&x)))
    {
        return Err("a search needs a box with finite sides and a place in it to begin at".into());
    }
    Ok(())
}

/// `rule(x, slope, mean, square, turn, rate) vec4` leads each number, x and slope measured in its range. `f` gives the loss and its slope.
/// After a step into nowhere it goes back to the best place with half the rate. It ends early after `patience` turns without a better one.
pub fn downhill(
    rule: &Program,
    x: &[f64],
    range: &[[f64; 2]],
    mut rate: f64,
    turns: usize,
    patience: usize,
    f: &mut dyn FnMut(&[f64]) -> Res<(f64, Vec<f64>)>,
) -> Res<Walk> {
    boxed(range, x)?;
    if rule.outputs.len() != 4 || rule.inputs.len() != 6 || super::width(rule) != 6 {
        return Err("a rule takes x, slope, mean, square, turn and rate, and gives four numbers".into());
    }
    let n = x.len();
    let whole = |u: &[f64]| -> Vec<f64> { u.iter().zip(range).map(|(u, [lo, hi])| lo + (hi - lo) * u).collect() };
    let mut u: Vec<f64> = x.iter().zip(range).map(|(x, [lo, hi])| (x - lo) / (hi - lo)).collect();
    let (mut mean, mut square) = (vec![0.; n], vec![0.; n]);
    let mut best = Walk { x: x.to_vec(), loss: f64::INFINITY, before: f64::INFINITY, calls: 0, lost: 0 };
    let (mut at_best, mut stale, mut since) = (u.clone(), 0, 0usize);
    let mut wide = Columns::default();
    for turn in 0..=turns {
        let (loss, slope) = f(&whole(&u))?;
        best.calls += 1;
        if slope.len() != n {
            return Err(format!("{} slopes for {n} numbers", slope.len()));
        }
        if !loss.is_finite() || slope.iter().any(|v| !v.is_finite()) {
            best.lost += 1;
            if turn == 0 {
                return Err("the search begins where the loss is no number".into());
            }
            rate *= 0.5;
            u.clone_from(&at_best);
            (mean, square, since) = (vec![0.; n], vec![0.; n], 0);
            continue;
        }
        if turn == 0 {
            best.before = loss;
        }
        if loss < best.loss {
            stale = if best.loss.is_infinite() || loss < best.loss - best.loss.abs() * 1e-9 { 0 } else { stale + 1 };
            best.loss = loss;
            best.x = whole(&u);
            at_best.clone_from(&u);
        } else {
            stale += 1;
        }
        if turn == turns || stale > patience {
            break;
        }
        let slope: Vec<f64> = slope.iter().zip(range).map(|(s, [lo, hi])| s * (hi - lo)).collect();
        let out = wide.run(rule, &[], &[&u, &slope, &mean, &square, &[since as f64], &[rate]], n)?;
        since += 1;
        for k in 0..n {
            if !(out[0][k].is_finite() && out[1][k].is_finite() && out[2][k].is_finite()) {
                return Err(format!("the rule leads number {k} nowhere at turn {turn}"));
            }
            u[k] = out[0][k].clamp(0., 1.);
            mean[k] = out[1][k];
            square[k] = out[2][k];
        }
    }
    Ok(best)
}

/// A cloud of tries that moves to its better half and learns how far to look in each number: the separable form of
/// covariance matrix adaptation (Ros and Hansen 2008). `f` is given a whole generation, so its tries may run side by side.
pub fn scatter(
    x: &[f64],
    range: &[[f64; 2]],
    width: f64,
    seed: u64,
    calls: usize,
    f: &mut dyn FnMut(&[Vec<f64>]) -> Vec<f64>,
) -> Res<Walk> {
    boxed(range, x)?;
    let n = x.len();
    let d = n as f64;
    let whole = |u: &[f64]| -> Vec<f64> { u.iter().zip(range).map(|(u, [lo, hi])| lo + (hi - lo) * u).collect() };
    let many = 4 + (3. * d.ln()).floor() as usize;
    let half = many / 2;
    let raw: Vec<f64> = (0..half).map(|i| (half as f64 + 0.5).ln() - ((i + 1) as f64).ln()).collect();
    let weight: Vec<f64> = raw.iter().map(|w| w / raw.iter().sum::<f64>()).collect();
    let eff = 1. / weight.iter().map(|w| w * w).sum::<f64>();
    let cs = (eff + 2.) / (d + eff + 5.);
    let ds = 1. + 2. * (((eff - 1.) / (d + 1.)).sqrt() - 1.).max(0.) + cs;
    let cc = (4. + eff / d) / (d + 4. + 2. * eff / d);
    let c1 = 2. / ((d + 1.3).powi(2) + eff);
    let faster = (d + 2.) / 3.;
    let cm = (2. * (eff - 2. + 1. / eff) / ((d + 2.).powi(2) + eff)).min(1. - c1);
    let (c1, cm) = ((c1 * faster).min(0.5), (cm * faster).min(0.5));
    let chi = d.sqrt() * (1. - 1. / (4. * d) + 1. / (21. * d * d));
    let mut rng = Rng(seed);
    let mut mean: Vec<f64> = x.iter().zip(range).map(|(x, [lo, hi])| (x - lo) / (hi - lo)).collect();
    let (mut size, mut wide) = (width, vec![1.; n]);
    let (mut ps, mut pc) = (vec![0.; n], vec![0.; n]);
    let first = f(&[x.to_vec()]).first().copied().unwrap_or(f64::NAN);
    let mut best = Walk {
        x: x.to_vec(),
        loss: if first.is_finite() { first } else { f64::INFINITY },
        before: first,
        calls: 1,
        lost: usize::from(!first.is_finite()),
    };
    let mut generation = 0;
    while best.calls + many <= calls && size > 1e-9 {
        let tries: Vec<Vec<f64>> = (0..many)
            .map(|_| (0..n).map(|k| (mean[k] + size * f64::sqrt(wide[k]) * rng.normal()).clamp(0., 1.)).collect())
            .collect();
        let losses = f(&tries.iter().map(|u| whole(u)).collect::<Vec<_>>());
        if losses.len() != many {
            return Err(format!("{} losses for {many} tries", losses.len()));
        }
        best.calls += many;
        best.lost += losses.iter().filter(|l| !l.is_finite()).count();
        let mut order: Vec<usize> = (0..many).filter(|&i| losses[i].is_finite()).collect();
        order.sort_by(|&a, &b| losses[a].total_cmp(&losses[b]));
        let Some(&top) = order.first() else {
            // Nowhere at all: look nearer to where it was good.
            size *= 0.5;
            continue;
        };
        if losses[top] < best.loss {
            best.loss = losses[top];
            best.x = whole(&tries[top]);
        }
        // Fewer than half gave a number: the best stands in for those that did not.
        let chosen: Vec<usize> = (0..half).map(|i| order.get(i).copied().unwrap_or(top)).collect();
        let old = mean.clone();
        for k in 0..n {
            mean[k] = chosen.iter().zip(&weight).map(|(&i, w)| w * tries[i][k]).sum();
        }
        generation += 1;
        let mut long = 0.;
        for k in 0..n {
            let y = (mean[k] - old[k]) / size;
            ps[k] = (1. - cs) * ps[k] + (cs * (2. - cs) * eff).sqrt() * y / f64::sqrt(wide[k]);
            long += ps[k] * ps[k];
        }
        let long = f64::sqrt(long);
        let calm = long / (1. - (1. - cs).powi(2 * generation)).sqrt() < (1.4 + 2. / (d + 1.)) * chi;
        for k in 0..n {
            let y = (mean[k] - old[k]) / size;
            pc[k] = (1. - cc) * pc[k] + if calm { (cc * (2. - cc) * eff).sqrt() * y } else { 0. };
            let spread: f64 = chosen.iter().zip(&weight).map(|(&i, w)| w * ((tries[i][k] - old[k]) / size).powi(2)).sum();
            let kept = (1. - c1 - cm) * wide[k] + if calm { 0. } else { c1 * cc * (2. - cc) * wide[k] };
            wide[k] = (kept + c1 * pc[k] * pc[k] + cm * spread).clamp(1e-12, 1e6);
        }
        size = (size * ((cs / ds) * (long / chi - 1.)).min(1.).exp()).min(1.);
    }
    if best.loss.is_finite() {
        Ok(best)
    } else {
        Err("no try gave a number".into())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{compile, fit::RULES};
    use super::*;
    use crate::field::source::Source;

    const BOX: [[f64; 2]; 3] = [[-4., 4.], [0., 100.], [-1., 1.]];
    fn bowl(x: &[f64]) -> f64 {
        (x[0] - 1.).powi(2) + ((x[1] - 30.) / 25.).powi(2) + 4. * (x[2] + 0.5).powi(2)
    }

    #[test]
    fn a_rule_out_of_ax_leads_to_the_bottom_and_back_out_of_nowhere() {
        let rule = compile(&Source::plain(RULES).unwrap(), "adam").unwrap();
        let mut lost = 0;
        let walk = downhill(&rule, &[-3., 90., 0.9], &BOX, 0.03, 900, 200, &mut |x| {
            // A hole on the way, once.
            if x[0] > -1. && lost == 0 {
                lost = 1;
                return Ok((f64::NAN, vec![0.; 3]));
            }
            Ok((bowl(x), vec![2. * (x[0] - 1.), 2. * (x[1] - 30.) / 625., 8. * (x[2] + 0.5)]))
        })
        .unwrap();
        assert!(walk.loss < 1e-4 && walk.lost == 1 && walk.before > 29., "{walk:?}");
        assert!(downhill(&rule, &[9., 0., 0.], &BOX, 0.1, 3, 3, &mut |_| Ok((0., vec![0.; 3]))).is_err());
    }

    #[test]
    fn a_cloud_finds_it_without_a_slope_and_the_same_again() {
        let mut f = |all: &[Vec<f64>]| all.iter().map(|x| if x[1] > 95. { f64::NAN } else { bowl(x) }).collect::<Vec<_>>();
        let a = scatter(&[-3., 90., 0.9], &BOX, 0.3, 7, 1500, &mut f).unwrap();
        assert!(a.loss < 1e-6, "{a:?}");
        assert_eq!(a.x, scatter(&[-3., 90., 0.9], &BOX, 0.3, 7, 1500, &mut f).unwrap().x);
        assert!(scatter(&[0., 1., 0.], &BOX, 0.3, 1, 50, &mut |all| vec![f64::NAN; all.len()]).is_err());
    }
}
