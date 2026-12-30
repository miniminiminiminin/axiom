//! `curve(x, 0,0, .06,.4, .3,1, 1,.08)`: a smooth line through the points that are given, x and y in turn. It is written here as a function of sums and clamps, so whoever reads
//! the language draws it, `derive` differentiates it and a box is told its bounds. Between two points it goes up or down as they do and never past either of them (monotone
//! cubics: Fritsch and Carlson 1980, with the slopes of Fritsch and Butland 1984); beyond the first and the last it stays where they are.
use super::Res;
use crate::field::flow::read::{words, Token};
use std::fmt::Write;

/// The slope of the line at every point.
fn slopes(p: &[[f64; 2]]) -> Vec<f64> {
    let n = p.len();
    let wide: Vec<f64> = p.windows(2).map(|w| w[1][0] - w[0][0]).collect();
    let chord: Vec<f64> = p.windows(2).zip(&wide).map(|(w, h)| (w[1][1] - w[0][1]) / h).collect();
    if n == 2 { return vec![chord[0]; 2] }
    // At an end: that of the parabola through three points, held back where it would leave the first two.
    let end = |h: f64, next: f64, a: f64, b: f64| {
        let m = ((2. * h + next) * a - h * b) / (h + next);
        if m * a <= 0. { 0. } else if a * b <= 0. && m.abs() > 3. * a.abs() { 3. * a } else { m }
    };
    (0..n).map(|k| match k {
        0 => end(wide[0], wide[1], chord[0], chord[1]),
        k if k == n - 1 => end(wide[n - 2], wide[n - 3], chord[n - 2], chord[n - 3]),
        k => {
            let (a, b) = (chord[k - 1], chord[k]);
            let (u, v) = (2. * wide[k] + wide[k - 1], wide[k] + 2. * wide[k - 1]);
            if a * b <= 0. { 0. } else { (u + v) / (u / a + v / b) }
        }
    }).collect()
}
/// The function itself: where it begins, and for every piece what it adds, none of it before the piece begins and all of it once it is over.
fn text(name: &str, p: &[[f64; 2]]) -> String {
    let m = slopes(p);
    let n = |v: f64| { let v = v as f32; if v == 0. { "0".into() } else if v < 0. { format!("(-{:?})", -v) } else { format!("{v:?}") } };
    let mut out = format!("func {name}(x float) float {{\n");
    let mut sum = n(p[0][1]);
    for (k, w) in p.windows(2).enumerate() {
        let (h, d) = (w[1][0] - w[0][0], w[1][1] - w[0][1]);
        if d == 0. { continue }
        let (a, b) = (m[k] * h, m[k + 1] * h);
        writeln!(out, "t{k} := clamp((x - {})*{}, 0, 1)", n(w[0][0]), n(1. / h)).unwrap();
        write!(sum, " + t{k}*({} + t{k}*({} + t{k}*{}))", n(a), n(3. * d - 2. * a - b), n(a + b - 2. * d)).unwrap();
    }
    writeln!(out, "return {sum}\n}}").unwrap();
    out
}

/// Every `curve(...)` of a text as a call of a function of its own, and those functions; nothing if there is none. The lines stay where they are. `worth`: what a sum of
/// constants comes to. An error begins with `line N:`.
pub(super) fn written(from: &str, worth: &mut dyn FnMut(&str) -> Res<f32>) -> Res<Option<[String; 2]>> {
    if !from.contains("curve") { return Ok(None) }
    let Ok(all) = words(from) else { return Ok(None) };
    // A module may have something of its own by that name.
    let word = |i: usize| all.get(i).map_or("", |t| t.word);
    if (1..all.len()).any(|i| word(i) == "curve" && (matches!(word(i - 1), "func" | "derive" | "dial" | "const" | "kernel") || word(i + 1) == ":=")) { return Ok(None) }
    let at = |t: &Token| t.word.as_ptr() as usize - from.as_ptr() as usize;
    let (mut out, mut done, mut made) = (String::new(), 0, vec![]);
    let mut calls: Vec<usize> = (0..all.len()).filter(|i| word(*i) == "curve" && word(i + 1) == "(" && (*i == 0 || word(i - 1) != ".")).collect();
    if calls.is_empty() { return Ok(None) }
    calls.push(all.len());
    for call in calls.windows(2) {
        let t = &all[call[0]];
        let bad = |e: String| format!("line {}: {e}", t.at.line);
        let (mut deep, mut commas, mut end) = (0i32, vec![], None);
        for (i, w) in all.iter().enumerate().skip(call[0] + 1) {
            match w.word { "(" | "[" => deep += 1, ")" | "]" => { deep -= 1; if deep == 0 { end = Some(i); break } } "," if deep == 1 => commas.push(i), _ => () }
        }
        let Some(end) = end else { return Ok(None) };
        if commas.first().is_some_and(|c| *c > call[1]) { return Err(bad("a curve within a curve: give the inner one a name first".into())) }
        let mut given = vec![];
        for (k, c) in commas.iter().enumerate() {
            let next = commas.get(k + 1).copied().unwrap_or(end);
            let sum = from[at(&all[*c]) + 1..at(&all[next])].lines().map(|l| l.split_once("//").map_or(l, |l| l.0)).collect::<Vec<_>>().join(" ");
            given.push(worth(sum.trim()).map_err(|_| bad(format!("`{}`: the points of a curve are numbers, x and y in turn; what turns it goes round it, as in `wide*curve(u, ...)`", sum.trim())))? as f64);
        }
        if given.len() < 4 || given.len() % 2 != 0 { return Err(bad("curve(x, x0,y0, x1,y1, ...): two points or more, x and y in turn".into())) }
        let points: Vec<[f64; 2]> = given.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
        if points.len() > 64 { return Err(bad("a curve has 64 points at most".into())) }
        if let Some(w) = points.windows(2).find(|w| w[0][0] >= w[1][0]) { return Err(bad(format!("the points of a curve go up in x, and {} does not come after {}", w[1][0], w[0][0]))) }
        let k = made.iter().position(|m| *m == points).unwrap_or_else(|| { made.push(points); made.len() - 1 });
        out.push_str(&from[done..at(t)]);
        write!(out, "_curve{k}").unwrap();
        // Up to the first comma it is what it was; the points go, and their line ends stay within the brackets, where they end nothing.
        out.push_str(&from[at(t) + t.word.len()..at(&all[commas[0]])]);
        done = at(&all[end]) + 1;
        out.extend(from[at(&all[commas[0]])..done].chars().filter(|c| *c == '\n'));
        out.push(')');
    }
    out.push_str(&from[done..]);
    Ok(Some([out, made.iter().enumerate().map(|(k, p)| text(&format!("_curve{k}"), p)).collect()]))
}

#[cfg(test)]
mod tests {
    use super::super::{diff, tiles::interval, Source};
    use crate::field::run::Module;
    use std::collections::HashMap;

    const LINE: &str = "module a\nconst TOP = 1\ndial fat = 2\nfunc half(u float) float {\n return fat*curve(u, 0,0, .06,.4, // the brow\n   .3,TOP, 1 - .07,.08, 1,0)\n}\nfunc flat(u float) float { return curve(u*2, 0,1, 1,1, 2,3) }\nderive lean = grad(half, u)\n";
    const POINTS: [[f32; 2]; 5] = [[0., 0.], [0.06, 0.4], [0.3, 1.], [0.93, 0.08], [1., 0.]];

    #[test]
    fn it_goes_through_its_points_and_past_none() {
        let m = Module::of(&Source::plain(LINE).unwrap(), &HashMap::new(), None).unwrap();
        let at = |f: &str, x: f32| m.ask(f, &[x]).unwrap()[0];
        for [x, y] in POINTS { assert!((at("half", x) - 2. * y).abs() < 1e-6, "{x}: {}", at("half", x)) }
        assert!(at("half", -3.) == 0. && at("half", 7.).abs() < 1e-6);
        assert_eq!((at("flat", 0.2), at("flat", 1.)), (1., 3.));
        for w in POINTS.windows(2) {
            let (lo, hi) = (2. * w[0][1].min(w[1][1]), 2. * w[0][1].max(w[1][1]));
            let mut last = 2. * w[0][1];
            for k in 0..=100 {
                let y = at("half", w[0][0] + (w[1][0] - w[0][0]) * k as f32 / 100.);
                assert!(y >= lo - 1e-5 && y <= hi + 1e-5 && (y - last) * (w[1][1] - w[0][1]) >= -1e-5, "{w:?} {k}: {y} after {last}");
                last = y;
            }
        }
    }

    #[test]
    fn its_slope_has_no_corner_and_a_box_knows_its_bounds() {
        let s = Source::plain(LINE).unwrap();
        let m = Module::of(&s, &HashMap::new(), None).unwrap();
        let at = |f: &str, x: f32| m.ask(f, &[x]).unwrap()[0];
        for k in 1..400 {
            let x = k as f32 / 400. + 0.0007;
            let by_hand = (at("half", x + 1e-3) - at("half", x - 1e-3)) / 2e-3;
            assert!((at("lean", x) - by_hand).abs() < 0.02 + 0.05 * by_hand.abs(), "{x}: {} and {by_hand}", at("lean", x));
        }
        for [x, _] in POINTS { assert!((at("lean", x - 2e-4) - at("lean", x + 2e-4)).abs() < 0.15 || x <= 0. || x >= 1., "a corner at {x}") }
        let p = diff::compile(&s, "half").unwrap();
        for k in 0..40 {
            let (a, b) = (k as f32 / 40. - 0.1, k as f32 / 40. + 0.05);
            let mut r: Vec<Option<[f32; 2]>> = vec![];
            for op in &p.ops {
                r.push(match *op {
                    crate::field::Op::Input(_) => Some([a, b]),
                    crate::field::Op::Const(v) | crate::field::Op::Dial(_, v) => Some([v, v]),
                    crate::field::Op::Unary(f, x) => r[x].and_then(|x| interval::unary(f, x, interval::On::Processor)),
                    crate::field::Op::Binary(f, x, y) => r[x].zip(r[y]).and_then(|(u, v)| interval::binary(f, u, v, x == y, interval::On::Processor)),
                    _ => None,
                });
            }
            let [lo, hi] = r[p.outputs[0]].expect("bounds");
            for j in 0..=20 { let y = at("half", a + (b - a) * j as f32 / 20.); assert!(lo <= y && y <= hi, "{y} is not within {lo} to {hi}") }
            assert!(hi - lo < 2., "{lo} to {hi} over {a} to {b}");
        }
    }

    #[test]
    fn what_is_no_curve_is_told_with_its_line() {
        for (says, why) in [("curve(u, 0,0)", "two points"), ("curve(u, 0,0, 1)", "in turn"), ("curve(u, 0,0, 0,1)", "go up in x"), ("curve(u, 0,0, 1,wide)", "are numbers"), ("curve(curve(u, 0,0, 1,1), 0,0, 1,1)", "a name first")] {
            let e = Source::plain(&format!("module a\ndial wide = 3\nfunc f(u float) float {{\n return {says} }}\n")).unwrap_err();
            assert!(e.starts_with("module.ax:4:") && e.contains(why), "{says}: {e}");
        }
        // The lines after it are where they were, and a function of that name is one's own.
        let s = Source::plain("module a\nfunc f(u float) float { return curve(u, 0,0,\n 1,1) }\nfunc g(u float) float { return gone }\n").unwrap();
        assert!(s.faults()[0].starts_with("module.ax:4:"), "{:?}", s.faults());
        assert!(Source::plain("module a\nfunc curve(a, b float) float { return a*b }\nfunc g(u float) float { return curve(u, 2) }\n").unwrap().faults().is_empty());
    }
}
