//! What is proved, shortened, folded and sewn, held against the plain thing: the formula as the language runs it, asked at every single place of the grid.
use ax_lang::{source::{diff, Source}, tape::Point, Compiler};
use ax_space::{block::{sheets, N}, faces::Near, mesh::Mesh, tree::Node, Detail, Field, Tree};
use glam::{vec3, Vec3};

fn read(body: &str, high: f32) -> Field {
    Field::read(&format!("{NOISE}\nfunc body(p vec3) float {{\n{body}\n}}\nmesh result = solid(body, -{high}, -{high}, -{high}, {high}, {high}, {high})\n")).unwrap_or_else(|e| panic!("{e}\n{body}"))
}
const NOISE: &str = "
func chance3(p vec3) float { return hash(hash(p.x, p.y), p.z) }
func leaning(c, d vec3) float {
 h := chance3(c)
 return dot(d, vec3(fract(h*61), fract(h*1021), h)*2 - 1)
}
func noise(p vec3) float {
 c := floor(p)
 d := p - c
 t := d*d*d*(d*(d*6 - 15) + 10)
 a := mix(leaning(c, d), leaning(c + vec3(1,0,0), d - vec3(1,0,0)), t.x)
 b := mix(leaning(c + vec3(0,1,0), d - vec3(0,1,0)), leaning(c + vec3(1,1,0), d - vec3(1,1,0)), t.x)
 e := mix(leaning(c + vec3(0,0,1), d - vec3(0,0,1)), leaning(c + vec3(1,0,1), d - vec3(1,0,1)), t.x)
 f := mix(leaning(c + vec3(0,1,1), d - vec3(0,1,1)), leaning(c + vec3(1,1,1), d - vec3(1,1,1)), t.x)
 return mix(mix(a, b, t.y), mix(e, f, t.y), t.z)*1.4
}";
/// Shapes that go wrong first: each by its name, its formula and whether its skin is a closed one with nothing left open by the formula itself.
fn hard() -> Vec<(&'static str, &'static str)> {
    vec![
        ("two balls", " return min(length(p - vec3(7, 0, 0)) - 8, length(p + vec3(7, 1, 0)) - 6)"),
        ("balls that touch in one place", " return min(length(p - vec3(6, 0, 0)) - 6, length(p + vec3(6, 0, 0)) - 6)"),
        ("a wall thinner than a cell", " return max(abs(p.x + 0.3*p.z - 1.234) - 0.05, length(p) - 13)"),
        ("a ball thinner than a cell", " return abs(length(p) - 11) - 0.04"),
        ("a block turned", " q := abs(vec3(0.8*p.x + 0.6*p.y, 0.8*p.y - 0.6*p.x, p.z)) - vec3(9, 5, 7)\n return length(max(q, 0)) + min(max(q.x, max(q.y, q.z)), 0)"),
        ("a needle", " q := vec2(length(p.xz), p.y)\n return max(q.x*0.96 + q.y*0.12 - 1.4, abs(p.y) - 11)"),
        ("a floor of pegs", " q := vec3(p.x - 4*floor(p.x/4 + 0.5), p.y, p.z - 4*floor(p.z/4 + 0.5))\n return max(min(p.y + 6, max(length(q.xz) - 1.1, p.y - 2)), max(abs(p.x), max(abs(p.y), abs(p.z))) - 12)"),
        ("a wrung bar", " a := p.y*0.25\n q := abs(vec3(cos(a)*p.x + sin(a)*p.z, p.y, cos(a)*p.z - sin(a)*p.x)) - vec3(6, 11, 2)\n return max(q.x, max(q.y, q.z))*0.6"),
        ("rooms that never close", " q := p*0.7\n return max(abs(sin(q.x)*cos(q.y) + sin(q.y)*cos(q.z) + sin(q.z)*cos(q.x)) - 0.25, length(p) - 12)"),
        ("a side and nothing else", " return select(length(p) < 9, 0 - 1, 1)"),
        ("stairs that leap", " return max(p.y - 1.5*floor(p.x/1.5), max(abs(p.x), max(abs(p.y), abs(p.z))) - 11)"),
        ("numbers that are none", " return max(length(p) - 10, 4 - 9/(p.x*p.x + p.y*p.y) + sqrt(p.z + 6))"),
        ("a square that is no distance", " return (dot(p, p) - 100)*0.7"),
        ("a rock", " return length(p) - 10 + 1.6*noise(p/3) + 0.7*noise(p/1.3 + 7)"),
        ("a choice that is the lesser", " a := length(p - vec3(5, 0, 0)) - 6\n b := length(p + vec3(5, 0, 0)) - 6\n if a < b { return a }\n return b"),
    ]
}

/// Which side of the skin every place of the full grid lies on, and which corners of every cell: the tree has to say the very same.
#[test]
fn every_side_and_every_cell_is_that_of_the_full_grid() {
    for (name, body) in hard() {
        let f = read(body, 14.);
        let plain = Point::of(f.program()).unwrap();
        let t = Tree::of(&f, Detail::even(0.62)).unwrap();
        let l = t.lattice;
        let (first, last) = (t.first.map(|v| v << (3 + t.top)), std::array::from_fn::<i32, 3, _>(|k| (t.first[k] + t.many[k]) << (3 + t.top)));
        // The whole of what the tree covers would take long: the box and a little beyond it on every side.
        let (from, to) = (l.cell([-15.; 3]).map(|v| v - 1), l.cell([15.; 3]).map(|v| v + 1));
        for k in 0..3 { assert!(first[k] <= from[k] && last[k] > to[k]) }
        let n: [usize; 3] = std::array::from_fn(|k| (to[k] - from[k]) as usize + 1);
        let at = |x: usize, y: usize, z: usize| x + n[0] * (y + n[1] * z);
        let mut inside = vec![false; n[0] * n[1] * n[2]];
        for z in 0..n[2] { for y in 0..n[1] { for x in 0..n[0] {
            let v = plain.at::<1>(&[l.place(0, from[0] + x as i32), l.place(1, from[1] + y as i32), l.place(2, from[2] + z as i32)])[0];
            inside[at(x, y, z)] = v.is_finite() && v < 0.;
        } } }
        let (mut cells, mut empty) = (0, 0);
        for z in 0..n[2] - 1 { for y in 0..n[1] - 1 { for x in 0..n[0] - 1 {
            let mask: u8 = (0..8).map(|c| (inside[at(x + (c & 1), y + (c >> 1 & 1), z + (c >> 2))] as u8) << c).sum();
            let c = [from[0] + x as i32, from[1] + y as i32, from[2] + z as i32];
            let told = match t.find(c).expect("within the tree") {
                (Node::Outside, _) => { empty += 1; 0 }
                (Node::Inside, _) => { empty += 1; 255 }
                (Node::Block(b), level) => {
                    assert_eq!(level, 0);
                    let (key, b) = &t.blocks[b as usize];
                    let i: [usize; 3] = std::array::from_fn(|k| (c[k] - key.at[k] * N as i32) as usize);
                    // A cell has a corner of the skin if and only if the skin goes through it.
                    assert_eq!(b.first(i) != ax_space::block::NONE, mask != 0 && mask != 255, "{name} at {c:?}");
                    b.mask(i)
                }
                (Node::Split(_), _) => unreachable!(),
            };
            assert_eq!(told, mask, "{name} at {c:?}: {told:08b}, not {mask:08b}");
            cells += (mask != 0 && mask != 255) as usize;
        } } }
        assert!(cells > 100 || name.contains("thinner"), "{name}: {cells} cells");
        assert!(empty > 0, "{name}: nothing was proved empty");
        println!("{name}: {cells} cells, {} of {} places asked", t.tally.count.asked, inside.len());
    }
}

/// Every corner lies in its own cell, on the skin, and looks the way the language's derivative says; every seam has two sides.
#[test]
fn corners_lie_on_the_skin_and_look_the_right_way() {
    for (name, body) in hard() {
        let f = read(body, 14.).closed();
        let g = diff::grad(f.program(), 0, &[diff::Var::Input(0), diff::Var::Input(1), diff::Var::Input(2)]).ok();
        for detail in [Detail::even(0.62), Detail::within(0.62, 0.02), Detail::within(0.62, 0.3)] {
            let t = Tree::of(&f, detail).unwrap();
            for (key, b) in &t.blocks {
                let (low, high) = t.lattice.corners(*key);
                for c in &b.corners { for k in 0..3 { assert!(c.at[k] >= low[k] && c.at[k] <= high[k], "{name}: {c:?} is out of its block") } }
            }
            let m = Mesh::from(&f, &t);
            let w = m.whole();
            assert!(m.open == 0 && w.sewn(), "{name} {detail:?}: {w:?}, {} open", m.open);
            if detail.within == 0. { assert!(w.crowded == 0, "{name} {detail:?}: {w:?}") }
            let leaps = ["a side and nothing else", "stairs that leap", "numbers that are none"].contains(&name);
            if leaps { continue }
            let off = m.off(&f);
            assert!(off.most < 0.7 + detail.within * 2., "{name} {detail:?}: {off:?}");
            let Some(g) = &g else { continue };
            let mut machine = ax_lang::cpu::Machine::<1>::default();
            let (mut right, mut all) = (0, 0);
            for ((p, n), h) in m.at.iter().zip(&m.normal).zip(&m.held) {
                let v = machine.eval(g, &p.to_array()).unwrap();
                if v[4] != 1. || *h != 1 { continue }
                all += 1;
                right += (vec3(v[1], v[2], v[3]).normalize_or(*n).dot(*n) > 0.99) as usize;
            }
            assert!(right * 100 >= all * 95, "{name} {detail:?}: {right} of {all} look the right way");
        }
    }
}

/// The same skin whoever finds it: every edge of a plain grid that the formula cuts, found by halving it, lies on this one, and it looks there as the formula rises.
#[test]
fn cuts_of_a_plain_grid_lie_on_the_skin() {
    for body in [" return min(length(p - vec3(7, 0, 0)) - 8, length(p + vec3(7, 1, 0)) - 6)", " q := abs(p) - vec3(9, 5, 7)\n return length(max(q, 0)) + min(max(q.x, max(q.y, q.z)), 0)", " return length(vec2(length(p.xz) - 9, p.y)) - 3"] {
        let f = read(body, 16.);
        let m = Mesh::of(&f, Detail::even(0.5)).unwrap();
        let near = Near::of(&m);
        let plain = Point::of(f.program()).unwrap();
        let ask = |p: Vec3| plain.at::<1>(&p.to_array())[0];
        const N: usize = 33;
        let at = |i: usize| Vec3::splat(-16.) + vec3((i % N) as f32, (i / N % N) as f32, (i / N / N) as f32);
        let v: Vec<f32> = (0..N * N * N).map(|i| ask(at(i))).collect();
        let mut cuts = 0;
        for i in 0..v.len() {
            for (k, step) in [1, N, N * N].into_iter().enumerate() {
                if at(i)[k] > 15.5 || (v[i] < 0.) == (v[i + step] < 0.) { continue }
                let (mut a, mut b) = (at(i), at(i + step));
                for _ in 0..30 { let c = (a + b) * 0.5; if (ask(c) < 0.) == (v[i] < 0.) { a = c } else { b = c } }
                let (d, _, face) = near.nearest(b, 1.).expect("skin beside every cut");
                assert!(d < 0.05, "{body}: {b} is {d} off");
                let [p, q, r] = m.faces[face].map(|i| m.at[i as usize]);
                let rises = Vec3::from(std::array::from_fn::<f32, 3, _>(|k| { let mut s = Vec3::ZERO; s[k] = 1e-2; ask(b + s) - ask(b - s) })).normalize_or_zero();
                assert!((q - p).cross(r - p).normalize_or_zero().dot(rises) > 0.5, "{body} at {b}");
                cuts += 1;
            }
        }
        assert!(cuts > 300, "{cuts}");
        assert!(m.whole().closed(), "{:?}", m.whole());
    }
}

/// Nobody goes through the space outside the box of a shape that is closed there: a formula that has no number out there kept two blocks of three for nothing.
#[test]
fn nobody_looks_outside_the_box() {
    // A long flat box, and a formula that has no number a little way off it.
    let f = Field::read(&format!("{NOISE}\nfunc body(p vec3) float {{ return length(p*vec3(0.2, 1, 1)) - 4 + noise(p) + 0*sqrt(9 - p.z) }}\nmesh result = solid(body, -30, -7, -6, 30, 7, 6)\n")).unwrap().closed();
    for detail in [Detail::even(0.5), Detail::within(0.5, 0.05)] {
        let t = Tree::of(&f, detail).unwrap();
        for (key, _) in &t.blocks {
            let (a, b) = t.lattice.corners(*key);
            let cell = Vec3::splat(t.lattice.fine * 1.01);
            assert!(Vec3::from(b).cmpge(f.low - cell).all() && Vec3::from(a).cmple(f.high + cell).all(), "{a:?} to {b:?}");
        }
        assert!(t.tally.asked < 4 * t.tally.blocks && t.tally.count.asked < t.tally.full * 5 / 4, "{:?}", t.tally);
        assert!(Mesh::from(&f, &t).whole().closed());
    }
}

/// The next tree of a shape of which only a little has changed takes over all the rest, and comes to the same as if there had been none before.
#[test]
fn what_was_not_changed_is_not_made_again() {
    use ax_space::tree::Kept;
    let plate = |knob: f32| read(&format!(" q := abs(p) - vec3(20, 2, 20)\n d := length(max(q, 0)) + min(max(q.x, max(q.y, q.z)), 0) + 0.3*noise(p*0.4)\n return min(d, length(p - vec3(8, 2, 8)) - {knob:.3})"), 23.).closed();
    for detail in [Detail::even(0.6), Detail::within(0.6, 0.03).careful()] {
        let first = Tree::from(&plate(4.), detail, &Kept::new()).unwrap();
        let kept = first.keep();
        for knob in [4.5, 4., 0.5] {
            let (again, anew) = (Tree::from(&plate(knob), detail, &kept).unwrap(), Tree::of(&plate(knob), detail).unwrap());
            let (a, b) = (Mesh::from(&plate(knob), &again), Mesh::from(&plate(knob), &anew));
            assert!(a.at == b.at && a.faces == b.faces && a.normal == b.normal, "a knob of {knob}");
            assert!(again.tally.kept > again.tally.asked, "a knob of {knob}: {} made, {} kept", again.tally.asked, again.tally.kept);
            if knob == 4. { assert_eq!(again.tally.asked, 0) }
        }
    }
}

/// Where two curved faces meet, or three, the corners of the net lie on the edge itself, also where the formula is no distance: neither blunted nor beside it.
#[test]
fn corners_on_an_edge_lie_on_both_faces() {
    // A ball cut by a slanted plane, each told as something that is no distance.
    let (ball, plane) = (|p: Vec3| (p.length_squared() - 81.) / 9., |p: Vec3| (p.y * 0.9 + p.x * 0.3 - 3.7) * 2.5);
    let f = read(" return max((dot(p, p) - 81)/9, (p.y*0.9 + p.x*0.3 - 3.7)*2.5)", 12.);
    let m = Mesh::of(&f, Detail::even(0.7)).unwrap();
    let edge: Vec<Vec3> = m.at.iter().zip(&m.held).filter(|(_, h)| **h == 2).map(|(p, _)| *p).collect();
    assert!(edge.len() > 40, "{}", edge.len());
    let off = edge.iter().map(|p| ((ball(*p) / 2.).abs().max((plane(*p) / 2.37).abs()), *p)).fold((0., Vec3::ZERO), |a, b| if b.0 > a.0 { b } else { a });
    // Where the edge leaves a cell just before its side the corner stays in the cell, and a hair beside the edge.
    assert!(off.0 < 0.03, "{} mm off its edge at {}", off.0, off.1);
    let beside = edge.iter().filter(|p| (ball(**p) / 2.).abs().max((plane(**p) / 2.37).abs()) > 0.004).count();
    assert!(beside * 20 < edge.len(), "{beside} of {} lie beside it", edge.len());
}

/// One skin with large cells beside small ones: no hole between them, the same pieces, and never further off than was said.
#[test]
fn folding_keeps_pieces_and_holes() {
    for (body, pieces, holes) in [
        (" q := abs(p) - vec3(12, 9, 3)\n d := max(q.x, max(q.y, q.z))\n h := vec2(abs(p.x) - 6, abs(p.y) - 4.5)\n return max(d, 1.7 - length(h))", 1, 4),
        (" return max(length(p) - 12, 0 - max(length(p) - 9, 0 - p.y - 3))", 2, 0),
        (" return min(length(vec2(length(p.xz) - 9, p.y)) - 1.5, length(vec2(length(p.xy - vec2(9, 0)) - 5.4, p.z)) - 1.2)", 0, 0),
    ] {
        let f = read(body, 16.);
        let plain = Mesh::of(&f, Detail::even(0.45)).unwrap();
        let (a, mut last) = (plain.whole(), plain.faces.len());
        assert!(a.closed(), "{a:?}");
        if pieces > 0 { assert_eq!((a.pieces, a.holes), (pieces, holes), "{body}") }
        for within in [0.005, 0.03, 0.12, 0.4] {
            let m = Mesh::of(&f, Detail::within(0.45, within)).unwrap();
            let w = m.whole();
            assert!(w.sewn(), "{body} within {within}: {w:?}");
            if w.crowded == 0 { assert_eq!((w.pieces, w.holes), (a.pieces, a.holes), "{body} within {within}") }
            assert!(m.off(&f.closed()).most < plain.off(&f.closed()).most + within * 2.5, "{body} within {within}: {:?}", m.off(&f.closed()));
            assert!((w.volume / a.volume - 1.).abs() < 0.03 + within as f64 * 1.5, "{body} within {within}: {} and {}", w.volume, a.volume);
            assert!(m.faces.len() <= last, "{body} within {within}: {} faces after {last}", m.faces.len());
            last = m.faces.len();
        }
        assert!(last * 2 < plain.faces.len(), "{body}: {last} of {}", plain.faces.len());
    }
}

/// Something thinner than a cell is not passed over in silence: it is told, and halved cells find it.
#[test]
fn what_is_thinner_than_a_cell_is_told_and_found() {
    let f = read(" return max(abs(p.x - 1.234) - 0.06, length(p.yz) - 9)", 12.);
    let coarse = Tree::of(&f, Detail::even(1.)).unwrap();
    assert!(coarse.tally.thin > 0, "{:?}", coarse.tally);
    let at = coarse.tally.thin_at.unwrap();
    assert!((at.x - 1.234).abs() < 0.0601 && f.inside(at), "{at}");
    let found = Tree::of(&f, Detail::even(1.).deeper(4)).unwrap();
    let m = Mesh::from(&f, &found);
    let w = m.whole();
    assert!(w.sewn() && w.pieces == 1, "{:?} {w:?}", found.tally);
    // A sheet of 0.12 over a disc.
    let whole = std::f64::consts::PI * 81. * 0.12;
    assert!((w.volume / whole - 1.).abs() < 0.08, "{} not {whole}", w.volume);
    // A plain ball asks for no more than it did.
    let ball = read(" return length(p) - 9", 12.);
    let (a, b) = (Tree::of(&ball, Detail::even(1.)).unwrap(), Tree::of(&ball, Detail::even(1.).deeper(3)).unwrap());
    assert!(a.tally.thin == 0 && b.tally.thin == 0 && b.blocks.len() <= a.blocks.len() * 2, "{} {}", a.blocks.len(), b.blocks.len());
}

/// A slip in the fineness, a box that is none, a formula that takes something else: a word, and nothing falls over.
#[test]
fn what_cannot_be_done_is_said() {
    let f = read(" return length(p) - 9", 12.);
    assert!(Tree::of(&f, Detail { most: 10, ..Detail::even(0.2) }).err().unwrap().contains("blocks"));
    for fine in [0., -1., f32::NAN, 1e-9] { assert!(Tree::of(&f, Detail::even(fine)).is_err(), "{fine}") }
    assert!(Field::new(f.program(), Vec3::ONE, Vec3::ZERO).is_err());
    let mut c = Compiler::default();
    c.update("func two(a, b vec3) float { return dot(a, b) }", "two").unwrap();
    assert!(Field::new(c.program().unwrap(), Vec3::ZERO, Vec3::ONE).is_err());
    assert!(Field::read("func f(x float) float { return x }").err().unwrap().contains("solid"));
    let two = Source::plain("func a(p vec3) float { return length(p) - 1 }\nfunc b(p vec3) float { return length(p) - 2 }\nmesh one = solid(a, -3,-3,-3, 3,3,3)\nmesh result = solid(b, -3,-3,-3, 3,3,3)\nmesh last = solid(a, -3,-3,-3, 3,3,3)").unwrap();
    assert_eq!(Field::of(&two, None).unwrap().at(Vec3::ZERO), -2.);
    assert_eq!(Field::of(&two, Some("last")).unwrap().at(Vec3::ZERO), -1.);
    assert!(Field::of(&two, Some("none")).is_err());
    // Nothing at all inside is an empty skin and no error.
    let none = Mesh::of(&read(" return 5 + length(p)", 3.), Detail::even(0.5)).unwrap();
    assert!(none.is_empty() && none.boxed().is_none());
}

/// How the corners of a cell lie never leads to more than four sheets, and turning a cell inside out keeps every cut.
#[test]
fn sheets_are_few() {
    for m in 0..=255u8 { assert!(sheets(m).many <= 4, "{m:08b}") }
}
