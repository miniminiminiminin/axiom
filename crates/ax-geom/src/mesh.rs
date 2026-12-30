//! Evaluate `.ax` `solid`, `sheet`, `warp`, `join`, `spread`, `mesh`, and `places` steps into welded meshes (metres, Y-up) and placement spots.
use ax_lang::{
    pipeline::{self, Step},
    run::{Module, Part},
    source::{Chart, Source, SPOT},
    tape::Point,
};
use ax_space::{Detail, Field, Mesh, Tree};
use glam::Vec3;
use rayon::prelude::*;
use std::{collections::HashMap, fmt::Write, sync::Arc, time::Instant};

pub type Res<T> = Result<T, String>;

/// A triangle mesh ready for export or rendering (positions in metres, Y-up, unit normals).
#[derive(Clone, Debug, Default)]
pub struct TriMesh {
    pub name: String,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// Axis-aligned bounding box in original `.ax` millimetres.
    pub bounds_mm: ([f32; 3], [f32; 3]),
    /// True when every boundary edge is sewn into closed watertight shell(s).
    pub closed: bool,
}

impl TriMesh {
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// One placed instance emitted by `places NAME = at(FUNC) over COUNT`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    /// Position in millimetres (Y-up).
    pub at: [f32; 3],
    /// Euler rotation in radians.
    pub turned: [f32; 3],
    /// Uniform scale factor.
    pub size: f32,
    /// Optional variant index when non-negative.
    pub kind: Option<usize>,
}

/// Options controlling `.ax` geometry evaluation.
#[derive(Clone, Debug)]
pub struct BuildOptions {
    /// Mesh name to evaluate; defaults to `"result"` or the last declared mesh.
    pub mesh: Option<String>,
    /// Cell spacing in millimetres for `solid` extraction. `None` selects an automatic spacing (~100 cells across the longest axis).
    pub fine: Option<f32>,
    /// Maximum surface error tolerance in millimetres for adaptive `solid` extraction. Defaults to `0.1 * fine`.
    pub within: Option<f32>,
    /// Crease split angle in degrees for smooth vs sharp normals. Defaults to 50 degrees.
    pub crease_deg: f32,
    /// Worker thread count for parallel kernel dispatch.
    pub threads: usize,
}

impl Default for BuildOptions {
    fn default() -> Self {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(1).max(1));
        Self {
            mesh: None,
            fine: None,
            within: None,
            crease_deg: 50.0,
            threads,
        }
    }
}

/// List non-internal mesh names declared by a compiled `.ax` source.
pub fn list_meshes(source: &Source) -> Res<Vec<String>> {
    let steps = pipeline::split(&source.text).map_err(|e| source.blame(&e))?.1;
    let own = |n: &str| !n.starts_with('_');
    Ok(steps
        .iter()
        .filter_map(|s| match s {
            Step::Mesh { name, .. } | Step::Join { name, .. } | Step::Solid { name, .. } | Step::Spread { name, .. } if own(name) => Some(name.clone()),
            _ => None,
        })
        .collect())
}

/// List placement buffer names declared by `places NAME = ...`.
pub fn list_places(source: &Source) -> Res<Vec<String>> {
    let steps = pipeline::split(&source.text).map_err(|e| source.blame(&e))?.1;
    Ok(steps
        .iter()
        .filter_map(|s| match s {
            Step::Dispatch { kernel, args, .. } if kernel.starts_with("_at_") => args.first().cloned(),
            _ => None,
        })
        .collect())
}

/// About a hundred samples across the longest solid axis, minimum 1 mm.
pub fn trial_spacing(steps: &[Step]) -> f32 {
    let longest = steps
        .iter()
        .filter_map(|s| match s {
            Step::Solid { low, high, .. } => Some((0..3).map(|k| high[k] - low[k]).fold(0f32, f32::max)),
            _ => None,
        })
        .reduce(f32::max)
        .unwrap_or(600.0);
    (longest / 100.0).round().max(1.0)
}

/// Evaluate one mesh of a `.ax` `Source` (`solid`, `sheet`, `warp`, `join`, `spread`, or `mesh`).
pub fn build_mesh(source: &Source, opts: &BuildOptions) -> Res<TriMesh> {
    let steps = pipeline::split(&source.text).map_err(|e| source.blame(&e))?.1;
    let auto_fine = trial_spacing(&steps);
    let fine = opts.fine.unwrap_or(auto_fine);
    if !fine.is_finite() || fine <= 0.0 {
        return Err(format!("invalid cell spacing `{fine}` mm: expected a positive number"));
    }
    if let Some(off) = opts.within {
        if !off.is_finite() || off <= 0.0 {
            return Err(format!("invalid surface tolerance `{off}` mm: expected a positive number"));
        }
    }

    let solid_fn = |n: &str| {
        steps.iter().find_map(|s| match s {
            Step::Solid { name, function, .. } if name == n => Some(function.as_str()),
            _ => None,
        })
    };
    let target_solid_only = opts
        .mesh
        .as_deref()
        .map_or_else(|| solid_fn("result"), solid_fn)
        .is_some_and(|f| !source.text.contains(&format!("{f}_on(")));

    let skin = |name: &str, f: Arc<Point>, low: [f32; 3], high: [f32; 3]| -> Res<[Vec<f32>; 2]> {
        // Defer solid extraction unless another downstream mesh step explicitly reads this solid.
        if target_solid_only || source.text.split(|c: char| !c.is_alphanumeric() && c != '_').filter(|w| *w == name).count() < 2 {
            return Ok([vec![], vec![]]);
        }
        let (low, high) = (Vec3::from(low), Vec3::from(high));
        let step = fine.max((high - low).max_element() / 320.0);
        let field = Field::new(f.program(), low, high)?;
        let mesh = Mesh::of(&field, Detail::within(step, step * 0.1))?;
        if mesh.is_empty() {
            return Err(format!("nothing of solid `{name}` lies inside its box at {step:.2} mm"));
        }
        Ok([
            mesh.at.iter().flat_map(|p| p.to_array()).collect(),
            mesh.faces.iter().flat_map(|t| t.map(|i| i as f32)).collect(),
        ])
    };

    let mut m = Module::of(source, &HashMap::new(), Some(&skin))?;
    m.threads = opts.threads.max(1);
    let name = match opts.mesh.as_deref() {
        Some(p) => m
            .meshes
            .iter()
            .find(|n| n.as_str() == p)
            .cloned()
            .ok_or_else(|| {
                let avail: Vec<&str> = m.meshes.iter().map(String::as_str).filter(|n| !n.starts_with('_')).collect();
                format!("no mesh `{p}` in module; available: {}", if avail.is_empty() { "none".into() } else { avail.join(", ") })
            })?,
        None => m
            .meshes
            .iter()
            .find(|n| n.as_str() == "result")
            .or_else(|| m.meshes.iter().rev().find(|n| !n.starts_with('_')))
            .or_else(|| m.meshes.last())
            .cloned()
            .ok_or_else(|| "module declares no mesh".to_string())?,
    };

    if m.solid(&name).is_some() {
        let field = Field::among(source, &mut m, &name)?;
        let off = opts.within.unwrap_or(fine * 0.1);
        let mesh = Mesh::of(&field, Detail::within(fine, off))?;
        if mesh.is_empty() {
            return Err(format!("solid `{name}` produced no surface inside its box"));
        }
        let closed = mesh.whole().sewn();
        let drawn = mesh.drawn(opts.crease_deg);
        let (low, high) = bounds_of(&drawn.at);
        let positions: Vec<[f32; 3]> = drawn.at.iter().map(|p| (*p * 1e-3).to_array()).collect();
        let normals: Vec<[f32; 3]> = drawn.normal.iter().map(|n| n.normalize_or(Vec3::Y).to_array()).collect();
        let indices: Vec<u32> = drawn.faces.iter().flat_map(|f| *f).collect();
        return Ok(TriMesh {
            name,
            positions,
            normals,
            uvs: vec![],
            indices,
            bounds_mm: (low.to_array(), high.to_array()),
            closed,
        });
    }

    m.run(Part::All)?;
    let [at, faces] = m.shape(&name).ok_or_else(|| format!("mesh `{name}` produced no geometry"))?;
    if let Some(chart) = m.charts.iter().find(|c| c.mesh == name && c.each == 1) {
        return build_single_chart(&name, at, faces, chart, opts.crease_deg);
    }
    build_welded(&name, at, faces, opts.crease_deg)
}

/// Evaluate `places NAME = at(FUNC) over COUNT` into placement spots.
pub fn build_places(source: &Source, name: Option<&str>) -> Res<Vec<Spot>> {
    let bare = |_: &str, _: Arc<Point>, _: [f32; 3], _: [f32; 3]| -> Res<[Vec<f32>; 2]> { Ok([vec![], vec![]]) };
    let mut m = Module::of(source, &HashMap::new(), Some(&bare))?;
    m.threads = std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(1).max(1));
    m.run(Part::All)?;
    let target = match name {
        Some(n) => n.to_string(),
        None => {
            let names = list_places(source)?;
            names.into_iter().next().unwrap_or_else(|| "places".to_string())
        }
    };
    let all = m.get(&target);
    if all.is_empty() || all.len() % SPOT != 0 {
        return Err(format!("module makes no places `{target}`"));
    }
    all.chunks_exact(SPOT)
        .enumerate()
        .filter(|(_, p)| p[6] > 0.0 || !p[6].is_finite())
        .map(|(i, p)| {
            if p.iter().any(|v| !v.is_finite()) {
                return Err(format!("places `{target}` row {i} contains a non-finite number"));
            }
            Ok(Spot {
                at: [p[0], p[1], p[2]],
                turned: [p[3], p[4], p[5]],
                size: p[6],
                kind: (p[7] >= 0.0).then_some(p[7].round() as usize),
            })
        })
        .collect()
}

/// Run exact interval/region proof diagnostics for a `solid` mesh and return a human-readable report.
pub fn prove_solid(source: &Source, mesh: Option<&str>, fine: Option<f32>) -> Res<String> {
    let steps = pipeline::split(&source.text).map_err(|e| source.blame(&e))?.1;
    let fine = fine.unwrap_or_else(|| trial_spacing(&steps));
    let plain = Field::of(source, mesh)?;
    let none = |_: &str, _: Arc<Point>, _: [f32; 3], _: [f32; 3]| -> Res<[Vec<f32>; 2]> { Ok([vec![], vec![]]) };
    let f = match Module::of(source, &HashMap::new(), Some(&none)) {
        Ok(mut m) => Field::among(source, &mut m, &plain.name)?,
        Err(_) => plain,
    };
    let mut out = String::new();
    writeln!(out, "  {}: box {:?} to {:?} mm, {} instructions", f.name, f.low.to_array(), f.high.to_array(), f.ops()).unwrap();
    let field = f.closed();
    for (label, d) in [
        ("uniform grid", Detail::even(fine).careful()),
        ("adaptive curvature", Detail::within(fine, fine * 0.1).careful()),
    ] {
        let since = Instant::now();
        let t = Tree::of(&field, d)?;
        let found = since.elapsed().as_secs_f32() * 1e3;
        let m = Mesh::from(&field, &t);
        let (took, w, off, n) = (since.elapsed().as_secs_f32() * 1e3, m.whole(), m.off(&field), t.tally);
        writeln!(
            out,
            "  {label}: {} vertices, {} triangles, {} ({} pieces, {} holes), mean error {:.3} mm, max {:.3} mm at {:.1}",
            m.at.len(),
            m.faces.len(),
            if w.sewn() { "closed" } else { "OPEN" },
            w.pieces,
            w.holes,
            off.mean,
            off.most,
            off.at
        )
        .unwrap();
        writeln!(
            out,
            "    {took:.1} ms ({found:.1} ms corners): {} boxes ({} proved empty), {} blocks ({} with surface, {} refined)",
            n.boxes, n.empty, n.asked, n.blocks, n.again
        )
        .unwrap();
        if let Some(p) = n.thin_at {
            writeln!(out, "    thin feature below cell size in {} blocks, first near {p:.1}", n.thin).unwrap();
        }
        if let Some(p) = n.nowhere_at {
            writeln!(out, "    non-finite value near {p:.1} ({} edges affected)", n.nowhere).unwrap();
        }
        if let Some((a, b)) = m.boxed() {
            if (b - a).element_product() < 0.6 * (f.high - f.low).element_product() {
                writeln!(out, "    occupied box {a:.1} to {b:.1} mm: a tighter `solid` box would be faster").unwrap();
            }
        }
    }
    for (k, c) in f.cut().into_iter().enumerate() {
        for (s, cut) in c.into_iter().enumerate() {
            if cut {
                writeln!(out, "  surface extends {} {} = {}, clipped by box", ["below", "beyond"][s], ["x", "y", "z"][k], [f.low, f.high][s][k]).unwrap();
            }
        }
    }
    Ok(out)
}

fn bounds_of(pts: &[Vec3]) -> (Vec3, Vec3) {
    pts.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(*p), hi.max(*p)))
}

fn build_single_chart(name: &str, at: &[f32], faces: &[f32], c: &Chart, crease_deg: f32) -> Res<TriMesh> {
    let mut p: Vec<Vec3> = at.chunks_exact(3).map(Vec3::from_slice).collect();
    if let Some(i) = p.iter().position(|v| !v.is_finite()) {
        return Err(format!(
            "sheet `{name}` has a non-finite point at u={:.3}, v={:.3}",
            (i / (c.nv + 1)) as f32 / c.nu.max(1) as f32,
            (i % (c.nv + 1)) as f32 / c.nv.max(1) as f32
        ));
    }
    let w = c.nv + 1;
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(p.len());
    for i in 0..=c.nu {
        let u = i as f32 / c.nu.max(1) as f32;
        for j in 0..=c.nv {
            let v = j as f32 / c.nv.max(1) as f32;
            uvs.push([u, v]);
        }
    }
    if c.round && p.len() >= (c.nu + 1) * w {
        for j in 0..w {
            p[c.nu * w + j] = p[j];
        }
    }
    let mut tris: Vec<[u32; 3]> = faces
        .chunks_exact(3)
        .map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
        .filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0] && t.iter().all(|&i| (i as usize) < p.len()))
        .collect();
    if tris.is_empty() {
        return Err(format!("sheet `{name}` produced no triangles"));
    }
    if c.round {
        let mid = p.iter().sum::<Vec3>() / p.len() as f32;
        let holds: f32 = tris.iter().map(|t| {
            let [a, b, d] = t.map(|i| p[i as usize] - mid);
            a.dot(b.cross(d))
        }).sum();
        if holds < 0.0 {
            for t in &mut tris {
                t.swap(1, 2);
            }
        }
    }
    let (low, high) = bounds_of(&p);
    let edge_cos = crease_deg.to_radians().cos();
    let way: Vec<Vec3> = tris.par_iter().map(|t| {
        let [a, b, d] = t.map(|i| p[i as usize]);
        (b - a).cross(d - a)
    }).collect();
    let mut from = vec![0u32; p.len() + 1];
    for t in &tris {
        for &i in t {
            from[i as usize + 1] += 1;
        }
    }
    for i in 0..p.len() {
        from[i + 1] += from[i];
    }
    let (mut next, mut round) = (from.clone(), vec![0u32; tris.len() * 3]);
    for (k, t) in tris.iter().enumerate() {
        for &i in t {
            round[next[i as usize] as usize] = k as u32;
            next[i as usize] += 1;
        }
    }
    let mut normals = vec![Vec3::ZERO; p.len()];
    // For smooth charts, average incident face normals within crease angle (wrap seam for `round` charts).
    normals.par_iter_mut().enumerate().for_each(|(i, dst)| {
        let mut sum = Vec3::ZERO;
        let slice = &round[from[i] as usize..from[i + 1] as usize];
        let seed = slice.first().map_or(Vec3::Y, |&f| way[f as usize].normalize_or(Vec3::Y));
        for &f in slice {
            let wv = way[f as usize];
            if wv.normalize_or(seed).dot(seed) > edge_cos {
                sum += wv;
            }
        }
        if c.round && w > 0 {
            let row = i / w;
            let col = i % w;
            let twin = if row == 0 {
                Some(c.nu * w + col)
            } else if row == c.nu {
                Some(col)
            } else {
                None
            };
            if let Some(t) = twin.filter(|&t| t < p.len()) {
                for &f in &round[from[t] as usize..from[t + 1] as usize] {
                    let wv = way[f as usize];
                    if wv.normalize_or(seed).dot(seed) > edge_cos {
                        sum += wv;
                    }
                }
            }
        }
        *dst = sum.normalize_or(seed);
    });
    Ok(TriMesh {
        name: name.to_string(),
        positions: p.iter().map(|v| (*v * 1e-3).to_array()).collect(),
        normals: normals.iter().map(|n| n.to_array()).collect(),
        uvs,
        indices: tris.iter().flat_map(|t| *t).collect(),
        bounds_mm: (low.to_array(), high.to_array()),
        closed: false,
    })
}

fn build_welded(name: &str, at: &[f32], faces: &[f32], crease_deg: f32) -> Res<TriMesh> {
    let p: Vec<Vec3> = at.chunks_exact(3).map(Vec3::from_slice).collect();
    if let Some(i) = p.iter().position(|v| !v.is_finite()) {
        return Err(format!("mesh `{name}` vertex {i} is non-finite"));
    }
    if p.is_empty() || faces.is_empty() {
        return Err(format!("mesh `{name}` has no triangles"));
    }
    let (low, high) = bounds_of(&p);
    let grain = 1.0 / ((high - low).max_element() * 4e-6).max(1e-6);
    let mut there: HashMap<[i32; 3], u32> = HashMap::with_capacity(p.len());
    let mut own: Vec<Vec3> = Vec::with_capacity(p.len());
    let one: Vec<u32> = p
        .iter()
        .map(|pt| {
            let key = ((*pt - low) * grain).round().as_ivec3().to_array();
            *there.entry(key).or_insert_with(|| {
                own.push(*pt);
                own.len() as u32 - 1
            })
        })
        .collect();
    let mut tris: Vec<[u32; 3]> = faces
        .chunks_exact(3)
        .filter_map(|t| {
            let [a, b, c] = [t[0] as usize, t[1] as usize, t[2] as usize];
            if a >= one.len() || b >= one.len() || c >= one.len() {
                return None;
            }
            let tri = [one[a], one[b], one[c]];
            (tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0]).then_some(tri)
        })
        .collect();
    if tris.is_empty() {
        return Err(format!("mesh `{name}` has only degenerate faces"));
    }

    // Connected components: orient every closed shell outward.
    let mut head: Vec<u32> = (0..own.len() as u32).collect();
    fn root(h: &mut [u32], mut k: u32) -> u32 {
        while h[k as usize] != k {
            h[k as usize] = h[h[k as usize] as usize];
            k = h[k as usize];
        }
        k
    }
    for t in &tris {
        let a = root(&mut head, t[0]);
        for &k in &[t[1], t[2]] {
            let b = root(&mut head, k);
            head[b as usize] = a;
        }
    }
    let mut sides: Vec<u64> = tris
        .par_iter()
        .flat_map_iter(|t| {
            [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])].map(|(a, b)| (a.min(b) as u64) << 33 | (a.max(b) as u64) << 1 | (a < b) as u64)
        })
        .collect();
    sides.par_sort_unstable();
    let mut piece: HashMap<u32, (f32, i32)> = HashMap::new();
    let mut open = false;
    for e in sides.chunk_by(|a, b| a >> 1 == b >> 1) {
        if e.iter().map(|e| (e & 1) as i32 * 2 - 1).sum::<i32>() != 0 {
            piece.entry(root(&mut head, (e[0] >> 33) as u32)).or_default().1 += 1;
            open = true;
        }
    }
    for t in &tris {
        let [a, b, c] = t.map(|i| own[i as usize] - low);
        piece.entry(root(&mut head, t[0])).or_default().0 += a.dot(b.cross(c));
    }
    for t in &mut tris {
        if piece.get(&root(&mut head, t[0])).is_some_and(|(v, o)| *o == 0 && *v < 0.0) {
            t.swap(1, 2);
        }
    }

    let edge_cos = crease_deg.to_radians().cos();
    let way: Vec<Vec3> = tris
        .par_iter()
        .map(|t| {
            let [a, b, c] = t.map(|i| own[i as usize]);
            (b - a).cross(c - a)
        })
        .collect();
    let mut from = vec![0u32; own.len() + 1];
    for t in &tris {
        for &i in t {
            from[i as usize + 1] += 1;
        }
    }
    for i in 0..own.len() {
        from[i + 1] += from[i];
    }
    let (mut next, mut round) = (from.clone(), vec![0u32; tris.len() * 3]);
    for (k, t) in tris.iter().enumerate() {
        for &i in t {
            round[next[i as usize] as usize] = k as u32;
            next[i as usize] += 1;
        }
    }
    let corner_normals: Vec<[f32; 3]> = tris
        .par_iter()
        .enumerate()
        .flat_map_iter(|(k, t)| {
            let mine = way[k].normalize_or(Vec3::Y);
            let (round, from, way) = (&round, &from, &way);
            t.iter().map(move |&i| {
                round[from[i as usize] as usize..from[i as usize + 1] as usize]
                    .iter()
                    .map(|&f| way[f as usize])
                    .filter(|w| w.normalize_or(mine).dot(mine) > edge_cos)
                    .sum::<Vec3>()
                    .normalize_or(mine)
                    .to_array()
            })
        })
        .collect();
    // Deduplicate `(spatial_vertex, quantized_normal)` pairs so smooth vertices stay shared
    // while sharp crease discontinuities (`> crease_deg`) receive split normals.
    let mut positions = Vec::with_capacity(own.len());
    let mut normals = Vec::with_capacity(own.len());
    let mut indices = Vec::with_capacity(tris.len() * 3);
    let mut split: HashMap<(u32, [i16; 3]), u32> = HashMap::with_capacity(own.len());
    for (k, t) in tris.iter().enumerate() {
        for (c, &vi) in t.iter().enumerate() {
            let n = corner_normals[k * 3 + c];
            let qn = [
                (n[0] * 1024.0).round().clamp(-1024.0, 1024.0) as i16,
                (n[1] * 1024.0).round().clamp(-1024.0, 1024.0) as i16,
                (n[2] * 1024.0).round().clamp(-1024.0, 1024.0) as i16,
            ];
            let idx = *split.entry((vi, qn)).or_insert_with(|| {
                let id = positions.len() as u32;
                positions.push((own[vi as usize] * 1e-3).to_array());
                normals.push(n);
                id
            });
            indices.push(idx);
        }
    }
    Ok(TriMesh {
        name: name.to_string(),
        positions,
        normals,
        uvs: vec![],
        indices,
        bounds_mm: (low.to_array(), high.to_array()),
        closed: !open,
    })
}
