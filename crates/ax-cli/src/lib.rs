//! Portable standalone `ax` CLI: `check`, `run`, `mesh`, `compile`, `pack`, and `info`.
pub mod compile;
pub mod pack;
pub mod resolve;

use ax_geom::{build_mesh, build_places, list_meshes, list_places, prove_solid, write_glb, write_obj, BuildOptions};
use ax_lang::{
    cpu::Machine,
    flow,
    pipeline::{self, Step},
    run::{Module, Part},
    source::Source,
};
use compile::{CompileOptions, Target};
use resolve::Resolver;
use std::{
    collections::HashMap,
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

const USAGE: &str = "\
ax - standalone AX formula language & geometry CLI

USAGE:
    ax check   <file.ax|dir>... [--json] [-I DIR]
    ax run     <file.ax> [--func NAME] [--args X,Y,...] [--ticks N] [--buffer NAME] [--json] [DIAL=V ...] [-I DIR]
    ax mesh    <file.ax> [--mesh NAME] [--fine MM|auto] [--within MM] [--crease DEG] [--prove] [--out FILE.glb|FILE.obj] [DIAL=V ...] [-I DIR]
    ax compile <file.ax> --target <cuda|wgsl|hlsl|glsl|rust> [--func NAME] [--live] [--runtime CRATE] [--out FILE] [DIAL=V ...] [-I DIR]
    ax pack    <file.ax> [--out FILE.ax|-] [--lowered] [--json] [DIAL=V ...] [-I DIR]
    ax info    <file.ax> [-I DIR]

GLOBAL OPTIONS:
    -I, --lib DIR   Add a module search directory (repeatable; also checks <input_dir>, cwd, AX_STDLIB, <exe_dir>/stdlib)
    -h, --help      Show this help message
    -V, --version   Show version";

/// Run the standalone CLI with arguments (excluding `argv[0]`).
pub fn run(args: &[String]) -> Result<(), String> {
    let Some(cmd) = args.first().map(String::as_str) else {
        println!("{USAGE}");
        return Ok(());
    };
    match cmd {
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        "-V" | "--version" | "version" => {
            println!("ax {VERSION}");
            Ok(())
        }
        "check" => cmd_check(&args[1..]),
        "run" => cmd_run(&args[1..]),
        "mesh" => cmd_mesh(&args[1..]),
        "compile" => cmd_compile(&args[1..]),
        "pack" => cmd_pack(&args[1..]),
        "info" => cmd_info(&args[1..]),
        other => Err(format!("unknown command `{other}`\n\n{USAGE}")),
    }
}

fn parse_dial(token: &str) -> Result<Option<(String, Vec<f32>)>, String> {
    let Some((k, v)) = token.split_once('=') else {
        return Ok(None);
    };
    if k.is_empty() || k.starts_with('-') {
        return Ok(None);
    }
    let vals: Vec<f32> = v
        .split(',')
        .map(|part| part.trim().parse::<f32>().map_err(|_| format!("invalid dial `{token}`: `{part}` is not a number")))
        .collect::<Result<_, _>>()?;
    Ok(Some((k.to_string(), vals)))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => write!(out, "\\u{:04x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out
}

fn collect_ax_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    if path.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(path)
            .map_err(|e| format!("cannot read directory `{}`: {e}", path.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        entries.sort();
        for entry in entries {
            if entry.is_dir() {
                collect_ax_files(&entry, out)?;
            } else if entry.extension().is_some_and(|e| e == "ax") {
                out.push(entry);
            }
        }
        return Ok(());
    }
    Err(format!("path not found: `{}`", path.display()))
}

fn load_source(
    target: &str,
    libs: &[PathBuf],
    dials: &[(String, Vec<f32>)],
) -> Result<(String, PathBuf, Source, Resolver), String> {
    let initial_parent = Path::new(target).parent().filter(|p| !p.as_os_str().is_empty());
    let base_resolver = Resolver::new(libs, initial_parent);
    let (name, text, resolved_path) = base_resolver.load_entry(target)?;
    let resolver = Resolver::new(libs, resolved_path.parent());
    let shelf = |m: &str| resolver.read_module(m);
    let source = Source::compose(&name, &text, &shelf, dials)?;
    Ok((name, resolved_path, source, resolver))
}

fn cmd_check(args: &[String]) -> Result<(), String> {
    let mut libs: Vec<PathBuf> = Vec::new();
    let mut targets: Vec<String> = Vec::new();
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-I" | "--lib" => {
                i += 1;
                let dir = args.get(i).ok_or("`-I` requires a directory path")?;
                libs.push(PathBuf::from(dir));
            }
            "--json" => json = true,
            "-h" | "--help" => {
                println!("USAGE: ax check <file.ax|dir>... [--json] [-I DIR]");
                return Ok(());
            }
            other if other.starts_with('-') => return Err(format!("unknown option `{other}` for `ax check`")),
            target => targets.push(target.to_string()),
        }
        i += 1;
    }
    if targets.is_empty() {
        return Err("`ax check` requires at least one `.ax` file or directory".into());
    }

    let since = Instant::now();
    let mut files: Vec<PathBuf> = Vec::new();
    for t in &targets {
        let p = Path::new(t);
        if p.exists() {
            collect_ax_files(p, &mut files)?;
        } else {
            let r = Resolver::new(&libs, None);
            let (_, _, resolved) = r.load_entry(t)?;
            files.push(resolved);
        }
    }
    if files.is_empty() {
        return Err("no `.ax` files found to check".into());
    }

    let mut faults: Vec<String> = Vec::new();
    for file in &files {
        let name = file.file_stem().and_then(|s| s.to_str()).unwrap_or("module");
        let resolver = Resolver::new(&libs, file.parent());
        let shelf = |m: &str| resolver.read_module(m);
        match fs::read_to_string(file) {
            Err(e) => faults.push(format!("{}: {e}", file.display())),
            Ok(text) => match Source::compose(name, &text, &shelf, &[]) {
                Err(e) => faults.extend(e.lines().map(String::from)),
                Ok(src) => faults.extend(src.faults()),
            },
        }
    }

    let ms = since.elapsed().as_secs_f32() * 1e3;
    if json {
        let ok = faults.is_empty();
        let items: Vec<String> = faults.iter().map(|f| format!("\"{}\"", json_escape(f))).collect();
        println!(
            r#"{{"ok":{ok},"files":{},"ms":{ms:.1},"faults":[{}]}}"#,
            files.len(),
            items.join(",")
        );
        return if ok { Ok(()) } else { Err("check failed".into()) };
    }
    if !faults.is_empty() {
        return Err(faults.join("\n"));
    }
    let noun = if files.len() == 1 { "file" } else { "files" };
    println!("ok: checked {} {noun} in {ms:.1} ms", files.len());
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    let mut libs: Vec<PathBuf> = Vec::new();
    let mut dials: Vec<(String, Vec<f32>)> = Vec::new();
    let mut target: Option<String> = None;
    let mut func: Option<String> = None;
    let mut fn_args: Vec<f32> = Vec::new();
    let mut ticks: usize = 1;
    let mut buffer: Option<String> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-I" | "--lib" => {
                i += 1;
                libs.push(PathBuf::from(args.get(i).ok_or("`-I` requires a directory path")?));
            }
            "--func" | "-f" => {
                i += 1;
                func = Some(args.get(i).ok_or("`--func` requires a function name")?.clone());
            }
            "--args" | "-a" => {
                i += 1;
                let raw = args.get(i).ok_or("`--args` requires comma-separated numbers")?;
                for part in raw.split(',').filter(|s| !s.trim().is_empty()) {
                    let v: f32 = part.trim().parse().map_err(|_| format!("invalid argument `{part}`"))?;
                    fn_args.push(v);
                }
            }
            "--ticks" | "-n" => {
                i += 1;
                ticks = args
                    .get(i)
                    .ok_or("`--ticks` requires a positive integer")?
                    .parse()
                    .map_err(|_| "`--ticks` must be a non-negative integer")?;
            }
            "--buffer" | "-b" => {
                i += 1;
                buffer = Some(args.get(i).ok_or("`--buffer` requires a buffer name")?.clone());
            }
            "--json" => json = true,
            "-h" | "--help" => {
                println!("USAGE: ax run <file.ax> [--func NAME] [--args X,Y,...] [--ticks N] [--buffer NAME] [--json] [DIAL=V ...] [-I DIR]");
                return Ok(());
            }
            other => {
                if let Some(d) = parse_dial(other)? {
                    dials.push(d);
                } else if other.starts_with('-') {
                    return Err(format!("unknown option `{other}` for `ax run`"));
                } else if target.is_none() {
                    target = Some(other.to_string());
                } else {
                    return Err(format!("unexpected argument `{other}`"));
                }
            }
        }
        i += 1;
    }
    let target = target.ok_or("`ax run` requires a `.ax` file")?;
    let since = Instant::now();
    let (name, _, source, _) = load_source(&target, &libs, &dials)?;

    if let Some(func_name) = func {
        let fm = flow::Module::of(&source)?;
        let prog = fm.program(&func_name)?;
        let expected: usize = prog.inputs.iter().map(|(_, w)| *w).sum();
        if fn_args.is_empty() && expected > 0 {
            fn_args = vec![0.0; expected];
        } else if fn_args.len() != expected {
            return Err(format!("`{func_name}` takes {expected} float argument(s), got {}", fn_args.len()));
        }
        let mut machine = Machine::<1>::default();
        let out = machine.eval(&prog, &fn_args)?.to_vec();
        let ms = since.elapsed().as_secs_f32() * 1e3;
        if json {
            let vals: Vec<String> = out.iter().map(|v| format!("{v}")).collect();
            println!(r#"{{"module":"{}","func":"{}","result":[{}],"ms":{ms:.2}}}"#, json_escape(&name), json_escape(&func_name), vals.join(","));
        } else {
            let vals: Vec<String> = out.iter().map(|v| format!("{v}")).collect();
            println!("{func_name}({}) = [{}]  ({ms:.2} ms)", fn_args.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(", "), vals.join(", "));
        }
        return Ok(());
    }

    let steps = pipeline::split(&source.text).map_err(|e| source.blame(&e))?.1;
    if steps.is_empty() {
        let fm = flow::Module::of(&source)?;
        let mut fns: Vec<String> = fm
            .functions
            .iter()
            .filter(|(n, _)| !n.starts_with('_'))
            .map(|(n, f)| {
                let params: Vec<String> = f.params.iter().map(|(p, t)| format!("{p} {}", fm.types.told(t))).collect();
                format!("  {n}({}) -> {}", params.join(", "), fm.types.told(&f.result))
            })
            .collect();
        fns.sort();
        println!("{name}: library module ({} functions); pass `--func NAME --args ...` to evaluate:", fns.len());
        for line in fns.iter().take(24) {
            println!("{line}");
        }
        if fns.len() > 24 {
            println!("  ... and {} more", fns.len() - 24);
        }
        return Ok(());
    }

    let has_states = steps.iter().any(|s| matches!(s, Step::State { .. }));
    let bare = |_: &str, _: std::sync::Arc<ax_lang::tape::Point>, _: [f32; 3], _: [f32; 3]| -> Result<[Vec<f32>; 2], String> {
        Ok([vec![], vec![]])
    };
    let mut m = Module::of(&source, &HashMap::new(), Some(&bare))?;
    m.threads = std::thread::available_parallelism().map_or(4, |n| n.get().saturating_sub(1).max(1));
    if has_states {
        for _ in 0..ticks {
            m.tick()?;
        }
        m.settle();
        m.show()?;
    } else {
        m.run(Part::All)?;
    }
    let ms = since.elapsed().as_secs_f32() * 1e3;

    if let Some(buf_name) = buffer {
        let data = m.now(&buf_name);
        if data.is_empty() {
            return Err(format!("{name}: buffer `{buf_name}` not found or empty"));
        }
        if json {
            let vals: Vec<String> = data.iter().map(|v| format!("{v}")).collect();
            println!(r#"{{"module":"{}","buffer":"{}","ticks":{ticks},"values":[{}],"ms":{ms:.2}}}"#, json_escape(&name), json_escape(&buf_name), vals.join(","));
        } else {
            println!("{buf_name} ({} floats, {ticks} tick(s), {ms:.2} ms):", data.len());
            let show = data.len().min(64);
            let vals: Vec<String> = data[..show].iter().map(|v| format!("{v:.6}")).collect();
            println!("  [{}]{}", vals.join(", "), if data.len() > show { format!(" ... ({} more)", data.len() - show) } else { String::new() });
        }
        return Ok(());
    }

    // Print summary of buffers, states, gathers, places, and meshes.
    let mut shown_names: Vec<String> = Vec::new();
    for s in &steps {
        let maybe = match s {
            Step::State { name, .. } | Step::Buffer { name, .. } | Step::Gather { name, .. } => Some(name.clone()),
            _ => None,
        };
        if let Some(n) = maybe {
            if !n.starts_with('_') && !shown_names.contains(&n) {
                shown_names.push(n);
            }
        }
    }
    let places = list_places(&source)?;
    let meshes = list_meshes(&source)?;
    println!("{name}: ran {} tick(s) in {ms:.2} ms", if has_states { ticks } else { 1 });
    for b in &shown_names {
        let vals = m.now(b);
        if vals.is_empty() {
            continue;
        }
        let preview = vals.len().min(12);
        let text: Vec<String> = vals[..preview].iter().map(|v| format!("{v:.5}")).collect();
        println!(
            "  buffer {b} ({} floats): [{}]{}",
            vals.len(),
            text.join(", "),
            if vals.len() > preview { " ..." } else { "" }
        );
    }
    for p in &places {
        if let Ok(spots) = build_places(&source, Some(p)) {
            println!("  places {p}: {} spots", spots.len());
        }
    }
    if !meshes.is_empty() {
        println!("  meshes: {} (use `ax mesh {target} --out model.glb` to export)", meshes.join(", "));
    }
    Ok(())
}

fn cmd_mesh(args: &[String]) -> Result<(), String> {
    let mut libs: Vec<PathBuf> = Vec::new();
    let mut dials: Vec<(String, Vec<f32>)> = Vec::new();
    let mut target: Option<String> = None;
    let mut opts = BuildOptions::default();
    let mut out_path: Option<PathBuf> = None;
    let mut prove = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-I" | "--lib" => {
                i += 1;
                libs.push(PathBuf::from(args.get(i).ok_or("`-I` requires a directory path")?));
            }
            "--mesh" | "-m" => {
                i += 1;
                opts.mesh = Some(args.get(i).ok_or("`--mesh` requires a mesh name")?.clone());
            }
            "--fine" => {
                i += 1;
                let v = args.get(i).ok_or("`--fine` requires a spacing in mm or `auto`")?;
                opts.fine = if v == "auto" {
                    None
                } else {
                    Some(v.parse().map_err(|_| format!("invalid `--fine` value `{v}`"))?)
                };
            }
            "--within" => {
                i += 1;
                let v = args.get(i).ok_or("`--within` requires a tolerance in mm")?;
                opts.within = Some(v.parse().map_err(|_| format!("invalid `--within` value `{v}`"))?);
            }
            "--crease" => {
                i += 1;
                let v = args.get(i).ok_or("`--crease` requires an angle in degrees")?;
                opts.crease_deg = v.parse().map_err(|_| format!("invalid `--crease` value `{v}`"))?;
            }
            "--out" | "-o" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("`--out` requires a file path (.glb or .obj)")?));
            }
            "--prove" => prove = true,
            "-h" | "--help" => {
                println!("USAGE: ax mesh <file.ax> [--mesh NAME] [--fine MM|auto] [--within MM] [--crease DEG] [--prove] [--out FILE.glb|FILE.obj] [DIAL=V ...] [-I DIR]");
                return Ok(());
            }
            other => {
                if let Some(d) = parse_dial(other)? {
                    dials.push(d);
                } else if other.starts_with('-') {
                    return Err(format!("unknown option `{other}` for `ax mesh`"));
                } else if target.is_none() {
                    target = Some(other.to_string());
                } else {
                    return Err(format!("unexpected argument `{other}`"));
                }
            }
        }
        i += 1;
    }
    let target = target.ok_or("`ax mesh` requires a `.ax` file")?;
    let total = Instant::now();
    let (name, _, source, _) = load_source(&target, &libs, &dials)?;

    if prove {
        println!("{name}: solid proof");
        let report = prove_solid(&source, opts.mesh.as_deref(), opts.fine)?;
        print!("{report}");
        if out_path.is_none() {
            return Ok(());
        }
    }

    let build_start = Instant::now();
    let mesh = build_mesh(&source, &opts)?;
    let build_ms = build_start.elapsed().as_secs_f32() * 1e3;
    let [lo, hi] = [mesh.bounds_mm.0, mesh.bounds_mm.1];
    let size = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];

    if let Some(path) = out_path {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| format!("cannot create output directory `{}`: {e}", parent.display()))?;
        }
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        let bytes_written = match ext.as_str() {
            "glb" => {
                let glb = write_glb(&mesh)?;
                fs::write(&path, &glb).map_err(|e| format!("cannot write `{}`: {e}", path.display()))?;
                glb.len()
            }
            "obj" => {
                let obj = write_obj(&mesh);
                fs::write(&path, obj.as_bytes()).map_err(|e| format!("cannot write `{}`: {e}", path.display()))?;
                obj.len()
            }
            _ => return Err(format!("unsupported mesh output extension `.{ext}`; expected `.glb` or `.obj`")),
        };
        println!(
            "{name}.{}: {} vertices, {} triangles, {:.1} x {:.1} x {:.1} mm ({}) -> {} ({bytes_written} bytes, build {build_ms:.1} ms, total {:.1} ms)",
            mesh.name,
            mesh.vertex_count(),
            mesh.triangle_count(),
            size[0],
            size[1],
            size[2],
            if mesh.closed { "closed" } else { "open" },
            path.display(),
            total.elapsed().as_secs_f32() * 1e3,
        );
    } else {
        println!(
            "{name}.{}: {} vertices, {} triangles, {:.1} x {:.1} x {:.1} mm ({}) in {build_ms:.1} ms",
            mesh.name,
            mesh.vertex_count(),
            mesh.triangle_count(),
            size[0],
            size[1],
            size[2],
            if mesh.closed { "closed" } else { "open" },
        );
    }
    Ok(())
}

fn cmd_compile(args: &[String]) -> Result<(), String> {
    let mut libs: Vec<PathBuf> = Vec::new();
    let mut dials: Vec<(String, Vec<f32>)> = Vec::new();
    let mut target_file: Option<String> = None;
    let mut opts = CompileOptions::default();
    let mut has_target = false;
    let mut out_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-I" | "--lib" => {
                i += 1;
                libs.push(PathBuf::from(args.get(i).ok_or("`-I` requires a directory path")?));
            }
            "--target" | "-t" => {
                i += 1;
                let t = args.get(i).ok_or("`--target` requires one of: cuda, wgsl, hlsl, glsl, rust")?;
                opts.target = Target::parse(t)?;
                has_target = true;
            }
            "--func" | "-f" => {
                i += 1;
                opts.func = Some(args.get(i).ok_or("`--func` requires a function name")?.clone());
            }
            "--live" => opts.live = true,
            "--runtime" => {
                i += 1;
                opts.runtime = args.get(i).ok_or("`--runtime` requires a Rust crate path")?.clone();
            }
            "--out" | "-o" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("`--out` requires a file path")?));
            }
            "-h" | "--help" => {
                println!("USAGE: ax compile <file.ax> --target <cuda|wgsl|hlsl|glsl|rust> [--func NAME] [--live] [--runtime CRATE] [--out FILE] [DIAL=V ...] [-I DIR]");
                return Ok(());
            }
            other => {
                if let Some(d) = parse_dial(other)? {
                    dials.push(d);
                } else if other.starts_with('-') {
                    return Err(format!("unknown option `{other}` for `ax compile`"));
                } else if target_file.is_none() {
                    target_file = Some(other.to_string());
                } else {
                    return Err(format!("unexpected argument `{other}`"));
                }
            }
        }
        i += 1;
    }
    let target_file = target_file.ok_or("`ax compile` requires a `.ax` file")?;
    if !has_target {
        return Err("`ax compile` requires `--target <cuda|wgsl|hlsl|glsl|rust>`".into());
    }
    let since = Instant::now();
    let (name, _, source, _) = load_source(&target_file, &libs, &dials)?;
    let (count, code) = compile::compile(&name, &source, &opts)?;
    let ms = since.elapsed().as_secs_f32() * 1e3;
    if let Some(path) = out_path {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| format!("cannot create output directory `{}`: {e}", parent.display()))?;
        }
        fs::write(&path, &code).map_err(|e| format!("cannot write `{}`: {e}", path.display()))?;
        println!(
            "{name}: compiled {count} function(s) to {} ({} lines, {} bytes) -> {} in {ms:.1} ms",
            opts.target.label(),
            code.lines().count(),
            code.len(),
            path.display()
        );
    } else {
        print!("{code}");
    }
    Ok(())
}

fn cmd_pack(args: &[String]) -> Result<(), String> {
    let mut libs: Vec<PathBuf> = Vec::new();
    let mut dials: Vec<(String, Vec<f32>)> = Vec::new();
    let mut target: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut lowered = false;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-I" | "--lib" => {
                i += 1;
                libs.push(PathBuf::from(args.get(i).ok_or("`-I` requires a directory path")?));
            }
            "--out" | "-o" => {
                i += 1;
                out_path = Some(args.get(i).ok_or("`--out` requires a file path or `-`")?.clone());
            }
            "--lowered" => lowered = true,
            "--json" => json = true,
            "-h" | "--help" => {
                println!("USAGE: ax pack <file.ax> [--out FILE.ax|-] [--lowered] [--json] [DIAL=V ...] [-I DIR]");
                return Ok(());
            }
            other => {
                if let Some(d) = parse_dial(other)? {
                    dials.push(d);
                } else if other.starts_with('-') {
                    return Err(format!("unknown option `{other}` for `ax pack`"));
                } else if target.is_none() {
                    target = Some(other.to_string());
                } else {
                    return Err(format!("unexpected argument `{other}`"));
                }
            }
        }
        i += 1;
    }
    let target = target.ok_or("`ax pack` requires a `.ax` file")?;
    let since = Instant::now();
    let initial_parent = Path::new(&target).parent().filter(|p| !p.as_os_str().is_empty());
    let base_resolver = Resolver::new(&libs, initial_parent);
    let (name, text, resolved_path) = base_resolver.load_entry(&target)?;
    let resolver = Resolver::new(&libs, resolved_path.parent());
    let shelf = |m: &str| resolver.read_module(m);
    let packed = pack::pack(&name, &text, &shelf, &dials, lowered)?;
    let ms = since.elapsed().as_secs_f32() * 1e3;

    let dest = out_path.unwrap_or_else(|| format!("{name}.packed.ax"));
    if dest == "-" {
        print!("{}", packed.text);
        return Ok(());
    }
    let path = PathBuf::from(&dest);
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("cannot create output directory `{}`: {e}", parent.display()))?;
    }
    fs::write(&path, &packed.text).map_err(|e| format!("cannot write `{}`: {e}", path.display()))?;
    if json {
        let mods: Vec<String> = packed.modules.iter().map(|m| format!("\"{}\"", json_escape(m))).collect();
        println!(
            r#"{{"ok":true,"out":"{}","modules":[{}],"dials":{},"bytes":{},"lowered":{lowered},"ms":{ms:.1}}}"#,
            json_escape(&path.display().to_string()),
            mods.join(","),
            packed.dials,
            packed.text.len()
        );
    } else {
        println!(
            "packed {} module(s) [{}] ({} dial(s), {} bytes) -> {} in {ms:.1} ms",
            packed.modules.len(),
            packed.modules.join(", "),
            packed.dials,
            packed.text.len(),
            path.display()
        );
    }
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), String> {
    let mut libs: Vec<PathBuf> = Vec::new();
    let mut target: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-I" | "--lib" => {
                i += 1;
                libs.push(PathBuf::from(args.get(i).ok_or("`-I` requires a directory path")?));
            }
            "-h" | "--help" => {
                println!("USAGE: ax info <file.ax> [-I DIR]");
                return Ok(());
            }
            other if other.starts_with('-') => return Err(format!("unknown option `{other}` for `ax info`")),
            other => {
                if target.is_none() {
                    target = Some(other.to_string());
                } else {
                    return Err(format!("unexpected argument `{other}`"));
                }
            }
        }
        i += 1;
    }
    let target = target.ok_or("`ax info` requires a `.ax` file")?;
    let since = Instant::now();
    let (name, path, source, _) = load_source(&target, &libs, &[])?;
    let faults = source.faults();
    let fm = flow::Module::of(&source)?;
    let meshes = list_meshes(&source)?;
    let places = list_places(&source)?;
    println!("{}  ({})", name, path.display());
    println!("  modules: {}  (read in {:.1} ms)", source.files.join(", "), since.elapsed().as_secs_f32() * 1e3);
    if !source.dials.is_empty() {
        println!("  dials:");
        for d in &source.dials {
            let vals: Vec<String> = d.value.iter().map(|v| format!("{v}")).collect();
            let range = d.range.map_or(String::new(), |[a, b]| format!(" in {a}..{b}"));
            let note = if d.says.is_empty() { String::new() } else { format!("  // {}", d.says) };
            println!("    {} = {}{range}{note}", d.name, vals.join(","));
        }
    }
    let mut fns: Vec<String> = fm
        .functions
        .iter()
        .filter(|(n, _)| !n.starts_with('_'))
        .map(|(n, f)| {
            let ps: Vec<String> = f.params.iter().map(|(p, t)| format!("{p} {}", fm.types.told(t))).collect();
            format!("{n}({}) -> {}", ps.join(", "), fm.types.told(&f.result))
        })
        .collect();
    fns.sort();
    println!("  functions ({}): {}", fns.len(), fns.iter().take(12).cloned().collect::<Vec<_>>().join("; "));
    if !meshes.is_empty() {
        println!("  meshes: {}", meshes.join(", "));
    }
    if !places.is_empty() {
        println!("  places: {}", places.join(", "));
    }
    if !faults.is_empty() {
        println!("  faults ({}):", faults.len());
        for f in &faults {
            println!("    {f}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch_dir(label: &str) -> PathBuf {
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("ax-cli-test")
            .join(format!("{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn check_run_compile_mesh_and_pack_work_without_repo_paths() {
        let dir = scratch_dir("full");
        let stdlib = dir.join("stdlib");
        fs::create_dir_all(&stdlib).unwrap();
        fs::write(
            stdlib.join("shapes_mini.ax"),
            "module shapes_mini\n\
             dial rim = 30 in 10..100\n\
             func orb(p vec3) float { return length(p) - rim }\n",
        )
        .unwrap();
        let model = dir.join("widget.ax");
        fs::write(
            &model,
            "module widget\n\
             use shapes_mini\n\
             dial bias = 2 in -10..10\n\
             func body(p vec3) float { return orb(p) - bias }\n\
             mesh result = solid(body, -45, -45, -45, 45, 45, 45)\n",
        )
        .unwrap();

        let s = |v: &str| v.to_string();
        let lib_s = stdlib.to_string_lossy().to_string();
        let model_s = model.to_string_lossy().to_string();

        // 1. check
        run(&[s("check"), model_s.clone(), s("-I"), lib_s.clone()]).unwrap();

        // 2. run --func
        run(&[s("run"), model_s.clone(), s("--func"), s("body"), s("--args"), s("0,0,0"), s("bias=5"), s("-I"), lib_s.clone()]).unwrap();

        // 3. mesh -> .glb and .obj
        let glb = dir.join("widget.glb");
        let obj = dir.join("widget.obj");
        run(&[s("mesh"), model_s.clone(), s("--fine"), s("5"), s("--out"), glb.to_string_lossy().to_string(), s("-I"), lib_s.clone()]).unwrap();
        run(&[s("mesh"), model_s.clone(), s("--fine"), s("5"), s("--out"), obj.to_string_lossy().to_string(), s("-I"), lib_s.clone()]).unwrap();
        let glb_bytes = fs::read(&glb).unwrap();
        assert_eq!(&glb_bytes[0..4], b"glTF");
        assert!(fs::read_to_string(&obj).unwrap().contains("vn "));

        // 4. compile -> cuda, wgsl, hlsl, glsl, rust
        for (target, ext, needle) in [
            ("cuda", "cuh", "__device__"),
            ("wgsl", "wgsl", "fn body("),
            ("hlsl", "hlsl", "float body("),
            ("glsl", "glsl", "body("),
            ("rust", "rs", "pub fn body<const N: usize>"),
        ] {
            let out = dir.join(format!("widget.{ext}"));
            run(&[
                s("compile"),
                model_s.clone(),
                s("--target"),
                s(target),
                s("--func"),
                s("body"),
                s("--out"),
                out.to_string_lossy().to_string(),
                s("-I"),
                lib_s.clone(),
            ])
            .unwrap();
            let emitted = fs::read_to_string(&out).unwrap();
            assert!(emitted.contains(needle), "target={target}:\n{emitted}");
        }

        // 5. pack -> self-contained file that runs with NO stdlib directory!
        let packed = dir.join("widget.packed.ax");
        run(&[
            s("pack"),
            model_s.clone(),
            s("--out"),
            packed.to_string_lossy().to_string(),
            s("-I"),
            lib_s.clone(),
        ])
        .unwrap();
        let packed_text = fs::read_to_string(&packed).unwrap();
        assert!(!packed_text.contains("use shapes_mini"));
        // Remove stdlib completely and prove the packed file still checks and meshes!
        fs::remove_dir_all(&stdlib).unwrap();
        let packed_glb = dir.join("packed.glb");
        run(&[s("check"), packed.to_string_lossy().to_string()]).unwrap();
        run(&[
            s("mesh"),
            packed.to_string_lossy().to_string(),
            s("--fine"),
            s("5"),
            s("bias=4"),
            s("--out"),
            packed_glb.to_string_lossy().to_string(),
        ])
        .unwrap();
        assert_eq!(&fs::read(&packed_glb).unwrap()[0..4], b"glTF");

        let _ = fs::remove_dir_all(&dir);
    }
}
