//! Target code generators for `ax compile` (CUDA, WGSL, HLSL, GLSL, and AOT SIMD Rust).
use ax_lang::{
    dispatch,
    edge::{number, Tongue},
    flow::{
        self,
        check::{Function, Ty},
        cuda, shade,
    },
    kernel, pipeline, rust, shader,
    source::Source,
    Program,
};
use std::{collections::HashSet, fmt::Write, sync::Arc};

/// Supported ahead-of-time and GPU compilation targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Cuda,
    Wgsl,
    Hlsl,
    Glsl,
    Rust,
}

impl Target {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "cuda" | "cu" | "cuh" => Ok(Self::Cuda),
            "wgsl" => Ok(Self::Wgsl),
            "hlsl" => Ok(Self::Hlsl),
            "glsl" => Ok(Self::Glsl),
            "rust" | "rs" => Ok(Self::Rust),
            _ => Err(format!("unknown target `{s}`; expected one of: cuda, wgsl, hlsl, glsl, rust")),
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA C++",
            Self::Wgsl => "WGSL",
            Self::Hlsl => "HLSL",
            Self::Glsl => "GLSL",
            Self::Rust => "AOT Rust",
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompileOptions {
    pub target: Target,
    pub func: Option<String>,
    /// Keep dials dynamic via uniform buffer / dial array when supported by the target.
    pub live: bool,
    /// Runtime crate prefix emitted for `--target rust` (defaults to `"::ax_lang"`).
    pub runtime: String,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            target: Target::Wgsl,
            func: None,
            live: false,
            runtime: "::ax_lang".to_string(),
        }
    }
}

fn can_shade_signature(f: &Function) -> bool {
    let ok = |ty: &Ty| matches!(ty, Ty::Plain(_) | Ty::Choice(_));
    ok(&f.result) && f.params.iter().all(|(_, ty)| ok(ty))
}

fn select_flow_functions(m: &flow::Module, source: &Source, func: Option<&str>) -> Result<Vec<(String, Arc<Function>)>, String> {
    let dial_names: HashSet<&str> = source.dials.iter().map(|d| d.name.as_str()).collect();
    match func {
        Some(name) => Ok(vec![(name.to_string(), m.function(name)?.clone())]),
        None => {
            let mut out: Vec<(String, Arc<Function>)> = m
                .functions
                .iter()
                .filter(|(name, f)| {
                    !(name.starts_with('_') || (f.params.is_empty() && dial_names.contains(name.as_str())))
                        && can_shade_signature(f)
                })
                .map(|(n, f)| (n.clone(), f.clone()))
                .collect();
            out.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(out)
        }
    }
}

/// Compile one function (`opts.func = Some(...)`) or all exported functions/kernels of `source`.
pub fn compile(module_name: &str, source: &Source, opts: &CompileOptions) -> Result<(usize, String), String> {
    match opts.target {
        Target::Cuda => cuda::emit_module(module_name, source, opts.func.as_deref()),
        Target::Wgsl => emit_wgsl(module_name, source, opts.func.as_deref(), opts.live),
        Target::Hlsl => emit_hlsl(module_name, source, opts.func.as_deref(), opts.live),
        Target::Glsl => emit_glsl(module_name, source, opts.func.as_deref()),
        Target::Rust => emit_rust(module_name, source, opts.func.as_deref(), &opts.runtime),
    }
}

fn emit_wgsl(module_name: &str, source: &Source, func: Option<&str>, live: bool) -> Result<(usize, String), String> {
    let m = flow::Module::of(source)?;
    let targets = select_flow_functions(&m, source, func)?;
    if targets.is_empty() {
        return Err(format!("{module_name}: no scalar/vector/matrix functions could be lowered to WGSL"));
    }
    let mut out = format!("// Generated from `{module_name}.ax` by `ax compile --target wgsl`.\n");
    if !m.numbers.is_empty() {
        if live {
            let vecs = m.numbers.len().div_ceil(4);
            writeln!(out, "@group(0) @binding(0) var<uniform> ax_dials: array<vec4<f32>, {vecs}>;\n").unwrap();
        } else {
            for (k, &v) in m.numbers.iter().enumerate() {
                writeln!(out, "const ax_dial_{k}: f32 = {};", number(Tongue::Wgsl, v)).unwrap();
            }
            out.push('\n');
        }
    }
    let mut seen_helpers: HashSet<String> = HashSet::new();
    let dial_expr = |k: u16| -> Result<String, String> {
        if live {
            Ok(format!("ax_dials[{}][{}]", k / 4, k % 4))
        } else {
            Ok(format!("ax_dial_{k}"))
        }
    };
    for (name, f) in &targets {
        let piece = shade::function_in(Tongue::Wgsl, f, &m.types, name, &dial_expr)?;
        // Deduplicate single-line helper functions (`fn ax_*`) when emitting multiple functions in one WGSL module.
        for line in piece.lines() {
            if line.starts_with("fn ax_") && !seen_helpers.insert(line.to_string()) {
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
    }
    Ok((targets.len(), out))
}

fn emit_hlsl(module_name: &str, source: &Source, func: Option<&str>, live: bool) -> Result<(usize, String), String> {
    let m = flow::Module::of(source)?;
    let targets = select_flow_functions(&m, source, func)?;
    if targets.is_empty() {
        return Err(format!("{module_name}: no scalar/vector/matrix functions could be lowered to HLSL"));
    }
    let mut out = format!("// Generated from `{module_name}.ax` by `ax compile --target hlsl`.\n");
    if live && !m.numbers.is_empty() {
        let vecs = m.numbers.len().div_ceil(4);
        writeln!(out, "cbuffer AxDials : register(b0) {{ float4 ax_dials[{vecs}]; }};\n").unwrap();
    }
    for (name, _) in &targets {
        let piece = shade::among_hlsl(&m, name, name, live)?;
        out.push_str(&piece);
        out.push('\n');
    }
    Ok((targets.len(), out))
}

fn emit_glsl(module_name: &str, source: &Source, func: Option<&str>) -> Result<(usize, String), String> {
    // Check if the caller targeted a `kernel` (emits a full GLSL 430 compute shader).
    if let Ok((text, _)) = pipeline::split(&source.text) {
        if let Ok(kmod) = kernel::Module::parse(&text) {
            if let Some(target_name) = func {
                if let Some(k) = kmod.kernels.iter().find(|k| k.name == target_name) {
                    let compiler = source.library()?;
                    let code = dispatch::glsl(&compiler, k)?;
                    return Ok((1, format!("// Generated from `{module_name}.ax` kernel `{target_name}` by `ax compile --target glsl`.\n{code}")));
                }
            }
        }
    }

    let m = flow::Module::of(source)?;
    let dial_names: HashSet<&str> = source.dials.iter().map(|d| d.name.as_str()).collect();
    let names: Vec<String> = match func {
        Some(name) => {
            m.function(name)?;
            vec![name.to_string()]
        }
        None => {
            let mut v: Vec<String> = m
                .functions
                .keys()
                .filter(|n| !n.starts_with('_') && !dial_names.contains(n.as_str()))
                .cloned()
                .collect();
            v.sort();
            v
        }
    };
    let mut compiled: Vec<(String, Program)> = Vec::new();
    for name in &names {
        if func.is_some() {
            compiled.push((name.clone(), m.program(name)?));
        } else if let Ok(p) = m.program(name) {
            compiled.push((name.clone(), p));
        }
    }
    if compiled.is_empty() {
        // Fall back to emitting the first kernel compute shader if the module only contains kernels.
        if let Ok((text, _)) = pipeline::split(&source.text) {
            if let Ok(kmod) = kernel::Module::parse(&text) {
                if let Some(k) = kmod.kernels.first() {
                    let compiler = source.library()?;
                    let code = dispatch::glsl(&compiler, k)?;
                    return Ok((1, format!("// Generated from `{module_name}.ax` kernel `{}` by `ax compile --target glsl`.\n{code}", k.name)));
                }
            }
        }
        return Err(format!("{module_name}: no functions or kernels could be lowered to GLSL"));
    }

    let mut out = format!("// Generated from `{module_name}.ax` by `ax compile --target glsl`.\n\n");
    for (name, prog) in &compiled {
        let code = shader::glsl(prog).replacen("ax_field(", &format!("{name}("), 1);
        out.push_str(&code);
        out.push('\n');
    }
    Ok((compiled.len(), out))
}

fn emit_rust(module_name: &str, source: &Source, func: Option<&str>, runtime: &str) -> Result<(usize, String), String> {
    let m = flow::Module::of(source)?;
    let dial_names: HashSet<&str> = source.dials.iter().map(|d| d.name.as_str()).collect();
    let names: Vec<String> = match func {
        Some(name) => {
            m.function(name)?;
            vec![name.to_string()]
        }
        None => {
            let mut v: Vec<String> = m
                .functions
                .keys()
                .filter(|n| !n.starts_with('_') && !dial_names.contains(n.as_str()))
                .cloned()
                .collect();
            v.sort();
            v
        }
    };
    let mut compiled: Vec<(String, Program)> = Vec::new();
    for name in &names {
        if func.is_some() {
            compiled.push((name.clone(), m.program(name)?));
        } else if let Ok(p) = m.program(name) {
            compiled.push((name.clone(), p));
        }
    }
    if compiled.is_empty() {
        return Err(format!("{module_name}: no scalar/vector functions could be lowered to AOT Rust"));
    }
    let refs: Vec<(&str, &Program)> = compiled.iter().map(|(n, p)| (n.as_str(), p)).collect();
    let code = rust::module_rust_with(module_name, &refs, runtime);
    Ok((compiled.len(), code))
}
