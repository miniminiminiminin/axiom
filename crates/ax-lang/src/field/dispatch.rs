//! Run a packed field kernel on CPU lanes or emit a complete GLSL/HLSL compute entry point.
use super::{
    cpu::Machine,
    kernel::{Index, Kernel},
    shader, Compiler, Program,
};
use std::fmt::Write;

/// One work item owns one output row. Bind distinct buffers in declaration order.
pub const GROUP_SIZE: usize = 64;
// GLSL array.length() is a signed int, including for runtime-sized arrays.
const MAX_FLOATS: usize = i32::MAX as usize;

/// Check the layout and compute the minimum number of readable rows per buffer.
/// Relative, quotient and remainder addresses extend the nearest edge. A literal
/// address always refers to that exact row, even when count differs from length.
fn layout(k: &Kernel) -> Result<Vec<usize>, String> {
    let mut needed = vec![1; k.buffers.len()];
    for b in &k.buffers {
        if b.width == 0 || b.width > MAX_FLOATS || b.len.is_some_and(|n| n > MAX_FLOATS / b.width) {
            return Err(format!("{} has an invalid buffer layout", b.name));
        }
    }
    let check = |id: usize, offset: usize, width: usize, write: bool| -> Result<(), String> {
        let b = k.buffers.get(id).ok_or("invalid kernel buffer index")?;
        if b.write != write || !(1..=4).contains(&width) || offset.saturating_add(width) > b.width {
            return Err(format!("invalid kernel access to {}", b.name));
        }
        Ok(())
    };
    for l in &k.loads {
        check(l.buffer, l.offset, l.width, false)?;
        match l.index {
            Index::Absolute(n) => {
                let b = &k.buffers[l.buffer];
                if n >= b.len.unwrap_or(MAX_FLOATS / b.width) {
                    return Err(format!("{}[{n}] exceeds the buffer length", b.name));
                }
                needed[l.buffer] = needed[l.buffer].max(n + 1);
            }
            Index::At(n) if n >= k.rows.len() => return Err("a row nobody works out".into()),
            Index::Div(n) | Index::Mod(n) if n == 0 || n > u32::MAX as usize => {
                return Err("index divisor must be a positive uint".into());
            }
            _ => {}
        }
    }
    for s in &k.stores {
        check(s.buffer, s.offset, s.width, true)?;
    }
    Ok(needed)
}

/// Check host-side bindings before dispatch. Lengths count packed f32s, not records.
pub fn validate(k: &Kernel, count: usize, lengths: &[usize]) -> Result<(), String> {
    if lengths.len() != k.buffers.len() || count > MAX_FLOATS {
        return Err(format!("invalid dispatch count or binding count for {}", k.name));
    }
    let needed = layout(k)?;
    for (id, (b, &n)) in k.buffers.iter().zip(lengths).enumerate() {
        let rows = n / b.width;
        let min = if b.write {
            count
        } else if count == 0 {
            0
        } else {
            needed[id]
        };
        if n > MAX_FLOATS || n % b.width != 0 {
            return Err(format!("{} has {n} floats, expected a multiple of {} up to {MAX_FLOATS}", b.name, b.width));
        }
        if let Some(len) = b.len {
            if len != rows {
                return Err(format!("{} has {rows} rows, expected exactly {len}", b.name));
            }
        }
        if rows < min {
            return Err(format!("{} has {rows} rows, expected at least {min}", b.name));
        }
    }
    Ok(())
}

// Resolve every expression before touching any destination. A stale kernel must
// never run against a different function signature after an edit.
fn programs<'a>(c: &'a Compiler, k: &Kernel) -> Result<Vec<&'a Program>, String> {
    k.stores.iter().map(|s| program(c, k, &s.function, k.loads.len(), s.width)).collect()
}
fn rows<'a>(c: &'a Compiler, k: &Kernel) -> Result<Vec<&'a Program>, String> {
    // It may only ask for what was read before the row it stands for.
    for (i, l) in k.loads.iter().enumerate() {
        if let Index::At(n) = l.index {
            if k.rows.get(n).is_none_or(|r| r.loads > i) {
                return Err(format!("{} reads a row before it is known", k.name));
            }
        }
    }
    k.rows.iter().map(|r| program(c, k, &r.function, r.loads, 1)).collect()
}
fn program<'a>(c: &'a Compiler, k: &Kernel, name: &str, loads: usize, width: usize) -> Result<&'a Program, String> {
    let p = c.function(name).ok_or_else(|| format!("missing function {name}"))?;
    let widths = std::iter::once(1).chain(k.loads[..loads].iter().map(|l| l.width));
    if p.outputs.len() != width || p.inputs.iter().map(|(_, n)| *n).ne(widths) {
        return Err(format!("kernel signature mismatch in {name}"));
    }
    Ok(p)
}
/// The row a worked-out number means: what is less than nothing, or none at all, is the first.
pub fn row(v: f32) -> usize {
    v.max(0.) as usize
}

/// Dispatch in groups of eight without reallocating the register file per record.
/// The last batch may contain inactive lanes. Only active lanes perform memory IO.
pub fn run(c: &Compiler, k: &Kernel, count: usize, buffers: &mut [Vec<f32>]) -> Result<(), String> {
    const N: usize = 8;
    let lengths = buffers.iter().map(Vec::len).collect::<Vec<_>>();
    validate(k, count, &lengths)?;
    let (funcs, finds) = (programs(c, k)?, rows(c, k)?);
    let mut machine = Machine::<N>::default();
    let mut args = vec![[0.; N]; 1 + k.loads.iter().map(|l| l.width).sum::<usize>()];
    for base in (0..count).step_by(N) {
        let live = (count - base).min(N);
        args[0] = std::array::from_fn(|lane| (base + lane) as f32);
        let mut slot = 1;
        for l in &k.loads {
            let data = &buffers[l.buffer];
            let stride = k.buffers[l.buffer].width;
            let last = data.len() / stride - 1;
            let found = match l.index {
                Index::At(n) => machine.run(finds[n], &args[..finds[n].inputs.iter().map(|i| i.1).sum()])?[0],
                _ => [0.; N],
            };
            for lane in 0..live {
                let i = base + lane;
                let row = match l.index {
                    Index::Relative(d) => i.saturating_add_signed(d as isize),
                    Index::Absolute(j) => j,
                    Index::Div(d) => i / d,
                    Index::Mod(d) => i % d,
                    Index::At(_) => row(found[lane]),
                }
                .min(last);
                let start = row * stride + l.offset;
                for j in 0..l.width {
                    args[slot + j][lane] = data[start + j];
                }
            }
            slot += l.width;
        }
        for (s, func) in k.stores.iter().zip(&funcs) {
            let values = machine.run(func, &args)?;
            let stride = k.buffers[s.buffer].width;
            for lane in 0..live {
                let start = (base + lane) * stride + s.offset;
                for (j, v) in values.iter().enumerate() {
                    buffers[s.buffer][start + j] = v[lane];
                }
            }
        }
    }
    Ok(())
}

/// OpenGL 4.3, SSBOs at bindings 0..N and a uint uniform ax_count.
pub fn glsl(c: &Compiler, k: &Kernel) -> Result<String, String> {
    emit(c, k, false)
}

/// Direct3D compute, ax_count at b0 and structured float buffers at tN or uN.
pub fn hlsl(c: &Compiler, k: &Kernel) -> Result<String, String> {
    emit(c, k, true)
}

fn emit(c: &Compiler, k: &Kernel, hlsl: bool) -> Result<String, String> {
    let needed = layout(k)?;
    let (funcs, finds) = (programs(c, k)?, rows(c, k)?);
    let ty = |width: usize| {
        if hlsl {
            ["", "float", "float2", "float3", "float4"][width]
        } else {
            ["", "float", "vec2", "vec3", "vec4"][width]
        }
    };
    let mut out = String::new();
    if hlsl {
        writeln!(out, "cbuffer AxDispatch : register(b0) {{ uint ax_count; }};").unwrap();
    } else {
        writeln!(out, "#version 430\nlayout(local_size_x={GROUP_SIZE}) in;\nuniform uint ax_count;").unwrap();
    }
    for (id, b) in k.buffers.iter().enumerate() {
        if hlsl {
            let (rw, reg) = if b.write { ("RW", "u") } else { ("", "t") };
            writeln!(out, "{rw}StructuredBuffer<float> ax_b{id} : register({reg}{id});").unwrap();
        } else {
            let mode = if b.write { "writeonly" } else { "readonly" };
            writeln!(out, "layout(std430,binding={id}) {mode} buffer AxBlock{id} {{ float ax_b{id}[]; }};").unwrap();
        }
    }
    for (what, func) in funcs.iter().enumerate().map(|(i, f)| (format!("ax_eval{i}("), f)).chain(finds.iter().enumerate().map(|(i, f)| (format!("ax_row{i}("), f))) {
        let code = if hlsl { shader::hlsl(func) } else { shader::glsl(func) };
        out.push_str(&code.replacen("ax_field(", &what, 1));
    }
    if hlsl {
        writeln!(out, "[numthreads({GROUP_SIZE},1,1)]\nvoid main(uint3 tid : SV_DispatchThreadID) {{\n    uint i = tid.x;")
            .unwrap();
    } else {
        writeln!(out, "void main() {{\n    uint i = gl_GlobalInvocationID.x;").unwrap();
    }
    out.push_str("    if (i >= ax_count) return;\n");
    // Query actual bound buffer lengths. SSBO vec3 arrays would have 16-byte
    // strides, so all addresses use scalar floats with the declared record stride.
    for (id, b) in k.buffers.iter().enumerate() {
        if hlsl {
            writeln!(out, "    uint n{id}, stride{id}; ax_b{id}.GetDimensions(n{id}, stride{id});").unwrap();
        } else {
            writeln!(out, "    uint n{id} = uint(ax_b{id}.length());").unwrap();
        }
        let width = b.width;
        let min = if b.write { "ax_count".to_owned() } else { format!("{}u", needed[id]) };
        writeln!(out, "    uint rows{id} = n{id} / {width}u;").unwrap();
        writeln!(out, "    if (n{id} > {MAX_FLOATS}u || n{id} % {width}u != 0u || rows{id} < {min}) return;").unwrap();
        if let Some(n) = b.len {
            writeln!(out, "    if (rows{id} != {n}u) return;").unwrap();
        }
    }
    for (id, l) in k.loads.iter().enumerate() {
        let b = l.buffer;
        let index = match l.index {
            Index::Relative(0) => "i".to_owned(),
            Index::Relative(d) if d < 0 => {
                let n = d.unsigned_abs();
                format!("max(i, {n}u) - {n}u")
            }
            Index::Relative(d) => format!("i + {d}u"),
            Index::Absolute(n) => format!("{n}u"),
            Index::Div(d) => format!("i / {d}u"),
            Index::Mod(d) => format!("i % {d}u"),
            Index::At(n) => {
                let seen: String = (0..k.rows[n].loads).map(|l| format!(", x{l}")).collect();
                format!("uint(max(ax_row{n}(float(i){seen}), 0.0))")
            }
        };
        writeln!(out, "    uint a{id} = min({index}, rows{b} - 1u) * {}u + {}u;", k.buffers[b].width, l.offset).unwrap();
        let t = ty(l.width);
        write!(out, "    {t} x{id} = {t}(").unwrap();
        for j in 0..l.width {
            if j != 0 {
                out.push_str(", ");
            }
            write!(out, "ax_b{b}[a{id} + {j}u]").unwrap();
        }
        out.push_str(");\n");
    }
    for (id, s) in k.stores.iter().enumerate() {
        let b = s.buffer;
        write!(out, "    {} y{id} = ax_eval{id}(float(i)", ty(s.width)).unwrap();
        for l in 0..k.loads.len() {
            write!(out, ", x{l}").unwrap();
        }
        out.push_str(");\n");
        for j in 0..s.width {
            let swizzle = if s.width == 1 { "" } else { [".x", ".y", ".z", ".w"][j] };
            writeln!(out, "    ax_b{b}[i * {}u + {}u] = y{id}{swizzle};", k.buffers[b].width, s.offset + j).unwrap();
        }
    }
    out.push_str("}\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::kernel::Module;
    use super::*;

    fn compile(src: &str) -> (Compiler, Kernel) {
        let mut module = Module::parse(src).unwrap();
        let k = module.kernels.pop().unwrap();
        let mut c = Compiler::default();
        c.update(&module.source, &k.stores[0].function).unwrap();
        (c, k)
    }

    #[test]
    fn packed_struct_preserves_mask_and_unwritten_tail() {
        let (c, k) = compile(
            "
            struct Vertex { pos vec3, mask float }
            func twist(p vec3) vec3 { return vec3(-p.y, p.x, p.z) }
            kernel move(i uint, src Buffer<Vertex>, dst Buffer<Vertex>) {
                v := src[i]
                dst[i] = Vertex(twist(v.pos), v.mask)
            }
        ",
        );
        let src = (0..36).map(|i| i as f32).collect::<Vec<_>>();
        let mut data = vec![src.clone(), vec![-9.; 40]];
        run(&c, &k, 9, &mut data).unwrap();
        assert_eq!(data[0], src);
        for (input, output) in src.chunks_exact(4).zip(data[1].chunks_exact(4)) {
            assert_eq!(output, &[-input[1], input[0], input[2], input[3]]);
        }
        assert_eq!(data[1][36..], [-9.; 4]);
        let g = glsl(&c, &k).unwrap();
        let h = hlsl(&c, &k).unwrap();
        assert!(g.contains("float ax_b0[]") && g.contains("uint(ax_b1.length())"));
        assert!(h.contains("ax_b0 : register(t0)") && h.contains("ax_b1 : register(u1)"));
        for src in [g, h] {
            assert!(src.contains("if (i >= ax_count) return;"));
            assert!(src.contains("ax_b1[i * 4u + 2u] = y0.z;"));
            assert!(src.contains("ax_b1[i * 4u + 3u] = y1;"));
        }
    }

    #[test]
    fn clamp_neighbors_expand_by_quotient_and_repeat_by_remainder() {
        let (c, k) = compile(
            "
            kernel gather(i uint, src Buffer<float>, dst Buffer<vec4>) {
                dst[i] = vec4(src[i-1], src[i+1], src[i/3], src[i%3])
            }
        ",
        );
        let mut data = vec![vec![1., 2., 3.], vec![0.; 40]];
        run(&c, &k, 10, &mut data).unwrap();
        assert_eq!(&data[1][..4], &[1., 2., 1., 1.]);
        assert_eq!(&data[1][4..8], &[1., 3., 1., 2.]);
        assert_eq!(&data[1][12..16], &[3., 3., 2., 1.]);
        assert_eq!(&data[1][36..40], &[3., 3., 3., 1.]);
        for src in [glsl(&c, &k).unwrap(), hlsl(&c, &k).unwrap()] {
            assert!(src.contains("max(i, 1u) - 1u") && src.contains("min(i + 1u, rows0 - 1u)"));
            assert!(src.contains("min(i / 3u, rows0 - 1u)") && src.contains("min(i % 3u, rows0 - 1u)"));
        }
    }

    #[test]
    fn reject_bad_bindings_before_any_store() {
        let (c, k) = compile("kernel copy(i uint, src Buffer<vec3>, dst [2]vec3) { dst[i] = src[1] }");
        let mut data = vec![vec![1.; 3], vec![-1.; 6]];
        assert!(run(&c, &k, 2, &mut data).is_err());
        assert_eq!(data[1], vec![-1.; 6]);
        assert!(validate(&k, 2, &[7, 6]).is_err());
        assert!(validate(&k, 2, &[6, 9]).is_err());
        assert!(validate(&k, 3, &[6, 6]).is_err());
        assert!(validate(&k, 2, &[6]).is_err());
        assert!(validate(&k, usize::MAX, &[6, 6]).is_err());
        assert!(validate(&k, 2, &[6, 6]).is_ok());
        run(&c, &k, 0, &mut data).unwrap();
        assert_eq!(data[1], vec![-1.; 6]);
        data[0].extend([7., 8., 9.]);
        run(&c, &k, 2, &mut data).unwrap();
        assert_eq!(data[1], vec![7., 8., 9., 7., 8., 9.]);
        for src in [glsl(&c, &k).unwrap(), hlsl(&c, &k).unwrap()] {
            assert!(src.contains("rows0 < 2u") && src.contains("rows1 != 2u"));
            assert!(src.contains("ax_b1[i * 3u + 2u] = y0.z;"));
        }
    }

    #[test]
    fn recompile_a_called_function_with_existing_buffers() {
        let src = "func height(x float) float { return x*x }
                   kernel lift(i uint, src Buffer<float>, dst Buffer<float>) { dst[i] = height(src[i]) }";
        let (mut c, k) = compile(src);
        let mut data = vec![vec![2., 3.], vec![0.; 2]];
        run(&c, &k, 2, &mut data).unwrap();
        assert_eq!(data[1], [4., 9.]);
        let original = glsl(&c, &k).unwrap();
        let edit = Module::parse(&src.replace("x*x", "x+5")).unwrap();
        c.update(&edit.source, &k.stores[0].function).unwrap();
        assert_ne!(glsl(&c, &k).unwrap(), original);
        run(&c, &k, 2, &mut data).unwrap();
        assert_eq!(data[1], [7., 8.]);
        assert!(c.update(&edit.source.replace("x+5", "bad"), &k.stores[0].function).is_err());
        data[0][0] = 4.;
        run(&c, &k, 2, &mut data).unwrap();
        assert_eq!(data[1], [9., 8.]);
    }
}
