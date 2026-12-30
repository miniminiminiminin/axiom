//! Lightweight Wavefront OBJ and spec-compliant binary glTF 2.0 (`.glb`) exporters for `TriMesh`.
use crate::mesh::TriMesh;
use std::fmt::Write;

/// Write a `TriMesh` to Wavefront OBJ format (metres, Y-up, with normals and optional UVs).
pub fn write_obj(mesh: &TriMesh) -> String {
    let mut out = String::with_capacity(mesh.positions.len() * 48 + mesh.indices.len() * 14);
    writeln!(out, "# ax-geom OBJ (metres, Y up): {}", mesh.name).unwrap();
    for p in &mesh.positions {
        writeln!(out, "v {} {} {}", p[0], p[1], p[2]).unwrap();
    }
    let has_uv = mesh.uvs.len() == mesh.positions.len();
    if has_uv {
        for uv in &mesh.uvs {
            writeln!(out, "vt {} {}", uv[0], uv[1]).unwrap();
        }
    }
    for n in &mesh.normals {
        writeln!(out, "vn {} {} {}", n[0], n[1], n[2]).unwrap();
    }
    for tri in mesh.indices.chunks_exact(3) {
        let [a, b, c] = [tri[0] + 1, tri[1] + 1, tri[2] + 1];
        if has_uv {
            writeln!(out, "f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}").unwrap();
        } else {
            writeln!(out, "f {a}//{a} {b}//{b} {c}//{c}").unwrap();
        }
    }
    out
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

/// Write a `TriMesh` to a self-contained binary glTF 2.0 (`.glb`) buffer (metres, Y-up).
pub fn write_glb(mesh: &TriMesh) -> Result<Vec<u8>, String> {
    if mesh.positions.is_empty() || mesh.indices.is_empty() {
        return Err("cannot export empty mesh to GLB".into());
    }
    if mesh.normals.len() != mesh.positions.len() {
        return Err("mesh normal count does not match vertex count".into());
    }
    let has_uv = mesh.uvs.len() == mesh.positions.len();

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for p in &mesh.positions {
        for k in 0..3 {
            if !p[k].is_finite() {
                return Err("mesh contains non-finite position".into());
            }
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
        }
    }

    let idx_bytes = mesh.indices.len() * 4;
    let pos_bytes = mesh.positions.len() * 12;
    let norm_bytes = mesh.normals.len() * 12;
    let uv_bytes = if has_uv { mesh.uvs.len() * 8 } else { 0 };
    let total_bin = idx_bytes + pos_bytes + norm_bytes + uv_bytes;
    let bin_pad = (4 - (total_bin % 4)) % 4;
    let bin_chunk_len = total_bin + bin_pad;

    let mut bin = Vec::with_capacity(bin_chunk_len);
    for &i in &mesh.indices {
        bin.extend_from_slice(&i.to_le_bytes());
    }
    for p in &mesh.positions {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    for n in &mesh.normals {
        for c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    if has_uv {
        for uv in &mesh.uvs {
            for c in uv {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    bin.resize(bin_chunk_len, 0u8);

    let pos_off = idx_bytes;
    let norm_off = pos_off + pos_bytes;
    let uv_off = norm_off + norm_bytes;
    let name = json_escape(if mesh.name.is_empty() { "mesh" } else { &mesh.name });
    let double_sided = if mesh.closed { "false" } else { "true" };

    let mut buffer_views = format!(
        r#"{{"buffer":0,"byteOffset":0,"byteLength":{idx_bytes},"target":34963}},{{"buffer":0,"byteOffset":{pos_off},"byteLength":{pos_bytes},"target":34962}},{{"buffer":0,"byteOffset":{norm_off},"byteLength":{norm_bytes},"target":34962}}"#
    );
    let mut accessors = format!(
        r#"{{"bufferView":0,"componentType":5125,"count":{},"type":"SCALAR"}},{{"bufferView":1,"componentType":5126,"count":{},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}},{{"bufferView":2,"componentType":5126,"count":{},"type":"VEC3"}}"#,
        mesh.indices.len(),
        mesh.positions.len(),
        min_p[0],
        min_p[1],
        min_p[2],
        max_p[0],
        max_p[1],
        max_p[2],
        mesh.normals.len(),
    );
    let attrs = if has_uv {
        write!(buffer_views, r#",{{"buffer":0,"byteOffset":{uv_off},"byteLength":{uv_bytes},"target":34962}}"#).unwrap();
        write!(accessors, r#",{{"bufferView":3,"componentType":5126,"count":{},"type":"VEC2"}}"#, mesh.uvs.len()).unwrap();
        r#""POSITION":1,"NORMAL":2,"TEXCOORD_0":3"#
    } else {
        r#""POSITION":1,"NORMAL":2"#
    };

    let mut json = format!(
        r#"{{"asset":{{"version":"2.0","generator":"ax-geom"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"name":"{name}","mesh":0}}],"materials":[{{"name":"default","pbrMetallicRoughness":{{"baseColorFactor":[0.8,0.8,0.8,1.0],"metallicFactor":0.0,"roughnessFactor":0.65}},"doubleSided":{double_sided}}}],"meshes":[{{"name":"{name}","primitives":[{{"attributes":{{{attrs}}},"indices":0,"material":0}}]}}],"buffers":[{{"byteLength":{total_bin}}}],"bufferViews":[{buffer_views}],"accessors":[{accessors}]}}"#
    );
    while json.len() % 4 != 0 {
        json.push(' ');
    }
    let json_bytes = json.as_bytes();
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    if total_len > u32::MAX as usize {
        return Err("GLB exceeds 4 GiB binary format limit".into());
    }

    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(&0x4654_6C67u32.to_le_bytes()); // "glTF"
    glb.extend_from_slice(&2u32.to_le_bytes()); // version 2
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes()); // "JSON"
    glb.extend_from_slice(json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes()); // "BIN\0"
    glb.extend_from_slice(&bin);
    Ok(glb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::{build_mesh, BuildOptions};
    use ax_lang::source::Source;

    #[test]
    fn builds_solid_and_exports_valid_glb_and_obj() {
        let src = Source::plain(
            "module ball\n\
             dial r = 40\n\
             func body(p vec3) float { return length(p) - r }\n\
             mesh result = solid(body, -50, -50, -50, 50, 50, 50)\n",
        )
        .unwrap();
        let mesh = build_mesh(&src, &BuildOptions { fine: Some(4.0), ..Default::default() }).unwrap();
        assert!(mesh.closed && mesh.triangle_count() > 200);
        let obj = write_obj(&mesh);
        assert!(obj.contains("v ") && obj.contains("vn ") && obj.contains("f "));
        let glb = write_glb(&mesh).unwrap();
        assert_eq!(&glb[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes(glb[4..8].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(glb[8..12].try_into().unwrap()) as usize, glb.len());
        let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
        assert_eq!(&glb[16..20], b"JSON");
        let json_str = std::str::from_utf8(&glb[20..20 + json_len]).unwrap();
        assert!(json_str.contains(r#""version":"2.0""#) && json_str.contains(r#""POSITION":1"#));
        let bin_off = 20 + json_len;
        assert_eq!(&glb[bin_off + 4..bin_off + 8], b"BIN\0");
    }

    #[test]
    fn builds_fern_example_directly_without_axiom_matter() {
        let fern = include_str!("../../../examples/fern.ax");
        let src = Source::plain(fern).unwrap();
        let mesh = build_mesh(&src, &BuildOptions::default()).unwrap();
        assert_eq!(mesh.triangle_count(), 36_640);
        assert!(mesh.closed, "fern mesh should be watertight");
        assert!(
            mesh.vertex_count() < mesh.triangle_count(),
            "welded crease-split mesh should share smooth vertices (got {} verts for {} tris)",
            mesh.vertex_count(),
            mesh.triangle_count()
        );
        let glb = write_glb(&mesh).unwrap();
        assert_eq!(&glb[0..4], b"glTF");
        assert!(glb.len() > 100_000);
    }
}
