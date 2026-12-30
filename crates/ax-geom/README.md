# ax-geom

Formula-driven 3D geometry evaluator and lightweight mesh exporter built on `ax-lang` and `ax-space`.

## Capabilities

- Evaluates implicit `solid` signed-distance fields via `ax-space` (interval/region empty-box culling, sharp-edge QEF, adaptive curvature refinement, and hybrid `FUNC_on(p, mesh)` composition of sheets inside solids).
- Evaluates `sheet`, `warp`, `join`, `spread`, and indexed `mesh(points, triangles)` pipelines via `ax-lang::run::Module`, welding coincident vertices, orienting closed shells outward, preserving single-sheet `(u, v)` coordinates, and splitting normals across creases.
- Evaluates `places` point clouds (`Spot`).
- Exports Wavefront `.obj` and spec-compliant binary glTF 2.0 `.glb` (metres, Y-up, `POSITION`, `NORMAL`, optional `TEXCOORD_0`, `indices`, `doubleSided` for open surfaces) with zero external serialization dependencies.
