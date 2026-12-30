//! Formula-based mesh generation, solid proving, placement evaluation, and OBJ/GLB export for `.ax` modules.
pub mod export;
pub mod mesh;

pub use export::{write_glb, write_obj};
pub use mesh::{build_mesh, build_places, list_meshes, list_places, prove_solid, trial_spacing, BuildOptions, Spot, TriMesh};
