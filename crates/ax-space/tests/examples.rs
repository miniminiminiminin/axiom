//! Verify that the bundled standalone solid and hybrid-sheet examples mesh cleanly and remain watertight.
use ax_lang::source::Source;
use ax_space::{mesh::Mesh, Detail, Field};
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().to_path_buf()
}

fn shelf(name: &str) -> Option<String> {
    ["stdlib", "examples"]
        .iter()
        .find_map(|d| std::fs::read_to_string(root().join(d).join(format!("{name}.ax"))).ok())
}

#[test]
fn bundled_crag_example_meshes_closed_and_accurate() {
    let s = Source::gather("crag", &shelf, &[]).unwrap();
    assert!(s.faults().is_empty(), "{:?}", s.faults());
    let f = Field::of(&s, None).unwrap();
    let m = Mesh::of(&f, Detail::within(4.0, 0.4)).unwrap();
    let w = m.whole();
    assert!(w.sewn() && !m.is_empty(), "{w:?}");
    assert!(m.off(&f).mean < 0.25);
}
