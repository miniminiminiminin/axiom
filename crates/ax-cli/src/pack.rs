//! Bundle a `.ax` module and its transitive `use` dependencies into a single standalone `.ax` file.
use ax_lang::source::{Shelf, Source};

/// Result of `ax pack`.
#[derive(Clone, Debug)]
pub struct Packed {
    /// Modules included in dependency order (root first).
    pub modules: Vec<String>,
    /// Number of live dials present in the packed output.
    pub dials: usize,
    /// Self-contained `.ax` source text (or lowered form if `lowered` was requested).
    pub text: String,
}

/// Bundle `name` and all transitive `use` dependencies from `shelf`.
/// - When `lowered` is false: preserves human-readable `.ax` source, live dials, and steps (`Source::bundle`).
/// - When `lowered` is true: emits the flat lowered single-file representation (`Source::compose` with `dials` applied).
pub fn pack(name: &str, text: &str, shelf: Shelf, dials: &[(String, Vec<f32>)], lowered: bool) -> Result<Packed, String> {
    if lowered {
        let src = Source::compose(name, text, shelf, dials)?;
        let faults = src.faults();
        if !faults.is_empty() {
            return Err(faults.join("\n"));
        }
        return Ok(Packed {
            modules: src.files,
            dials: src.dials.len(),
            text: src.text,
        });
    }
    if !dials.is_empty() {
        return Err("dial overrides require `--lowered` when packing (without `--lowered`, dials stay live in the packed .ax)".into());
    }
    let (modules, bundled) = Source::bundle(name, text, shelf)?;
    let verified = Source::compose(name, &bundled, &|_| None, &[])?;
    let faults = verified.faults();
    if !faults.is_empty() {
        return Err(faults.join("\n"));
    }
    Ok(Packed {
        modules,
        dials: verified.dials.len(),
        text: bundled,
    })
}
