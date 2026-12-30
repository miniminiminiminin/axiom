//! Portable `.ax` module resolver with zero compile-time repository paths.
use std::{
    env, fs,
    path::{Path, PathBuf},
};

/// Resolves `.ax` entry files and transitive `use` modules from portable search directories.
#[derive(Clone, Debug)]
pub struct Resolver {
    dirs: Vec<PathBuf>,
}

impl Resolver {
    /// Build a resolver searching: explicit `-I` dirs, input file dir, cwd, `AX_STDLIB`,
    /// `<exe_dir>/stdlib`, and `<exe_dir>/../stdlib`.
    pub fn new(extra_libs: &[PathBuf], input_dir: Option<&Path>) -> Self {
        let mut dirs: Vec<PathBuf> = Vec::new();
        let mut push_unique = |p: PathBuf| {
            if p.is_dir() && !dirs.iter().any(|existing| existing == &p) {
                dirs.push(p);
            }
        };

        for lib in extra_libs {
            push_unique(lib.clone());
        }
        if let Some(dir) = input_dir {
            push_unique(dir.to_path_buf());
        }
        if let Ok(cwd) = env::current_dir() {
            push_unique(cwd.clone());
            push_unique(cwd.join("stdlib"));
        }
        if let Some(raw) = env::var_os("AX_STDLIB") {
            for p in env::split_paths(&raw) {
                push_unique(p);
            }
        }
        if let Ok(exe) = env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                push_unique(exe_dir.join("stdlib"));
                if let Some(parent) = exe_dir.parent() {
                    push_unique(parent.join("stdlib"));
                }
            }
        }

        Self { dirs }
    }

    /// The active search directories in lookup order.
    pub fn search_dirs(&self) -> &[PathBuf] {
        &self.dirs
    }

    /// Load an entry `.ax` file by filesystem path or bare module name on the search path.
    /// Returns `(module_name, source_text, resolved_path)`.
    pub fn load_entry(&self, target: &str) -> Result<(String, String, PathBuf), String> {
        let path = Path::new(target);
        if path.is_file() {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("module")
                .to_string();
            let text = fs::read_to_string(path).map_err(|e| format!("cannot read `{}`: {e}", path.display()))?;
            return Ok((name, text, path.to_path_buf()));
        }
        if !target.ends_with(".ax") && valid_module_name(target) {
            for dir in &self.dirs {
                let candidate = dir.join(format!("{target}.ax"));
                if candidate.is_file() {
                    let text = fs::read_to_string(&candidate)
                        .map_err(|e| format!("cannot read `{}`: {e}", candidate.display()))?;
                    return Ok((target.to_string(), text, candidate));
                }
            }
        }
        let searched = if self.dirs.is_empty() {
            "(no search directories found)".to_string()
        } else {
            self.dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
        };
        Err(format!("cannot find `.ax` file or module `{target}` (searched: {searched})"))
    }

    /// Read a `use`-imported module by bare name from the active search directories.
    pub fn read_module(&self, name: &str) -> Option<String> {
        if !valid_module_name(name) {
            return None;
        }
        let filename = format!("{name}.ax");
        for dir in &self.dirs {
            let candidate = dir.join(&filename);
            if let Ok(text) = fs::read_to_string(&candidate) {
                return Some(text);
            }
        }
        None
    }
}

fn valid_module_name(name: &str) -> bool {
    !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-'))
}
