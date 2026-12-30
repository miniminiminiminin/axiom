//! Space told by a formula. One `func body(p vec3) float` of an `.ax` module is asked which side a place is on and for its skin at any fineness, sharp where the formula has an
//! edge, with the way it looks there, and with what is thinner than its cells looked for and found.
//!
//! The way of it, from the bottom up:
//!  - ax-lang/src/field/interval.rs, region.rs: what a formula can come to in a box, how steep it can be there, and the shorter formula that is left.
//!  - `field`: a formula with its box and its parts.      - `beside`: drawn sheets and meshes whose distance a formula reads like any number, found by `faces`.
//!  - `block`, `tree`, `weave`: boxes that provably hold no skin are never looked into; the others are sampled, folded together where they are flat, and sewn without a gap.
//!    What has not changed since the last time is taken over (`Tree::from`).      - `mesh`: the skin, and what can be said of it.
//!
//! Millimetres for things, y up, less than 0 inside, as everywhere in `.ax`.
pub mod beside;
pub mod block;
pub mod faces;
pub mod field;
pub mod grid;
pub mod mesh;
pub mod qef;
pub mod tree;
pub mod weave;

pub use beside::Beside;
pub use field::Field;
pub use law::{On, Ready, Slope};
pub use mesh::Mesh;
pub use tree::{Detail, Tree};

/// The language's side of it, named in one place: if the modules move there, only this line does here.
pub(crate) mod law {
    pub use ax_lang::source::tiles::{
        interval::{On, Range},
        region::{Code, Ready, Registers, Slope, Work, EIGHT, FAR},
    };
}

/// A number for the code that makes a skin: whoever keeps one on the disk keeps this with it, or a mended fault is served for ever.
pub fn revision() -> u64 {
    static OF: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *OF.get_or_init(|| {
        let own = [include_str!("beside.rs"), include_str!("block.rs"), include_str!("faces.rs"), include_str!("field.rs"), include_str!("mesh.rs"), include_str!("qef.rs"), include_str!("tree.rs"), include_str!("weave.rs")];
        own.into_iter().chain(ax_lang::source::tiles::TEXTS).flat_map(str::bytes).fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
    })
}

pub type Res<T> = Result<T, String>;
