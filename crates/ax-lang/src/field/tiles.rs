//! What a formula of a shape can come to in a box of space, and edges that several cells speak of, each found once. Whoever looks for the skin of a shape is space/.
use crate::field::{cpu::Machine, Program};

/// What every instruction can come to, for the processor and for a card. The proofs of region.rs stand on it.
#[path = "interval.rs"]
pub mod interval;
/// A formula that is shortened box within box, with its slopes, and laid out for many places at once. What walks through space (space/) asks there.
#[path = "region.rs"]
pub mod region;

type Res<T> = Result<T, String>;

/// What the numbers of a formula come of, once it is told as instructions: whoever keeps some on the disk keeps these with them, or a mended fault is served for ever.
pub const TEXTS: [&str; 5] = [include_str!("cpu.rs"), include_str!("wide.rs"), include_str!("tape.rs"), include_str!("interval.rs"), include_str!("region.rs")];

/// Start point in x-major order (point counts, not cell counts), then positive axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Edge(pub u64, pub u8);

pub struct Unique<T> {
    pub keys: Vec<T>,
    pub first: Vec<usize>,
    pub inverse: Vec<usize>,
}

/// Exact integer keys. Sorting equal rows by their original index makes the representative stable.
pub fn unique<T: Copy + Ord>(rows: &[T]) -> Unique<T> {
    let mut order: Vec<_> = (0..rows.len()).collect();
    order.sort_unstable_by_key(|&i| (rows[i], i));
    let (mut keys, mut first, mut inverse) = (Vec::new(), Vec::new(), vec![0; rows.len()]);
    for i in order {
        if keys.last() != Some(&rows[i]) {
            keys.push(rows[i]);
            first.push(i);
        }
        inverse[i] = keys.len() - 1;
    }
    Unique { keys, first, inverse }
}

fn check(p: &Program) -> Res<()> {
    if p.inputs.iter().try_fold(0usize, |n, (_, w)| n.checked_add(*w)) != Some(3) || p.outputs.len() != 1 {
        return Err("a surface needs three input components and one output".into());
    }
    // Validate before tape::trim, which expects a well-formed register graph.
    Machine::<1>::default().eval(p, &[0.; 3])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_keys_and_inverse_keep_the_first_row() {
        let big = 1u64 << 60;
        let rows = [Edge(big + 1, 0), Edge(big, 2), Edge(big, 0), Edge(big, 2), Edge(big + 1, 0)];
        let u = unique(&rows);
        assert_eq!(u.keys, [Edge(big, 0), Edge(big, 2), Edge(big + 1, 0)]);
        assert_eq!(u.first, [2, 1, 0]);
        for (k, &j) in u.inverse.iter().enumerate() {
            assert_eq!(rows[k], u.keys[j]);
        }
        assert!(unique::<Edge>(&[]).inverse.is_empty());
    }
}
