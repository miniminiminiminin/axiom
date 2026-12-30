//! Edges of a grid that several cells speak of, found once.
use ax_lang::source::tiles;
pub use ax_lang::source::tiles::{Edge, Unique};
use rayon::prelude::*;

/// `tiles::unique`, on every thread: the keys in their order, of each the first row that says it, and for every row which key it has.
pub fn unique(rows: &[Edge]) -> Unique<Edge> {
    if rows.len() < 20_000 { return tiles::unique(rows) }
    let mut order: Vec<(Edge, u32)> = rows.par_iter().enumerate().map(|(i, e)| (*e, i as u32)).collect();
    order.par_sort_unstable();
    let (mut keys, mut first, mut inverse) = (vec![], vec![], vec![0usize; rows.len()]);
    for (e, i) in order {
        if keys.last() != Some(&e) { keys.push(e); first.push(i as usize) }
        inverse[i as usize] = keys.len() - 1;
    }
    Unique { keys, first, inverse }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edges_are_told_apart_the_same_way_on_many_threads() {
        let rows: Vec<Edge> = (0..60_000u64).map(|i| Edge(i.wrapping_mul(2_654_435_761) % 9_000, (i % 3) as u8)).collect();
        let (a, b) = (unique(&rows), tiles::unique(&rows));
        assert!(a.keys == b.keys && a.first == b.first && a.inverse == b.inverse);
    }
}
