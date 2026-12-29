//! A plan's scratch layout: an offset in the plan's buffer for every tensor the plan owns, from when each is live --
//! the job ggml's graph allocator does -- and a check, independent of the packing, that no two tensors live at the same
//! time share a byte. Pure: no device, no ggml; the recorder makes the `Life`s (rec.rs's `lives`).

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

/// One tensor a plan owns: its bytes (already a multiple of the alignment) and the launches it is live through, both
/// inclusive, in the tape's order. A launch reads its sources before any later launch runs, so two tensors whose
/// spans do not meet may share memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Life {
    pub size: usize,
    pub from: u32,
    pub to: u32,
}

impl Life {
    fn meets(&self, o: &Life) -> bool { self.from <= o.to && o.from <= self.to }
}

/// Where each tensor goes (`offsets[i]` for `lives[i]`) and the bytes the plan needs.
#[derive(Debug, Default)]
pub struct Layout {
    pub offsets: Vec<usize>,
    pub need: usize,
}

/// `pack_into`'s and `check_with`'s working memory, kept between calls: laying a prefill chunk out then makes no host
/// block of 64 KiB or more once these have grown to the worst chunk at startup. Only the check's tree makes small nodes
/// as it goes.
#[derive(Default)]
pub struct Bufs {
    order: Vec<usize>,
    placed: Vec<(usize, usize, u32)>,
    by_from: Vec<usize>,
    live: BTreeMap<usize, usize>,
    ends: BinaryHeap<Reverse<(u32, usize)>>,
}

/// `pack_into` in fresh memory.
#[cfg(test)]
pub fn pack(lives: &[Life]) -> Layout {
    let mut lay = Layout::default();
    pack_into(lives, &mut lay, &mut Bufs::default());
    lay
}

/// Place `lives` into `lay`, in `b`'s memory: the largest first, then the earliest, then by index (a fixed order, so
/// one plan always gets one layout); each at the lowest offset where it overlaps no tensor already placed that is live
/// at the same time. Offsets are sums of sizes, so they keep the sizes' alignment. The placed tensors are kept in one
/// list by offset and walked from the bottom, past those not live at the same time, until a gap fits: the choices of a
/// scan of every placed tensor sorted by offset (`tests::pack_scan`), without a sort per tensor. The index settles
/// every tie, so an unstable sort gives the same order and needs no scratch space.
pub fn pack_into(lives: &[Life], lay: &mut Layout, b: &mut Bufs) {
    let order = &mut b.order;
    order.clear();
    order.extend(0..lives.len());
    order.sort_unstable_by(|&a, &b| {
        lives[b].size.cmp(&lives[a].size).then(lives[a].from.cmp(&lives[b].from)).then(a.cmp(&b))
    });
    let offsets = &mut lay.offsets;
    offsets.clear();
    offsets.resize(lives.len(), 0);
    let placed = &mut b.placed;
    placed.clear();
    let mut need = 0;
    for &i in order.iter() {
        let l = lives[i];
        if l.size == 0 { continue; }
        let mut at = 0;
        for &(lo, hi, j) in placed.iter() {
            if !lives[j as usize].meets(&l) { continue; }
            if lo >= at + l.size { break; }
            at = at.max(hi);
        }
        offsets[i] = at;
        need = need.max(at + l.size);
        let k = placed.partition_point(|&(lo, hi, _)| (lo, hi) < (at, at + l.size));
        placed.insert(k, (at, at + l.size, i as u32));
    }
    lay.need = need;
}

/// `check_with` in fresh memory.
#[cfg(test)]
pub fn check(lives: &[Life], layout: &Layout) -> Result<(), String> {
    check_with(lives, layout, &mut Bufs::default())
}

/// In `b`'s memory: every two tensors live at the same time occupy disjoint bytes, and every tensor fits in `need`. A
/// sweep over the launches: the tensors live at each are kept by offset, and they never overlap one another (each was
/// checked when it joined), so a new one need only be checked against its two neighbours by offset.
pub fn check_with(lives: &[Life], layout: &Layout, b: &mut Bufs) -> Result<(), String> {
    let o = &layout.offsets;
    if o.len() != lives.len() { return Err(format!("layout: {} offsets for {} tensors", o.len(), lives.len())); }
    let by_from = &mut b.by_from;
    by_from.clear();
    by_from.extend((0..lives.len()).filter(|&i| lives[i].size > 0));
    by_from.sort_unstable_by_key(|&i| (lives[i].from, i));
    let live = &mut b.live; // offset -> tensor
    live.clear();
    let ends = &mut b.ends; // (to, tensor), the earliest end first
    ends.clear();
    for &i in by_from.iter() {
        let (lo, hi) = (o[i], o[i] + lives[i].size);
        if hi > layout.need { return Err(format!("layout: tensor {i} ends at {hi} past the need {}", layout.need)); }
        while let Some(&Reverse((to, j))) = ends.peek() {
            if to >= lives[i].from { break; }
            ends.pop();
            live.remove(&o[j]);
        }
        let clash = |j: usize| format!("layout: tensors {i} {:?} at {lo}..{hi} and {j} {:?} at {}..{} overlap while both live",
                                       lives[i], lives[j], o[j], o[j] + lives[j].size);
        if let Some((&lo_b, &j)) = live.range(..=lo).next_back() { if lo_b + lives[j].size > lo { return Err(clash(j)); } }
        if let Some((_, &j)) = live.range(lo..).next() { if o[j] < hi { return Err(clash(j)); } }
        live.insert(lo, i);
        ends.push(Reverse((lives[i].to, i)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l(size: usize, from: u32, to: u32) -> Life { Life { size, from, to } }

    /// The first version: every placed tensor scanned for each new one. `pack` must choose exactly what it chooses.
    fn pack_scan(lives: &[Life]) -> Layout {
        let mut order: Vec<usize> = (0..lives.len()).collect();
        order.sort_by(|&a, &b| lives[b].size.cmp(&lives[a].size).then(lives[a].from.cmp(&lives[b].from)).then(a.cmp(&b)));
        let mut offsets = vec![0usize; lives.len()];
        let mut placed: Vec<usize> = Vec::with_capacity(lives.len());
        let mut busy: Vec<(usize, usize)> = Vec::new();
        let mut need = 0;
        for &i in &order {
            let l = lives[i];
            if l.size > 0 {
                busy.clear();
                busy.extend(placed.iter().filter(|&&j| lives[j].meets(&l)).map(|&j| (offsets[j], offsets[j] + lives[j].size)));
                busy.sort_unstable();
                let mut at = 0;
                for &(lo, hi) in &busy {
                    if lo >= at + l.size { break; }
                    at = at.max(hi);
                }
                offsets[i] = at;
                need = need.max(at + l.size);
            }
            placed.push(i);
        }
        Layout { offsets, need }
    }

    #[test]
    fn the_walk_chooses_what_the_scan_chooses() {
        // plan-like lives: many short spans, some to the end, sizes of a few alignments, a few large
        for seed in 0..20u64 {
            let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let mut next = || { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 33) as u32 };
            let n_ops = 400 + next() % 3000;
            let lives: Vec<Life> = (0..3400).map(|_| {
                let from = next() % n_ops;
                let len = match next() % 10 { 0 => n_ops, 1..=2 => next() % 200, _ => next() % 8 };
                let size = 256 * (match next() % 20 { 0 => 4096, 1..=3 => 64 + next() % 512, _ => 1 + next() % 16 } as usize);
                l(if next() % 50 == 0 { 0 } else { size }, from, (from + len).min(n_ops - 1))
            }).collect();
            let (a, b) = (pack(&lives), pack_scan(&lives));
            assert_eq!(a.offsets, b.offsets, "seed {seed}");
            assert_eq!(a.need, b.need);
            check(&lives, &a).unwrap();
        }
    }

    #[test]
    fn disjoint_spans_share_memory_and_overlapping_ones_do_not() {
        let lives = [l(256, 0, 1), l(256, 2, 3), l(128, 1, 2)];
        let lay = pack(&lives);
        check(&lives, &lay).unwrap();
        assert_eq!(lay.offsets[0], lay.offsets[1], "spans 0-1 and 2-3 never meet");
        assert_eq!(lay.need, 384);
    }

    #[test]
    fn the_layout_is_a_function_of_the_lives() {
        let lives: Vec<Life> = (0..200u32).map(|i| l(128 * (1 + (i as usize * 7919) % 13), i % 37, i % 37 + (i % 11))).collect();
        let (a, b) = (pack(&lives), pack(&lives));
        assert_eq!(a.offsets, b.offsets);
        check(&lives, &a).unwrap();
    }

    #[test]
    fn the_check_refuses_a_bad_layout() {
        let lives = [l(256, 0, 2), l(256, 1, 3)];
        let bad = Layout { offsets: vec![0, 128], need: 384 };
        assert!(check(&lives, &bad).is_err());
        let short = Layout { offsets: vec![0, 256], need: 384 };
        assert!(check(&lives, &short).is_err());
        // a tensor ending at the step another begins is not dead there
        assert!(check(&[l(256, 0, 1), l(256, 1, 2)], &Layout { offsets: vec![0, 0], need: 256 }).is_err());
    }

    #[test]
    fn a_dead_tensors_place_is_reused() {
        // three long-lived tensors take [0, 768); the short-lived fourth goes after them, and the fifth, live only after
        // the fourth is dead, reuses its place
        let lives = [l(256, 0, 9), l(256, 0, 9), l(256, 0, 9), l(256, 0, 1), l(256, 5, 6)];
        let lay = pack(&lives);
        check(&lives, &lay).unwrap();
        assert_eq!(lay.offsets[4], lay.offsets[3], "the short-lived one's place is free again at 5");
    }

    /// `cargo test --release pack_speed -- --ignored --nocapture`: the two packers' time on a plan-like set
    #[test]
    #[ignore]
    fn pack_speed() {
        let mut x = 7u64;
        let mut next = || { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 33) as u32 };
        let n_ops = 3000;
        let lives: Vec<Life> = (0..3400).map(|_| {
            let from = next() % n_ops;
            let len = match next() % 10 { 0 => n_ops, 1..=2 => next() % 200, _ => next() % 8 };
            l(256 * (1 + next() % 64) as usize, from, (from + len).min(n_ops - 1))
        }).collect();
        let t = std::time::Instant::now();
        for _ in 0..10 { std::hint::black_box(pack_scan(&lives)); }
        let scan = t.elapsed() / 10;
        let t = std::time::Instant::now();
        for _ in 0..10 { std::hint::black_box(pack(&lives)); }
        let walk = t.elapsed() / 10;
        let lay = pack(&lives);
        let t = std::time::Instant::now();
        check(&lives, &lay).unwrap();
        eprintln!("3,400 tensors: scan {scan:?}, walk {walk:?}, check {:?}", t.elapsed());
    }
}
