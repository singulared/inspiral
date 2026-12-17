// Portions derived from ggml (MIT); see kernels-rs/ORIGINS.md and kernels-rs/licenses/.
//! Selection primitives for the indexer's top-k, held to ggml's order: past 1,024 pools rocPRIM's
//! stable radix order — a strict total order once the index breaks ties, so any exact top-k under
//! `rank` reproduces it — and up to 1,024 ggml's bitonic network, whose tie order only the network
//! itself reproduces.

use core::arch::amdgpu::{ballot, mbcnt_lo, readlane_u32};
use core::sync::atomic::{AtomicU32, Ordering};

use crate::gpu::sync_threads;

/// rocPRIM's radix key for a float (type_traits.hpp): −0 read as +0, then the flip under which
/// unsigned order is float order.
#[inline(always)]
pub fn order_key(x: f32) -> u32 {
    let b = x.to_bits();
    let b = if b == 0x8000_0000 { 0 } else { b };
    if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 }
}

/// (score, index) as one word under which larger is rocPRIM's descending order: the key, then the
/// lower index. Distinct for distinct indices, so the order is total.
#[inline(always)]
pub fn rank(x: f32, idx: u32) -> u64 {
    ((order_key(x) as u64) << 32) | (!idx) as u64
}

/// The index a rank was made from.
#[inline(always)]
pub fn rank_index(r: u64) -> u32 {
    !(r as u32)
}

/// ggml's descending bitonic argsort (argsort.cu:173-221) of one row of `n` <= 1024 scores `x`, into
/// `d` (np = n.next_power_of_two() slots; both pointers into LDS). Every thread of the block calls
/// it: the stages are separated by barriers. Thread `tid` owns the pairs (col, col ^ j) for col =
/// tid, tid + block, ... — one stage's pairs are disjoint, so this is the kernel's parallel step
/// whatever the block size. The compares are strict, as ggml's: equal scores never swap, and a
/// padding index (>= n) ranks below every score. `MUTANT` swaps equal scores too — a
/// control for the per-operation tests, never production.
#[inline(always)]
pub unsafe fn ggml_argsort_desc<const MUTANT: bool>(d: *mut u32, x: *const f32, n: u32, tid: u32, block: u32) {
    let np = n.next_power_of_two();
    let mut col = tid;
    while col < np { unsafe { *d.add(col as usize) = col }; col += block; }
    sync_threads();
    let mut k = 2;
    while k <= np {
        let mut j = k / 2;
        while j > 0 {
            let mut col = tid;
            while col < np {
                let ixj = col ^ j;
                if ixj > col {
                    let (a, b) = unsafe { (*d.add(col as usize), *d.add(ixj as usize)) };
                    let (xa, xb) = if a < n && b < n { unsafe { (*x.add(a as usize), *x.add(b as usize)) } } else { (0.0, 0.0) };
                    let lt = if MUTANT { xa <= xb } else { xa < xb };
                    let gt = if MUTANT { xa >= xb } else { xa > xb };
                    let swap = if col & k == 0 { a >= n || (b < n && lt) } else { b >= n || (a < n && gt) };
                    if swap { unsafe { *d.add(col as usize) = b; *d.add(ixj as usize) = a; } }
                }
                col += block;
            }
            sync_threads();
            j /= 2;
        }
        k *= 2;
    }
}

/// Sort `np` (a power of two) distinct ranks in LDS, largest first. Distinct keys have one sorted
/// order, so the network's tie behaviour cannot matter here; it is the merge step of the streaming
/// top-k. Same calling convention as `ggml_argsort_desc`.
#[inline(always)]
pub unsafe fn sort_desc_u64(r: *mut u64, np: u32, tid: u32, block: u32) {
    let mut k = 2;
    while k <= np {
        let mut j = k / 2;
        while j > 0 {
            let mut i = tid;
            while i < np {
                let ixj = i ^ j;
                if ixj > i {
                    let (a, b) = unsafe { (*r.add(i as usize), *r.add(ixj as usize)) };
                    if (i & k == 0 && a < b) || (i & k != 0 && a > b) {
                        unsafe { *r.add(i as usize) = b; *r.add(ixj as usize) = a; }
                    }
                }
                i += block;
            }
            sync_threads();
            j /= 2;
        }
        k *= 2;
    }
}

/// Wave-level stream compaction: the lanes with `keep` take consecutive slots from `*count` on —
/// in lane order within a wave, waves in whatever order their atomics land — and get their slot;
/// the others get u32::MAX. One atomic per wave, by lane 0, its base broadcast with readlane. Every
/// lane of the wave must call it (it reads lane 0).
#[inline(always)]
pub unsafe fn compact(keep: bool, count: *mut u32) -> u32 {
    let mask = ballot(keep) as u32;               // wave32: the upper half is zero
    let below = mbcnt_lo(mask, 0);                // kept lanes below this one
    let lane = mbcnt_lo(u32::MAX, 0);
    let mut base = 0;
    if lane == 0 && mask != 0 {
        base = unsafe { AtomicU32::from_ptr(count) }.fetch_add(mask.count_ones(), Ordering::Relaxed);
    }
    let base = unsafe { readlane_u32(base, 0) };
    if keep { base + below } else { u32::MAX }
}

/// Count every lane with `take` into `hist[bin]`, one atomic per distinct bin in the wave: neighbouring
/// scores share their high bits, so a radix pass's lanes mostly hit the same bin, and an atomic per
/// lane would queue 32 deep on one LDS address. The lowest pending lane's bin is broadcast, all lanes
/// in it are counted by one ballot and added by that lane; repeat until no lane is pending. Every lane
/// of the wave must call it (the loop runs on wave-uniform ballots).
#[inline(always)]
pub unsafe fn hist_add(hist: *mut u32, bin: u32, take: bool) {
    let lane = mbcnt_lo(u32::MAX, 0);
    let mut pending = take;
    loop {
        let active = ballot(pending) as u32;
        if active == 0 { break; }
        let leader = active.trailing_zeros();
        let b = unsafe { readlane_u32(bin, leader) };
        let mine = pending && bin == b;
        let peers = ballot(mine) as u32;
        if lane == leader {
            unsafe { AtomicU32::from_ptr(hist.add(b as usize)) }.fetch_add(peers.count_ones(), Ordering::Relaxed);
        }
        if mine { pending = false; }
    }
}

/// This lane's rank among the wave's lanes with `flag`, and how many lanes of the wave have it.
#[inline(always)]
pub fn wave_rank(flag: bool) -> (u32, u32) {
    let m = ballot(flag) as u32;
    (mbcnt_lo(m, 0), m.count_ones())
}
