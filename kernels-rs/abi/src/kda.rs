//! The KDA layers' kernels (list.rs's KDA family): the convolution and its windows, the prefill scan, the lanes'
//! scan and what a lane keeps; and Gated DeltaNet's gates, whose layers take the others as they are.

use core::mem::offset_of;

/// `kda_conv_f32` / `kda_conv_f16(qkv, state, w, y, ch)`: ggml's causal depthwise convolution over KDA's q|k|v
/// (d_conv 4) with its fused silu, bit for bit, reading the window in place: the stored state [3, ch] then q|k|v
/// [ch, rows] (channel fastest, f32 or the dense GEMM's f16) into y [ch, rows]. Grid (ceil(ch / BLOCK), rows).
/// `kda_keep_f32` / `kda_keep_f16(qkv, state, y, ch, end)`: the window's three positions from `end` into y [3, ch], the
/// state to store; grid ceil(ch / BLOCK).
/// `kda_conv_win(win, w, y, ch)`: the same convolution over windows already gathered, for the batched decode
/// (`kda_win`: per row its four positions, win [4, ch, rows] contiguous), ggml's short-sequence kernel for one-token
/// sequences, bit for bit; y [ch, rows]; grid (ceil(ch / BLOCK), rows).
pub mod kda_conv {
    pub const NAMES: [&[u8]; 2] = [b"kda_conv_f32\0", b"kda_conv_f16\0"];
    pub const NAME_WIN: &[u8] = b"kda_conv_win\0";
    pub const KEEP_NAMES: [&[u8]; 2] = [b"kda_keep_f32\0", b"kda_keep_f16\0"];
    pub const D_CONV: u32 = 4;
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
}

/// `gdn_scan(q, k, v, g, beta, state, out, heads, rows, sq1, sq2, sv1, sv2, sb1, sb2, scale, kslots)`: the KDA prefill
/// scan as the tiled kernel of this project's ggml fork computes it, bit for bit, into ggml's packed layout (scores
/// [128 · heads, rows], then max(kslots, 1) states of 128 · 128 · heads). Grid (heads, 128 / (WARPS · COLS)), WARPS
/// waves a block, LDS for TT rows of q, k and the gate (128 each), the block's v columns and beta.
pub mod gdn_scan {
    pub const NAME: &[u8] = b"gdn_scan\0";
    pub const WARPS: usize = 8;
    pub const COLS: usize = 8;
    pub const TT: usize = 16;
    pub const BLOCK: u32 = (WARPS * 32) as u32;
    pub const LDS_BYTES: u32 = ((3 * TT * 128 + TT * WARPS * COLS + TT) * 4) as u32;
    pub const fn blocks_per_head() -> u32 { (128 / (WARPS * COLS)) as u32 }
}

/// `gdn_gate(x, dt_bias, a, b, y, heads, rows, head_dim, x_stride, b_stride)`: Gated DeltaNet's two gates, in the form
/// that the scans read. y[0..head_dim · heads · rows] is the decay gate, one value a head, written for each of the
/// head's channels: `a[h]` · softplus(`x[r · x_stride + h]` + `dt_bias[h]`), where `a[h]` is −exp of the layer's
/// `A_log`; the scan takes its exp. The heads · rows floats after it are beta, sigmoid(`b[r · b_stride + h]`). x and b
/// are read at their row strides, so both may be columns of one product. One element per thread.
pub mod gdn_gate {
    pub const NAME: &[u8] = b"gdn_gate\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    /// The blocks for `n` elements, both gates together.
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}

/// One entry of a KDA descriptor: `rows` rows from `row0` on are `lane`'s, their planes from `plane0` on; no rows, an
/// idle entry. Four i32 in this order, as the kernels read them (`kda_scan`, `kda_win`, `kda_put`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct KdaEntry { pub lane: i32, pub row0: i32, pub rows: i32, pub plane0: i32 }

const _: () = assert!(size_of::<KdaEntry>() == 4 * kda_scan::DESC && align_of::<KdaEntry>() == 4);
const _: () = assert!(offset_of!(KdaEntry, lane) == 0 && offset_of!(KdaEntry, row0) == 4
                      && offset_of!(KdaEntry, rows) == 8 && offset_of!(KdaEntry, plane0) == 12);

/// `kda_scan(q, k, v, g, beta, state, planes, scores, desc, n_head, lane_stride, scale[, variant])`: the gated
/// delta-net scan of the KDA layers per lane (kernels-rs/gpu/src/kda.rs). q, k, v, g are
/// [HEAD_DIM, n_head, rows], beta [n_head, rows], scores [HEAD_DIM, n_head, rows]; `state` holds the lanes' states,
/// lane L at `L * lane_stride` elements, each [HEAD_DIM, HEAD_DIM, n_head] with a column contiguous; `planes` holds
/// states of that shape back to back. `desc` is ENTRIES rows of four i32: the entry's lane, its first row, its row
/// count (0: the entry is idle) and its first plane -- the state after its row t < n-1 goes to plane `first + t`, the
/// state after its last row back in place. One block of BLOCK threads per (entry, head, four columns): a wave a column.
pub mod kda_scan {
    pub const NAME: &[u8] = b"kda_scan\0";
    pub const NAME_MUTANT: &[u8] = b"kda_scan_mutant\0";
    pub const HEAD_DIM: usize = 128;
    pub const WAVE: u32 = 32;
    pub const BLOCK: u32 = 128;
    /// column groups a head: HEAD_DIM columns, BLOCK / WAVE of them a block
    pub const GROUPS: u32 = HEAD_DIM as u32 / (BLOCK / WAVE);
    pub const ENTRIES: usize = 8;
    pub const DESC: usize = 4;
    pub const LDS_BYTES: u32 = 0;
    /// the launch grid for `entries` descriptor entries of `n_head` heads: (column group, head, entry). Three ids, so a
    /// block divides nothing to find its place (ggml's kernel is launched the same way), and the column group is the
    /// fastest, so neighbouring blocks work on neighbouring memory of one head's state
    pub const fn grid(entries: u32, n_head: u32) -> (u32, u32, u32) { (GROUPS, n_head, entries) }
    const _: () = assert!(HEAD_DIM % WAVE as usize == 0 && HEAD_DIM / WAVE as usize == 4 && BLOCK % WAVE == 0);
}

/// `kda_win(conv_in, qkv, win, desc, rows, chans, d_conv, entries)`: the convolution's input for rows of several lanes.
/// `conv_in` is `[d_conv, chans, rows]`, a one-token sequence per row: the row's own q|k|v last, before it the
/// `d_conv - 1` inputs that precede the row in its lane -- earlier rows of the same descriptor entry, then the lane's
/// stored window (`win`, `[d_conv - 1, chans, lanes]`, oldest first). Bytes only: ggml's own convolution reads the
/// result. A row no entry names is not written. One thread per (row, channel).
pub mod kda_win {
    pub const NAME: &[u8] = b"kda_win\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(rows: u32, chans: u32) -> u32 { (rows * chans).div_ceil(BLOCK) }
}

/// `kda_put(win, state, planes, conv_in, desc, chans, d_conv, state_len, restore)`: what a lane keeps after its rows.
/// Per descriptor entry `(lane, row0, n, plane0)` with n > 0: the lane's window becomes the last `d_conv - 1` inputs
/// as of row `row0 + n - 1` (from `kda_win`'s `conv_in`); with `restore`, the lane's state also becomes plane
/// `plane0 + n - 1` -- the state after that row. So the store after a scan takes the scan's descriptor, and a rollback
/// takes it with n set to the rows a lane keeps (an entry that keeps everything is idle: n = 0). Copies only.
/// Blocks per entry: the window's, then (restore) the state's.
pub mod kda_put {
    pub const NAME: &[u8] = b"kda_put\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn win_blocks(chans: u32) -> u32 { chans.div_ceil(BLOCK) }
    pub const fn blocks(chans: u32, state_len: u32, restore: bool) -> u32 {
        win_blocks(chans) + if restore { state_len.div_ceil(BLOCK) } else { 0 }
    }
    pub const fn grid(entries: u32, chans: u32, state_len: u32, restore: bool) -> u32 { entries * blocks(chans, state_len, restore) }
}
