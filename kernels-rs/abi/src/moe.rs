//! The MoE kernels (list.rs's MoE family): the router and the combine; the experts' GEMMs are EXL3's.

/// `moe_router_ids` / `moe_router_w(logits, bias, out, n_used, clamp, scale)`: ggml's fused top-k routing
/// (`topk_moe_cuda<288, true>`, sigmoid gating, normalized) bit for bit: per token (one wave, grid = tokens) logits F32
/// `[EXPERTS]` → the chosen experts I32 `[n_used]` (`_ids`) or their weights F32 `[n_used]` (`_w`), contiguous. n_used
/// ≤ 32. The same selection runs in both; a graph node has one output.
pub mod moe_router {
    pub const NAMES: [&[u8]; 2] = [b"moe_router_ids\0", b"moe_router_w\0"];
    pub const EXPERTS: u32 = 288;
    pub const EPT: usize = 9;
    pub const BLOCK: u32 = 32;
    pub const LDS_BYTES: u32 = 0;
}

/// `moe_combine(d, w, s, y, n_embd, n_used, n)`: ggml's mul of the experts' outputs d [n_embd, n_used, rows] by their
/// weights w [n_used, rows], its add chain over them in order and the shared expert s [n_embd, rows] (null: none) after,
/// bit for bit, into y [n_embd, rows]; n = n_embd · rows, one element per thread.
pub mod moe_combine {
    pub const NAME: &[u8] = b"moe_combine\0";
    pub const BLOCK: u32 = 256;
    pub const LDS_BYTES: u32 = 0;
    pub const fn grid(n: u32) -> u32 { n.div_ceil(BLOCK) }
}
