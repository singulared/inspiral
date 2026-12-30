//! The recorder: a graph's tensors as its builders make them (`Rec`), and the plan made of them (`Planned`). It works
//! on the host alone: its code holds no unsafe block, names no device and does not depend on ggml.
//!
//! A tensor is a `Desc` -- type, shape and byte strides -- and a `Mem`, where its bytes are: a root the plan places, a
//! view some bytes into a root, a persistent tensor at its own address (`Ext`), or a root of another plan (`Import`).
//! A `Node` adds what makes it (a leaf, a view or a launch, lk.rs's `Lk`), its sources, what its launch does to each of
//! them and to it (`Eff`, `DstEff`), and its name. An `Id` is a node's place in its Rec.
//!
//! Recording: the builders share `&Rec`. Each maker (`leaf`, `input`, the views, `reshape`, `permute`, `cast_f16`,
//! `node`, `external`, `import`) computes its node and pushes it, but `cast_f16` of the same source and `external` and
//! `import` of the same key give back the first node; where ggml would assert, it is an Err and nothing is recorded.
//! `pin`, `out`, `out_i32` and `sink` give a node a role. `clear` forgets the recording and keeps every capacity.
//!
//! Planning: `finish` walks the graph in ggml_build_forward_expand's order from the pins, the outputs and the sinks
//! (`expand`), finds the roots the plan owns and their lives (`lives`), makes the tape, each launch lowered as it is
//! added (`tape`), lays the lives out and checks the layout (layout.rs), records each input's and output's `Slot`, and
//! holds the lives to the tape and the roles (`held_lives`). `finish_ordered` plans exactly the nodes it is given, in
//! their order: such a plan owns nothing and reads the roots of one other plan, its producer. Both refill a `Planned`
//! in place.
//!
//! Linking: a finished tape's addresses are null. `Planned::resolve` puts an owned root at the plan's base plus its
//! offset, an import at the producer's base plus its offset, a persistent tensor at its address and a view at its
//! root's address plus its own offset; at another base it is a move. `Planned::slot` then says where a run copies to
//! and from, and `Rec::place` where any tensor of the recording lies.
//!
//! The size functions follow ggml's, C's integer conversions and Q8_0's blocks included. `nbytes` is an extent, first
//! byte to last, and not the elements' bytes. A view's bound reads its contiguous bytes and not its extent.
//! `alloc_size` adds the padding of a quantized matrix's last row. `permute` takes ne and nb through `int`, as ggml
//! does: an Err where that changes an ne or the stride of a dim whose ne is not 1, and ggml's value where it changes
//! the stride of a dim of 1. These sizes and the strides wrap past 2^64 as C's size_t does, in a debug build as in a
//! release one. A tensor or a view whose contiguous bytes or offset would wrap is an Err (`packed_bytes`,
//! `Desc::view_place`). No real tensor comes near that, or near the 2^63 elements past which C's signed counts are
//! undefined.
//! A stride that `permute` changes to one near 2^64 is a dim of 1's, which `nbytes` counts 0 times (a quantized dim 0
//! once, over its block) and `contiguous` carries on times 1: no product overflows but where a later dim of more than
//! 1 has that same stride, a negative one.
//!
//! Checks a caller turns on (`ExecOpts::checks`): the launches' declared effects against each other (`Rec::effects`),
//! each persistent tensor outside the plans' bytes (`Rec::clear_of`, `Planned::checked`), and each arena entry whole
//! inside exactly one live persistent owner (`Rec::held_in`).
//!
//! The tests hold the sizes, views, names, makers, plans, links and checks to values worked out by hand. plan.rs's
//! tests hold random graphs' recordings and plans to the digests in goldens/dags.tsv, and ops.rs's hold each launch's
//! lowered steps to goldens/steps.tsv (`digests`, `golden`).

use std::cell::{Ref, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt::{self, Debug, Display, Formatter};
use std::io::Write;
use std::iter::once;
use std::num::NonZeroU64;
use std::ops::Deref;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, Ordering};

use super::exec::{Tape, Tensor, NONE};
use super::layout::{self, Bufs, Layout, Life};
use super::lk::{DstEff, Eff, Lk};
use super::mem::Keep;
use super::ops::copy;
use super::tensor::{Ty, T, MAX_SRC};

/// ggml_backend_cuda_buffer_type_get_alignment (ggml-cuda.cu:1021-1025): the HIP buffer type starts every tensor at a
/// multiple of this, so lives rounds each owned size up to one.
pub const ALIGN: usize = 128;

/// MATRIX_ROW_PADDING (ggml-cuda/common.cuh:217): the HIP buffer type pads a quantized matrix's last row to a multiple
/// of this many elements.
const MATRIX_ROW_PADDING: i64 = 512;

/// A tensor's element type, shape and byte strides: ggml's `type`, `ne` and `nb`. A dim the shape does not name is 1.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Desc {
    pub ty: Ty,
    pub ne: [i64; 4],
    pub nb: [usize; 4],
}

/// Where a tensor's bytes lie: `offs` bytes into its root, whose extent (`nbytes`) is `root_bytes`; ggml's `view_offs`
/// and the `ggml_nbytes(view_src)` its view bound reads. A root lies at 0 in itself. A view's root is never a view
/// (ggml.c:1819-1822), so a view of a view lies in its source's root, at the sum of the two offsets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Place {
    pub root_bytes: usize,
    pub offs: usize,
}

impl Place {
    /// A root's own place: at 0 in itself.
    #[cfg(test)]
    pub fn root(d: &Desc) -> Place { Place { root_bytes: d.nbytes(), offs: 0 } }
}

/// The most bytes a tensor may have, and the most the roots of one plan may have together: Rust's own limit for one
/// allocation. Rounding a size up to ALIGN, its padding and a region's slack cannot wrap a size this far below 2^64.
const MOST: usize = isize::MAX as usize;

/// The bytes of a tensor of shape `ne` whose elements lie side by side: ggml_row_size of ne0 times the other dims
/// (ggml.c:1824-1827). ggml's size_t wraps here, and a tensor that wraps passes for a small one. So this is an Err for
/// a dim below 0, for more than MOST bytes, and where a product on the way passes 2^64: ne0's elements before their
/// division by the block, then each dim in turn, a later dim of 0 or not.
fn packed_bytes(ty: Ty, ne: [i64; 4]) -> Result<usize, String> {
    let (size, block) = ty.block();
    let dim = |n: i64| usize::try_from(n).ok();
    let row = dim(ne[0]).and_then(|n| n.checked_mul(size)).map(|b| b / block);
    let all = ne[1..].iter().fold(row, |all, &n| all?.checked_mul(dim(n)?));
    all.filter(|&b| b <= MOST).ok_or_else(|| {
        format!("a {ty:?} tensor of ne {ne:?}: a dim below 0, or bytes that wrap or are more than {MOST}")
    })
}

/// The product of `ne`, None where it is past an i64
fn count(ne: &[i64]) -> Option<i64> { ne.iter().try_fold(1i64, |all, &n| all.checked_mul(n)) }

/// `ne` as 4 dims, those it does not name 1 (ggml_new_tensor_impl's { 1, 1, 1, 1 }, ggml.c:1853).
fn padded(ne: &[i64]) -> [i64; 4] {
    let mut all = [1; 4];
    all[..ne.len()].copy_from_slice(ne);
    all
}

impl Desc {
    /// A fresh tensor of 1 to 4 dims, as ggml_new_tensor_1d..4d make one (ggml_new_tensor_impl, ggml.c:1807-1883).
    pub fn new(ty: Ty, ne: &[i64]) -> Desc {
        assert!((1..=4).contains(&ne.len()), "a tensor of {} dims: ggml_new_tensor_impl asserts 1 to 4", ne.len());
        Desc::fresh(ty, padded(ne))
    }

    /// ggml_new_tensor_impl's strides (ggml.c:1874-1878): nb0 the type's size, nb1 = nb0 * (ne0 / block), and each
    /// further one the one before it times the dim before it.
    fn fresh(ty: Ty, ne: [i64; 4]) -> Desc {
        let (size, block) = ty.block();
        let nb1 = size.wrapping_mul((ne[0] / block as i64) as usize);
        let nb2 = nb1.wrapping_mul(ne[1] as usize);
        Desc { ty, ne, nb: [size, nb1, nb2, nb2.wrapping_mul(ne[2] as usize)] }
    }

    /// ggml_nelements (ggml.c:1327-1331): ne0 * ne1 * ne2 * ne3, multiplied in that order, as tensor.rs's T::nelements.
    pub fn nelements(&self) -> i64 { self.ne.iter().product() }

    /// ggml_nbytes (ggml.c:1339-1362): the extent, from the first byte to one past the last, which over strides that
    /// skip or overlap is not the elements' bytes; 0 if any ne <= 0. Dim 0 counts in blocks of a quantized type.
    pub fn nbytes(&self) -> usize {
        if self.ne.iter().any(|&n| n <= 0) {
            return 0;
        }
        let (size, block) = self.ty.block();
        let first = if block == 1 {
            size.wrapping_add(((self.ne[0] - 1) as usize).wrapping_mul(self.nb[0]))
        } else {
            (self.ne[0] as usize).wrapping_mul(self.nb[0]) / block
        };
        self.ne[1..].iter().zip(&self.nb[1..])
            .fold(first, |all, (&n, &b)| all.wrapping_add(((n - 1) as usize).wrapping_mul(b)))
    }

    /// nbytes term for term with each product and sum checked: None where one passes 2^64, an extent nbytes wraps as
    /// ggml_nbytes does -- as over a dim of more than 1 at a stride near 2^64 (a negative one, wrapped) -- and
    /// nbytes' value everywhere else. The lives check reads it (`held_lives`), where None lies past every life.
    pub fn checked_nbytes(&self) -> Option<usize> {
        if self.ne.iter().any(|&n| n <= 0) {
            return Some(0);
        }
        let (size, block) = self.ty.block();
        let first = if block == 1 {
            size.checked_add(((self.ne[0] - 1) as usize).checked_mul(self.nb[0])?)?
        } else {
            (self.ne[0] as usize).checked_mul(self.nb[0])? / block
        };
        self.ne[1..].iter().zip(&self.nb[1..])
            .try_fold(first, |all, (&n, &b)| all.checked_add(((n - 1) as usize).checked_mul(b)?))
    }

    /// ggml_backend_cuda_buffer_type_get_alloc_size (ggml-cuda.cu:1027-1044), the bytes the HIP buffer type takes for a
    /// tensor it places: nbytes, and for a quantized type (of ours Q8_0, the one with blocks) whose ne0 is not a
    /// multiple of MATRIX_ROW_PADDING, ggml_row_size of the elements that would pad it to one -- C's `%` and size_t
    /// arithmetic as they are, so a negative ne0 pads by more than a row and an empty tensor still pads. ggml asserts
    /// there that nb0 is the type's size, which a root's is (`new`), and lives sizes roots alone. Its FLASH_ATTN_EXT
    /// arm is left out: no recorded node is one.
    pub fn alloc_size(&self) -> usize {
        let (size, block) = self.ty.block();
        let rem = self.ne[0] % MATRIX_ROW_PADDING;
        let pad = if block > 1 && rem != 0 { size.wrapping_mul((MATRIX_ROW_PADDING - rem) as usize) / block }
                  else { 0 };
        self.nbytes().wrapping_add(pad)
    }

    /// The bytes a persistent entry of this Desc takes, `alloc_size`'s. An Err for one that stands for no memory: a dim
    /// below 0, elements past an i64, an extent past 2^64, its padding included, and a quantized type's nb0 that is not
    /// its block's size, which ggml asserts where it sizes a tensor and the kernels take as given.
    pub(super) fn entry_size(&self) -> Result<usize, String> {
        let (size, block) = self.ty.block();
        let shaped = self.ne.iter().all(|&n| n >= 0) && count(&self.ne).is_some() && (block == 1 || self.nb[0] == size);
        let all = self.checked_nbytes().map(|n| (n, self.alloc_size())).filter(|&(n, all)| shaped && all >= n);
        all.map(|(_, all)| all).ok_or_else(|| {
            format!("{:?} of ne {:?} at strides {:?}: a dim below 0, a size that wraps, or blocks not side by side",
                    self.ty, self.ne, self.nb)
        })
    }

    /// Whether `at`, an address or an offset from one that is, begins a whole element: a multiple of the type's size.
    /// Any does for Q8_0, whose blocks are read a byte at a time.
    pub(super) fn whole_at(&self, at: usize) -> bool {
        let (size, block) = self.ty.block();
        block > 1 || at % size == 0
    }

    /// ggml_is_contiguous_m_n(m, 4) (ggml.c:1515-1533): dim 0 at the type's size, unless it is one block; each dim past
    /// `m` right after the one before it, but a dim of 1, at any stride; and dims 1 to `m` at any stride, each starting
    /// the count again from its own ne * nb.
    fn contiguous_m(&self, m: usize) -> bool {
        let (size, block) = self.ty.block();
        if self.ne[0] != block as i64 && self.nb[0] != size {
            return false;
        }
        let mut next = size.wrapping_mul((self.ne[0] / block as i64) as usize);
        for (i, (&n, &b)) in self.ne.iter().zip(&self.nb).enumerate().skip(1) {
            if i > m {
                if n != 1 && b != next {
                    return false;
                }
                next = next.wrapping_mul(n as usize);
            } else {
                next = (n as usize).wrapping_mul(b);
            }
        }
        true
    }

    /// ggml_is_contiguous (ggml.c:1535-1537): m = 0, every dim right after the one before it.
    pub fn contiguous(&self) -> bool { self.contiguous_m(0) }

    /// ggml_is_contiguous_2 (ggml.c:1547-1549), sgemm's check (blas::sgemm): m = 2, dims 1 and 2 at any stride and dim
    /// 3 right after dim 2's own extent, ne2 * nb2, which for a dim 2 of 1 is its stride. So where `contiguous` skips
    /// a dim 2 of 1 at any stride, this one wants ne3 = 1 or nb3 = nb2.
    pub fn contiguous_2(&self) -> bool { self.contiguous_m(2) }

    /// ggml_are_same_shape (ggml.c:1605-1613).
    pub fn same_shape(&self, o: &Desc) -> bool { self.ne == o.ne }

    /// ggml_is_empty (ggml.c:1595-1603): a dim of 0. `tape` skips such a node.
    pub fn empty(&self) -> bool { self.ne.contains(&0) }

    /// Where a tensor of shape `ne` lies `offs` bytes past `self`'s place, as ggml_new_tensor_impl places a view of
    /// `self` (ggml.c:1819-1829): in `self`'s root, at the offsets' sum. Err where ggml asserts its view bound (1829):
    /// the view's contiguous bytes (`packed_bytes`), not its extent, past the root's end; never for a view of 0 bytes.
    /// ggml adds the offsets and the bytes in size_t, so an offset just below 2^64 passes its bound and lies before
    /// the root. Here a sum past 2^64 is an Err, and so are a dim below 0 and bytes that do not fit. So is an offset
    /// within an element, which ggml lets pass: with every root at a whole element (`Desc::whole_at`), every tensor of
    /// a recording begins at one, as the kernels read and write whole elements.
    fn view_place(&self, at: Place, ne: [i64; 4], offs: usize) -> Result<Place, String> {
        let data = packed_bytes(self.ty, ne)?;
        let offs = at.offs.checked_add(offs)
            .ok_or_else(|| format!("a view {offs} B past an offset of {} B: a sum past 2^64", at.offs))?;
        if !self.whole_at(offs) { return Err(format!("a view at {offs} B: within an element of {:?}", self.ty)); }
        if data != 0 && offs.checked_add(data).is_none_or(|end| end > at.root_bytes) {
            return Err(format!("a view of {data} B at {offs} in a root of {} B: past its end, which \
                                ggml_new_tensor_impl asserts", at.root_bytes));
        }
        Ok(Place { root_bytes: at.root_bytes, offs })
    }

    /// ggml_view_1d (ggml.c:3841-3849): `ne0` elements `offs` bytes past `self`'s place, with fresh strides.
    #[cfg(any(test, feature = "test-support"))]
    pub fn view_1d(&self, at: Place, ne0: i64, offs: usize) -> Result<(Desc, Place), String> {
        let ne = [ne0, 1, 1, 1];
        let at = self.view_place(at, ne, offs)?;
        Ok((Desc::fresh(self.ty, ne), at))
    }

    /// ggml_view_2d (ggml.c:3853-3869): rows `nb1` apart, and nb2 = nb3 = nb1 * ne1.
    pub fn view_2d(&self, at: Place, ne0: i64, ne1: i64, nb1: usize, offs: usize) -> Result<(Desc, Place), String> {
        let ne = [ne0, ne1, 1, 1];
        let at = self.view_place(at, ne, offs)?;
        let mut d = Desc::fresh(self.ty, ne);
        d.nb[1] = nb1;
        d.nb[2] = nb1.wrapping_mul(ne1 as usize);
        d.nb[3] = d.nb[2];
        Ok((d, at))
    }

    /// ggml_view_3d (ggml.c:3873-3891): nb1 and nb2 as given, and nb3 = nb2 * ne2.
    pub fn view_3d(&self, at: Place, ne: [i64; 3], nb1: usize, nb2: usize, offs: usize)
                   -> Result<(Desc, Place), String> {
        let ne = [ne[0], ne[1], ne[2], 1];
        let at = self.view_place(at, ne, offs)?;
        let mut d = Desc::fresh(self.ty, ne);
        d.nb[1] = nb1;
        d.nb[2] = nb2;
        d.nb[3] = nb2.wrapping_mul(ne[2] as usize);
        Ok((d, at))
    }

    /// ggml_view_4d (ggml.c:3895-3915): nb1 to nb3 as given.
    pub fn view_4d(&self, at: Place, ne: [i64; 4], nb: [usize; 3], offs: usize) -> Result<(Desc, Place), String> {
        let at = self.view_place(at, ne, offs)?;
        let mut d = Desc::fresh(self.ty, ne);
        d.nb[1..].copy_from_slice(&nb);
        Ok((d, at))
    }

    /// ggml_reshape_1d..4d by `ne`'s length (ggml.c:3748-3820): the same elements as a fresh tensor of shape `ne` at
    /// `self`'s place, so the odd strides of `self`'s dims of 1 are not kept. Err where ggml asserts: `self` not
    /// contiguous, another element count (3752-3753, 3770-3771, 3789-3790, 3809-3810), and the view bound; and for a
    /// count past an i64, which ggml's product wraps.
    pub fn reshape(&self, at: Place, ne: &[i64]) -> Result<(Desc, Place), String> {
        let dims = ne.len();
        if !(1..=4).contains(&dims) {
            return Err(format!("a reshape to {dims} dims: ggml reshapes to 1 to 4"));
        }
        if !self.contiguous() {
            return Err(format!("a reshape of ne {:?}, nb {:?}, which is not contiguous: ggml_reshape_{dims}d asserts",
                               self.ne, self.nb));
        }
        // two counts past an i64 are equal here: view_place refuses the bytes of such a shape, but for one with a dim
        // of 0 after them, and then both have no element
        if count(ne) != count(&self.ne) {
            return Err(format!("a reshape of {:?} to {ne:?}, another element count: ggml_reshape_{dims}d asserts",
                               self.ne));
        }
        let ne = padded(ne);
        let at = self.view_place(at, ne, 0)?;
        Ok((Desc::fresh(self.ty, ne), at))
    }

    /// ggml_permute (ggml.c:3919-3971): dim k becomes dim `axes[k]`, its ne and nb with it, at `self`'s place. Err
    /// where ggml asserts: `axes` not a permutation of 0..4 (3926-3936), and the view bound on `self`'s own shape
    /// (ggml_view_tensor, 2007). ggml moves ne and nb through `int` (3941-3962), which keeps an ne in int's range and
    /// an nb below 2^31 or within 2^31 of 2^64 (a negative stride wrapped into size_t comes back sign-extended), and
    /// changes any other. Where the only values it changes are strides of dims of 1, which address no second element,
    /// the permute takes ggml's, `nb as i32 as usize`: attention over gathered rows permutes F32 [512, n_sel, nt],
    /// whose nb3, of ne3 = 1, passes 2^31 at n_sel 2051 and nt 512. Err where an ne changes, or the stride of a dim
    /// whose ne is not 1: above 1, ggml addresses other bytes.
    pub fn permute(&self, at: Place, axes: [u8; 4]) -> Result<(Desc, Place), String> {
        let mut seen = [false; 4];
        for &a in &axes {
            if a >= 4 || seen[a as usize] {
                return Err(format!("a permute by {axes:?}, not a permutation of 0..4: ggml_permute asserts"));
            }
            seen[a as usize] = true;
        }
        let at = self.view_place(at, self.ne, 0)?;
        let changes = |what: String| format!("a permute of ne {:?}, nb {:?}: ggml_permute's int changes {what}",
                                              self.ne, self.nb);
        if let Some(k) = (0..4).find(|&k| self.ne[k] as i32 as i64 != self.ne[k]) {
            return Err(changes(format!("ne{k}")));
        }
        if let Some(k) = (0..4).find(|&k| self.ne[k] != 1 && self.nb[k] as i32 as usize != self.nb[k]) {
            return Err(changes(format!("the stride of dim {k} of {}", self.ne[k])));
        }
        let mut d = *self;
        for (k, &a) in axes.iter().enumerate() {
            d.ne[a as usize] = self.ne[k];
            // C's int, then size_t: sign-extended; above, only a dim of 1's can change
            d.nb[a as usize] = self.nb[k] as i32 as usize;
        }
        Ok((d, at))
    }
}

/// A node of a recording: the place it was made in since the last `Rec::clear`, from 0. `Option<Id>`
/// is ggml's null source (exec::NONE in the tapes). Its default, the first node's, is a placeholder (plan.rs's Feeds).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Id(u32);

impl Id {
    /// The place it was made in, which indexes its Rec's nodes.
    pub fn index(self) -> usize { self.0 as usize }
}

/// Which recording a value was checked in (`ops::weights`, `ops::moe::Gu`): another one for each Rec and after each
/// `Rec::clear`, as an Id is a place alone and names another node in another recording. It can only be compared: it has
/// no `Debug` and gives no number, which depends on the recordings the process made before, so no text, dump or digest
/// can hold it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Recording(u64);

impl Default for Recording {
    /// One of its own, never made before. No allocation.
    fn default() -> Recording {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Recording(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// A builder's tensor: a node of its Rec.
pub type Tn = Id;

/// ggml's GGML_MAX_NAME: a tensor's name field, its NUL included.
const NAME: usize = 64;

/// A name as a ggml tensor keeps one (`ggml_tensor.name`): its first 63 bytes, up to a NUL, cut there as ggml_set_name
/// (ggml.c:1987-1994) and ggml_format_name's vsnprintf (1996-2002) cut a longer one; zeros after. A fixed array, so a
/// `Node` is `Copy`, and naming one or an `Ext` allocates nothing.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Name([u8; NAME]);

impl Default for Name {
    fn default() -> Name { Name([0; NAME]) }
}

impl Name {
    pub fn new(s: &str) -> Name { Name::default().and(s) }

    /// `self` and then `more`, cut as ggml cuts: ggml_format_name's "%s (view)" and its kin.
    fn and(mut self, more: &str) -> Name {
        let more = more.as_bytes();
        let more = &more[..more.iter().position(|&b| b == 0).unwrap_or(more.len())];
        let at = self.as_bytes().len();
        let n = more.len().min(NAME - 1 - at);
        self.0[at..at + n].copy_from_slice(&more[..n]);
        self
    }

    /// Its bytes, up to its NUL.
    pub fn as_bytes(&self) -> &[u8] { &self.0[..self.0.iter().position(|&b| b == 0).unwrap_or(NAME)] }
}

impl Display for Name {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result { f.write_str(&String::from_utf8_lossy(self.as_bytes())) }
}

impl Debug for Name {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result { write!(f, "{:?}", String::from_utf8_lossy(self.as_bytes())) }
}

/// A device address, never null.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DevPtr(pub NonZeroU64);

/// A persistent tensor's identity, which `interned` keeps its node by. It is not the data's address, which would merge
/// two persistent tensors over the same bytes. An import has a key too, in the Rec's same index (`import`), and an
/// arena entry one of its own (`fresh`); both set a high bit that no address has, so that memory
/// which is not the runtime's may be keyed by its own (`address`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ExtKey(pub(super) usize);

impl ExtKey {
    /// A Rec's key of `root`, a root of plan `from` that it imports: bit 63 set, which no struct's address has (a user
    /// address lies below 2^57, 5-level paging's), the producer's id in bits 32 to 62 and the root's Id below them --
    /// no persistent tensor's key, and one key a root of one producer. A panic for an id of 2^31 or more:
    /// Rec::import interns by key before imports_from looks, so a key wrapped onto another plan's would alias that
    /// plan's root silently. No process finishes 2^31 plans.
    pub(super) fn import(from: PlanId, root: Id) -> ExtKey {
        assert!(from.0 < 1 << 31, "ExtKey::import: {from:?} past the key's 31 bits");
        ExtKey((1 << 63) | ((from.0 as usize) << 32) | root.index())
    }

    /// A key of its own, each arena entry's and any `Ext::foreign`'s that asks for one: a process-wide count from 1
    /// with bit 62 set and bit 63 clear, so that it is no struct's address (below 2^57), no import's (bit 63) and no
    /// key a test writes by hand; one an entry for the process's life.
    pub fn fresh() -> ExtKey {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        ExtKey(1 << 62 | NEXT.fetch_add(1, Ordering::Relaxed) as usize)
    }

    /// The key of memory that is not the runtime's by its address, `at`: one node a recording for one buffer met twice,
    /// as `Ext::foreign`'s caller may want it. A panic for an address of 2^62 or more, which no buffer has and which
    /// would be another kind's key.
    pub fn address(at: DevPtr) -> ExtKey {
        let at = at.0.get() as usize;
        assert!(at >> 62 == 0, "ExtKey::address: {at:#x} past the key's 62 bits");
        ExtKey(at)
    }

    /// Whether this key is one that `fresh` made: bit 62 set, bit 63 clear
    pub fn entry(self) -> bool { self.0 >> 62 == 1 }
}

/// A persistent tensor as the recorder sees it: a weight, a cache, a table. mem.rs's `Packed::ext` makes one of an
/// arena entry. It holds its memory, and so do a recording that took it and the plan made from that recording: a drop
/// of the Packed leaves the bytes to them. What it is is read through it (`Seen`: `e.d`, `e.at`), and not changed, so
/// that its bytes stay its owner's:
///
/// ```
/// # use inspiral_runtime::rec::{Desc, Ext};
/// fn shape(e: &Ext) -> Desc { e.d }
/// ```
///
/// ```compile_fail,E0594
/// # use inspiral_runtime::rec::{Desc, Ext};
/// fn reshape(e: &mut Ext, d: Desc) { e.d = d; }
/// ```
///
/// Nor is one made of parts but by mem.rs's `Ext::foreign`, whose caller answers for the memory:
///
/// ```compile_fail,E0451
/// # use inspiral_runtime::rec::{Ext, Seen};
/// fn made(seen: Seen, e: Ext) -> Ext { Ext { seen, ..e } }
/// ```
#[derive(Clone)]
pub struct Ext {
    seen: Seen,
    keep: Keep,
}

/// What an Ext is, read through it: its key, its Desc, its address and its name.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Seen {
    pub key: ExtKey,
    pub d: Desc,
    pub at: DevPtr,
    pub name: Name,
}

impl Deref for Ext {
    type Target = Seen;
    fn deref(&self) -> &Seen { &self.seen }
}

/// The same tensor: who holds its memory is no part of it
impl PartialEq for Ext {
    fn eq(&self, o: &Ext) -> bool { self.seen == o.seen }
}

impl Eq for Ext {}

impl Debug for Ext {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result { self.seen.fmt(f) }
}

impl Ext {
    /// mem.rs's alone, `Packed::ext`'s and `Ext::foreign`'s: the tensor `seen`, whose bytes `keep` holds
    pub(super) fn held(seen: Seen, keep: Keep) -> Ext { Ext { seen, keep } }

    /// The same tensor named `name`, under the same key
    pub fn named(mut self, name: &str) -> Ext {
        self.seen.name = Name::new(name);
        self
    }

    /// Who holds its memory
    pub(super) fn keep(&self) -> &Keep { &self.keep }

    /// The crate's tests' own, of any parts, host memory: no copy or launch of theirs reaches a made-up address
    #[cfg(test)]
    pub(crate) fn fixture(key: ExtKey, d: Desc, at: DevPtr, name: Name) -> Ext {
        Ext { seen: Seen { key, d, at, name }, keep: Keep::Caller(None) }
    }

    /// The crate's tests' own too: this one with what `set` changes of it, held as it is
    #[cfg(test)]
    pub(crate) fn with(mut self, set: impl FnOnce(&mut Seen)) -> Ext {
        set(&mut self.seen);
        self
    }
}

/// Where a node's bytes are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mem {
    /// a root the plan places: a launch's fresh output, an input, a scratch leaf
    Owned,
    /// `offs` bytes into `root`: a view's, an in-place launch's (Out::Alias), a launch's output within its source
    /// (Out::Within, at 0). One level, as ggml's view_src (ggml.c:1819-1822): `root` is never a View, and may be
    /// External or an Import, a root too, so that `offs` is ggml's view_offs
    View { root: Id, offs: usize },
    /// a persistent tensor's own: its Ext's index in the Rec's externals (`Rec::ext`), so that a node holds no Ext
    External(u32),
    /// a root of the plan an ordered plan reads, the producer's (`Rec::import`): its index in the Rec's imports
    Import(u32),
}

/// A root of another plan as an ordered plan reads it -- a rollback's planes and conv_in, a restore's: that plan, its
/// key (`ExtKey::import`), its Desc and name, and where it lies in that plan's bytes, which `linked` adds to the
/// producer's base. Its fields are private to the crate, where plan.rs's Plan::export alone makes one, so that it lies
/// within the producer's bytes:
///
/// ```
/// # use inspiral_runtime::{plan::Plan, rec::{Rec, Tn}};
/// fn planes(r: &Rec, producer: &Plan, t: Tn) -> Result<Tn, String> {
///     let i = producer.export(t)?;
///     Ok(r.import(&i))
/// }
/// ```
///
/// One moved by hand would read what lies elsewhere:
///
/// ```compile_fail,E0616
/// # use inspiral_runtime::{plan::Plan, rec::{Rec, Tn}};
/// fn planes(r: &Rec, producer: &Plan, t: Tn) -> Result<Tn, String> {
///     let mut i = producer.export(t)?;
///     i.offs += 4096;
///     Ok(r.import(&i))
/// }
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Import {
    pub(super) from: PlanId,
    pub(super) key: ExtKey,
    pub(super) d: Desc,
    pub(super) offs: usize,
    pub(super) name: Name,
}

/// A node no launch makes, which the walk sends to its leaf list (ggml's op NONE).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Leaf {
    /// fed before the run: live from the first launch, and finish's Err if no launch reads it
    Input,
    /// the plan's own memory for a launch: a part, a meta, a plane
    Scratch,
    /// a persistent tensor's, or another plan's root an import takes, whose memory is never the plan's
    External,
}

/// A view's maker: ggml's VIEW, RESHAPE and PERMUTE, walk nodes that lives numbers and no tape launches.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ViewOp { View, Reshape, Permute }

/// What makes a node.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Op { Leaf(Leaf), View(ViewOp), Launch(Lk) }

/// One recorded tensor: its descriptor, its memory, what makes it, its sources in ggml's slots (a view's source in slot
/// 0, ggml's `src[0]`), what its launch does to them and to it, and its name.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Node {
    pub d: Desc,
    pub mem: Mem,
    pub op: Op,
    pub src: [Option<Id>; MAX_SRC],
    /// what its launch does to each source: In in a slot without one, and for a node no launch makes
    pub eff: [Eff; MAX_SRC],
    /// what its launch does to it: Full for a node no launch makes
    pub dst: DstEff,
    pub name: Name,
}

/// A node's effects where it has none: no launch makes it.
const NO_EFF: [Eff; MAX_SRC] = [Eff::In; MAX_SRC];

/// Where a launch's output lives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Out<'a> {
    /// Fresh contiguous tensor owned by the plan
    New,
    /// in place on source k: copy's and set_rows' outputs, as ggml's in-place ops are
    Alias(u8),
    /// its own contiguous strides at offset 0 of source k, which is a root: exl3_moe_down's output in gu
    Within(u8),
    /// its own strides at a persistent tensor's address, not a view of it: a restore's kda_put into its sink
    Into(&'a Ext),
}

/// Whether a plan fits the bytes it may take (plan_within's refusal past its `limit`, and compute_in_into's past the
/// reserved scratch).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fit {
    Fits,
    /// its layout needs `need` bytes, more than the `have` it was given
    Short { need: usize, have: usize },
}

/// A plan's identity, unique in the process: a finished plan's, a plan.rs Plan's, and the producer an ordered plan
/// reads. From one counter for every Rec and every Plan, so that the two are compared: a region notes the
/// id of the Plan that ran last in it (mem.rs's `Region::ran`, None after a chunk), and the plan a rollback reads must
/// be it, whichever Rec recorded either; every finish is a new plan, even into the same `Planned` (a prefill
/// chunk refilled in place). 0 is a `Planned`'s before its first finish and no plan's: the counter starts at 1. An id
/// never leaves the process: no corpus or registry record holds one.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct PlanId(u64);

impl PlanId {
    pub fn next() -> PlanId {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        PlanId(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// Where a tape tensor's bytes are, which `Planned::resolve` reads: a root the plan owns, its index in `owned` and
/// `lives`; a persistent tensor's, an external's or an Into node's, at its Ext's address; a view (an in-place output
/// and one within a source too), its tape root's data plus its offs; a producer's root, its index in the plan's
/// imports; and a root a plan owns that no plan places, an ordered plan's source, which `resolve` refuses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Link { Owned(u32), At(DevPtr), View, Import(u32), Unplaced }

/// Where a root's `link` puts it once the plan is linked at `base` and its producer at `producer`: an owned root at
/// `base` plus its offset, a persistent tensor at its address, an import at `producer` plus its offset. Err for a root
/// its plan owns that no plan places, an import without `producer`, and a View, which lies at its root's. resolve's for
/// the tape, and the slots' and `Rec::place`'s, so that each address is its tape tensor's.
fn linked(link: Link, base: usize, producer: Option<usize>, offsets: &[usize], imports: &[Import])
          -> Result<usize, &'static str> {
    match link {
        Link::Owned(life) => Ok(base + offsets[life as usize]),
        Link::At(at) => Ok(at.0.get() as usize),
        Link::Import(i) => producer.map(|at| at + imports[i as usize].offs).ok_or("an import, and no producer's base"),
        Link::Unplaced => Err("a root its plan owns, unplaced"),
        Link::View => Err("a view, which lies at its root's"),
    }
}

/// The own-bytes rule, `resolve`'s where its plan is `checked`: `t`, linked at `data`, a persistent address, lies
/// outside the plan's own `need` bytes at `base` -- its extent (Desc::checked_nbytes, an extent it cannot tell to the
/// end of the address space) meets none of them; a tensor of 0 bytes meets none, nor do a plan's 0 bytes. Err naming
/// the bytes, which an arena that placed a persistent tensor in a plan's region would make.
fn outside(t: &T, data: usize, base: usize, need: usize) -> Result<(), String> {
    let bytes = Desc { ty: t.ty, ne: t.ne, nb: t.nb }.checked_nbytes();
    if !meets(data, bytes, base, need) { return Ok(()); }
    let bytes = bytes.map_or("an extent ggml_nbytes wraps".into(), |b| format!("{b} B"));
    Err(format!("a persistent tensor's {bytes} at {data:#x}, inside the plan's own bytes {base:#x}..{:#x}",
                base + need))
}

/// Whether `bytes` at `data` (None: an extent ggml_nbytes wraps, to the end of the address space) meet the `need` bytes
/// at `base`: the test of the own-bytes rule and of the region table's (`Rec::clear_of`); 0 meet none.
fn meets(data: usize, bytes: Option<usize>, base: usize, need: usize) -> bool {
    let end = bytes.and_then(|b| data.checked_add(b));
    !(need == 0 || bytes == Some(0) || data >= base + need || end.is_some_and(|e| e <= base))
}

/// What a run copies through a plan's tensor, each under `holds`' rules: an input it feeds, an output it reads back as
/// f32, an i32 output as i32.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Io { Feed, Read, ReadI32 }

impl Io {
    /// Whether `bytes` of a tensor of `d` are a copy of this kind: all of its extent (`Desc::nbytes`, which a
    /// contiguous tensor's elements fill), and a read's of a contiguous tensor of the type it reads (a feed's of any:
    /// every fed tensor is a fresh root). The Err says why.
    pub fn holds(self, d: &Desc, bytes: usize) -> Result<(), String> {
        let ty = match self { Io::Feed => None, Io::Read => Some(Ty::F32), Io::ReadI32 => Some(Ty::I32) };
        if let Some(ty) = ty.filter(|&ty| d.ty != ty || !d.contiguous()) {
            return Err(format!("{:?} of ne {:?} nb {:?}, not a contiguous {ty:?}", d.ty, d.ne, d.nb));
        }
        match (bytes == d.nbytes(), self) {
            (true, _) => Ok(()),
            (false, Io::Feed) => Err(format!("input wants {} B, got {bytes} B", d.nbytes())),
            (false, _) => Err(format!("{bytes} B of a tensor of {} B", d.nbytes())),
        }
    }
}

/// An input's or an output's place as finish records it, the Rec's marks still knowing each root's life: its kind of
/// copy, its node and Desc, its root's link (`root_link`, intern's) and its offset in that root, and its node's name,
/// which a feed's refusal names. Copied out of the marks, so that a Planned's slots outlive `release_finish`.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Slot { io: Io, t: Id, d: Desc, link: Link, offs: usize, name: Name }

/// A recording's plan, as `finish` or `finish_ordered` made it: the walk's node list (what a tape launches, in its
/// order) and leaf list, the roots the plan owns with their lives and places, its outputs and inputs, the producer it
/// reads and the roots of it imported, and its tape. Refilled in place, keeping every capacity, so that a warmed-up
/// finish grows none of them. Its links, one a tape tensor, are what `resolve` fills the tape's data from; its slots
/// and the bases it was linked at, where a run's copies go.
#[derive(Default)]
pub struct Planned {
    pub id: PlanId,
    order: Vec<Id>,
    leaves: Vec<Id>,
    owned: Vec<Id>,
    lives: Vec<Life>,
    layout: Layout,
    outs: Vec<Id>,
    outs_i32: Vec<Id>,
    inputs: Vec<Id>,
    reads: Option<PlanId>,
    imports: Vec<Import>,
    tape: Tape,
    /// each tape tensor's link, in the tape's order
    links: Vec<Link>,
    /// each tape op's step: its node's index in `order`, the lives' clock, views counted (`held_lives`)
    steps: Vec<u32>,
    /// each input's, output's and i32 output's place, in that order, as finish records them: an ordered plan has none
    slots: Vec<Slot>,
    /// the plan's base and its producer's where `resolve` last linked the tape, which the slots and `Rec::place` are
    /// linked at: None before the first, after an Err and once renewed, so that no copy finds a stale address
    at: Option<(usize, Option<usize>)>,
    /// the own-bytes rule of the effect checks (`ExecOpts::checks`), set where plan.rs's `ours` checked the plan (an
    /// ordered plan owns no byte): `resolve` holds every tensor it links at a persistent address outside the plan's own
    /// bytes
    pub checked: bool,
}

impl Planned {
    /// The bytes its layout takes: 0 for an ordered plan, which owns nothing.
    pub fn need(&self) -> usize { self.layout.need }

    /// The node list, ggml_graph_node's: the views and launches the walk reached, in its order.
    pub fn order(&self) -> &[Id] { &self.order }

    /// The leaf list: the inputs, scratch leaves and externals the walk reached, in its order.
    #[cfg_attr(not(test), allow(dead_code))] // the tests read it
    pub fn leaves(&self) -> &[Id] { &self.leaves }

    /// The roots it owns, in the order lives first touched them; `lives()[i]` and `offsets()[i]` are `owned()[i]`'s.
    pub fn owned(&self) -> &[Id] { &self.owned }

    pub fn lives(&self) -> &[Life] { &self.lives }

    /// Where each owned root lies in the plan's bytes.
    pub fn offsets(&self) -> &[usize] { &self.layout.offsets }

    /// Its layout, the offsets and the need: what corpus::layout records of the plan.
    pub fn layout(&self) -> &Layout { &self.layout }

    pub fn outs(&self) -> &[Id] { &self.outs }

    pub fn outs_i32(&self) -> &[Id] { &self.outs_i32 }

    #[cfg_attr(not(test), allow(dead_code))] // the tests read it; a feed takes its slot
    pub fn inputs(&self) -> &[Id] { &self.inputs }

    /// The plan whose tensors this one reads, which must be the last to have run in its region: an ordered plan's
    /// producer.
    pub fn reads(&self) -> Option<PlanId> { self.reads }

    /// The producer's roots the recording imports, in the Rec's order: each where it lies in the producer's bytes.
    #[cfg_attr(not(test), allow(dead_code))] // the tests read it; `resolve` and `slot` read the field
    pub fn imports(&self) -> &[Import] { &self.imports }

    /// Its launches, with every tensor's data null until `resolve` links them to the plan's places.
    pub fn tape(&self) -> &Tape { &self.tape }

    /// Each tape op's step: its node's index in `order()`, the effects audit's way from a launch to its node's declared
    /// effects (backend.rs's `audited`).
    pub fn steps(&self) -> &[u32] { &self.steps }

    /// Its tape to change in place: the tests plant a wrong relocation in it (`Tape::skew`).
    #[cfg(test)]
    pub fn tape_mut(&mut self) -> &mut Tape { &mut self.tape }

    /// Its tape at `base`, the plan's bytes: each tensor's data where its link puts it -- an owned root at `base` plus
    /// its offset, a persistent tensor at its address, a view at its root's data (resolved first: intern puts a root
    /// before its views) plus its offs, an import at `producer`, the producer's base, plus its offs; then the lowered
    /// steps' pointer arguments, each where its tensor now lies (`Tape::patch`): every path that binds or moves a plan
    /// is this one, so no run issues a step that was not patched for where its plan is. Allocates nothing. Again at
    /// another base it is a move: the owned roots and their views move, the persistent tensors stay, and the imports
    /// and their views move with `producer`. Err, naming the tensor, for a root it owns that no plan places, for an
    /// import without `producer` and for a lowered launch's operand linked at null; the tensors before it resolved. Its
    /// bases are kept (`at`), the slots' and `Rec::place`'s, cleared first, and its tape unbound first, so that after
    /// an Err nothing is linked and no lowered step is issued.
    /// Where `checked`, an Err too for a tensor linked at a persistent address (a persistent tensor's, an Into node's)
    /// whose bytes meet the plan's own, `[base, base + need)`.
    /// In the tests, the lowered launches held to their tensors where it linked them (`Tape::relowered`).
    pub fn resolve(&mut self, base: usize, producer: Option<usize>) -> Result<(), String> {
        self.at = None;
        let Planned { tape, links, layout, imports, checked, .. } = self;
        tape.unbind();
        for (k, &link) in links.iter().enumerate() {
            let x = tape.tensors[k];
            let data = match link {
                Link::View => tape.tensors[x.root as usize].t.data as usize + x.offs,
                _ => linked(link, base, producer, &layout.offsets, imports)
                    .map_err(|e| format!("tape tensor {k}: {e}"))?,
            };
            if *checked && matches!(link, Link::At(_)) {
                outside(&x.t, data, base, layout.need).map_err(|e| format!("tape tensor {k}: {e}"))?;
            }
            tape.tensors[k].t.data = data as *mut c_void;
        }
        // the lowered steps' pointer arguments where the tensors lie now
        tape.patch()?;
        #[cfg(any(test, feature = "test-support"))]
        tape.relowered(false).map_err(|e| format!("resolve: {e}"))?;
        self.at = Some((base, producer));
        Ok(())
    }

    /// Where a run copies `bytes` to or from `t` as `io` says, the plan as `resolve` last linked it: `t` one of its
    /// inputs for a feed, of its outputs or i32 outputs for a read, under `Io::holds`' rules -- its slot's root linked
    /// as the tape's (`linked`), so that it is its tape tensor's address, plus its offset. Err, naming the plan and the
    /// node, for a tensor the plan copies no such way, a read's rule broken, an import without a producer's base and a
    /// plan not linked. A feed of the wrong size, and after that check a feed of an input no launch reads, whose root
    /// no plan places, are Errs that do not name the plan; the second names the input as finish does.
    pub fn slot(&self, io: Io, t: Id, bytes: usize) -> Result<usize, String> {
        let unit = || format!("plan {:?}: {io:?} of node {}", self.id, t.index());
        let s = self.slots.iter().find(|s| s.io == io && s.t == t);
        let s = s.ok_or_else(|| format!("{}: not the plan's", unit()))?;
        io.holds(&s.d, bytes).map_err(|e| if io == Io::Feed { e } else { format!("{}: {e}", unit()) })?;
        let (base, producer) = self.at.ok_or_else(|| format!("{}: the plan is not linked", unit()))?;
        match linked(s.link, base, producer, &self.layout.offsets, &self.imports) {
            Ok(at) => Ok(at + s.offs),
            Err(_) if io == Io::Feed && s.link == Link::Unplaced => {
                Err(format!("input {} is not reachable from any output", input_name(s.name, &self.leaves, t)))
            }
            Err(e) => Err(format!("{}: {e}", unit())),
        }
    }

    /// Where the plan's own bytes begin as `resolve` last linked it: plan.rs's Plan::base and its poison's ranges. None
    /// before the first resolve, after an Err, once renewed, and for an ordered plan, which owns nothing and is linked
    /// at its producer's base (`at`'s second).
    pub fn base(&self) -> Option<usize> { self.at.filter(|&(_, producer)| producer.is_none()).map(|(base, _)| base) }

    /// The bases `resolve` last linked it at, its own and its producer's (`at`): what plan.rs's run_into holds to where
    /// the plan's bytes and its producer's are at each run, relinking a plan whose are elsewhere.
    pub fn at(&self) -> Option<(usize, Option<usize>)> { self.at }

    /// Empty, under a new id, keeping every capacity.
    fn renew(&mut self) {
        self.id = PlanId::next();
        let lists = [&mut self.order, &mut self.leaves, &mut self.owned, &mut self.outs, &mut self.outs_i32,
                     &mut self.inputs];
        for v in lists {
            v.clear();
        }
        self.lives.clear();
        self.layout.offsets.clear();
        self.layout.need = 0;
        self.reads = None;
        self.imports.clear();
        self.tape.clear();
        self.links.clear();
        self.steps.clear();
        self.slots.clear();
        self.at = None;
    }
}

/// The recorder: a graph's tensors as its builders make them, then its plan -- `finish`'s, laid out by the walk's
/// lives, or `finish_ordered`'s, plan_nodes'. Used through `&self`, with a RefCell inside: the builders share `&Rec`,
/// each interning its weights' handles. `clear` keeps every capacity, the nodes', the externals' and their index's and
/// finish's, so a chunk recorded again in a warmed-up Rec allocates nothing, and planned again in a warmed-up Planned
/// allocates only what the layout's own calls do: check_with's tree small blocks, its sorts and pack_into's being
/// unstable (plan.rs's rec_walks_a_deep_chain counts them).
///
/// A launch is recorded by one of ops/'s builders. One whose checks are shown to be enough is safe, as `add` is, and so
/// is `cast_f16`, which checks where its launch reads. Any other is unsafe: its caller answers for what the builder
/// does not check, which differs from one to the next.
///
/// ```
/// # use inspiral_runtime::{ops::copy::cast, rec::{Rec, Tn}, tensor::Ty};
/// unsafe fn copied(r: &Rec, x: Tn) -> Result<Tn, String> { unsafe { cast(r, x, Ty::F32) } }
/// ```
///
/// The method that a builder records its node by is private to the crate, since it takes a launch of any shapes over
/// any sources:
///
/// ```compile_fail,E0624
/// # use inspiral_runtime::rec::Rec;
/// let node = Rec::node;
/// ```
#[derive(Default)]
pub struct Rec {
    inner: RefCell<Inner>,
}

#[derive(Default)]
struct Inner {
    /// which recording this is, another one after `clear`
    recording: Recording,
    nodes: Vec<Node>,
    /// the externals' and the imports' nodes, by key: one node per persistent tensor and per producer's root
    exts: HashMap<ExtKey, Id>,
    /// the persistent tensors whose memory a node's is (`Mem::External`'s index): an external's node's, one per key,
    /// and each Into node's
    externals: Vec<Ext>,
    /// the producer's roots whose memory an import's node's is (`Mem::Import`'s index), one per key
    imports: Vec<Import>,
    inputs: Vec<Id>,
    pins: Vec<Id>,
    outs: Vec<Id>,
    outs_i32: Vec<Id>,
    sinks: Vec<Id>,
    /// cast_f16's nodes by source node, forgotten with the recording
    f16: HashMap<Id, Id>,
    /// finish's working memory, the marks finish_ordered's too: each node's marks, the walk's stack of (node, the slot
    /// of its next source), the layout's
    marks: Vec<Mark>,
    stack: Vec<(Id, u8)>,
    bufs: Bufs,
}

/// What finish knows of a node: ggml's visited set and flags as the walk leaves them, and where lives and the tape
/// keep it (finish_ordered's tape too).
#[derive(Clone, Copy, Default)]
struct Mark {
    /// in the walk's visited set (ggml's visited_hash_set)
    visited: bool,
    /// in the node list
    walked: bool,
    /// GGML_TENSOR_FLAG_OUTPUT
    output: bool,
    /// its index in `owned` and `lives`, once lives has touched it as a root
    life: Option<u32>,
    /// its index in the tape's tensors, once `tape` has interned it
    tape: Option<u32>,
}

/// `t`'s root: the tensor whose memory it is in, itself unless it is a View (ggml's view_src, or the tensor).
fn root(nodes: &[Node], t: Id) -> Id {
    match nodes[t.index()].mem {
        Mem::View { root, .. } => root,
        _ => t,
    }
}

/// `t`'s root's link, as intern links a root, an owned one's life `life`'s, and `t`'s offset in that root: intern's
/// roots and finish's slots, from its marks, and `Rec::place`'s, from a plan's owned roots, so that a slot's and a
/// place's root is linked as its tape tensor is. A view's root is never a view: View is intern's link of a view, which
/// it makes itself.
fn root_link(nodes: &[Node], externals: &[Ext], t: Id, life: impl Fn(Id) -> Option<u32>) -> (Link, usize) {
    let (r, offs) = match nodes[t.index()].mem {
        Mem::View { root, offs } => (root, offs),
        _ => (t, 0),
    };
    let link = match nodes[r.index()].mem {
        Mem::Owned => life(r).map_or(Link::Unplaced, Link::Owned),
        Mem::External(e) => Link::At(externals[e as usize].at),
        Mem::Import(i) => Link::Import(i),
        Mem::View { .. } => Link::View,
    };
    (link, offs)
}

/// An input's name as ggml's graph names a tensor, which a refusal of it names (finish's, a feed's slot): an unnamed
/// one in the leaf list `leaves` leaf_N, N its place there, else its own.
fn input_name(name: Name, leaves: &[Id], t: Id) -> String {
    match leaves.iter().position(|&l| l == t) {
        Some(k) if name.as_bytes().is_empty() => format!("leaf_{k}"),
        _ => name.to_string(),
    }
}

/// `t`'s name, `name` as recorded, as ggml's walk of `p`'s graph names a tensor: an unnamed one leaf_k, k its place in
/// `p`'s leaf list, or node_i, i its place in its node list (ggml.c:7416-7427), else its own. What Plan::export names a
/// root by.
pub(crate) fn graph_name(name: Name, p: &Planned, t: Id) -> Name {
    if !name.as_bytes().is_empty() { return name; }
    let at = |list: &[Id]| list.iter().position(|&n| n == t);
    match (at(&p.leaves), at(&p.order)) {
        (Some(k), _) => Name::new(&format!("leaf_{k}")),
        (None, Some(i)) => Name::new(&format!("node_{i}")),
        (None, None) => name,
    }
}

impl Rec {
    pub fn new() -> Rec { Rec::default() }

    /// Forget the recording -- its nodes, roles, externals, imports and their index, cast_f16's memo; the next one's
    /// Ids count from 0 again -- keeping every capacity: a prefill clears one Rec for each chunk, whose recording must
    /// make no host block of 64 KiB or more per chunk, and no allocation at all once warm.
    pub fn clear(&self) {
        let g = &mut *self.inner.borrow_mut();
        g.recording = Recording::default();
        g.nodes.clear();
        g.exts.clear();
        g.externals.clear();
        g.imports.clear();
        for v in [&mut g.inputs, &mut g.pins, &mut g.outs, &mut g.outs_i32, &mut g.sinks] {
            v.clear();
        }
        g.f16.clear();
    }

    /// The recording in progress.
    pub(crate) fn recording(&self) -> Recording { self.inner.borrow().recording }

    fn push(&self, node: Node) -> Id {
        let nodes = &mut self.inner.borrow_mut().nodes;
        nodes.push(node);
        Id(nodes.len() as u32 - 1)
    }

    /// A fresh tensor no launch makes, unnamed, of 1 to 4 dims: Err for another count, where Desc::new panics, and for
    /// a size that does not fit (`packed_bytes`).
    fn fresh(ty: Ty, ne: &[i64], leaf: Leaf) -> Result<Node, String> {
        if !(1..=4).contains(&ne.len()) {
            return Err(format!("a tensor of {} dims: ggml_new_tensor_impl asserts 1 to 4", ne.len()));
        }
        packed_bytes(ty, padded(ne))?;
        Ok(Node { d: Desc::new(ty, ne), mem: Mem::Owned, op: Op::Leaf(leaf), src: [None; MAX_SRC], eff: NO_EFF,
                  dst: DstEff::Full, name: Name::default() })
    }

    /// `e`'s memory: its place in the externals.
    fn external_mem(&self, e: Ext) -> Mem {
        let externals = &mut self.inner.borrow_mut().externals;
        externals.push(e);
        Mem::External(externals.len() as u32 - 1)
    }

    /// A view of `t` that `make` (a Desc method) describes and places: in `t`'s root, `t` its source, named as ggml
    /// names it from `t`'s name.
    fn view(&self, t: Id, op: ViewOp, suffix: &str, make: impl FnOnce(&Desc, Place) -> Result<(Desc, Place), String>)
            -> Result<Node, String> {
        let (n, root, at) = {
            let g = self.inner.borrow();
            let n = g.nodes[t.index()];
            let (root, offs) = match n.mem {
                Mem::View { root, offs } => (root, offs),
                _ => (t, 0),
            };
            (n, root, Place { root_bytes: g.nodes[root.index()].d.nbytes(), offs })
        };
        let (d, at) = make(&n.d, at)?;
        let mut src = [None; MAX_SRC];
        src[0] = Some(t);
        let name = n.name.and(suffix);
        Ok(Node { d, mem: Mem::View { root, offs: at.offs }, op: Op::View(op), src, eff: NO_EFF, dst: DstEff::Full,
                  name })
    }

    /// Plan the recording into `out`. The walk: each pin (`pin`'s) expanded in pin order, then each of the outs,
    /// outs_i32 and sinks, those lists in that order, flagged OUTPUT and expanded (an input is flagged by being one).
    /// The roots it owns and their lives are `lives`', the layout layout::pack_into and check_with's. `Short` where a
    /// `limit` is given and the layout needs more, plan_within's rule; `out` holds the whole plan then, as it does with
    /// the Err for an input no launch reads, which comes once the layout is made and which a refusal goes before. That
    /// Err names the input as it is named after the walk: an unnamed one the walk reached is
    /// `leaf_<its place in the leaf list>`, the name ggml_visit_parents_graph gives it (ggml.c:7416-7418). Each finish
    /// is a new plan, `out.id`, with its tape (`tape`'s, made after the lives) and the Rec's imports, which its links
    /// index.
    /// Each input's, output's and i32 output's slot (`Slot`) is recorded from the marks before both refusals, so that a
    /// one-off placed past the unread input's Err has its slots; that Err's name is `input_name`'s, a feed's too.
    /// Its lives are held to its own tape and roles (`held_lives`, given the sinks' roots), after the slots and before
    /// both refusals: an Err where a life is cut or a launch's tensor passes its root's, which no refusal follows,
    /// `out` the whole plan then too. An Err as well, and nothing in `out`, for roots of more than MOST bytes together.
    pub fn finish(&self, limit: Option<usize>, out: &mut Planned) -> Result<Fit, String> {
        let g = &mut *self.inner.borrow_mut();
        out.renew();
        g.marks.clear();
        g.marks.resize(g.nodes.len(), Mark::default());
        let Inner { nodes, externals, imports, inputs, pins, outs, outs_i32, sinks, marks, stack, bufs, .. } = g;
        for &t in pins.iter() {
            expand(nodes, marks, stack, t, out);
        }
        for &t in outs.iter().chain(outs_i32.iter()).chain(sinks.iter()) {
            set_output(nodes, marks, t);
            expand(nodes, marks, stack, t, out);
        }
        lives(nodes, marks, out);
        // no end the layout adds up is past the sum of the sizes: where that fits, none of them wraps. Stricter than a
        // limit on the need, which is less than the sum where roots take turns
        if out.lives.iter().try_fold(0usize, |all, l| all.checked_add(l.size)).is_none_or(|all| all > MOST) {
            let roots = out.lives.len();
            out.renew();
            return Err(format!("plan {:?}: its {roots} roots come to more than {MOST} B", out.id));
        }
        tape(nodes, externals, marks, true, out);
        out.imports.extend_from_slice(imports);
        layout::pack_into(&out.lives, &mut out.layout, bufs);
        layout::check_with(&out.lives, &out.layout, bufs)?;
        out.outs.extend_from_slice(outs);
        out.outs_i32.extend_from_slice(outs_i32);
        out.inputs.extend_from_slice(inputs);
        for (io, ts) in [(Io::Feed, &*inputs), (Io::Read, &*outs), (Io::ReadI32, &*outs_i32)] {
            out.slots.extend(ts.iter().map(|&t| {
                let (link, offs) = root_link(nodes, externals, t, |r| marks[r.index()].life);
                Slot { io, t, d: nodes[t.index()].d, link, offs, name: nodes[t.index()].name }
            }));
        }
        held_lives(out, sinks.iter().map(|&t| root_link(nodes, externals, t, |r| marks[r.index()].life).0))?;
        if let Some(have) = limit.filter(|&have| out.need() > have) {
            return Ok(Fit::Short { need: out.need(), have });
        }
        if let Some(&t) = inputs.iter().find(|t| marks[t.index()].life.is_none()) {
            let name = input_name(nodes[t.index()].name, &out.leaves, t);
            return Err(format!("plan: input {name} is not reachable from any output"));
        }
        Ok(Fit::Fits)
    }

    /// Plan exactly `order`'s nodes in that order, plan_nodes' plan: no walk -- a node is added without its sources, as
    /// ggml_graph_add_node adds one -- so no leaf, nothing owned and a need of 0; a plan that reads `reads`'s tensors,
    /// so it runs only where that one ran last. Each node must have memory without the plan: its root External, an
    /// external's or an Into node's, or an import of `reads`'s roots. The first whose root a plan owns is an Err that
    /// names it, and so is an import of another plan's (`imports_from`'s rule); `out` is then as it was: plan_nodes
    /// makes no plan there. Its tape is `tape`'s over `order`, its imports the Rec's. No slots: plan_nodes' plans run
    /// with no feed and no read; plan.rs's Backend::read of one takes `Rec::place`.
    pub fn finish_ordered(&self, order: &[Id], reads: PlanId, out: &mut Planned) -> Result<(), String> {
        let g = &mut *self.inner.borrow_mut();
        if let Some(&t) = order.iter().find(|&&t| g.nodes[root(&g.nodes, t).index()].mem == Mem::Owned) {
            return Err(format!("finish_ordered: {} has no data: its root is a plan's own (plan_nodes' Err)",
                               g.nodes[t.index()].name));
        }
        if let Some(i) = g.imports.iter().find(|i| i.from != reads) {
            return Err(format!("finish_ordered: {} is plan {:?}'s, and the plan reads {reads:?}", i.name, i.from));
        }
        out.renew();
        out.reads = Some(reads);
        out.imports.extend_from_slice(&g.imports);
        out.order.extend_from_slice(order);
        g.marks.clear();
        g.marks.resize(g.nodes.len(), Mark::default());
        tape(&g.nodes, &g.externals, &mut g.marks, false, out);
        Ok(())
    }

    /// finish's working memory released -- the marks, the walk's stack, the layout's buffers -- for a plan's Rec once
    /// its plan is made and kept (plan.rs's plan_with and plan_within; its plan_nodes, whose finish_ordered marks),
    /// so that the plan holds its Planned and no scratch beside it. Not for a Rec that `clear` empties and each prefill
    /// chunk finishes again: each finish would grow it all again, blocks a request makes. A finish after it is a cold
    /// one.
    pub fn release_finish(&self) {
        let g = &mut *self.inner.borrow_mut();
        g.marks = Vec::new();
        g.stack = Vec::new();
        g.bufs = Bufs::default();
    }
}

/// The makers: each computes its node, what the ggml call its doc names would make, by Desc's functions: an Err where
/// ggml asserts and, for `permute`, where ggml's trip through `int` would change an ne or the stride of a dim whose ne
/// is not 1 (a dim of 1's takes ggml's value); then pushes it. Each is an Err for a size or an offset that does not fit
/// (`packed_bytes`), for `leaf`, `input` and `reshape` at a rank ggml has no call for, which no caller passes, and for
/// `node` where its doc says. Beside them the readers, `d`, `src`, `mem` and `ext`, which read a node of this Rec; the
/// order pins, `pin` and `pins`, and the roles finish expands, `out`, `out_i32` and `sink`, the Rec's own; and
/// `external` and `import`, the node of a tensor no maker made.
impl Rec {
    /// A fresh tensor no launch makes, of `ne`'s 1 to 4 dims: ggml_new_tensor_1d..4d (a launch's scratch).
    pub fn leaf(&self, ty: Ty, ne: &[i64]) -> Result<Tn, String> { Ok(self.push(Rec::fresh(ty, ne, Leaf::Scratch)?)) }

    /// A tensor each run feeds, made as `leaf` makes one and unnamed: a caller names it by `name`, and the Errs that
    /// name an unnamed input name it as ggml's walk does. Recorded as an input.
    pub fn input(&self, ty: Ty, ne: &[i64]) -> Result<Tn, String> {
        let t = self.push(Rec::fresh(ty, ne, Leaf::Input)?);
        self.inner.borrow_mut().inputs.push(t);
        Ok(t)
    }

    /// ggml_view_1d of `t`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn view_1d(&self, t: Tn, ne0: i64, offs: usize) -> Result<Tn, String> {
        let n = self.view(t, ViewOp::View, " (view)", |d, at| d.view_1d(at, ne0, offs))?;
        Ok(self.push(n))
    }

    /// ggml_view_2d of `t`.
    pub fn view_2d(&self, t: Tn, ne0: i64, ne1: i64, nb1: usize, offs: usize) -> Result<Tn, String> {
        let n = self.view(t, ViewOp::View, " (view)", |d, at| d.view_2d(at, ne0, ne1, nb1, offs))?;
        Ok(self.push(n))
    }

    /// ggml_view_3d of `t`.
    pub fn view_3d(&self, t: Tn, ne: [i64; 3], nb1: usize, nb2: usize, offs: usize) -> Result<Tn, String> {
        let n = self.view(t, ViewOp::View, " (view)", |d, at| d.view_3d(at, ne, nb1, nb2, offs))?;
        Ok(self.push(n))
    }

    /// ggml_view_4d of `t`.
    pub fn view_4d(&self, t: Tn, ne: [i64; 4], nb: [usize; 3], offs: usize) -> Result<Tn, String> {
        let n = self.view(t, ViewOp::View, " (view)", |d, at| d.view_4d(at, ne, nb, offs))?;
        Ok(self.push(n))
    }

    /// ggml_reshape_1d..4d of `t`, by `ne`'s length.
    pub fn reshape(&self, t: Tn, ne: &[i64]) -> Result<Tn, String> {
        let n = self.view(t, ViewOp::Reshape, " (reshaped)", |d, at| d.reshape(at, ne))?;
        Ok(self.push(n))
    }

    /// ggml_permute of `t`: dim k becomes dim `axes[k]`. Desc::permute's: Err where ggml asserts (`axes` not a
    /// permutation of 0..4, the view bound) and where its trip through `int` would change an ne or the stride of a dim
    /// whose ne is not 1; a dim of 1's stride it changes is ggml's value.
    pub fn permute(&self, t: Tn, axes: [u8; 4]) -> Result<Tn, String> {
        let n = self.view(t, ViewOp::Permute, " (permuted)", |d, at| d.permute(at, axes))?;
        Ok(self.push(n))
    }

    /// `t` named `name` (ggml_set_name), which makes no tensor: `t` itself, its node renamed; never an Err.
    pub fn name(&self, t: Tn, name: &str) -> Result<Tn, String> {
        self.inner.borrow_mut().nodes[t.index()].name = Name::new(name);
        Ok(t)
    }

    /// `x` cast to f16, one node per source node, by the Rec's memo. For dense linears that read one activation: a memo
    /// hit anywhere else would make one node of what ggml has as two, and change the walk. A miss is copy.rs's
    /// `cast_f16`, copy::cast's node through this Rec, or an Err for an `x` that reaches past its root or begins within
    /// an element (`within_root`).
    pub fn cast_f16(&self, x: Tn) -> Result<Tn, String> {
        if let Some(&t) = self.inner.borrow().f16.get(&x) {
            return Ok(t);
        }
        let t = copy::cast_f16(self, x)?;
        self.inner.borrow_mut().f16.insert(x, t);
        Ok(t)
    }

    /// Err unless `t`'s bytes, from its offset to its last element's end, lie within its root's, and begin at a whole
    /// element. A view of a persistent tensor or of an import may reach past them, since a view is held to its count of
    /// elements alone, at whatever offset and strides, and a plan's lives (`held_lives`) are those of its own roots.
    /// For a `t` of a type of one element a block, whose strides its builder checks.
    pub(super) fn within_root(&self, t: Tn) -> Result<(), String> {
        let g = self.inner.borrow();
        let of = root(&g.nodes, t);
        let (d, offs, name) = (g.nodes[t.index()].d, offset(&g.nodes, t), g.nodes[of.index()].name);
        let have = root_bytes(&g.nodes, &g.externals, of);
        if past(&d, offs, have) {
            let (ne, nb) = (d.ne, d.nb);
            return Err(format!("ne {ne:?} at strides {nb:?}, {offs} B into '{name}': past its {have} B"));
        }
        let at = begin(&g.nodes, &g.externals, of);
        if d.whole_at(at.wrapping_add(offs)) { return Ok(()); }
        Err(format!("{offs} B into '{name}' at {at:#x}: within an element of {:?}", d.ty))
    }

    /// Where `t` begins, but for a multiple of ALIGN: an address in a persistent tensor, else an offset in a plan's
    /// root.
    fn begins(&self, t: Tn) -> usize {
        let g = self.inner.borrow();
        begin(&g.nodes, &g.externals, root(&g.nodes, t)).wrapping_add(offset(&g.nodes, t))
    }

    /// Whether `t` begins at a multiple of `n` B, for a kernel that reads more than one element at a time. `n` divides
    /// ALIGN.
    pub(super) fn begins_at(&self, t: Tn, n: usize) -> bool { self.begins(t) % n == 0 }

    /// A launch's node, the ops/ builders': `lk`'s launch and params, of `ty` and shape `ne`, over `src` with what the
    /// launch does to each, named `name` unless it is empty, its memory as `out` says. Err where the declarations'
    /// structure does not hold (`declared`): shapes, types and strides are the builder's to check, or its caller's to
    /// answer for. The recording holds an `Out::Into`'s Ext as it does one that `external` takes.
    ///
    /// # Safety
    /// In every run, what `lk`'s launch makes of these tensors reads and writes inside the extents they declare alone
    /// (`Desc::checked_nbytes`): the output's and each source's. The rest is held elsewhere: each extent lies within
    /// its root where the recording is planned (`held_lives`, `held_roots`), and each tensor begins at a whole element
    /// (`Desc::whole_at`). A builder shows it, or is `unsafe` itself and hands it on.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn node(&self, lk: Lk, ty: Ty, ne: &[i64], src: &[(Tn, Eff)], out: Out, dst: DstEff, name: &str)
                -> Result<Tn, String> {
        let n = self.launch(lk, ty, ne, src, out, dst, name)?;
        Ok(self.push(n))
    }

    /// `e`, a persistent tensor, as a builder's: the Rec's External node of its key, one per key (`interned`'s), its
    /// name the Ext's. The rollbacks' and the restores' reads of their producer's tensors are `import`'s.
    pub fn external(&self, e: &Ext) -> Tn { self.interned(e) }

    /// `i`, a root of the plan an ordered plan reads, as a builder's: the Rec's Import node of its key,
    /// `ExtKey::import`'s, one per key, an external leaf as `external`'s node is, its Desc and name the root's.
    /// plan_nodes (`imports_from`) and finish_ordered refuse it unless the plan reads `i.from`.
    pub fn import(&self, i: &Import) -> Tn {
        let known = self.inner.borrow().exts.get(&i.key).copied();
        known.unwrap_or_else(|| {
            let g = &mut *self.inner.borrow_mut();
            g.imports.push(*i);
            g.nodes.push(Node { d: i.d, mem: Mem::Import(g.imports.len() as u32 - 1), op: Op::Leaf(Leaf::External),
                                src: [None; MAX_SRC], eff: NO_EFF, dst: DstEff::Full, name: i.name });
            let t = Id(g.nodes.len() as u32 - 1);
            g.exts.insert(i.key, t);
            t
        })
    }

    /// Err unless each of this Rec's imports is a root of `reads`, the plan its ordered plan reads: plan_nodes'. The
    /// executor's guard sees only the plan's `reads`, and the lanes' plans share a base, so that another lane's import
    /// would read where this lane's producer wrote.
    pub fn imports_from(&self, reads: PlanId) -> Result<(), String> {
        match self.inner.borrow().imports.iter().find(|i| i.from != reads) {
            Some(i) => Err(format!("plan_nodes: {} is plan {:?}'s, and the plan reads {reads:?}", i.name, i.from)),
            None => Ok(()),
        }
    }

    /// `t`'s type, shape and strides -- ggml's type as a Ty, its ne and nb -- as its node holds them: a made tensor's
    /// as its maker computed them, a persistent one's Ext's, another plan's root its Import's. A panic for an Id past
    /// this Rec's nodes; another Rec's Id within them reads this Rec's node at its place.
    pub fn d(&self, t: Tn) -> Desc { self.inner.borrow().nodes[t.index()].d }

    /// `t`'s source in ggml's slot `k`, None where the slot is empty, as its node holds them (an external node has
    /// none); a panic past MAX_SRC, and where `d` panics.
    pub fn src(&self, t: Tn, k: usize) -> Option<Tn> { self.inner.borrow().nodes[t.index()].src[k] }

    /// `t`'s memory as its node holds it: its root and offset where ggml has a view_src and view_offs; a panic where
    /// `d` panics. `mem` and `ext` read what `finish` plans from, which reads the nodes itself: the tests' readers, and
    /// `mem` Plan::export's, which exports an Owned root alone.
    pub fn mem(&self, t: Tn) -> Mem { self.inner.borrow().nodes[t.index()].mem }

    /// Where `t` lies in `p`, the plan this Rec was finished into, as `resolve` last linked it, and its Desc: its
    /// root's place, an owned root's in `p`'s layout, a persistent tensor's address, an import's at the producer's
    /// base, plus its offset in the root. plan.rs's Backend::read takes it, for a rollback's import and its view; a
    /// run's feeds and reads take the slots. Err, naming the plan and the node, for a root `p` does not place, an
    /// import without a producer's base and a plan not linked.
    pub fn place(&self, p: &Planned, t: Tn) -> Result<(usize, Desc), String> {
        let g = self.inner.borrow();
        let unit = || format!("plan {:?}: node {} ({})", p.id, t.index(), g.nodes[t.index()].name);
        let owned = |r: Id| p.owned.iter().position(|&o| o == r).map(|k| k as u32);
        let (link, offs) = root_link(&g.nodes, &g.externals, t, owned);
        let (base, producer) = p.at.ok_or_else(|| format!("{}: the plan is not linked", unit()))?;
        let at = linked(link, base, producer, &p.layout.offsets, &p.imports).map_err(|e| format!("{}: {e}", unit()))?;
        Ok((at + offs, g.nodes[t.index()].d))
    }

    /// What the persistent tensor is whose memory `t`'s is, where it is External: an external's node, an Into node. Not
    /// its Ext, by which a copy could write a tensor that its owner gives to nobody (`Exl3Counters`)
    #[cfg(any(test, feature = "test-support"))]
    pub fn ext(&self, t: Tn) -> Option<Seen> {
        let g = self.inner.borrow();
        match g.nodes[t.index()].mem {
            Mem::External(i) => Some(*g.externals[i as usize]),
            _ => None,
        }
    }

    /// An order pin of this Rec's graph: `t` expanded before the outputs, in pin order, and left unflagged, so that
    /// what it reaches comes first -- the routing tail as one run, a KDA store right after its scan. Which nodes a
    /// graph pins is its builder's choice. The Rec keeps the pin, forgetting it with the recording, so that a build
    /// that fails leaves no pin to the next.
    pub fn pin(&self, t: Tn) { self.inner.borrow_mut().pins.push(t); }

    /// The pins in pin order, duplicates kept: read, never taken. A `pin` while the list it returns is held panics (the
    /// Rec's RefCell is borrowed).
    #[cfg_attr(not(test), allow(dead_code))] // the tests read it; finish walks the field
    pub fn pins(&self) -> Ref<'_, [Tn]> { Ref::map(self.inner.borrow(), |g| g.pins.as_slice()) }

    /// An output read back as f32: flagged OUTPUT, so its root lives to the end. `out`, `out_i32` and `sink` set the
    /// roles `finish` flags and expands, each list in call order.
    pub fn out(&self, t: Tn) { self.inner.borrow_mut().outs.push(t); }

    /// An output read back as i32: as `out`, expanded after every `out`.
    pub fn out_i32(&self, t: Tn) { self.inner.borrow_mut().outs_i32.push(t); }

    /// A tensor computed and never read back (a cache's write): as `out`, expanded after every output.
    pub fn sink(&self, t: Tn) { self.inner.borrow_mut().sinks.push(t); }

    /// The outputs in call order, read, never taken, as `pins` is: a role set while the list is held panics.
    pub fn outs(&self) -> Ref<'_, [Tn]> { Ref::map(self.inner.borrow(), |g| g.outs.as_slice()) }

    /// The i32 outputs, read as `outs` is.
    #[cfg_attr(not(test), allow(dead_code))] // the tests read it; finish walks the field
    pub fn outs_i32(&self) -> Ref<'_, [Tn]> { Ref::map(self.inner.borrow(), |g| g.outs_i32.as_slice()) }

    /// The sinks, read as `outs` is.
    #[cfg_attr(not(test), allow(dead_code))] // the tests read it; finish walks the field
    pub fn sinks(&self) -> Ref<'_, [Tn]> { Ref::map(self.inner.borrow(), |g| g.sinks.as_slice()) }

    /// `t`'s node as recorded: what ops.rs's frozen table holds to each case's declarations, and the name Plan::export
    /// gives a root.
    pub fn recorded(&self, t: Tn) -> Node { self.inner.borrow().nodes[t.index()] }
}

/// `external` interns persistent tensors by key. `node` records a fresh launch.
impl Rec {
    /// A persistent tensor's node, one per key: `e` again, by its key, is its first node, whatever its name. A panic
    /// for a key that comes again with another Desc, address or owner, which `Ext::foreign`'s caller alone can give:
    /// the first node would stand for memory it is not in, or the recording not hold the second's.
    fn interned(&self, e: &Ext) -> Id {
        let known = self.inner.borrow().exts.get(&e.key).copied();
        if let Some(t) = known {
            let g = self.inner.borrow();
            if let Mem::External(k) = g.nodes[t.index()].mem {
                let first = &g.externals[k as usize];
                assert!((first.d, first.at) == (e.d, e.at) && first.keep.same(&e.keep),
                        "external: one key for two tensors, or for one of two owners: {first:?} and {e:?}");
            }
            return t;
        }
        let mem = self.external_mem(e.clone());
        let t = self.push(Node { d: e.d, mem, op: Op::Leaf(Leaf::External), src: [None; MAX_SRC], eff: NO_EFF,
                                 dst: DstEff::Full, name: e.name });
        self.inner.borrow_mut().exts.insert(e.key, t);
        t
    }

    /// Build a launch node for `lk` of type `ty` and shape `ne`. Each source in `src` declares its effect,
    /// `dst` describes writes to the output and `out` determines where the output lives.
    /// - `New`: a fresh contiguous root the plan owns;
    /// - `Alias(k)`: an in-place output (copy's, set_rows'): `ty` and `ne` as given (theirs are those of src k), src
    ///   k's strides, and src k's memory -- a View of its root at its offset, or of src k itself where it is a root,
    ///   an External's included;
    /// - `Within(k)`: exl3_moe_down's: its own contiguous strides at offset 0 of src k, which must be a root (an owned
    ///   one or an External's);
    /// - `Into(e)`: the restore's kda_put: its own strides at `e`'s address, the plan's no more than `e`'s node is; a
    ///   node of its own, never `e`'s, so that two puts into one sink are two nodes, as two ggml structs are.
    ///
    /// `node`'s node: Err where the declarations' structure does not hold (`declared`) and where the output's size does
    /// not fit (`packed_bytes`).
    #[allow(clippy::too_many_arguments)]
    fn launch(&self, lk: Lk, ty: Ty, ne: &[i64], src: &[(Id, Eff)], out: Out, dst: DstEff, name: &str)
              -> Result<Node, String> {
        declared(name, ne, src, out, dst, |b| matches!(self.inner.borrow().nodes[b.index()].mem, Mem::View { .. }))?;
        packed_bytes(ty, padded(ne)).map_err(|e| format!("{name}: {e}"))?;
        let mut d = Desc::new(ty, ne);
        // over other memory, whose type may be another
        let over = match out {
            Out::New => 0,
            Out::Alias(k) | Out::Within(k) => self.begins(src[k as usize].0),
            Out::Into(e) => e.at.0.get() as usize,
        };
        if !d.whole_at(over) { return Err(format!("{name}: an output at {over:#x}: within an element of {ty:?}")); }
        let mem = match out {
            Out::New => Mem::Owned,
            Out::Alias(k) => {
                let b = src[k as usize].0;
                let g = self.inner.borrow();
                let n = &g.nodes[b.index()];
                d.nb = n.d.nb;
                match n.mem {
                    Mem::View { .. } => n.mem,
                    _ => Mem::View { root: b, offs: 0 },
                }
            }
            Out::Within(k) => Mem::View { root: src[k as usize].0, offs: 0 },
            Out::Into(e) => self.external_mem(e.clone()),
        };
        // the slots and effects in arrays: a warm Rec records a launch without allocating
        let (mut slots, mut eff) = ([None; MAX_SRC], NO_EFF);
        for (k, &(t, e)) in src.iter().enumerate() {
            slots[k] = Some(t);
            eff[k] = e;
        }
        Ok(Node { d, mem, op: Op::Launch(lk), src: slots, eff, dst, name: Name::new(name) })
    }
}

/// Check the launch declarations. Each launch takes at most MAX_SRC sources and has one to four dimensions.
/// Alias and Within must name a source the launch writes (Out, OutPart or InOut). Within also requires a root.
/// Into requires an Unwritten output.
fn declared(name: &str, ne: &[i64], src: &[(Id, Eff)], out: Out, dst: DstEff, view: impl Fn(Id) -> bool)
            -> Result<(), String> {
    if src.len() > MAX_SRC {
        return Err(format!("{name}: {} sources, more than the {MAX_SRC} ggml_ext asserts", src.len()));
    }
    if !(1..=4).contains(&ne.len()) {
        return Err(format!("{name}: a launch of {} dims, which ggml_new_tensor_impl asserts are 1 to 4", ne.len()));
    }
    // the source an output in place is on: one the launch writes
    let on = |k: u8, how: &str| {
        let &(t, eff) = src.get(k as usize)
            .ok_or_else(|| format!("{name}: {how} source {k}, of {} sources", src.len()))?;
        if !matches!(eff, Eff::Out | Eff::OutPart | Eff::InOut) {
            return Err(format!("{name}: {how} source {k}, declared {eff:?}: a source the launch does not write"));
        }
        Ok(t)
    };
    match out {
        Out::New => {}
        Out::Alias(k) => {
            on(k, "in place on")?;
        }
        Out::Within(k) => {
            if view(on(k, "within")?) {
                return Err(format!("{name}: within source {k}, a view: its output's view_src would be no root"));
            }
        }
        Out::Into(e) => {
            if dst != DstEff::Unwritten {
                return Err(format!("{name}: into {}, its output {dst:?}: a sink's is Unwritten", e.name));
            }
        }
    }
    Ok(())
}

/// `t`'s offset in its root: a view's, else 0
fn offset(nodes: &[Node], t: Id) -> usize {
    if let Mem::View { offs, .. } = nodes[t.index()].mem { offs } else { 0 }
}

/// The bytes of root `r`: its Desc's, and an Into node's its sink's, whose memory it writes
fn root_bytes(nodes: &[Node], externals: &[Ext], r: Id) -> usize {
    match nodes[r.index()].mem {
        Mem::External(e) => externals[e as usize].d.nbytes(),
        _ => nodes[r.index()].d.nbytes(),
    }
}

/// Where root `r` begins: a persistent tensor's address; 0 for a plan's own root and for its producer's, which lie at
/// multiples of ALIGN.
fn begin(nodes: &[Node], externals: &[Ext], r: Id) -> usize {
    match nodes[r.index()].mem {
        Mem::External(e) => externals[e as usize].at.0.get() as usize,
        _ => 0,
    }
}

/// Whether a tensor of `d` at `offs` of a root reaches past the root's `have` bytes: one of 0 bytes never, and one
/// whose extent ggml_nbytes wraps, or whose end is past 2^64, always
fn past(d: &Desc, offs: usize, have: usize) -> bool {
    d.checked_nbytes().is_none_or(|b| b > 0 && offs.checked_add(b).is_none_or(|end| end > have))
}

/// ggml_visit_parents_graph (ggml.c:7368-7434) from `t`, as ggml_build_forward_expand calls it (compute,
/// LEFT_TO_RIGHT), with `stack` for its recursion -- a node and the slot of its next source -- so that a chain of any
/// depth is walked in the heap. A node is marked visited on entry, its sources are visited in slot order, then it goes
/// to the leaf list if it is a leaf and to the node list otherwise; a view's parent is its source in slot 0, and a
/// View's root is not followed. A visited node met again changes nothing. ggml's branch there (7376-7390, the fork's,
/// not upstream's) visits again the sources that lack the COMPUTE flag, but a non-leaf has it from its first visit
/// (7369-7371), which comes before any reader's, so only leaves lack it, and leaves have no sources: the branch neither
/// flags nor adds a node.
fn expand(nodes: &[Node], marks: &mut [Mark], stack: &mut Vec<(Id, u8)>, t: Id, out: &mut Planned) {
    if marks[t.index()].visited {
        return;
    }
    marks[t.index()].visited = true;
    stack.push((t, 0));
    while let Some(&(n, next)) = stack.last() {
        let src = &nodes[n.index()].src;
        match (next as usize..MAX_SRC).find_map(|k| src[k].map(|s| (k, s))) {
            Some((k, s)) => {
                let top = stack.len() - 1;
                stack[top].1 = k as u8 + 1;
                if !marks[s.index()].visited {
                    marks[s.index()].visited = true;
                    stack.push((s, 0));
                }
            }
            None => {
                stack.pop();
                if let Op::Leaf(_) = nodes[n.index()].op {
                    out.leaves.push(n);
                } else {
                    marks[n.index()].walked = true;
                    out.order.push(n);
                }
            }
        }
    }
}

/// ggml_set_output (ggml.c:8130-8134): `t`'s OUTPUT flag and, up its view_src, its root's.
fn set_output(nodes: &[Node], marks: &mut [Mark], t: Id) {
    marks[t.index()].output = true;
    marks[root(nodes, t).index()].output = true;
}

/// The roots the plan owns and their lives, over the walk's node list: for each node, views of externals included, the
/// node and then each source in slot order touched at the node's index. A touch of `t` at `i` finds its root and does
/// nothing unless the plan owns it. The first makes the root's life -- from `i` if the root is in the node list and no
/// input, else from 0; its size the HIP buffer type's (Desc::alloc_size) rounded up to ALIGN -- and puts the root in
/// `owned`; every touch extends the life to `i`, and to the last node if `t` or its root is flagged OUTPUT.
fn lives(nodes: &[Node], marks: &mut [Mark], out: &mut Planned) {
    let last = (out.order.len().max(1) - 1) as u32;
    let Planned { order, owned, lives, .. } = out;
    let mut touch = |t: Id, i: u32| {
        let r = root(nodes, t);
        if nodes[r.index()].mem != Mem::Owned {
            return;
        }
        let k = match marks[r.index()].life {
            Some(k) => k as usize,
            None => {
                let input = nodes[r.index()].op == Op::Leaf(Leaf::Input);
                let from = if marks[r.index()].walked && !input { i } else { 0 };
                let size = nodes[r.index()].d.alloc_size().div_ceil(ALIGN) * ALIGN;
                marks[r.index()].life = Some(owned.len() as u32);
                owned.push(r);
                lives.push(Life { size, from, to: i });
                owned.len() - 1
            }
        };
        lives[k].to = lives[k].to.max(i);
        if marks[t.index()].output || marks[r.index()].output {
            lives[k].to = last;
        }
    };
    for (i, &t) in order.iter().enumerate() {
        touch(t, i as u32);
        for &s in nodes[t.index()].src.iter().flatten() {
            touch(s, i as u32);
        }
    }
}

/// The lives check: `p`'s lives held to its own tape and roles on every finish. Each root the plan owns that a launch
/// touches -- its output, an in-place one's (Alias) and one within a source's (Within) too, and each source, a view
/// through its tape root -- is live at the launch's step (`steps`) and holds that tensor's extent there: its offset
/// plus Desc::checked_nbytes, the strided extent, which ggml's view bound (`view_place`'s contiguous size) does not
/// read, within the life's size, alloc_size rounded to ALIGN; an extent ggml_nbytes wraps (a stride near 2^64 over a
/// dim of more than 1: checked_nbytes' None) or an end past 2^64 lies past every life; a tensor of 0 bytes touches
/// none. Each input it owns lives from the first step (0), before which it is fed; each output, i32 output and sunk
/// root (`sunk`, the sinks' root links) to the last step, after which it is read or a reader plan imports it. With
/// layout::check_with, which keeps roots live at once apart, no launch touches bytes another root holds at its step:
/// the layout is safe for the tape the executor runs. The step and role rules restate how `lives` makes the lives; the
/// extent rule is this check's alone. An ordered plan owns nothing: nothing to hold. Allocates nothing. The Err names
/// the plan, the launch (its index in the tape, its name, its step, the bytes it touches, or 'an extent ggml_nbytes
/// wraps', and their offset) or the role, and the root (its index in `owned`, its node, its life).
fn held_lives(p: &Planned, sunk: impl Iterator<Item = Link>) -> Result<(), String> {
    let last = (p.order.len().max(1) - 1) as u32;
    let unit = |what: String, k: u32| {
        let (t, l) = (p.owned[k as usize].index(), p.lives[k as usize]);
        format!("lives: plan {:?}: {what}: owned root {k} (node {t}) {l:?}", p.id)
    };
    for (n, (op, &i)) in p.tape.ops.iter().zip(&p.steps).enumerate() {
        for x in once(op.dst).chain(op.srcs.into_iter().filter(|&s| s != NONE)) {
            let x = &p.tape.tensors[x as usize];
            let Link::Owned(k) = p.links[x.root as usize] else { continue };
            let (l, bytes) = (p.lives[k as usize], Desc { ty: x.t.ty, ne: x.t.ne, nb: x.t.nb }.checked_nbytes());
            // an empty tensor touches no byte, whatever its offset (ggml's view bound passes one past an empty root);
            // an extent ggml_nbytes wraps (None: a stride near 2^64 over a dim of more than 1) or an end past 2^64
            // lies past every life
            let past = bytes.is_none_or(|b| b > 0 && x.offs.checked_add(b).is_none_or(|e| e > l.size));
            if !(l.from..=l.to).contains(&i) || past {
                let name = String::from_utf8_lossy(&p.tape.names[n]);
                let bytes = bytes.map_or("an extent ggml_nbytes wraps".into(), |b| format!("{b} B"));
                let what = format!("launch {n} '{}' at step {i} touches {bytes} at {}", name.trim_end_matches('\0'),
                                   x.offs);
                return Err(unit(what, k));
            }
        }
    }
    let roles = p.slots.iter().map(|s| (s.io == Io::Feed, s.link)).chain(sunk.map(|l| (false, l)));
    for (fed, link) in roles {
        let Link::Owned(k) = link else { continue };
        let l = p.lives[k as usize];
        if (fed && l.from != 0) || (!fed && l.to != last) {
            return Err(unit(format!("{} outside its life", if fed { "fed" } else { "read after the run" }), k));
        }
    }
    Ok(())
}

/// The effect checks' working memory: each node's marks, the accesses of the tape that runs and the ancestor walk's
/// stack, refilled per check with every capacity kept, so that a check grows none of them once a plan as large was
/// checked. The Backend holds one beside its held plan, which the finishes at startup grow, so that a prefill chunk's
/// check makes no host block of 64 KiB or more (backend.rs).
#[derive(Default)]
pub struct Effects {
    marks: Vec<EffMark>,
    acc: Vec<Access>,
    stack: Vec<Id>,
}

/// What the effect checks know of a node: its step in the plan (UNWALKED where the plan does not run it), the ancestor
/// walk's stamp, whether a launch writes in place on it (an owned root's), and an owned root's definition and the
/// launch that set it
#[derive(Clone, Copy)]
struct EffMark { step: u32, seen: u32, by: u32, inplace: bool, def: Def }

/// The step of a node the plan does not run
const UNWALKED: u32 = u32::MAX;

/// A node before the checks mark it
const FRESH: EffMark = EffMark { step: UNWALKED, seen: 0, by: 0, inplace: false, def: Def::Unset };

/// An owned root's bytes as the definition check walks the tape: not yet written, fed before the run (an input),
/// written by a launch (Part counts), or taken as a launch's scratch since
#[derive(Clone, Copy, PartialEq, Eq)]
enum Def { Unset, Fed, Written, Scratch }

/// Where an access's bytes lie: a persistent tensor's addresses (aliases share them), the producer's bytes an import
/// lies in, or an owned root's own
#[derive(Clone, Copy, PartialEq, Eq)]
enum Space { At, Import, Owned(Id) }

/// One launch's read or write of one source's bytes, `lo..hi` in `space`
#[derive(Clone, Copy)]
struct Access { step: u32, node: Id, slot: u8, write: bool, space: Space, lo: usize, hi: usize }

/// `t`'s bytes for the hazard check: its root's space, from its offset there to its end (Desc::checked_nbytes; an
/// extent it cannot tell, to the space's end); None for a tensor of no bytes, which touches none
fn span(nodes: &[Node], externals: &[Ext], imports: &[Import], t: Id) -> Option<(Space, usize, usize)> {
    let (r, offs) = match nodes[t.index()].mem {
        Mem::View { root, offs } => (root, offs),
        _ => (t, 0),
    };
    let (space, at) = match nodes[r.index()].mem {
        Mem::External(e) => (Space::At, externals[e as usize].at.0.get() as usize),
        Mem::Import(i) => (Space::Import, imports[i as usize].offs),
        _ => (Space::Owned(r), 0),
    };
    let lo = at.saturating_add(offs);
    match nodes[t.index()].d.checked_nbytes() {
        Some(0) => None,
        n => Some((space, lo, n.map_or(usize::MAX, |n| lo.saturating_add(n)))),
    }
}

/// Whether `to`, a launch at step `floor`, is among `from`'s ancestors: a walk back through every source slot -- a
/// view's source, Order sources too -- that skips a launch before `floor`, which a topological walk puts before `to`,
/// so that it cannot follow it; views and leaves at any step (an ordered plan lists its views anywhere)
fn reaches(nodes: &[Node], marks: &mut [EffMark], stack: &mut Vec<Id>, from: Id, to: Id, floor: u32, stamp: u32)
           -> bool {
    stack.clear();
    stack.push(from);
    while let Some(n) = stack.pop() {
        for s in nodes[n.index()].src.into_iter().flatten() {
            if s == to {
                return true;
            }
            let m = &mut marks[s.index()];
            if m.seen == stamp || (matches!(nodes[s.index()].op, Op::Launch(_)) && m.step < floor) {
                continue;
            }
            m.seen = stamp;
            stack.push(s);
        }
    }
    false
}

impl Rec {
    /// The effect checks of `p`, the plan this Rec was last finished into, over its tape's launches in their steps,
    /// each source's effect as its builder declared it (lk.rs's Eff): In read, Out and OutPart written, InOut both,
    /// Scratch the launch's own, Restoring and Order no access; an output Unwritten no access, one in place its
    /// source's write:
    /// - unreached: every launch of the recording that writes a persistent tensor or an import (a source Out, OutPart
    ///   or InOut on one) is the plan's, so that the walk drops no write;
    /// - definition: no launch reads an owned root (In, InOut or Restoring) that is neither fed (an input) nor written
    ///   by a launch before it (a source Out, OutPart or InOut, or its output Full or Part: Part counts), nor one a
    ///   launch took as scratch since it was; Scratch is a scratch leaf the plan owns;
    /// - hazard: each access after a write whose bytes meet it -- by address plus extent, never by key, so that two
    ///   keys over one range meet -- reaches the writer through its sources (`reaches`); a reader before the writer is
    ///   among the writer's ancestors (an edge either way, so that the verdict is the graph's and not the walk's). Over
    ///   persistent tensors, imports and the owned roots a launch writes in place (a fresh output's readers reach it by
    ///   construction);
    /// - width: an output in place (Alias, Within), written or not (a later launch takes its extent as its source's),
    ///   lies inside a source the launch writes, whose access the hazard check holds: so that no declared output
    ///   reaches bytes past its source's that no access names.
    ///
    /// Allocates nothing once `e` checked a plan as large. Err naming the plan, the launches and the bytes.
    pub fn effects(&self, p: &Planned, e: &mut Effects) -> Result<(), String> {
        let g = self.inner.borrow();
        let (nodes, externals, imports) = (&g.nodes, &g.externals, &g.imports);
        let Effects { marks, acc, stack } = e;
        marks.clear();
        marks.resize(nodes.len(), FRESH);
        acc.clear();
        for (i, &t) in p.order.iter().enumerate() {
            marks[t.index()].step = i as u32;
        }
        let unit = |what: String| format!("effects: plan {:?}: {what}", p.id);
        let name = |t: Id| format!("'{}' (node {})", nodes[t.index()].name, t.index());
        let writes = |f: Eff| matches!(f, Eff::Out | Eff::OutPart | Eff::InOut);
        let owned = |t: Id| nodes[root(nodes, t).index()].mem == Mem::Owned;
        for (k, n) in nodes.iter().enumerate() {
            // matches!, not ==: Op's PartialEq stays inlined where lives compares it
            if matches!(n.op, Op::Leaf(Leaf::Input)) {
                marks[k].def = Def::Fed;
            }
            if !matches!(n.op, Op::Launch(_)) || n.d.empty() || marks[k].step != UNWALKED {
                continue;
            }
            let written = (0..MAX_SRC).find_map(|s| n.src[s].filter(|&t| writes(n.eff[s]) && !owned(t))
                .map(|t| (s, t)));
            if let Some((s, t)) = written {
                return Err(unit(format!("launch {} writes {} (source {s}, {:?}) and is not in the plan: nothing \
                                         the plan runs reaches it", name(Id(k as u32)), name(root(nodes, t)),
                                        n.eff[s])));
            }
        }
        let launches = || p.steps.iter().map(|&i| (i, p.order[i as usize]));
        for (_, t) in launches() {
            let n = &nodes[t.index()];
            for (s, f) in n.src.iter().zip(n.eff) {
                if let Some(s) = s.filter(|&s| writes(f) && owned(s)) {
                    marks[root(nodes, s).index()].inplace = true;
                }
            }
        }
        for (i, t) in launches() {
            let n = &nodes[t.index()];
            let at = || format!("launch {} at step {i}", name(t));
            // its output in place inside a source it writes (an output of no bytes reaches none)
            let in_place = matches!(n.mem, Mem::View { .. });
            if let Some((space, lo, hi)) = in_place.then(|| span(nodes, externals, imports, t)).flatten() {
                let holds = |(s, f): (&Option<Id>, Eff)| writes(f) && s.and_then(|s| span(nodes, externals, imports, s))
                    .is_some_and(|(o, a, b)| o == space && a <= lo && hi <= b);
                if !n.src.iter().zip(n.eff).any(holds) {
                    return Err(unit(format!("{} writes its output in place over {} {lo:#x}..{hi:#x}, past every \
                                             source it writes", at(), name(root(nodes, t)))));
                }
            }
            for (k, (s, f)) in n.src.iter().zip(n.eff).enumerate() {
                let Some(s) = *s else { continue };
                let r = root(nodes, s);
                let (m, mine) = (marks[r.index()], nodes[r.index()].mem == Mem::Owned);
                let read = matches!(f, Eff::In | Eff::InOut | Eff::Restoring);
                if mine && read && !matches!(m.def, Def::Fed | Def::Written) {
                    let why = if m.def == Def::Scratch { format!("as data after launch {} took it as scratch",
                                                                 name(Id(m.by))) }
                              else { "before any launch wrote it".into() };
                    return Err(unit(format!("{} reads owned root {} (source {k}, {f:?}) {why}", at(), name(r))));
                }
                if f == Eff::Scratch && !(mine && matches!(nodes[r.index()].op, Op::Leaf(Leaf::Scratch))) {
                    return Err(unit(format!("{} takes {} as scratch (source {k}): not a scratch leaf the plan owns",
                                            at(), name(r))));
                }
                let write = writes(f);
                if (write || f == Eff::In) && (!mine || m.inplace) {
                    if let Some((space, lo, hi)) = span(nodes, externals, imports, s) {
                        acc.push(Access { step: i, node: t, slot: k as u8, write, space, lo, hi });
                    }
                }
            }
            for (s, f) in n.src.iter().zip(n.eff) {
                let Some(s) = s.filter(|&s| owned(s)) else { continue };
                let m = &mut marks[root(nodes, s).index()];
                match f {
                    Eff::Out | Eff::OutPart | Eff::InOut => (m.def, m.by) = (Def::Written, t.0),
                    Eff::Scratch => (m.def, m.by) = (Def::Scratch, t.0),
                    _ => {}
                }
            }
            if n.dst != DstEff::Unwritten && owned(t) {
                let m = &mut marks[root(nodes, t).index()];
                (m.def, m.by) = (Def::Written, t.0);
            }
        }
        let bytes = |a: &Access| {
            let s = nodes[a.node.index()].src[a.slot as usize].map_or(a.node, |s| root(nodes, s));
            format!("{} {:#x}..{:#x} (source {})", name(s), a.lo, a.hi, a.slot)
        };
        let mut stamp = 0;
        for (k, w) in acc.iter().enumerate().filter(|(_, a)| a.write) {
            // the accesses are in step order, a launch's together: those after `w`'s launch
            let meets = |a: &&Access| a.step > w.step && a.space == w.space && a.lo < w.hi && w.lo < a.hi;
            let after = acc[k + 1..].iter().filter(meets);
            for a in after {
                stamp += 1;
                if !reaches(nodes, marks, stack, a.node, w.node, w.step, stamp) {
                    return Err(unit(format!("launch {} at step {} {} {} after launch {} at step {} wrote {}, with \
                                             no edge from the writer", name(a.node), a.step,
                                            if a.write { "writes" } else { "reads" }, bytes(a), name(w.node), w.step,
                                            bytes(w))));
                }
            }
            // and the reads before it, which the writer reaches: an edge either way, so that no walk order decides (a
            // write before it was held above, as that writer's later access, by the same walk)
            let before = |a: &&Access| !a.write && a.step < w.step && a.space == w.space && a.lo < w.hi && w.lo < a.hi;
            for a in acc[..k].iter().filter(before) {
                stamp += 1;
                if !reaches(nodes, marks, stack, w.node, a.node, a.step, stamp) {
                    return Err(unit(format!("launch {} at step {} writes {} after launch {} at step {} read {}, with \
                                             no edge to it", name(w.node), w.step, bytes(w), name(a.node), a.step,
                                            bytes(a))));
                }
            }
        }
        Ok(())
    }

    /// The lives check's extent rule (`held_lives`) for the roots no plan owns: each tensor a launch of `order` touches
    /// in a persistent tensor or in an import, its output and each source, lies within its root's bytes, a restore's
    /// output within its sink's. ggml's view bound (`view_place`'s) reads the contiguous size alone, so a view at wide
    /// strides passes it. An empty launch runs none and touches nothing. plan.rs's `ours` and `ordered` hold every plan
    /// that can run to it, not `finish`, which places a recording and leaves to them whether it runs. Allocates
    /// nothing. The Err names the launch, the tensor's extent and offset, and the root.
    pub(super) fn held_roots(&self, order: &[Id]) -> Result<(), String> {
        let g = self.inner.borrow();
        for (i, &t) in order.iter().enumerate() {
            let n = &g.nodes[t.index()];
            if !matches!(n.op, Op::Launch(_)) || n.d.empty() { continue; }
            for x in once(t).chain(n.src.iter().flatten().copied()) {
                let r = root(&g.nodes, x);
                if g.nodes[r.index()].mem == Mem::Owned { continue; }
                let (d, offs) = (&g.nodes[x.index()].d, offset(&g.nodes, x));
                let have = root_bytes(&g.nodes, &g.externals, r);
                if past(d, offs, have) {
                    let bytes = d.checked_nbytes().map_or("an extent ggml_nbytes wraps".into(), |b| format!("{b} B"));
                    return Err(format!("roots: launch '{}' at step {i} touches {bytes} at {offs} of '{}', its {have} B",
                                       n.name, g.nodes[r.index()].name));
                }
            }
        }
        Ok(())
    }

    /// The effect checks' rule against every region: each persistent tensor the recording interned (its externals,
    /// reached or not) outside every one of `regions`, each a base and a size -- mem.rs's table of the live plan
    /// regions -- its extent (Desc::checked_nbytes) meeting none (`meets`). Allocates nothing. Err naming the first, in
    /// the externals' order, and the region it meets.
    pub fn clear_of(&self, regions: &[(usize, usize)]) -> Result<(), String> {
        for e in &self.inner.borrow().externals {
            let (at, bytes) = (e.at.0.get() as usize, e.d.checked_nbytes());
            let Some(&(base, size)) = regions.iter().find(|&&(base, size)| meets(at, bytes, base, size)) else {
                continue;
            };
            let bytes = bytes.map_or("an extent ggml_nbytes wraps".into(), |b| format!("{b} B"));
            return Err(format!("regions: a persistent tensor's {bytes} at {at:#x} ('{}'), inside a live plan region \
                                {base:#x}..{:#x}", e.name, base + size));
        }
        Ok(())
    }

    /// Err for a persistent tensor the recording interned whose memory is not of the kind its plan runs on, host memory
    /// where `host` and the device's else: a CPU Backend, which only a test build has, would hand its host copies and
    /// its audit a device address, and the GPU a host's. Two Backends on the GPU may share one. Allocates nothing.
    #[cfg(any(test, feature = "test-support"))]
    pub(super) fn held_as(&self, host: bool) -> Result<(), String> {
        let kind = |host| if host { "host memory" } else { "device memory" };
        match self.inner.borrow().externals.iter().find(|e| e.keep.stream().is_none() != host) {
            Some(e) => Err(format!("'{}' at {:#x}: {}, for a plan on {}", e.name, e.at.0.get(), kind(!host),
                                   kind(host))),
            None => Ok(()),
        }
    }

    /// The effect checks' containment rule: each arena entry the recording interned (an external that an owner of ours
    /// holds; an `Ext::foreign` is skipped, its memory no arena's), its extent (Desc::checked_nbytes) whole inside
    /// exactly one of `owners`, each a base and a size -- mem.rs's table of the live persistent owners -- where
    /// `clear_of` holds it outside every live plan region. An owner made with these checks off is in no table, so its
    /// entries are refused on any Backend with them on. The entries held; allocates nothing. Err naming the first
    /// that is not, in the externals' order, and how many owners hold it.
    pub fn held_in(&self, owners: &[(usize, usize)]) -> Result<usize, String> {
        let mut held = 0;
        for e in self.inner.borrow().externals.iter().filter(|e| matches!(e.keep, Keep::Owner(_))) {
            let (at, bytes) = (e.at.0.get() as usize, e.d.checked_nbytes());
            let end = bytes.and_then(|b| at.checked_add(b));
            let k = owners.iter().filter(|&&(base, size)| base <= at && end.is_some_and(|x| x <= base + size)).count();
            if k != 1 {
                let bytes = bytes.map_or("an extent ggml_nbytes wraps".into(), |b| format!("{b} B"));
                return Err(format!("owners: an arena entry's {bytes} at {at:#x} ('{}') lies whole inside {k} live \
                                    persistent owners, not one", e.name));
            }
            held += 1;
        }
        Ok(held)
    }
}

/// The plan's tape, over its node list: each launch but an empty one -- views, reshapes and permutes are View nodes and
/// leaves no nodes, and ggml's COMPUTE flag is not asked for, as every node a walk or plan_nodes adds has it -- its
/// output, then each source in slot order (`intern`), the op its launch over them with its params, named by its node,
/// lowered into its steps as it is added (`Tape::push`). An unnamed launch is named node_N, N its place in the node
/// list, views counted, as ggml's walk names it (ggml.c:7425-7427), where the list is `walked` (finish's), and stays
/// unnamed where it is not (finish_ordered's: ggml_graph_add_node names nothing). The corpus's canon leaves node_N out.
fn tape(nodes: &[Node], externals: &[Ext], marks: &mut [Mark], walked: bool, out: &mut Planned) {
    let Planned { order, tape, links, steps, .. } = out;
    for (i, &t) in order.iter().enumerate() {
        let n = &nodes[t.index()];
        let Op::Launch(lk) = n.op else { continue };
        if n.d.empty() {
            continue;
        }
        let dst = intern(nodes, externals, marks, t, tape, links);
        let mut srcs = [NONE; MAX_SRC];
        for (k, s) in n.src.iter().enumerate() {
            if let Some(s) = *s {
                srcs[k] = intern(nodes, externals, marks, s, tape, links);
            }
        }
        steps.push(i as u32);
        let mut name = [0u8; 32];
        if walked && n.name.as_bytes().is_empty() {
            // in the name's own bytes: a warm finish allocates nothing
            let _ = write!(&mut name[..], "node_{i}");
        }
        for (b, &c) in name.iter_mut().zip(n.name.as_bytes()) {
            *b = c;
        }
        tape.push(lk, dst, srcs, name);
    }
}

/// `t`'s place in the tape's tensors, added the first time it is met, a View after its root: a
/// View's root and offset are its Mem's, and any other node is its own root, an Into node, an external and an import
/// too. Its descriptor is its Desc, its data null, and its link (`links`) its memory's: View for a view, an owned
/// root's life, or Unplaced without one (finish_ordered's, which lives none), an External's address, an import's index.
fn intern(nodes: &[Node], externals: &[Ext], marks: &mut [Mark], t: Id, tape: &mut Tape, links: &mut Vec<Link>)
          -> u32 {
    if let Some(i) = marks[t.index()].tape {
        return i;
    }
    let n = &nodes[t.index()];
    let (root, offs, link) = match n.mem {
        Mem::View { root, offs } => (Some(intern(nodes, externals, marks, root, tape, links)), offs, Link::View),
        _ => (None, 0, root_link(nodes, externals, t, |r| marks[r.index()].life).0),
    };
    let i = tape.tensors.len() as u32;
    let desc = T { data: null_mut(), ty: n.d.ty, ne: n.d.ne, nb: n.d.nb };
    tape.tensors.push(Tensor { t: desc, root: root.unwrap_or(i), offs });
    links.push(link);
    marks[t.index()].tape = Some(i);
    i
}

/// `p`, the plan of a recording made on `r`, resolved at `base` and `producer`, entry by entry: the walk's lists and
/// the steps; resolve's outcome; the roots owned with their lives and layout; the roles and the producer read; the
/// imports; the tape -- its ops, each launch by its name and params (its Lk's), its tensors with their data, its names
/// -- and its links; the slots and the bases resolve kept (`at`); and the place of every node the walk reached
/// (`Rec::place`). Every PlanId in them unnumbered (`unnumbered`), and no key: so the same in every process, as a
/// golden line's digests need them (`digests`).
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn plan_text(r: &Rec, p: &mut Planned, base: usize, producer: Option<usize>)
                        -> [(&'static str, String); 11] {
    let resolved = format!("{:?}", p.resolve(base, producer));
    let p = &*p;
    let ops = p.tape.ops.iter().map(|o| (o.lk.name(), o.dst, o.srcs, o.lk.params())).collect::<Vec<_>>();
    let tensors = p.tape.tensors.iter().map(|x| (x.t.ty, x.t.ne, x.t.nb, x.t.data, x.root, x.offs));
    let imports = p.imports.iter().map(|i| (i.from, i.d, i.offs, i.name)).collect::<Vec<_>>();
    let places = p.order.iter().chain(&p.leaves).map(|&t| r.place(p, t)).collect::<Vec<_>>();
    let text = [("the walk", format!("{:?} {:?} {:?}", p.order, p.leaves, p.steps)), ("resolve", resolved),
                ("the roots owned", format!("{:?} {:?} {:?} {}", p.owned, p.lives, p.layout.offsets, p.layout.need)),
                ("the roles", format!("{:?} {:?} {:?} {:?}", p.outs, p.outs_i32, p.inputs, p.reads)),
                ("the imports", format!("{imports:?}")), ("the tape's ops", format!("{ops:?}")),
                ("the tape's tensors", format!("{:?}", tensors.collect::<Vec<_>>())),
                ("the tape's names", format!("{:?}", p.tape.names)), ("the links", format!("{:?}", p.links)),
                ("the slots", format!("{:?} at {:?}", p.slots, p.at)), ("the places", format!("{places:?}"))];
    text.map(|(entry, text)| (entry, unnumbered(&text)))
}

/// `r`'s recording: each node in Id order -- its Desc, its memory (an external's Ext and an import's Import but their
/// keys and producer, which are the process's), what makes it (a launch by its Lk's name and params), its sources with
/// their effects, its own effect and its name -- then its roles, each list in call order
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn rec_text(r: &Rec) -> String {
    use std::fmt::Write as _;
    let g = r.inner.borrow();
    let mut text = String::new();
    for (i, n) in g.nodes.iter().enumerate() {
        let mem = match n.mem {
            Mem::External(k) => {
                let e = &g.externals[k as usize];
                format!("External({:?} at {:#x} {:?})", e.d, e.at.0.get(), e.name)
            }
            Mem::Import(k) => {
                let m = g.imports[k as usize];
                format!("Import({:?} +{} {:?})", m.d, m.offs, m.name)
            }
            mem => format!("{mem:?}"),
        };
        let op = match n.op { Op::Launch(lk) => format!("{} {:?}", lk.name(), lk.params()), op => format!("{op:?}") };
        let _ = writeln!(text, "{i} {:?} {mem} {op} {:?} {:?} {:?} {:?}", n.d, n.src, n.eff, n.dst, n.name);
    }
    let _ = writeln!(text, "roles {:?} {:?} {:?} {:?} {:?}", g.inputs, g.pins, g.outs, g.outs_i32, g.sinks);
    text
}

/// `text` with every PlanId's number left out: an id is the process's, from a counter every test's plans share
#[cfg(any(test, feature = "test-support"))]
fn unnumbered(text: &str) -> String {
    let (mut out, mut rest) = (String::with_capacity(text.len()), text);
    while let Some(at) = rest.find("PlanId(") {
        out.push_str(&rest[..at + "PlanId(".len()]);
        rest = rest[at + "PlanId(".len()..].trim_start_matches(|c: char| c.is_ascii_digit());
    }
    out + rest
}

/// A golden line's two digests, FNV-1a's in hex: of `r`'s recording (`rec_text`), and of `outcome`, what finish gave
/// `p`, the plan of that recording, with `plan_text`'s entries of `p` at `base` and `producer`, each unnumbered; two,
/// so that a line that differs says whether the recording did or the plan.
/// Where the plan resolved, its lowered launches are held too, none of it in the digests: the plan is moved a step
/// along (its producer three), then far (`FAR`), and back, each resolve holding every lowered launch's steps to its
/// tensors, a refused one's too (`Tape::relowered`). Err where one does not hold
#[cfg(any(test, feature = "test-support"))]
pub fn digests(r: &Rec, outcome: &str, p: &mut Planned, base: usize, producer: Option<usize>)
                      -> Result<String, String> {
    let fnv = |s: &str| s.bytes().fold(0xcbf2_9ce4_8422_2325, |h: u64, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
    let entries = plan_text(r, p, base, producer).map(|(entry, text)| format!("{entry}: {text}\n"));
    let plan: String = once(unnumbered(outcome) + "\n").chain(entries).collect();
    if p.at.is_some() {
        let moves = [(base + MOVED, producer.map(|at| at + 3 * MOVED)), (base + FAR, producer.map(|at| at + 2 * FAR)),
                     (base, producer)];
        for (base, producer) in moves {
            p.resolve(base, producer)?;
            p.tape.relowered(true)?;
        }
    }
    Ok(format!("{:016x}\t{:016x}", fnv(&rec_text(r)), fnv(&plan)))
}

/// How far `digests` moves a plan and back: shift mode's step and one unit of the alignment, so that no address there
/// is aligned further than a root's own
#[cfg(any(test, feature = "test-support"))]
const MOVED: usize = (1 << 20) + ALIGN;

/// How far `digests` moves a plan the second time: into the high half of a user's 47 bits of address, where a
/// device's buffers are mapped and no fixture's base is, so that a lowering that read an address by its range would
/// lower otherwise there
#[cfg(any(test, feature = "test-support"))]
const FAR: usize = 0x6f3a_5c00_0000;

/// The effect `lk` passes its source `k` for: `declared`, but in two forms of a launch. kda_put without `restore` gives
/// its kernel the state and the planes as with it, and the kernel leaves both alone: they are declared an order, as
/// planes declared read would have to be written before it, and by default a put is pinned to run before its layer's
/// scan. lid at prefill in one split has no candidates, so its scratch, a leaf of one element that it declares all the
/// same, reaches no field
#[cfg(any(test, feature = "test-support"))]
fn passed_for(lk: &Lk, k: usize, declared: Eff) -> Eff {
    match (lk, k, declared) {
        (Lk::KdaPut { restore: false, .. }, 1, Eff::Order) => Eff::OutPart,
        (Lk::KdaPut { restore: false, .. }, 2, Eff::Order) => Eff::In,
        (Lk::Lid(p), 4, Eff::Scratch) if !p.decode && p.splits == 1 => Eff::Order,
        _ => declared,
    }
}

/// What each lowered launch of `p`, `r`'s plan, passes its tensors as, against what its node declares it does to
/// them, over all the launch's steps together (a launch of several may read in one what it wrote in another): a
/// pointer argument's field kind (`Tape::reaches`) against its tensor's effect. A tensor the node only reads (a
/// source In) reaches In and Maybe fields, none that is written (Out, InOut, MaybeOut); one it does not touch
/// (a source Order, an output Unwritten) reaches none; one it writes (a source Out, OutPart, Scratch, InOut or
/// Restoring, its output) reaches any, and at least one that is written (Out, InOut, MaybeOut), itself or through a
/// tensor of the same root (a copy in place writes its destination through its output). A tensor in several slots
/// holds by any of them; a launch that passes no pointer is not held; two launches pass a source for another effect
/// than they declare (`passed_for`). Err naming the launch, the tensor and the kind. For plans whose nodes their
/// builders made (ops.rs's lk table's): a test's own launch declares what its test needs
#[cfg(any(test, feature = "test-support"))]
pub fn passed_as_declared(r: &Rec, p: &Planned) -> Result<(), String> {
    use inspiral_kernel_abi::Kind;
    let (g, tape) = (r.inner.borrow(), &p.tape);
    let reached: Vec<(usize, u32, Kind)> = tape.reaches().collect();
    let mut from = 0;
    for (i, op) in tape.ops.iter().enumerate() {
        let to = from + reached[from..].iter().take_while(|&&(j, ..)| j == i).count();
        let (mine, n) = (&reached[from..to], &g.nodes[p.order[p.steps[i] as usize].index()]);
        from = to;
        if mine.is_empty() { continue; }
        let effs = |t: u32| {
            (0..MAX_SRC).filter(move |&k| op.srcs[k] == t).map(move |k| passed_for(&op.lk, k, n.eff[k]))
        };
        let written = |t: u32| {
            (t == op.dst && n.dst != DstEff::Unwritten) || effs(t).any(|e| !matches!(e, Eff::In | Eff::Order))
        };
        let declared = || format!("its output {:?}, its sources {:?}", n.dst, n.eff);
        for &(_, t, kind) in mine {
            let only_read = matches!(kind, Kind::In | Kind::Maybe);
            if !written(t) && !(only_read && effs(t).any(|e| e == Eff::In)) {
                return Err(format!("launch {i} ('{}', {}) passes tape tensor {t} as {kind:?}, which nothing it \
                                    declares for it allows: {}", n.name, op.lk.name(), declared()));
            }
        }
        let root = |t: u32| tape.tensors[t as usize].root;
        let writes = |t: u32| mine.iter().any(|&(_, u, kind)| {
            root(u) == root(t) && matches!(kind, Kind::Out | Kind::InOut | Kind::MaybeOut)
        });
        let unwritten = op.srcs.iter().chain([&op.dst]).find(|&&t| t != NONE && written(t) && !writes(t));
        if let Some(t) = unwritten {
            return Err(format!("launch {i} ('{}', {}) declares that it writes tape tensor {t} and passes it, and its \
                                root, to no field that is written: {}", n.name, op.lk.name(), declared()));
        }
    }
    Ok(())
}

/// `lines`, a test's golden lines, against `frozen`, the text of its golden file `name` (this crate's are in goldens/):
/// Ok where they are its lines, in order, `dir`/`name` removed (an earlier run's); else Err naming the first line that
/// differs and the file the lines were written to, that one -- the bake: a new golden, once reviewed, is that file
/// copied over the frozen one. `dir` is the caller's, its crate's target/goldens-new
#[cfg(any(test, feature = "test-support"))]
pub fn golden(dir: &str, name: &str, frozen: &str, lines: &[String]) -> Result<(), String> {
    use std::fs::{create_dir_all, remove_file, write};
    let path = format!("{dir}/{name}");
    if frozen.lines().eq(lines.iter().map(String::as_str)) {
        // a file there is an earlier run's, not lines to copy over the golden
        let _ = remove_file(&path);
        return Ok(());
    }
    let text = lines.iter().map(|l| format!("{l}\n")).collect::<String>();
    create_dir_all(dir).and_then(|_| write(&path, text)).map_err(|e| format!("{path}: {e}"))?;
    let at = frozen.lines().zip(lines).position(|(a, b)| a != b).unwrap_or(frozen.lines().count().min(lines.len()));
    Err(format!("{name}, line {}: frozen {:?}, now {:?}; the {} lines written to {path}", at + 1,
                frozen.lines().nth(at), lines.get(at), lines.len()))
}

#[cfg(test)]
mod made {
    use super::{DstEff, Eff, Lk, Out, Rec, Tn, Ty};

    impl Rec {
        /// `node` for the tests, whose recordings run on no GPU
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn made(&self, lk: Lk, ty: Ty, ne: &[i64], src: &[(Tn, Eff)], out: Out, dst: DstEff, name: &str)
                           -> Result<Tn, String> {
            // SAFETY: no launch of it is issued
            unsafe { self.node(lk, ty, ne, src, out, dst, name) }
        }
    }
}

/// The size functions and the views by hand, on the host with no device; the Rec's makers, finish, finish_ordered and
/// resolve by hand; the lives check and the effect checks, each with plants it must refuse. plan.rs's tests hold
/// what the makers and the plans give to goldens/dags.tsv.
#[cfg(test)]
mod tests {
    use std::fs::{read_to_string, remove_dir_all};
    use std::iter::once;
    use std::mem::{replace, size_of};
    use std::num::NonZeroU64;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::process;
    use std::str::from_utf8;

    use super::super::exec::NONE;
    use super::{golden, held_lives, passed_as_declared, Desc, DevPtr, DstEff, Eff, Effects, Ext, ExtKey, Fit, Id,
                Import, Io, Leaf, Life, Link, Lk, Mem, Name, Node, Op as NodeOp, Out, PlanId, Place, Planned, Rec, Ty,
                ViewOp, ALIGN, MAX_SRC};
    use crate::corpus::tests::corpus_dir;
    use crate::mem::Packed;
    use crate::ops::copy;
    use crate::ops::LidParams;
    use crate::tests::non_test;

    /// One op that makes a view
    #[derive(Clone, Copy, Debug)]
    enum Op {
        /// ne0, offs
        View1(i64, usize),
        /// ne, nb1, offs
        View2([i64; 2], usize, usize),
        /// ne, nb1 and nb2, offs
        View3([i64; 3], [usize; 2], usize),
        /// ne, nb1 to nb3, offs
        View4([i64; 4], [usize; 3], usize),
        /// ne and how many of its dims are named (1 to 4); the dims past them are 1
        Reshape([i64; 4], usize),
        Permute([u8; 4]),
    }

    fn ours(d: &Desc, at: Place, op: Op) -> Result<(Desc, Place), String> {
        match op {
            Op::View1(ne0, offs) => d.view_1d(at, ne0, offs),
            Op::View2([ne0, ne1], nb1, offs) => d.view_2d(at, ne0, ne1, nb1, offs),
            Op::View3(ne, [nb1, nb2], offs) => d.view_3d(at, ne, nb1, nb2, offs),
            Op::View4(ne, nb, offs) => d.view_4d(at, ne, nb, offs),
            Op::Reshape(ne, dims) => d.reshape(at, &ne[..dims]),
            Op::Permute(axes) => d.permute(at, axes),
        }
    }

    /// nbytes by hand: each type's elements; an extent, not the elements' bytes, over rows that skip or overlap and a
    /// transpose; 0 with a dim of 0, also for a view of 0 elements past the root's end, which has no bound; Q8_0 by
    /// blocks; and a view whose extent runs past the root's end, which ggml's bound does not read
    #[test]
    fn nbytes_by_hand() {
        let cases: [(Ty, &[i64], &[Op], usize); 15] = [
            (Ty::F32, &[3, 2], &[], 24),
            (Ty::I16, &[3, 2], &[], 12),
            (Ty::I32, &[3, 2], &[], 24),
            (Ty::I64, &[3], &[], 24),
            (Ty::I8, &[5, 1, 1, 2], &[], 10),
            (Ty::F16, &[0], &[], 0),
            (Ty::Q8_0, &[32], &[], 34),
            (Ty::Q8_0, &[64, 3], &[], 204),
            (Ty::Q8_0, &[32, 0], &[], 0),
            // rows 40 B apart of 3 elements: 4 + 2 * 4 + 1 * 40
            (Ty::F32, &[10, 10], &[Op::View2([3, 2], 40, 0)], 52),
            // rows 4 B apart of 4, overlapping: 4 + 3 * 4 + 2 * 4
            (Ty::F32, &[10, 10], &[Op::View2([4, 3], 4, 0)], 24),
            // [4, 3] transposed, ne [3, 4], nb [16, 4]: 4 + 2 * 16 + 3 * 4
            (Ty::F32, &[4, 3], &[Op::Permute([1, 0, 2, 3])], 48),
            // two rows of two blocks of Q8_0 [64, 4]: 64 * 34 / 32 + 1 * 68
            (Ty::Q8_0, &[64, 4], &[Op::View2([64, 2], 68, 0)], 136),
            (Ty::F32, &[10, 10], &[Op::View1(0, 404)], 0),
            // rows 40 B apart of 2, at 4 in 48 B: an extent of 4 + 1 * 4 + 1 * 40, to 52; 16 contiguous B, to 20
            (Ty::F32, &[4, 3], &[Op::View2([2, 2], 40, 4)], 48),
        ];
        for (ty, ne, ops, bytes) in cases {
            let d = Desc::new(ty, ne);
            let (d, _) = ops.iter().try_fold((d, Place::root(&d)), |(d, at), &op| ours(&d, at, op))
                .unwrap_or_else(|e| panic!("{ty:?} {ne:?} {ops:?}: {e}"));
            assert_eq!(d.nbytes(), bytes, "{ty:?} {ne:?} {ops:?}");
        }
    }

    /// What a permute gives: each ne and stride as it was, only a dim of 1's stride changed by `int`, or an Err that
    /// names the ne or the stride that `int` changes
    #[derive(Clone, Copy, Debug)]
    enum Permuted { Exact, Wraps, Refused(&'static str) }

    /// permute's round trip through `int` at its edges: an ne or an nb of 2^31 - 1 and an nb of 2^64 - 2^31 (a stride
    /// of -2^31 wrapped into size_t) go through unchanged; one past each, an ne or a stride at a dim of 2, is an Err
    /// that says which, as for 2^32 + 8 at a dim of 2 (int's 8); a dim of 1's stride past them comes out as int makes
    /// it: F32 [512, 2051, nt] has nb3 25,165,824 at nt 4096, sign-extended from [2^31, 2^32) at nt 512, and its nbytes
    /// overflows nothing
    #[test]
    fn permute_truncation_by_hand() {
        const EDGE: i64 = 1 << 31;
        // -2^31 as size_t
        const WRAPPED: usize = (EDGE as usize).wrapping_neg();
        let axes = [1, 0, 2, 3];
        use Permuted::{Exact, Refused, Wraps};
        // a root of 8 GiB and more: a descriptor holds no data
        let cases: [(&[i64], &[Op], Permuted); 10] = [
            (&[EDGE + 4], &[Op::View4([1, EDGE - 1, 1, 1], [4, 4, 4], 0)], Exact),
            (&[EDGE + 4], &[Op::View4([1, EDGE, 1, 1], [4, 4, 4], 0)], Refused("int changes ne1")),
            (&[64], &[Op::View4([2, 2, 1, 1], [EDGE as usize - 1, 8, 8], 0)], Exact),
            (&[64], &[Op::View4([2, 2, 1, 1], [EDGE as usize, 8, 8], 0)], Refused("the stride of dim 1 of 2")),
            (&[64], &[Op::View4([2, 1, 1, 1], [WRAPPED, 8, 8], 0)], Exact),
            (&[64], &[Op::View4([2, 1, 1, 1], [WRAPPED - 1, 8, 8], 0)], Wraps),
            (&[64], &[Op::View4([2, 2, 1, 1], [WRAPPED - 1, 8, 8], 0)], Refused("the stride of dim 1 of 2")),
            (&[64], &[Op::View4([2, 1, 2, 1], [8, 1 << 32 | 8, 8], 0)], Refused("the stride of dim 2 of 2")),
            (&[512, 2051, 4096], &[], Wraps),
            (&[512, 2051, 512], &[], Wraps),
        ];
        for (ne, ops, want) in cases {
            let what = format!("{ne:?} {ops:?}");
            let root = Desc::new(Ty::F32, ne);
            let (d, at) = ops.iter().try_fold((root, Place::root(&root)), |(d, at), &op| ours(&d, at, op))
                .expect("the view");
            // dims 0 and 1 change places, no value changed
            let (ne, nb) = ([d.ne[1], d.ne[0], d.ne[2], d.ne[3]], [d.nb[1], d.nb[0], d.nb[2], d.nb[3]]);
            let exact = Desc { ne, nb, ..d };
            match (ours(&d, at, Op::Permute(axes)), want) {
                (Err(e), Refused(why)) => assert!(e.contains(why), "{what}: {e}"),
                (Ok((p, to)), Exact) => assert_eq!((p, to), (exact, at), "{what}"),
                (Ok((p, to)), Wraps) => {
                    assert_eq!((p.ty, p.ne, to), (exact.ty, exact.ne, at), "{what}");
                    let mut changed = 0;
                    for k in 0..4 {
                        if p.nb[k] != exact.nb[k] {
                            assert_eq!((p.ne[k], p.nb[k]), (1, exact.nb[k] as i32 as usize), "{what}: dim {k}");
                            changed += 1;
                        }
                    }
                    assert_eq!(changed, 1, "{what}: {p:?}");
                    // nbytes' (ne - 1) * nb summed, checked: a wrapped stride's ne - 1 is 0
                    let sum = p.ne.iter().zip(p.nb)
                        .try_fold(4usize, |sum, (&n, b)| sum.checked_add((n as usize).wrapping_sub(1).checked_mul(b)?));
                    assert_eq!(sum, Some(p.nbytes()), "{what}: nbytes, overflowing");
                }
                (got, want) => panic!("{what}: {got:?}, not {want:?}"),
            }
        }
        // nb3 = 4 * 512 * 2051 * nt through int: 25,165,824 at nt 4096, -2,144,337,920 at nt 512; on a Rec, computed
        let rec = Rec::new();
        for (nt, nb3) in [(4096, 25_165_824), (512, 18_446_744_071_565_213_696)] {
            let g = rec.leaf(Ty::F32, &[512, 2051, nt]).and_then(|g| rec.permute(g, axes)).expect("a permute");
            assert_eq!(rec.d(g).nb[3], nb3, "nt {nt}");
        }
    }

    /// The shape of the root of the tests below: F32 [4, 3], 48 B
    const ROOT: [i64; 2] = [4, 3];

    /// The views that are an Err, each a chain of ops over the root: a view past the bound, also one whose extent fits
    /// but whose contiguous bytes do not; a reshape of a source that is not contiguous and one to another element
    /// count; a permute by axes that are not a permutation. The control, 4 B inside the bound, is a view.
    #[test]
    fn refused_views_by_hand() {
        let cases: [(&str, &[Op], bool); 6] = [
            // 32 B at 8, then 16 B at 8 + 28: 52 B of 48
            ("a view past the bound", &[Op::View1(8, 8), Op::View1(4, 28)], true),
            // rows 4 B apart, overlapping: an extent of 24 B at 8 fits, the bound's 48 contiguous B at 8 do not
            ("a view of rows that overlap", &[Op::View2([4, 3], 4, 8)], true),
            ("a reshape, not contiguous", &[Op::Permute([1, 0, 2, 3]), Op::Reshape([12, 1, 1, 1], 1)], true),
            ("a reshape to another count", &[Op::Reshape([5, 2, 1, 1], 2)], true),
            ("a permute by no permutation", &[Op::Permute([0, 0, 2, 3])], true),
            // 16 B at 8 + 24: up to the root's last byte, 4 B short of the first case's
            ("the control", &[Op::View1(8, 8), Op::View1(4, 24)], false),
        ];
        let root = Desc::new(Ty::F32, &ROOT);
        for (name, ops, refused) in cases {
            let (last, before) = ops.split_last().expect("an op");
            let (d, at) = before.iter().try_fold((root, Place::root(&root)), |(d, at), &op| ours(&d, at, op))
                .unwrap_or_else(|e| panic!("{name}, before its last op: {e}"));
            let got = ours(&d, at, *last);
            assert_eq!(got.is_err(), refused, "{name}: {got:?}");
        }
    }

    /// What `Rec::node` refuses over copies of the root, its output's dims all 2: more than MAX_SRC sources, no dims,
    /// five dims. The control, MAX_SRC sources and 4 dims, is a node.
    #[test]
    fn refused_nodes_by_hand() {
        for (name, srcs, dims, refused) in [("too many sources", MAX_SRC + 1, 2, true), ("no dims", 1, 0, true),
                                            ("five dims", 1, 5, true), ("the control", MAX_SRC, 4, false)] {
            let r = Rec::new();
            let t = r.leaf(Ty::F32, &ROOT).expect("a root");
            let got = r.made(Lk::Copy, Ty::F32, &[2; 5][..dims], &vec![(t, Eff::In); srcs], Out::New, DstEff::Full,
                             name);
            assert_eq!(got.is_err(), refused, "{name}: {got:?}");
        }
    }

    /// Offsets, dims and sizes at the edge of what fits, each beside the last one that does. Views and reshapes of the
    /// root: an offset whose end or whose sum with the source's passes 2^64 (ggml's size_t wraps both, and the view
    /// lies before the root), a dim below 0 (also [2, -2^61], whose bytes ggml wraps to 0, a view past no bound), bytes
    /// that wrap to 48 and an element count that wraps to the root's 12. A view of 0 bytes is held to no bound, at the
    /// root's end, past it and up to 2^64, but it begins at a whole element as every other, where ggml's need not.
    #[test]
    fn views_that_do_not_fit_by_hand() {
        const MAX: usize = usize::MAX;
        let tail = Op::View1(8, 16);
        let cases: [(&str, &[Op], bool); 20] = [
            ("16 B up to the end", &[Op::View1(4, 32)], false),
            ("16 B, 4 past the end", &[Op::View1(4, 36)], true),
            ("16 B, their end at 2^64", &[Op::View1(4, MAX - 15)], true),
            ("16 B, their end 4 past 2^64", &[Op::View1(4, MAX - 11)], true),
            ("rows, 8 B before the root", &[Op::View2([2, 2], 16, MAX - 7)], true),
            ("planes, 8 B before the root", &[Op::View3([1, 2, 2], [4, 8], MAX - 7)], true),
            ("4 dims, 8 B before the root", &[Op::View4([1, 1, 2, 2], [4, 4, 8], MAX - 7)], true),
            ("a view's view, up to the end", &[tail, Op::View1(4, 16)], false),
            ("a view's view, 8 B back", &[tail, Op::View1(4, MAX - 7)], true),
            ("a view's view, back past the root", &[tail, Op::View1(4, MAX - 23)], true),
            ("0 B at the end", &[Op::View1(0, 48)], false),
            ("0 B far past it", &[tail, Op::View1(0, MAX - 19)], false),
            ("0 B within an element", &[tail, Op::View1(0, MAX - 16)], true),
            ("16 B within an element", &[Op::View1(4, 2)], true),
            ("rows within an element", &[tail, Op::View2([1, 2], 4, 1)], true),
            ("0 B at a sum of 2^64", &[tail, Op::View1(0, MAX - 15)], true),
            ("no element of -1 rows", &[Op::View2([0, -1], 16, 0)], true),
            ("-2^61 rows of 8 B", &[Op::View2([2, -(1 << 61)], 4, 0)], true),
            ("2^64 + 48 B", &[Op::View2([(1 << 60) + 3, 4], 4, 0)], true),
            ("a reshape to -4 x -3", &[Op::Reshape([-4, -3, 1, 1], 2)], true),
        ];
        let root = Desc::new(Ty::F32, &ROOT);
        for (name, ops, refused) in cases {
            let (last, before) = ops.split_last().expect("an op");
            let (d, at) = before.iter().try_fold((root, Place::root(&root)), |(d, at), &op| ours(&d, at, op))
                .unwrap_or_else(|e| panic!("{name}, before its last op: {e}"));
            let got = ours(&d, at, *last);
            assert_eq!(got.is_err(), refused, "{name}: {got:?}");
        }
        // 2^64 + 12 elements, refused for their count and not for their bytes
        let got = ours(&root, Place::root(&root), Op::Reshape([(1 << 62) + 3, 4, 1, 1], 2));
        assert!(got.as_ref().is_err_and(|e| e.contains("another element count")), "{got:?}");
        // a source no Rec makes: its own count is past an i64 too
        let vast = Desc::new(Ty::F32, &[1 << 40, 1 << 40]);
        let got = ours(&vast, Place::root(&vast), Op::Reshape([1 << 41, 1 << 39, 1, 1], 2));
        assert!(got.as_ref().is_err_and(|e| e.contains("more than")), "{got:?}");
    }

    /// The roots a Rec makes, `leaf`'s, `input`'s and a launch's output, by their packed bytes: up to 2^63 - 1, which
    /// for F32 is 2^61 - 1 elements, no dim below 0, and no product past 2^64 on the way there, as Q8_0's 34 B a block
    /// times 2^60 elements before their division by 32. Past it a size wraps, at 2^64 - 4 B once it is rounded up to
    /// ALIGN, and the plan's region is smaller than its tensors. Then a plan's roots together: 2^62 B and 128 less fit
    /// beside each other, two of 2^62 B do not, though each does, and four, whose sum wraps to 0, do not either. After
    /// that Err nothing is planned: a root's place is an Err too.
    #[test]
    fn roots_that_do_not_fit_are_refused() {
        let cases: [(&[i64], bool); 11] = [
            (&[(1 << 61) - 1], false),
            (&[1 << 61], true),
            (&[(1 << 62) - 1], true),
            (&[(1 << 62) + 16], true),
            (&[1 << 30, 1 << 30], false),
            (&[1 << 30, 1 << 31], true),
            (&[2, 1 << 20, 1 << 20, 1 << 20], true),
            (&[0, 1 << 40, 1 << 40], false),
            (&[4, 0, 3], false),
            (&[-4], true),
            (&[-4, -4], true),
        ];
        for (ne, refused) in cases {
            let r = Rec::new();
            let x = r.leaf(Ty::F32, &ROOT).expect("a root");
            let node = r.made(Lk::Copy, Ty::F32, ne, &[(x, Eff::In)], Out::New, DstEff::Full, "y");
            for (made, got) in [("leaf", r.leaf(Ty::F32, ne)), ("input", r.input(Ty::F32, ne)), ("node", node)] {
                assert_eq!(got.is_err(), refused, "{made} {ne:?}: {got:?}");
            }
        }
        for (ty, ne, refused) in [(Ty::Q8_0, 1 << 57, false), (Ty::Q8_0, 1 << 60, true), (Ty::F16, 1 << 61, false)] {
            assert_eq!(Rec::new().leaf(ty, &[ne]).is_err(), refused, "{ty:?} {ne}");
        }
        let half = 1i64 << 60;
        for (ne, fits) in [(&[half, half - 32][..], true), (&[half; 2], false), (&[half; 4], false)] {
            let (r, mut p) = (Rec::new(), Planned::default());
            let src: Vec<_> = ne.iter().map(|&n| (r.input(Ty::F32, &[n]).expect("an input"), Eff::In)).collect();
            r.out(r.made(Lk::Copy, Ty::F32, &[0], &src, Out::New, DstEff::Full, "y").expect("y"));
            let got = r.finish(None, &mut p);
            let want = format!("plan {:?}: its {} roots come to more than {} B", p.id, ne.len() + 1, isize::MAX);
            assert_eq!(got, if fits { Ok(Fit::Fits) } else { Err(want) }, "{ne:?}");
            let at = p.resolve(0x1000, None).and_then(|()| r.place(&p, src[0].0).map(|_| ()));
            assert_eq!((at.is_ok(), p.need() > 0), (fits, fits), "{ne:?}: its first root's place: {at:?}");
        }
    }

    /// `contiguous` and `contiguous_2` where they differ, and `same_shape` over all four dims
    #[test]
    fn contiguity_by_hand() {
        let cases: [(&[i64], Option<Op>, bool, bool); 4] = [
            (&[4, 3], None, true, true),
            // dim 2 is a 1 at a stride of 100: dim 3 follows dim 1's 48 B, and not dim 2
            (&[8, 8], Some(Op::View4([4, 3, 1, 2], [16, 100, 48], 0)), true, false),
            // rows of 8 B, 16 B apart
            (&[8, 8], Some(Op::View2([2, 3], 16, 0)), false, true),
            // dims 2 and 3 swapped
            (&[4, 3, 2, 2], Some(Op::Permute([0, 1, 3, 2])), false, false),
        ];
        for (ne, op, all, from_2) in cases {
            let root = Desc::new(Ty::F32, ne);
            let d = op.map_or(root, |op| ours(&root, Place::root(&root), op).expect("a view").0);
            assert_eq!((d.contiguous(), d.contiguous_2()), (all, from_2), "{ne:?} {op:?}");
        }
        let shape = |ne3| Desc::new(Ty::F32, &[4, 3, 2, ne3]);
        assert!(shape(2).same_shape(&shape(2)) && !shape(2).same_shape(&shape(3)), "dim 3 alone differs");
    }

    /// A stride past 2^64, in a debug build as in a release one: view_3d's nb3, nb2 = 2^63 times ne2 = 2, wraps to 0 as
    /// C's size_t does, the view's 8 contiguous bytes within the root, its extent 2^63 + 4
    #[test]
    fn wrapped_stride_by_hand() {
        let (root, op) = (Desc::new(Ty::F32, &ROOT), Op::View3([1, 1, 2], [4, 1 << 63], 0));
        let (d, _) = ours(&root, Place::root(&root), op).unwrap_or_else(|e| panic!("{op:?}: {e}"));
        assert_eq!((d.nb, d.nbytes()), ([4, 4, 1 << 63, 0], (1 << 63) + 4));
    }

    /// Desc::alloc_size by hand: nbytes, and for Q8_0 whose ne0 is not a multiple of 512 the bytes of the elements up
    /// to one, as ggml_row_size computes them (34 * n / 32, down) -- also for an empty tensor and a negative ne0
    #[test]
    fn alloc_size_by_hand() {
        let cases: [(Ty, &[i64], usize); 8] = [
            (Ty::F32, &[3, 2], 24),
            (Ty::F16, &[33], 66),
            (Ty::Q8_0, &[512, 2], 1088),
            (Ty::Q8_0, &[1024], 1088),
            // 68, then 480 elements: 510
            (Ty::Q8_0, &[32, 2], 578),
            // 33 * 34 / 32 = 35, then 479: 508
            (Ty::Q8_0, &[33], 543),
            (Ty::Q8_0, &[33, 0], 508),
            // -5 % 512 = -5 in C: 517 elements, 549
            (Ty::Q8_0, &[-5], 549),
        ];
        for (ty, ne, size) in cases {
            assert_eq!(Desc::new(ty, ne).alloc_size(), size, "{ty:?} {ne:?}");
        }
    }

    /// Names as ggml names its tensors: cut at 63 bytes and at a NUL, and a view's its source's name and " (view)",
    /// " (reshaped)" or " (permuted)", cut alike
    #[test]
    fn names_by_hand() {
        let long = "blk.45.ffn_down_exps.weight#fold.and.some.more.to.pass.sixty.three.bytes";
        let cut = "blk.45.ffn_down_exps.weight#fold.and.some.more.to.pass.sixty.th";
        assert_eq!((cut.len(), &long[..63]), (63, cut));
        let sixty = &long[..60];
        for (given, own, view, reshaped, permuted) in [
            ("", "", " (view)", " (reshaped)", " (permuted)"),
            ("x", "x", "x (view)", "x (reshaped)", "x (permuted)"),
            ("a\0b", "a", "a (view)", "a (reshaped)", "a (permuted)"),
            (sixty, sixty, &*format!("{sixty} (v"), &*format!("{sixty} (r"), &*format!("{sixty} (p")),
            (long, cut, cut, cut, cut),
        ] {
            let r = Rec::new();
            let t = r.input(Ty::F32, &[4, 3]).and_then(|t| r.name(t, given)).expect("an input");
            let views = [r.view_1d(t, 4, 0), r.reshape(t, &[12]), r.permute(t, [1, 0, 2, 3])];
            let names: Vec<Vec<u8>> = once(t).chain(views.into_iter().map(|v| v.expect("a view")))
                .map(|v| node_of(&r, v).name.as_bytes().to_vec()).collect();
            assert_eq!(names, [own, view, reshaped, permuted].map(|n| n.as_bytes().to_vec()), "{given:?}");
        }
    }

    /// A fake persistent tensor at `at`
    fn ext(key: usize, ty: Ty, ne: &[i64], at: u64, name: &str) -> Ext {
        let at = DevPtr(NonZeroU64::new(at).expect("an address"));
        Ext::fixture(ExtKey(key), Desc::new(ty, ne), at, Name::new(name))
    }

    /// `t`'s node, as recorded
    fn node_of(r: &Rec, t: Id) -> Node { r.inner.borrow().nodes[t.index()] }

    /// One key for two tensors, which `Ext::foreign`'s caller alone can give: a panic for another Desc, another
    /// address, and the same bytes held by another owner or by a caller, whose memory the first one's node would not
    /// hold; the same tensor again, under another name too, is its first node
    #[test]
    fn a_key_for_two_tensors_panics() {
        let d = Desc::new(Ty::F32, &[64]);
        let [p, q] = [(); 2].map(|()| Packed::host([d, d], "w", false).expect("an owner"));
        let first = p.ext(0, d);
        let (key, at) = (first.key, first.at);
        let again = |e: Ext| {
            let r = Rec::new();
            let t = r.external(&first);
            catch_unwind(AssertUnwindSafe(|| r.external(&e) == t)).map_err(|said| {
                let said = said.downcast_ref::<String>().expect("a text");
                let text = "external: one key for two tensors, or for one of two owners: Seen {";
                assert!(said.starts_with(text), "{said}");
            })
        };
        assert_eq!((again(first.clone()), again(first.clone().named("w"))), (Ok(true), Ok(true)));
        let other = Desc::new(Ty::F16, &[128]);
        for (e, why) in [(first.clone().with(|e| e.d = other), "a Desc"),
                         (p.ext(ALIGN, d).with(|e| e.key = key), "a place"),
                         (q.ext(0, d).with(|e| (e.key, e.at) = (key, at)), "an owner"),
                         (Ext::fixture(key, d, at, Name::default()), "a caller's")] {
            assert_eq!(again(e), Err(()), "{why}");
        }
    }

    /// What each maker records, by hand: inputs and leaves owned, one node per external key (two keys over the same
    /// bytes are two nodes), views in the root of their source at the summed offset, a launch with its kind and its
    /// declarations, an in-place launch in its source's memory with its strides, sources in slots from 0, and Err where
    /// a view runs past its root (a launch's refusals are node_declarations')
    #[test]
    fn makers_record_by_hand() {
        let r = Rec::new();
        let x = r.input(Ty::F32, &[8, 4]).and_then(|x| r.name(x, "x")).expect("x");
        let w = r.leaf(Ty::I32, &[3]).expect("w");
        let e = ext(0x10, Ty::F16, &[16, 8], 0x7000, "cache");
        let c = r.external(&e);
        assert_eq!((r.external(&e), r.external(&e.clone().named("other"))), (c, c), "by key, whatever its name");
        let alias = r.external(&ext(0x20, Ty::F16, &[16, 8], 0x7000, "win_all"));
        assert_ne!(alias, c, "another key over the same bytes");
        assert_eq!(node_of(&r, x).op, NodeOp::Leaf(Leaf::Input));
        let n = node_of(&r, w);
        assert_eq!((n.op, n.mem, n.name, n.eff, n.dst),
                   (NodeOp::Leaf(Leaf::Scratch), Mem::Owned, Name::default(), [Eff::In; MAX_SRC], DstEff::Full));
        let ce = node_of(&r, c);
        assert_eq!((ce.op, ce.mem, ce.d, ce.name), (NodeOp::Leaf(Leaf::External), Mem::External(0), e.d, e.name));
        assert_eq!((r.ext(c), r.ext(alias).map(|a| a.name), r.ext(x)), (Some(*e), Some(Name::new("win_all")), None));
        // rows 2 and 3 of the cache, then the second of them: 64 + 32 B into it
        let rows = r.view_2d(c, 16, 2, 32, 64).expect("rows");
        let row = r.view_1d(rows, 16, 32).expect("a row");
        let n = node_of(&r, row);
        assert_eq!((n.mem, n.op, n.src[0], n.src[1]), (Mem::View { root: c, offs: 96 }, NodeOp::View(ViewOp::View),
                                                       Some(rows), None));
        assert_eq!((r.src(row, 0), r.d(row).ne, r.ext(row)), (Some(rows), [16, 1, 1, 1], None));
        assert_eq!(node_of(&r, r.reshape(x, &[32]).expect("a reshape")).op, NodeOp::View(ViewOp::Reshape));
        assert_eq!(node_of(&r, r.permute(x, [1, 0, 2, 3]).expect("a permute")).op, NodeOp::View(ViewOp::Permute));
        let lk = Lk::RmsNorm { eps: 1e-6 };
        let y = r.made(lk, Ty::F32, &[8, 4], &[(x, Eff::In), (w, Eff::Scratch), (x, Eff::In)], Out::New, DstEff::Part,
                       "y").expect("a launch");
        let n = node_of(&r, y);
        assert_eq!((n.mem, n.op, n.d, n.dst), (Mem::Owned, NodeOp::Launch(lk), Desc::new(Ty::F32, &[8, 4]),
                                               DstEff::Part));
        assert_eq!((&n.src[..4], &n.eff[..4]), (&[Some(x), Some(w), Some(x), None][..],
                                                &[Eff::In, Eff::Scratch, Eff::In, Eff::In][..]));
        // copy's output in place on a row of the cache (its src 1), set_rows' on the cache itself (its src 0)
        let copy = r.made(Lk::Copy, Ty::F16, &[16], &[(y, Eff::In), (row, Eff::Out)], Out::Alias(1), DstEff::Full,
                          "copy").expect("a copy");
        let n = node_of(&r, copy);
        assert_eq!((n.mem, n.d.nb), (Mem::View { root: c, offs: 96 }, r.d(row).nb));
        let set = r.made(Lk::SetRows, Ty::F16, &[16, 8], &[(c, Eff::OutPart), (y, Eff::In), (w, Eff::In)],
                         Out::Alias(0), DstEff::Part, "set_rows").expect("a set_rows");
        assert_eq!(node_of(&r, set).mem, Mem::View { root: c, offs: 0 });
        let mut on_y = r.view_1d(y, 4, 16).expect("a view of y");
        on_y = r.made(Lk::Copy, Ty::F32, &[4], &[(w, Eff::In), (on_y, Eff::Out)], Out::Alias(1), DstEff::Full,
                      "in place").expect("in place");
        assert_eq!(node_of(&r, on_y).mem, Mem::View { root: y, offs: 16 });
        assert!(r.view_1d(row, 81, 0).is_err(), "162 B at 96: past the cache's 256");
    }

    /// Check output declarations separately from the size limits in `refused_nodes_by_hand`.
    /// The invalid cases include an Alias or a Within of a slot past the sources, or of a
    /// source declared anything but Out, OutPart or InOut; a Within of a view; an Into whose output is not Unwritten. A
    /// Within over an owned root and over an external, an Into, and two Intos into one sink, which are two nodes in the
    /// sink's memory, the plan's neither.
    #[test]
    fn node_declarations() {
        let r = Rec::new();
        let gu = r.leaf(Ty::F32, &[64, 4]).expect("gu");
        let ids = r.input(Ty::I32, &[4]).and_then(|t| r.name(t, "ids")).expect("ids");
        let e = ext(0x40, Ty::F32, &[64, 16], 0x9000, "sink");
        let sink = r.external(&e);
        let rows = r.view_2d(gu, 64, 2, 256, 512).expect("gu's last rows");
        let node = |src: &[(Id, Eff)], out, dst| r.made(Lk::Exl3MoeDown { limit: 7.0 }, Ty::F32, &[64, 4], src, out,
                                                        dst, "n");
        let refused = |src: &[(Id, Eff)], out, dst, why: &str| {
            let err = node(src, out, dst).expect_err(why);
            assert!(err.contains(why), "{why}: {err}");
        };
        refused(&[(gu, Eff::Out)], Out::Alias(1), DstEff::Full, "in place on source 1, of 1 sources");
        refused(&[(gu, Eff::Out)], Out::Within(1), DstEff::Full, "within source 1, of 1 sources");
        for eff in [Eff::In, Eff::Scratch, Eff::Restoring, Eff::Order] {
            refused(&[(ids, Eff::In), (gu, eff)], Out::Alias(1), DstEff::Full, &format!("declared {eff:?}"));
            refused(&[(gu, eff), (ids, Eff::In)], Out::Within(0), DstEff::Full, &format!("declared {eff:?}"));
        }
        refused(&[(rows, Eff::InOut)], Out::Within(0), DstEff::Full, "within source 0, a view");
        for dst in [DstEff::Full, DstEff::Part] {
            refused(&[(ids, Eff::In)], Out::Into(&e), dst, &format!("into sink, its output {dst:?}"));
        }
        assert_eq!(r.inner.borrow().externals.len(), 1, "a refused Into adds no external");
        for eff in [Eff::Out, Eff::OutPart, Eff::InOut] {
            node(&[(ids, Eff::In), (rows, eff)], Out::Alias(1), DstEff::Full).expect("in place on a written source");
        }
        let within = node(&[(gu, Eff::InOut), (ids, Eff::In)], Out::Within(0), DstEff::Full).expect("within gu");
        let n = node_of(&r, within);
        assert_eq!((n.mem, n.d), (Mem::View { root: gu, offs: 0 }, Desc::new(Ty::F32, &[64, 4])));
        let on_ext = node(&[(sink, Eff::Out)], Out::Within(0), DstEff::Full).expect("within an external");
        assert_eq!(node_of(&r, on_ext).mem, Mem::View { root: sink, offs: 0 });
        let into = |name| r.made(Lk::KdaPut { entries: 1, state_len: 64, restore: true }, Ty::F32, &[1],
                                 &[(gu, Eff::OutPart)], Out::Into(&e), DstEff::Unwritten, name).expect("an Into");
        let (a, b) = (into("put.0"), into("put.1"));
        assert!(a != b && a != sink && b != sink, "two Intos into one sink: {a:?} {b:?}, its node {sink:?}");
        for t in [a, b] {
            let n = node_of(&r, t);
            assert_eq!((n.d, n.dst, r.ext(t)), (Desc::new(Ty::F32, &[1]), DstEff::Unwritten, Some(*e)));
            assert!(matches!(n.mem, Mem::External(_)), "{:?}", n.mem);
        }
        r.out(a);
        r.out(within);
        r.sink(b);
        let mut p = Planned::default();
        assert_eq!(r.finish(None, &mut p), Ok(Fit::Fits));
        assert!(p.order().contains(&a) && p.order().contains(&b), "both walked: {:?}", p.order());
        assert!(!p.owned().contains(&a) && !p.owned().contains(&b), "an Into owned: {:?}", p.owned());
    }

    /// Storing an index in Mem::External keeps each node within 280 B, including its launch kind and effects.
    #[test]
    fn node_is_small() {
        eprintln!("rec node: {} B", size_of::<Node>());
        assert!(size_of::<Node>() <= 280, "a Node of {} B", size_of::<Node>());
    }

    /// The capacities and places of every buffer `r` and `p` hold
    fn buffers(r: &Rec, p: &Planned) -> Vec<(usize, usize)> {
        let g = r.inner.borrow();
        let ids = |v: &Vec<Id>| (v.capacity(), v.as_ptr() as usize);
        let mut all = vec![(g.nodes.capacity(), g.nodes.as_ptr() as usize),
                           (g.marks.capacity(), g.marks.as_ptr() as usize), (g.f16.capacity(), 0),
                           (g.stack.capacity(), g.stack.as_ptr() as usize), (g.exts.capacity(), 0),
                           (g.externals.capacity(), g.externals.as_ptr() as usize),
                           (g.imports.capacity(), g.imports.as_ptr() as usize),
                           (p.imports.capacity(), p.imports.as_ptr() as usize),
                           (p.lives.capacity(), p.lives.as_ptr() as usize),
                           (p.layout.offsets.capacity(), p.layout.offsets.as_ptr() as usize),
                           (p.links.capacity(), p.links.as_ptr() as usize),
                           (p.steps.capacity(), p.steps.as_ptr() as usize),
                           (p.slots.capacity(), p.slots.as_ptr() as usize)];
        all.extend([&g.inputs, &g.pins, &g.outs, &g.outs_i32, &g.sinks, &p.order, &p.leaves, &p.owned, &p.outs,
                    &p.outs_i32, &p.inputs].map(ids));
        all
    }

    /// A small graph of every kind: an input read by two launches through views, a pinned scratch leaf, an external
    /// written in place as a sink, an output, an i32 output; `unread` adds an input no launch reads
    fn record(r: &Rec, unread: bool) -> [Id; 3] {
        let x = r.input(Ty::F32, &[64, 4]).and_then(|x| r.name(x, "x")).expect("x");
        let part = r.leaf(Ty::F32, &[256]).expect("part");
        let c = r.external(&ext(0x30, Ty::F32, &[64, 16], 0x8000, "kv"));
        if unread {
            r.input(Ty::I32, &[4]).and_then(|t| r.name(t, "pos")).expect("pos");
        }
        let xs = r.view_2d(x, 64, 4, 256, 0).expect("x");
        let h = r.made(Lk::Exl3Linear, Ty::F32, &[64, 4], &[(xs, Eff::In), (part, Eff::Scratch)], Out::New,
                       DstEff::Full, "h").expect("h");
        let ids = r.made(Lk::MoeRouter { n_used: 2, clamp: 0.0, scale: 1.0 }, Ty::I32, &[2, 4], &[(h, Eff::In)],
                         Out::New, DstEff::Full, "ids").expect("ids");
        let kv = r.view_2d(c, 64, 4, 256, 1024).expect("kv rows");
        let put = r.made(Lk::Copy, Ty::F32, &[64, 4], &[(h, Eff::In), (kv, Eff::Out)], Out::Alias(1), DstEff::Full,
                         "put").expect("put");
        let last = r.view_1d(h, 64, 768).expect("h's last row");
        let y = r.made(Lk::Exl3Linear, Ty::F32, &[64], &[(last, Eff::In), (part, Eff::Scratch)], Out::New,
                       DstEff::Full, "y").expect("y");
        r.pin(part);
        r.out(y);
        r.out_i32(ids);
        r.sink(put);
        [x, y, put]
    }

    /// clear keeps every capacity: the same graph recorded again into a cleared Rec, and finished into the same
    /// Planned, grows no buffer of either and moves none, and plans the same again under a new id
    #[test]
    fn clear_keeps_every_buffer() {
        let r = Rec::new();
        let mut p = Planned::default();
        let [x, ..] = record(&r, false);
        assert_eq!(r.finish(None, &mut p), Ok(Fit::Fits));
        let (first, id) = ((p.order.clone(), p.leaves.clone(), p.owned.clone(), p.lives.clone(), p.need()), p.id);
        r.cast_f16(x).expect("a memo for clear to forget");
        let before = buffers(&r, &p);
        r.clear();
        {
            let g = r.inner.borrow();
            let roles = [&g.inputs, &g.pins, &g.outs, &g.outs_i32, &g.sinks];
            assert!(g.nodes.is_empty() && g.exts.is_empty() && g.externals.is_empty(), "the recording");
            assert!(roles.iter().all(|v| v.is_empty()) && g.f16.is_empty(), "the roles and the memo");
        }
        record(&r, false);
        assert_eq!(r.finish(None, &mut p), Ok(Fit::Fits));
        assert_eq!(buffers(&r, &p), before, "a buffer grew or moved");
        assert_eq!((p.order.clone(), p.leaves.clone(), p.owned.clone(), p.lives.clone(), p.need()), first);
        assert_ne!(p.id, id, "a new plan");
    }

    /// The order pins are each Rec's own, in pin order, duplicates kept, the same at every read (read, never taken);
    /// none in another Rec, before its pins or after; none in a Rec made after one with pins is dropped, in its slot
    #[test]
    fn pins_are_each_recs_own() {
        let (mut a, b) = (Rec::new(), Rec::new());
        let [x, y] = [a.leaf(Ty::F32, &[4]), a.leaf(Ty::F16, &[4, 2])].map(|t| t.expect("a tensor of a's"));
        // b's third: an Id a has none of
        let z = [b.leaf(Ty::I32, &[2]), b.leaf(Ty::I32, &[2]), b.leaf(Ty::I32, &[2])].map(|t| t.expect("b's"))[2];
        assert!(a.pins().is_empty() && b.pins().is_empty(), "no pin yet");
        for t in [y, x, y, y, x] {
            a.pin(t);
        }
        assert_eq!(*a.pins(), [y, x, y, y, x], "pin order, duplicates kept");
        assert_eq!(*a.pins(), [y, x, y, y, x], "read again");
        assert!(b.pins().is_empty(), "a's pins in b");
        b.pin(z);
        assert_eq!((&*a.pins(), &*b.pins()), (&[y, x, y, y, x][..], &[z][..]), "b's pin in a");
        drop(a);
        a = Rec::new();
        assert!(a.pins().is_empty(), "a's pins in the Rec made after it in its slot");
        assert_eq!(*b.pins(), [z]);
    }

    /// A Rec records: each maker its node, Ids from 0, and `name` renames one, giving it back; at a rank ggml has no
    /// call for an Err; cast_f16 records its node, a miss then a hit
    #[test]
    fn a_rec_records_every_maker() {
        let r = Rec::new();
        let t = r.leaf(Ty::F32, &[4]).expect("a leaf");
        let all = [r.input(Ty::F32, &[4]), r.view_1d(t, 4, 0), r.view_2d(t, 4, 1, 16, 0),
                   r.view_3d(t, [4, 1, 1], 16, 16, 0), r.view_4d(t, [4, 1, 1, 1], [16, 16, 16], 0), r.reshape(t, &[4]),
                   r.permute(t, [1, 0, 2, 3]), r.name(t, "x")];
        let node = r.made(Lk::Copy, Ty::F32, &[4], &[(t, Eff::In)], Out::New, DstEff::Full, "y");
        let made: Vec<usize> = all.into_iter().chain([node]).map(|m| m.expect("recorded").index()).collect();
        assert_eq!(made, [1, 2, 3, 4, 5, 6, 7, 0, 8], "each maker's node, name's its own");
        assert_eq!((r.d(t), r.recorded(t).name.to_string()), (Desc::new(Ty::F32, &[4]), "x".to_string()));
        assert!(r.leaf(Ty::F32, &[]).is_err() && r.input(Ty::F32, &[1; 5]).is_err(), "a rank ggml has none for");
        let t16 = r.cast_f16(t).expect("a cast");
        assert_eq!((r.cast_f16(t), r.recorded(t16).op, r.src(t16, 0)), (Ok(t16), NodeOp::Launch(Lk::Copy), Some(t)));
    }

    /// src past MAX_SRC panics at the node's array bound, rather than read past it
    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn src_past_max_src_panics() {
        let r = Rec::new();
        r.src(r.leaf(Ty::F32, &[4]).expect("a leaf"), MAX_SRC);
    }

    /// A lowered launch passes each tensor as its node declares it does to it (`passed_as_declared`, the kernel
    /// list's kinds against the declared effects, over the launch's steps together), and a wrong declaration is
    /// refused: add reads its two sources and writes its output, so a source declared written or the launch's own
    /// (no field writes it), one declared untouched, and an output declared Unwritten, are each named; a copy in
    /// place writes through its output alone, its destination a source it does not pass; exl3_linear reads and writes
    /// its counters and its part (InOut fields), so either declared only read is named. Two forms of a launch declare
    /// what they do not pass so (`passed_for`): kda_put without `restore` orders itself by the state
    /// and the planes it hands its kernel, its other sources and a restoring one held to what they are; lid in one
    /// split takes a scratch it hands no kernel, one in two splits writes its own. A BLAS library's product reads its
    /// two factors and writes its result
    #[test]
    fn a_lowered_launch_passes_its_tensors_as_declared() {
        let held = |r: &Rec, t: Id| {
            r.sink(t);
            let mut p = Planned::default();
            assert_eq!(r.finish(None, &mut p), Ok(Fit::Fits));
            p.resolve(0x7000_0000, None).expect("resolved");
            passed_as_declared(r, &p)
        };
        let plan = |lk: Lk, eff: [Eff; 2], out: Out, dst: DstEff| {
            let r = Rec::new();
            let (a, b) = (r.input(Ty::F32, &[64]).expect("a"), r.leaf(Ty::F32, &[64]).expect("b"));
            let t = r.made(lk, Ty::F32, &[64], &[(a, eff[0]), (b, eff[1])], out, dst, "t").expect("a launch");
            held(&r, t)
        };
        let linear = |counters: Eff, part: Eff| {
            let r = Rec::new();
            let t = |ty, ne: &[i64], eff| (r.leaf(ty, ne).expect("a tensor"), eff);
            let scale = || t(Ty::F32, &[128], Eff::In);
            let src = [scale(), t(Ty::I16, &[32, 8, 8], Eff::In), scale(), scale(), t(Ty::I32, &[1], counters),
                       t(Ty::F32, &[512], part)];
            let y = r.made(Lk::Exl3Linear, Ty::F32, &[128], &src, Out::New, DstEff::Full, "t").expect("a launch");
            held(&r, y)
        };
        assert_eq!(plan(Lk::Add, [Eff::In, Eff::In], Out::New, DstEff::Full), Ok(()));
        assert_eq!(plan(Lk::Add, [Eff::In, Eff::In], Out::New, DstEff::Part), Ok(()));
        for lk in [Lk::Sgemm, Lk::Hgemm, Lk::DenseGemm, Lk::DenseGemmRb { nn: false, f32acc: false }] {
            assert_eq!(plan(lk, [Eff::In, Eff::In], Out::New, DstEff::Full), Ok(()));
            for (eff, dst, why) in [([Eff::Out, Eff::In], DstEff::Full, "tape tensor 1 and passes it, and its root"),
                                    ([Eff::In, Eff::Order], DstEff::Full, "passes tape tensor 2 as In, which"),
                                    ([Eff::In, Eff::In], DstEff::Unwritten, "passes tape tensor 0 as Out, which")] {
                let e = plan(lk, eff, Out::New, dst).expect_err("not what a product does");
                assert!(e.starts_with(&format!("launch 0 ('t', {}) ", lk.name())) && e.contains(why), "{why}: {e}");
            }
        }
        for wrong in [Eff::Out, Eff::OutPart, Eff::Scratch, Eff::InOut, Eff::Restoring] {
            let e = plan(Lk::Add, [Eff::In, wrong], Out::New, DstEff::Full).expect_err("a source add only reads");
            assert!(e.starts_with("launch 0 ('t', add) declares that it writes tape tensor 2 and passes it, and its \
                                   root, to no field that is written: its output Full, its sources [In, "),
                    "{wrong:?}: {e}");
        }
        let e = plan(Lk::Add, [Eff::In, Eff::Order], Out::New, DstEff::Full).expect_err("a source add reads");
        assert!(e.starts_with("launch 0 ('t', add) passes tape tensor 2 as In, which nothing it declares for it \
                               allows: "), "{e}");
        let e = plan(Lk::Add, [Eff::In, Eff::In], Out::New, DstEff::Unwritten).expect_err("add writes its output");
        assert!(e.starts_with("launch 0 ('t', add) passes tape tensor 0 as Out, which nothing it declares "), "{e}");
        assert_eq!(plan(Lk::Copy, [Eff::In, Eff::Out], Out::Alias(1), DstEff::Full), Ok(()));
        assert!(plan(Lk::Copy, [Eff::Order, Eff::Out], Out::Alias(1), DstEff::Full).is_err(), "copy reads its source");
        assert_eq!(linear(Eff::Restoring, Eff::Scratch), Ok(()));
        for (counters, part) in [(Eff::In, Eff::Scratch), (Eff::Restoring, Eff::In)] {
            let e = linear(counters, part).expect_err("exl3_linear writes its counters and its part");
            assert!(e.contains(" as InOut, which nothing it declares for it allows: "), "{counters:?} {part:?}: {e}");
        }
        // win, state, planes, conv_in
        let put = |restore: bool, eff: [Eff; 4]| {
            let r = Rec::new();
            let t = |ty, ne: &[i64], eff| (r.leaf(ty, ne).expect("a tensor"), eff);
            let src = [t(Ty::F32, &[3, 8], eff[0]), t(Ty::F32, &[16], eff[1]), t(Ty::F32, &[16], eff[2]),
                       t(Ty::F32, &[4, 8], eff[3]), t(Ty::I32, &[4, 8], Eff::In)];
            let lk = Lk::KdaPut { entries: 1, state_len: 16, restore };
            let y = r.made(lk, Ty::F32, &[1], &src, Out::New, DstEff::Unwritten, "t").expect("a launch");
            held(&r, y)
        };
        let (order, whole) = ([Eff::OutPart, Eff::Order, Eff::Order, Eff::In],
                              [Eff::OutPart, Eff::OutPart, Eff::In, Eff::In]);
        assert_eq!((put(false, order), put(true, whole)), (Ok(()), Ok(())));
        for (restore, eff, tensor, kind) in
            [(true, [Eff::OutPart, Eff::Order, Eff::In, Eff::In], 2, "Out"),
             (true, [Eff::OutPart, Eff::OutPart, Eff::Order, Eff::In], 3, "In"),
             (false, [Eff::Order; 4], 1, "Out"), (false, [Eff::OutPart, Eff::In, Eff::Order, Eff::In], 2, "Out"),
             (false, [Eff::OutPart, Eff::Order, Eff::Order, Eff::Order], 4, "In")] {
            let e = put(restore, eff).expect_err("not what kda_put does");
            let want = format!(" passes tape tensor {tensor} as {kind}, which nothing it declares for it allows: ");
            assert!(e.contains(&want), "restore {restore}, {eff:?}: {e}");
        }
        let lid = |splits: u32, scratch: Eff, dst: DstEff| {
            let r = Rec::new();
            let t = |ty, ne: &[i64], eff| (r.leaf(ty, ne).expect("a tensor"), eff);
            let src = [t(Ty::F32, &[4096, 16], Eff::In), t(Ty::F16, &[128, 4096], Eff::In),
                       t(Ty::F32, &[32, 16], Eff::In), t(Ty::F32, &[16], Eff::In), t(Ty::I32, &[1536], scratch),
                       t(Ty::I32, &[16], Eff::In)];
            let lk = Lk::Lid(LidParams { k: 24, splits, layer: 3, decode: false, p_slot: 4096 });
            held(&r, r.made(lk, Ty::I32, &[24, 16], &src, Out::New, dst, "t").expect("a launch"))
        };
        assert_eq!((lid(1, Eff::Scratch, DstEff::Full), lid(2, Eff::Scratch, DstEff::Full)), (Ok(()), Ok(())));
        for (splits, scratch, dst) in [(1, Eff::Out, DstEff::Full), (1, Eff::Scratch, DstEff::Unwritten),
                                       (2, Eff::In, DstEff::Full), (2, Eff::Order, DstEff::Full)] {
            assert!(lid(splits, scratch, dst).is_err(), "{splits} splits, the scratch {scratch:?}, {dst:?}");
        }
    }

    /// In the tests `resolve` holds every lowered launch to its tensors where it linked them (`Tape::relowered`): a
    /// relocation skewed after the finish is its Err, naming the launch and the step, and the plan is left unlinked.
    /// The patch itself is every build's, the tests' check after it, and the tape is unbound before the first link
    /// (held as text: no test build can tell the first, and no plan here fails a link half way); and a lowered
    /// launch's operand linked at null is resolve's Err, the plan left unlinked
    #[test]
    fn resolve_holds_the_lowered_steps_in_the_tests() {
        let code = non_test(include_str!("rec.rs")).expect("rec.rs's code");
        let (before, after) = code.split_once("        tape.patch()?;\n").expect("resolve's patch");
        let check = "        #[cfg(any(test, feature = \"test-support\"))]\n        tape.relowered(false)";
        assert!(before.ends_with("        }\n") && after.starts_with(check), "resolve: the patch, then the check");
        assert!(before.contains("        tape.unbind();\n        for (k, &link) in links.iter().enumerate() {\n"),
                "resolve: its tape unbound before a tensor is linked");
        // the tape's and the funnel's code is every build's too, but for the whole items a cfg of the tests stands
        // over, each attribute alone on its line: no statement of `patch`, `issue` or `run` is one build's alone; of
        // the funnel's, the tap's alone, asked for once where a run's issuer is made
        let seam = "#[cfg(any(test, feature = \"test-support\"))]";
        let exec = ["use inspiral_kernel_abi::Kind;", "pub fn relowered(", "pub(crate) fn reaches("];
        let funnel = ["use std::cell::RefCell;", "use super::exec::Step;", "pub(super) fn text(", "Tap,",
                      "if TAP.with(|t| t.borrow().is_some()) { return Ok(Issuer::Tap); }",
                      "Issuer::Tap => launched(d, |_| tap(Step::Kernel(*d))),", "Issuer::Tap => tap(Step::Blas(*b)),",
                      "pub(super) fn text(", "thread_local! {", "pub fn tapped<R>(", "fn tap("];
        for (text, items) in [(include_str!("exec.rs"), &exec[..]), (include_str!("funnel.rs"), &funnel[..])] {
            let code = non_test(text).expect("its code");
            let lines: Vec<&str> = code.lines().map(str::trim).collect();
            let under: Vec<&str> = lines.windows(2).filter(|w| w[0].contains("cfg"))
                .map(|w| if [seam, "#[cfg(test)]"].contains(&w[0]) { w[1] } else { w[0] }).collect();
            assert!(under.len() == items.len() && under.iter().zip(items).all(|(l, item)| l.starts_with(item)),
                    "a cfg stands over {under:?}, not over {items:?} alone");
        }
        let r = Rec::new();
        let (a, b) = (r.input(Ty::F32, &[64]).expect("a"), r.input(Ty::F32, &[64]).expect("b"));
        let t = r.made(Lk::Add, Ty::F32, &[64], &[(a, Eff::In), (b, Eff::In)], Out::New, DstEff::Full, "sum");
        r.out(t.expect("a launch"));
        let mut p = Planned::default();
        assert_eq!(r.finish(None, &mut p), Ok(Fit::Fits));
        assert_eq!((p.resolve(0x7000_0000, None), p.at()), (Ok(()), Some((0x7000_0000, None))));
        p.tape_mut().skew();
        let e = p.resolve(0x7000_0000, None).expect_err("a skewed relocation");
        assert!(e.starts_with("resolve: launch 0 ('add'): step 0 of 1 is not what its tensors lower to now"), "{e}");
        assert_eq!(p.at(), None, "left unlinked");
        assert_eq!(r.finish(None, &mut p), Ok(Fit::Fits));
        let e = p.resolve(0, None).expect_err("a root at address 0");
        assert!(e.starts_with("tape tensor ") && e.ends_with(": linked at null, an operand of add_f32"), "{e}");
        assert_eq!(p.at(), None, "left unlinked");
    }

    /// A tape by hand: each op's name, output and sources (up to the first absent one), and each tensor's root and
    /// offset
    type Taped<'a> = (Vec<(&'a str, u32, Vec<u32>)>, Vec<(u32, usize)>);

    /// Each of `p`'s tape tensors' data
    fn data(p: &Planned) -> Vec<usize> { p.tape().tensors.iter().map(|t| t.t.data as usize).collect() }

    /// `p`'s tape by hand, a name per op
    fn taped(p: &Planned) -> Taped<'_> {
        let t = p.tape();
        assert_eq!(t.names.len(), t.ops.len(), "a name per op");
        let ops = t.ops.iter().zip(&t.names).map(|(o, n)| {
            let name = from_utf8(&n[..n.iter().position(|&b| b == 0).unwrap_or(n.len())]).expect("a name");
            (name, o.dst, o.srcs.iter().copied().take_while(|&s| s != NONE).collect::<Vec<_>>())
        });
        (ops.collect(), t.tensors.iter().map(|t| (t.root, t.offs)).collect())
    }

    /// finish by hand on `record`'s graph -- 0 x, 1 part, 2 kv, 3 x's view, 4 h, 5 ids, 6 kv's rows, 7 put, 8 h's last
    /// row, 9 y: the walk (the pinned leaf, then y's chain, ids, put's), the roots owned and their lives, the roles,
    /// the tape. An input no launch reads is plan_with's Err once the layout is made, under the name the walk leaves
    /// it; a limit below the need is plan_within's Short, which comes before that Err; either holds the whole plan.
    #[test]
    fn finish_by_hand() {
        let r = Rec::new();
        let [x, y, _] = record(&r, false);
        let mut p = Planned::default();
        assert_eq!(p.id, PlanId::default(), "0 before the first finish");
        assert_eq!(r.finish(None, &mut p), Ok(Fit::Fits));
        assert_ne!(p.id, PlanId::default());
        let ids = |of: &[u32]| of.iter().map(|&i| Id(i)).collect::<Vec<_>>();
        assert_eq!(p.leaves(), ids(&[1, 0, 2]));
        assert_eq!(p.order(), ids(&[3, 4, 8, 9, 5, 6, 7]));
        assert_eq!((p.outs(), p.outs_i32(), p.inputs(), p.reads()), (&[y][..], &ids(&[5])[..], &[x][..], None));
        // x read by its view (0) and h (1); h from 1 to put (6); part from 0 to y (3); y and ids to the end, the
        // walk's last node; the cache's are not the plan's
        assert_eq!(p.owned(), ids(&[0, 4, 1, 9, 5]));
        let life = |size, from, to| Life { size, from, to };
        assert_eq!(p.lives(), [life(1024, 0, 1), life(1024, 1, 6), life(1024, 0, 3), life(256, 3, 6), life(128, 4, 6)]);
        // the largest first, each at the lowest offset clear of those live with it: y in x's place, dead by then, and
        // ids right after y
        assert_eq!((p.offsets(), p.need()), (&[0, 2048, 1024, 0, 256][..], 3072));
        // the tape: h over x's view, after x, its root, and over part; y over h's last row; ids; put in place on kv's
        // rows, after kv
        let ops = vec![("h", 0, vec![2, 3]), ("y", 4, vec![5, 3]), ("ids", 6, vec![0]), ("put", 8, vec![0, 9])];
        let tensors = vec![(0, 0), (1, 0), (1, 0), (3, 0), (4, 0), (0, 768), (6, 0), (7, 0), (7, 1024), (7, 1024)];
        assert_eq!(taped(&p), (ops, tensors));
        // an input nothing reads, made third: the Err names it, the plan is all there
        let r = Rec::new();
        record(&r, true);
        let mut q = Planned::default();
        let unread = Err("plan: input pos is not reachable from any output".to_string());
        assert_eq!(r.finish(None, &mut q), unread);
        assert_eq!((q.order().len(), q.lives(), q.need(), taped(&q)),
                   (p.order().len(), p.lives(), p.need(), taped(&p)));
        assert_eq!(r.finish(Some(p.need()), &mut q), unread);
        assert_eq!(r.finish(Some(p.need() - 1), &mut q), Ok(Fit::Short { need: p.need(), have: p.need() - 1 }));
        assert_eq!((q.lives(), taped(&q)), (p.lives(), taped(&p)));
        // an unnamed input no launch reads: the walk names it as ggml's does when it reaches it -- pinned after the
        // part, it is leaf 1 -- and one it does not reach keeps its empty name
        let mut unnamed = |pin| {
            let r = Rec::new();
            record(&r, false);
            let t = r.input(Ty::I32, &[4]).expect("an unnamed input");
            if pin {
                r.pin(t);
            }
            r.finish(None, &mut q)
        };
        assert_eq!(unnamed(true), Err("plan: input leaf_1 is not reachable from any output".to_string()));
        assert_eq!(unnamed(false), Err("plan: input  is not reachable from any output".to_string()));
    }

    /// `record`'s plan (finish_by_hand's: launches h, y, ids and put at steps 1, 3, 4 and 6; x, h, part, y and
    /// ids owned, live 0-1, 1-6, 0-3, 3-6 and 4-6) holds its lives to its tape and roles, a sink's root to the end and
    /// kv's, which it does not own, not at all; and refuses each plant, naming the launch at its step or the role, and
    /// the root: x's life a step short of h's read, h's begun a step past its making, h's a byte short of its bytes,
    /// x fed into a life begun at its reader, the output y's and the i32 output ids' a step short of the end, and a
    /// sink's (part's) that ends at its reader. finish calls it, a whole statement of its own block, after the slots
    /// and before both refusals
    #[test]
    fn lives_hold_to_the_tape() {
        let r = Rec::new();
        record(&r, false);
        let mut p = Planned::default();
        r.finish(None, &mut p).expect("a plan");
        assert_eq!(p.steps, [1, 3, 4, 6], "each launch's step");
        let kv = Link::At(DevPtr(NonZeroU64::new(0x8000).expect("kv's")));
        assert_eq!(held_lives(&p, [Link::Owned(1), kv].into_iter()), Ok(()));
        let (life, id, owned) = (|size, from, to| Life { size, from, to }, p.id, p.owned.clone());
        let mut planted = |k: usize, l: Life| {
            let was = replace(&mut p.lives[k], l);
            let e = held_lives(&p, once(kv));
            p.lives[k] = was;
            e
        };
        let (h, read) = ("launch 0 'h' at step 1 touches 1024 B at 0", "read after the run outside its life");
        let plants = [(0, life(1024, 0, 0), h), (1, life(1024, 2, 6), h), (1, life(1023, 1, 6), h),
                      (0, life(1024, 1, 1), "fed outside its life"), (3, life(256, 3, 5), read),
                      (4, life(128, 4, 5), read)];
        for (k, l, what) in plants {
            let want = format!("lives: plan {id:?}: {what}: owned root {k} (node {}) {l:?}", owned[k].index());
            assert_eq!(planted(k, l), Err(want));
        }
        let sunk = format!("lives: plan {id:?}: {read}: owned root 2 (node 1) Life {{ size: 1024, from: 0, to: 3 }}");
        assert_eq!(held_lives(&p, once(Link::Owned(2))), Err(sunk), "part sunk");
        let code = non_test(include_str!("rec.rs")).expect("rec.rs's code");
        let finish = &code[code.find("pub fn finish(").expect("finish")..];
        let finish = &finish[..finish.find("\n    }\n").expect("finish's end")];
        let call = "\n        held_lives(out, sinks.iter().map(|&t| root_link(nodes, externals, t, |r| marks[r.index()]\
                    .life).0))?;\n";
        let at = ["out.slots.extend(", call, "Fit::Short", "is not reachable"]
            .map(|t| finish.find(t).unwrap_or_else(|| panic!("finish: {t}")));
        assert!(at.is_sorted(), "finish's lives check: {at:?}");
    }

    /// `cast_f16`, a cast that checks first, over views of a persistent tensor of 64 f32 and of an import of as many:
    /// whole, its last value alone and every other one are cast; one value past its end, by the stride and by the
    /// offset, and far past it are refused, and no node recorded; and a view that begins within a value is not made.
    /// finish takes a view past the persistent tensor from an unsafe builder, whose caller answers for it
    #[test]
    fn a_safe_cast_stays_within_its_root() {
        let r = Rec::new();
        let w = r.external(&ext(0x10, Ty::F32, &[64], 0x8000, "w"));
        let i = Import { from: PlanId(3), key: ExtKey::import(PlanId(3), Id(0)), d: Desc::new(Ty::F32, &[64]), offs: 0,
                         name: Name::new("i") };
        for (t, name) in [(w, "w"), (r.import(&i), "i")] {
            let view = |rows: i64, step: usize, offs: usize| r.view_2d(t, 1, rows, step, offs).expect("a view");
            for x in [t, view(64, 4, 0), view(1, 4, 252), view(1, 1 << 40, 252), view(32, 8, 4)] {
                assert!(r.cast_f16(x).is_ok(), "{name}: {:?} within it", r.d(x));
            }
            // the last one's extent is more than a usize holds
            for (rows, step, offs) in [(2, 256, 0), (32, 8, 8), (64, 1 << 30, 0), (2, 1 << 62, 0), (5, 1 << 62, 0)] {
                let x = r.view_4d(t, [1, rows, 1, 1], [step, 4, 4], offs).expect("a view");
                let nodes = r.inner.borrow().nodes.len();
                let e = r.cast_f16(x).expect_err("past its end");
                let end = format!("{offs} B into '{name}': past its 256 B");
                assert!(e.starts_with("cast_f16: ") && e.ends_with(&end), "{e}");
                assert_eq!(r.inner.borrow().nodes.len(), nodes, "no node");
            }
            for offs in [1, 2, 251] {
                let e = r.view_2d(t, 1, 1, 4, offs).expect_err("within an element");
                assert_eq!(e, format!("a view at {offs} B: within an element of F32"));
            }
        }
        // a persistent tensor's own address counts, which no owner gives (`Packed::ext`): half a f32 in, a whole f16
        let half = r.external(&ext(0x11, Ty::F32, &[8], 0x8002, "half"));
        let e = r.cast_f16(half).expect_err("within an element");
        assert!(e.contains("0 B into 'half' at 0x8002: ") && e.ends_with("within an element of F32"), "{e}");
        assert!(r.cast_f16(r.external(&ext(0x12, Ty::F16, &[8], 0x8002, "h"))).is_ok());
        // a persistent tensor's own bytes count, not those it takes with ALIGN's padding: 32 of 128
        let few = r.external(&ext(0x14, Ty::F32, &[8], 0xa000, "few"));
        for (step, ok) in [(28, true), (32, false)] {
            let x = r.view_2d(few, 1, 2, step, 0).expect("a view");
            assert_eq!(r.cast_f16(x).is_ok(), ok, "a value {step} B in, of 32");
        }
        // a restore's output has its sink's bytes, not its own
        let sink = ext(0x13, Ty::F32, &[64], 0x9000, "sink");
        for (n, ok) in [(64, true), (65, false)] {
            let put = Lk::KdaPut { entries: 1, state_len: 64, restore: true };
            let y = r.made(put, Ty::F32, &[n], &[(half, Eff::In)], Out::Into(&sink), DstEff::Unwritten, "y");
            assert_eq!(r.cast_f16(y.expect("y")).is_ok(), ok, "{n} of the sink's 64");
        }
        let r = Rec::new();
        let w = r.external(&ext(0x10, Ty::F32, &[64], 0x8000, "w"));
        let wide = r.view_2d(w, 1, 64, 1 << 30, 0).expect("a view");
        r.out(unsafe { copy::cast(&r, wide, Ty::F16) }.expect("a builder's"));
        assert_eq!(r.finish(None, &mut Planned::default()), Ok(Fit::Fits));
    }

    /// Every tensor of a recording begins at a whole element of its type. A view of each kind within one is refused, at
    /// whatever offset its source has, and one of Q8_0 is not, whose blocks are bytes; so is a launch into a sink that
    /// begins within an element of the launch's type, whatever the sink's. `begins_at` counts from the root's address
    #[test]
    fn a_tensor_begins_at_a_whole_element() {
        let r = Rec::new();
        for (ty, whole) in [(Ty::F32, 4), (Ty::F16, 2), (Ty::I64, 8), (Ty::I8, 1), (Ty::Q8_0, 1)] {
            let (t, row) = (r.leaf(ty, &[64, 4]).expect("a leaf"), Desc::new(ty, &[32]).nbytes());
            for offs in 0..=16 {
                let views = [r.view_1d(t, 32, offs), r.view_2d(t, 32, 1, row, offs),
                             r.view_3d(t, [32, 1, 1], row, row, offs), r.view_4d(t, [32, 1, 1, 1], [row; 3], offs)];
                for v in views {
                    assert_eq!(v.is_ok(), offs % whole == 0, "{ty:?} at {offs}: {v:?}");
                    let Ok(v) = v else { continue };
                    for more in 0..=8 {
                        assert_eq!(r.view_1d(v, 32, more).is_ok(), more % whole == 0, "{ty:?} at {offs} + {more}");
                    }
                }
            }
        }
        let put = Lk::KdaPut { entries: 1, state_len: 64, restore: true };
        for (at, ty, ok) in [(0x9000, Ty::F16, true), (0x9002, Ty::F16, false), (0x9002, Ty::F32, false)] {
            let r = Rec::new();
            let x = r.leaf(Ty::F32, &[64]).expect("a leaf");
            let sink = ext(at as usize, ty, &[64], at, "sink");
            let y = r.made(put, Ty::F32, &[8], &[(x, Eff::In)], Out::Into(&sink), DstEff::Unwritten, "y");
            assert!(y.as_ref().err().is_none_or(|e| e == "y: an output at 0x9002: within an element of F32"), "{y:?}");
            assert_eq!(y.is_ok(), ok, "into {ty:?} at {at:#x}");
            // and an output over a source, whole or a view of it
            let t = r.external(&sink);
            let view = r.view_1d(t, 32, ty.size()).expect("a view");
            for (over, out, ok) in [(t, Out::Alias(0), ok), (t, Out::Within(0), ok),
                                    (view, Out::Alias(0), (at as usize + ty.size()) % 4 == 0)] {
                let y = r.made(Lk::Copy, Ty::F32, &[8], &[(over, Eff::Out)], out, DstEff::Full, "y");
                assert_eq!(y.is_ok(), ok, "over {ty:?} at {at:#x}: {y:?}");
            }
        }
        let w = r.external(&ext(0x20, Ty::F16, &[64], 0x8002, "w"));
        let at = |t, offs| r.begins_at(r.view_1d(t, 8, offs).expect("a view"), 4);
        assert_eq!([at(w, 0), at(w, 2), at(w, 4), at(w, 6)], [false, true, false, true], "from 0x8002");
        let h = r.leaf(Ty::F16, &[64]).expect("a leaf");
        assert_eq!([at(h, 0), at(h, 2), at(h, 4), at(h, 6)], [true, false, true, false], "from a plan's root");
    }

    /// The lives check's extent rule through finish: a launch's source a view_3d 256 B into x, its planes 640 B apart,
    /// its extent of 832 B past x's 1024 B where its contiguous 256 B are not (ggml's view bound passes it), refused,
    /// naming the launch and the bytes it touches from its offset; an output within a leaf of 64 B, 256 B of it,
    /// refused; and so, as touching an extent ggml_nbytes wraps, in a debug build as in a release one, views
    /// of x whose extent nbytes wraps, at a stride over each dim (view_4d's; dim 0's a permute of dim 1's): two rows,
    /// the second 16 or 8 B before the first (2^64 - 16, at dim 1 also 2^64 - 8: a sum past 2^64, wrapped to 0 or 8; at
    /// dim 0 two elements 4 B apart backwards, 2^64 - 4, as its first term is 4 B: wrapped to 12), three 2^63 B apart
    /// (a product past 2^64, wrapped to 16; at dim 0 16 B apart backwards, as a permute takes no 2^63 over a dim of 3:
    /// wrapped to 2^64 - 16), and a Q8_0 x's two rows 16 B apart backwards permuted to dim 0 (the quantized arm's
    /// product, ne0 * nb0, past 2^64 where its extent, 2^60 + 1053 B, is not); and passed, a launch over rows past an
    /// external's end, a view of 0 B past x's end, rows past an input's 64 B but within its life's 128 (ALIGN's
    /// rounding), and a dim of 1 at a stride near 2^64: a row at nb1 2^64 - 16, and a permute of F32 [512, 2051, 512],
    /// whose nb3 `int` changes
    #[test]
    fn extents_lie_within_their_roots_lives() {
        let mut p = Planned::default();
        let r = Rec::new();
        let x = r.input(Ty::F32, &[64, 4]).expect("x");
        let v = r.view_3d(x, [16, 2, 2], 128, 640, 256).expect("x's rows apart");
        r.out(r.made(Lk::Copy, Ty::F32, &[16, 2, 2], &[(v, Eff::In)], Out::New, DstEff::Full, "y").expect("y"));
        let (e, life) = (r.finish(None, &mut p), "owned root 0 (node 0) Life { size: 1024, from: 0, to: 1 }");
        assert_eq!(e, Err(format!("lives: plan {:?}: launch 0 'y' at step 1 touches 832 B at 256: {life}", p.id)));
        let r = Rec::new();
        let g = r.leaf(Ty::F32, &[16]).expect("g");
        r.out(r.made(Lk::Copy, Ty::F32, &[64], &[(g, Eff::Out)], Out::Within(0), DstEff::Full, "w").expect("w"));
        let (e, life) = (r.finish(None, &mut p), "owned root 0 (node 0) Life { size: 128, from: 0, to: 0 }");
        assert_eq!(e, Err(format!("lives: plan {:?}: launch 0 'w' at step 0 touches 256 B at 0: {life}", p.id)));
        // two rows of 4 B, the second 8 B before the first and so 4 B before the root: an extent that fits, its end at
        // 2^64
        let r = Rec::new();
        let v = r.input(Ty::F32, &[64]).and_then(|x| r.view_2d(x, 1, 2, usize::MAX - 7, 4)).expect("x's rows back");
        r.out(r.made(Lk::Copy, Ty::F32, &[1, 2], &[(v, Eff::In)], Out::New, DstEff::Full, "y").expect("y"));
        let (e, life) = (r.finish(None, &mut p), "owned root 0 (node 0) Life { size: 256, from: 0, to: 1 }");
        let past = format!("lives: plan {:?}: launch 0 'y' at step 1 touches {} B at 4: {life}", p.id, usize::MAX - 3);
        assert_eq!(e, Err(past));
        let m = usize::MAX;
        for (k, n, nb, wrapped) in [(1, 2, m - 15, 0), (1, 2, m - 7, 8), (1, 3, 1 << 63, 16), (2, 2, m - 15, 0),
                                    (2, 3, 1 << 63, 16), (3, 2, m - 15, 0), (3, 3, 1 << 63, 16), (0, 2, m - 3, 12),
                                    (0, 3, m - 15, m - 15)] {
            let r = Rec::new();
            let x = r.input(Ty::F32, &[16]).expect("x");
            let (mut ne, mut nbs, i) = ([4, 1, 1, 1], [16; 3], 1 + (k == 0) as u32);
            (ne[k.max(1)], nbs[k.max(1) - 1]) = (n, nb);
            let v = r.view_4d(x, ne, nbs, 0).and_then(|v| if k > 0 { Ok(v) } else { r.permute(v, [1, 0, 2, 3]) });
            let v = v.expect("x's first 16 B, and 16 B at the stride");
            r.out(r.made(Lk::Copy, Ty::F32, &r.d(v).ne, &[(v, Eff::In)], Out::New, DstEff::Full, "y").expect("y"));
            assert_eq!((r.d(v).nbytes(), r.d(v).checked_nbytes()), (wrapped, None), "dim {k}: {n} at {nb}");
            let (e, life) = (r.finish(None, &mut p), format!("Life {{ size: 128, from: 0, to: {i} }}"));
            let want = format!("lives: plan {:?}: launch 0 'y' at step {i} touches an extent ggml_nbytes wraps at 0: \
                                owned root 0 (node 0) {life}", p.id);
            assert_eq!(e, Err(want), "dim {k}: {n} at {nb}");
        }
        let r = Rec::new();
        let x = r.input(Ty::Q8_0, &[32, 4]).expect("x");
        let v = r.view_2d(x, 32, 2, usize::MAX - 15, 0).and_then(|v| r.permute(v, [1, 0, 2, 3])).expect("x's rows");
        r.out(r.made(Lk::Copy, Ty::F32, &[2, 32], &[(v, Eff::In)], Out::New, DstEff::Full, "y").expect("y"));
        let (e, life) = (r.finish(None, &mut p), "owned root 0 (node 0) Life { size: 768, from: 0, to: 2 }");
        let want = format!("lives: plan {:?}: launch 0 'y' at step 2 touches an extent ggml_nbytes wraps at 0: \
                            {life}", p.id);
        assert_eq!((r.d(v).checked_nbytes(), e), (None, Err(want)), "a quantized dim 0 at a stride near 2^64");
        let r = Rec::new();
        let (x, e) = (r.input(Ty::F32, &[16]).expect("x"), r.external(&ext(0x20, Ty::F32, &[16], 0x8000, "e")));
        let g = r.input(Ty::F32, &[512, 2051, 512]).expect("g at nt 512");
        let past = [r.view_2d(e, 4, 4, 64, 0), r.view_1d(x, 0, 4096), r.view_2d(x, 4, 2, 96, 0),
                    r.view_2d(x, 4, 1, usize::MAX - 15, 0), r.permute(g, [1, 0, 2, 3])];
        let src = past.map(|v| (v.expect("a view"), Eff::In));
        r.out(r.made(Lk::Copy, Ty::F32, &[4], &src, Out::New, DstEff::Full, "y").expect("y"));
        assert_eq!(r.finish(None, &mut p), Ok(Fit::Fits), "an external's, empty, within the life, a dim of 1's");
    }

    /// `record`'s plan resolved by hand. Its tape's tensors -- h, x, x's view, part, y, h's last row, ids, kv, put (in
    /// place on kv's rows) and kv's rows -- have no data until resolve puts each owned root at the base plus its offset
    /// (finish_by_hand's: x 0, h 2048, part 1024, y 0, ids 256), kv at its address and each view at its root's plus its
    /// offset; again at another base, and back, a move: the owned roots and their views move, kv and its views stay
    #[test]
    fn resolve_by_hand() {
        let r = Rec::new();
        record(&r, false);
        let mut p = Planned::default();
        r.finish(None, &mut p).expect("a plan");
        assert_eq!(data(&p), [0; 10], "no data before resolution");
        let at = |b: usize| vec![b + 2048, b, b, b + 1024, b, b + 2048 + 768, b + 256, 0x8000, 0x8400, 0x8400];
        for base in [0x10_0000, 0x20_0000, 0x10_0000] {
            assert_eq!((p.resolve(base, None), data(&p)), (Ok(()), at(base)), "at {base:#x}");
        }
    }

    /// `record`'s copies by hand, where its plan is linked and where it moves: x fed at the base (its offset 0), y read
    /// there too (x dead by then), ids read as i32 256 B on, and y's second half, an output that is a view, at its
    /// offset in y, 128 B on; each refused as another kind of copy (y fed, x read, ids read as f32), and a copy before
    /// the plan is linked; a feed a byte short and a read a byte long, the feed's Err without the plan's name.
    /// `Io::holds`' rules on a strided view and on the wrong type; an input no launch reads, which no plan places, an
    /// Err with finish's name for it and not the plan's. `place`: x's view, h's last row, the cache's rows and put in
    /// place on them at its address; a rollback's ordered plan, which has no slots, refilled unlinked, then its import
    /// and its row at the producer's base and the copy at its lane's address, each plus its offset, each with its own
    /// Desc, and refused again after a link that failed (resolve clears `at` first); then finished as a made plan whose
    /// output is the row, its slot at the producer's base plus the import's offset and its own, as `place` has it
    #[test]
    fn slots_and_places_by_hand() {
        let r = Rec::new();
        let [x, y, put] = record(&r, false);
        let (ids, yv, mut p) = (Id(5), r.view_1d(y, 32, 128).expect("y's second half"), Planned::default());
        r.out(yv);
        r.finish(None, &mut p).expect("a plan");
        let refused = |p: &Planned, io: Io, t: Id, why: &str| {
            Err(format!("plan {:?}: {io:?} of node {}: {why}", p.id, t.index()))
        };
        assert_eq!(p.slot(Io::Feed, x, 1024), refused(&p, Io::Feed, x, "the plan is not linked"));
        for base in [0x10_0000, 0x20_0000] {
            p.resolve(base, None).expect("resolved");
            let got = [p.slot(Io::Feed, x, 1024), p.slot(Io::Read, y, 256), p.slot(Io::ReadI32, ids, 32),
                       p.slot(Io::Read, yv, 128)];
            assert_eq!(got, [Ok(base), Ok(base), Ok(base + 256), Ok(base + 128)], "at {base:#x}");
            for (io, t) in [(Io::Feed, y), (Io::Read, x), (Io::Read, ids)] {
                assert_eq!(p.slot(io, t, r.d(t).nbytes()), refused(&p, io, t, "not the plan's"));
            }
            assert_eq!(p.slot(Io::Feed, x, 1023), Err("input wants 1024 B, got 1023 B".into()),
                       "the size, without the plan's name");
            assert_eq!(p.slot(Io::Read, y, 257), refused(&p, Io::Read, y, "257 B of a tensor of 256 B"));
            let at = [Id(3), Id(8), Id(6), put].map(|t| r.place(&p, t).map(|(at, _)| at));
            assert_eq!(at, [Ok(base), Ok(base + 2048 + 768), Ok(0x8400), Ok(0x8400)], "views and the cache's");
        }
        let window = Desc { ty: Ty::F32, ne: [3, 5, 1, 1], nb: [4, 16, 80, 80] };
        let i32s = Desc { ty: Ty::I32, ..r.d(y) };
        let strided = "F32 of ne [3, 5, 1, 1] nb [4, 16, 80, 80], not a contiguous F32";
        assert_eq!(Io::Read.holds(&window, 76), Err(strided.to_string()));
        assert_eq!((Io::Feed.holds(&window, 76), Io::ReadI32.holds(&i32s, 256)), (Ok(()), Ok(())));
        assert!(Io::Read.holds(&i32s, 256).is_err() && Io::ReadI32.holds(&r.d(y), 256).is_err(), "the wrong type");
        let unread = Rec::new();
        record(&unread, true);
        let words = "input pos is not reachable from any output";
        assert_eq!(unread.finish(None, &mut p), Err(format!("plan: {words}")));
        assert!(p.resolve(0x10_0000, None).is_ok(), "a plan, linked");
        assert_eq!(p.slot(Io::Feed, p.inputs()[1], 16), Err(words.into()), "finish's name for the input");
        let planes = Import { from: p.id, key: ExtKey(0x40), d: Desc::new(Ty::F32, &[64, 3]), offs: 0x1_0000,
                              name: Name::new("planes") };
        let o = Rec::new();
        let it = o.import(&planes);
        let (row, lane) = (o.view_1d(it, 64, 256).expect("row 1"), o.external(&ext(0x60, Ty::F32, &[64], 0x9000, "s")));
        let snap = o.made(Lk::Copy, Ty::F32, &[64], &[(row, Eff::In), (lane, Eff::Out)], Out::Alias(1), DstEff::Full,
                          "snap").expect("the copy");
        o.finish_ordered(&[row, snap], planes.from, &mut p).expect("an ordered plan");
        assert!(p.slots.is_empty() && p.at.is_none(), "an ordered plan's slots, its bases");
        p.resolve(0, Some(0x50_0000)).expect("linked at the producer's base");
        let at = [it, row, snap].map(|t| o.place(&p, t).map(|(at, d)| (at, d == o.d(t))));
        assert_eq!(at, [Ok((0x51_0000, true)), Ok((0x51_0100, true)), Ok((0x9000, true))]);
        assert!(p.resolve(0, None).is_err() && o.place(&p, it).is_err_and(|e| e.ends_with("not linked")));
        o.out(row);
        assert!(o.finish(None, &mut p).is_ok() && p.resolve(0, Some(0x50_0000)).is_ok(), "a made plan of the row");
        assert_eq!(p.slot(Io::Read, row, 256), Ok(0x51_0100), "the row's slot, linked at the producer's base");
    }

    /// release_finish frees finish's working memory -- the marks, the walk's stack (and the layout's buffers, which
    /// plan.rs's rec_records_warm_without_allocating counts) -- and nothing a finish reads: finished again into its
    /// warm Planned, `record`'s Rec plans, tapes, links and resolves as a fresh Rec's cold finish does
    #[test]
    fn release_finish_then_a_cold_finish() {
        let (r, cold) = (Rec::new(), Rec::new());
        let (mut p, mut q) = (Planned::default(), Planned::default());
        record(&r, false);
        r.finish(None, &mut p).expect("a plan");
        r.release_finish();
        assert_eq!((r.inner.borrow().marks.capacity(), r.inner.borrow().stack.capacity()), (0, 0), "released");
        r.finish(None, &mut p).expect("the plan again");
        record(&cold, false);
        cold.finish(None, &mut q).expect("a cold plan");
        for p in [&mut p, &mut q] {
            p.resolve(0x10_0000, None).expect("resolved");
        }
        let all = |p: &Planned| (p.order().to_vec(), p.leaves().to_vec(), p.owned().to_vec(), p.lives().to_vec(),
                                 p.offsets().to_vec(), p.need(), p.links.clone(), data(p), p.slots.clone(), p.at,
                                 p.steps.clone());
        assert_eq!((all(&p), taped(&p)), (all(&q), taped(&q)));
    }

    /// ExtKey::import of a producer id past the key's 31 bits panics, rather than wrap onto another plan's key, which
    /// Rec::import would intern as that plan's root
    #[test]
    #[should_panic(expected = "ExtKey::import: PlanId(2147483648) past the key's 31 bits")]
    fn an_import_key_past_31_bits_panics() { ExtKey::import(PlanId(1 << 31), Id(0)); }

    /// finish_ordered as plan_nodes: exactly the nodes given, in the order given (no source added, no leaf), nothing
    /// owned, a need of 0, the producer as `reads`, a new id, the tape of their launches; an Into node among them, the
    /// restore's put into a sink. A node whose root a plan owns -- a launch's fresh output, a view of one, an input --
    /// has no data there: an Err, which leaves the plan as it was, its tape too.
    #[test]
    fn finish_ordered_as_plan_nodes() {
        let r = Rec::new();
        let [x, y, put] = record(&r, false);
        let mut producer = Planned::default();
        r.finish(None, &mut producer).expect("the producer");
        // a rollback's shape: a row of the cache written in place from another row of it
        let kv = ext(0x30, Ty::F32, &[64, 16], 0x8000, "kv");
        let c = r.external(&kv);
        let from = r.view_1d(c, 64, 2048).expect("row 8");
        let to = r.view_1d(c, 64, 256).expect("row 1");
        let back = r.made(Lk::Copy, Ty::F32, &[64], &[(from, Eff::In), (to, Eff::Out)], Out::Alias(1), DstEff::Full,
                          "rollback").expect("the copy");
        let restore = r.made(Lk::KdaPut { entries: 1, state_len: 64, restore: true }, Ty::F32, &[1],
                             &[(c, Eff::OutPart), (from, Eff::In)], Out::Into(&kv), DstEff::Unwritten, "restore")
            .expect("the put");
        let mut p = Planned::default();
        r.finish(None, &mut p).expect("a plan to refill");
        r.finish_ordered(&[back, to, from, restore, put], producer.id, &mut p).expect("an ordered plan");
        assert_eq!(p.order(), [back, to, from, restore, put]);
        assert!(p.leaves().is_empty() && p.owned().is_empty() && p.lives().is_empty() && p.offsets().is_empty());
        assert_eq!((p.need(), p.reads(), p.outs(), p.outs_i32(), p.inputs()),
                   (0, Some(producer.id), &[][..], &[][..], &[][..]));
        assert_ne!(p.id, producer.id);
        // the views are no ops; kv before the copy and its rows, the restore a root of its own, and put's source h too
        let tape = (vec![("rollback", 1, vec![2, 3]), ("restore", 4, vec![0, 2]), ("put", 5, vec![6, 7])],
                    vec![(0, 0), (0, 256), (0, 2048), (0, 256), (4, 0), (0, 1024), (6, 0), (0, 1024)]);
        assert_eq!(taped(&p), tape);
        // put's source h, tape tensor 6, is a root a plan owns that this one does not place: resolve's Err, no panic,
        // the tensors before it resolved -- kv, the copy back, row 8, row 1, the restore, put -- at kv's address plus
        // their offsets
        assert_eq!(p.resolve(0x10_0000, None), Err("tape tensor 6: a root its plan owns, unplaced".to_string()));
        let before = [0x8000, 0x8100, 0x8800, 0x8100, 0x8000, 0x8400];
        assert_eq!((p.links[6], &data(&p)[..6]), (Link::Unplaced, &before[..]));
        let id = p.id;
        for t in [y, x, r.view_1d(y, 4, 0).expect("a view of y")] {
            let e = r.finish_ordered(&[back, t], producer.id, &mut p).expect_err("no data");
            assert!(e.contains("has no data"), "{e}");
            assert_eq!((p.id, p.order()), (id, &[back, to, from, restore, put][..]), "the plan as it was");
            assert_eq!(taped(&p), tape, "the tape as it was");
        }
    }

    /// A rollback over its producer's roots, imported -- one node a key, an external leaf, Mem::Import, its Desc and
    /// name the root's -- a row of the planes copied into a lane's state: finish_ordered plans it as the plan of the
    /// producer it reads, its imports carried in the plan, its tape the one the same roots give as externals; and
    /// refuses it as the plan of any other, the plan as it was, as imports_from does in plan_nodes' words. The imports
    /// are each finish's (`renew`) and each recording's (`clear`), and never a plan's own memory; and ExtKey::import's
    /// key, each field to its edge, which a Rec takes as any other
    #[test]
    fn an_ordered_plan_imports_its_producer() {
        let (a, b) = (PlanId::next(), PlanId::next());
        let planes = Import { from: a, key: ExtKey(0x40), d: Desc::new(Ty::F32, &[64, 3]), offs: 0x1_0000,
                              name: Name::new("planes") };
        let conv_in = Import { key: ExtKey(0x50), d: Desc::new(Ty::F32, &[4, 16, 4]), offs: 0x2_0000,
                               name: Name::new("conv_in"), ..planes };
        // the rollback's nodes over the planes' node: row 1 copied into the lane's state
        let rollback = |r: &Rec, planes: Id| {
            let lane = r.external(&ext(0x60, Ty::F32, &[64], 0x9000, "state"));
            let snap = r.view_1d(planes, 64, 256).expect("row 1");
            [snap, r.made(Lk::Copy, Ty::F32, &[64], &[(snap, Eff::In), (lane, Eff::Out)], Out::Alias(1), DstEff::Full,
                          "snap").expect("the copy")]
        };
        let r = Rec::new();
        let [p, c] = [planes, conv_in].map(|i| r.import(&i));
        assert_eq!((r.import(&planes), r.d(p), r.mem(p), r.mem(c)), (p, planes.d, Mem::Import(0), Mem::Import(1)));
        assert_eq!((node_of(&r, c).op, node_of(&r, c).name), (NodeOp::Leaf(Leaf::External), conv_in.name));
        let order = rollback(&r, p);
        let mut q = Planned::default();
        r.finish_ordered(&order, a, &mut q).expect("an ordered plan of a's");
        assert_eq!((q.reads(), q.imports(), q.order()), (Some(a), &[planes, conv_in][..], &order[..]));
        // resolved: the lane and the copy into it at the lane's address, the planes at the producer's base
        // plus their offset and the row 256 B on; without the producer's base, the planes an Err
        let unbased = Err("tape tensor 2: an import, and no producer's base".to_string());
        assert_eq!(q.resolve(0, None), unbased);
        q.resolve(0, Some(0x50_0000)).expect("resolved at the producer's base");
        assert_eq!(data(&q), [0x9000, 0x9000, 0x51_0000, 0x51_0100]);
        let e = Rec::new();
        let x = e.external(&ext(planes.key.0, planes.d.ty, &planes.d.ne[..2], 0x7000, "planes"));
        let mut theirs = Planned::default();
        e.finish_ordered(&rollback(&e, x), a, &mut theirs).expect("the externals' plan");
        let descs = |p: &Planned| p.tape().tensors.iter().map(|t| (t.t.ty, t.t.ne, t.t.nb)).collect::<Vec<_>>();
        assert_eq!((taped(&q), descs(&q)), (taped(&theirs), descs(&theirs)), "the tape as the externals'");
        let id = q.id;
        let refused = |at: &str| Err(format!("{at}: planes is plan {a:?}'s, and the plan reads {b:?}"));
        assert_eq!(r.finish_ordered(&order, b, &mut q), refused("finish_ordered"));
        assert_eq!((q.id, q.reads(), q.imports(), q.order()), (id, Some(a), &[planes, conv_in][..], &order[..]),
                   "the plan as it was");
        assert_eq!((r.imports_from(a), r.imports_from(b)), (Ok(()), refused("plan_nodes")));
        // finished again, a new plan with this finish's imports alone; finished unordered, a plan that owns neither;
        // and cleared, a Rec whose next import is its first
        r.finish_ordered(&order, a, &mut q).expect("the plan again");
        assert_eq!((q.id == id, q.imports()), (false, &[planes, conv_in][..]), "the imports renewed");
        r.sink(order[1]);
        let mut u = Planned::default();
        assert_eq!(r.finish(None, &mut u), Ok(Fit::Fits));
        assert_eq!((u.order(), u.owned(), u.imports()), (&order[..], &[][..], &[planes, conv_in][..]),
                   "no import owned");
        assert_eq!(u.resolve(0, None), unbased, "its imports linked as finish_ordered's");
        r.clear();
        assert_eq!(r.mem(r.import(&conv_in)), Mem::Import(0), "the imports forgotten");
        // bit 63, the producer's id in bits 32 to 62 and the root's Id below, each field to its edge
        let edges = [(PlanId(3), Id(5)), (PlanId((1 << 31) - 1), Id(u32::MAX))].map(|(a, t)| ExtKey::import(a, t).0);
        assert_eq!(edges, [(1 << 63) | (3 << 32) | 5, usize::MAX], "the key's fields");
        let tagged = Import { key: ExtKey::import(PlanId(8), Id(3)), ..planes };
        let free = Rec::new();
        assert_eq!(free.mem(free.import(&tagged)), Mem::Import(0), "a Rec's import of the key");
    }

    /// `r` finished, then its effects held; finish's Err a panic
    fn effects_of(r: &Rec) -> Result<(), String> {
        let mut p = Planned::default();
        r.finish(None, &mut p).expect("a plan");
        r.effects(&p, &mut Effects::default())
    }

    /// Whether `got` is the effect checks' Err and holds each of `words`
    fn refused(got: &Result<(), String>, words: &[&str]) -> bool {
        got.as_ref().is_err_and(|e| e.starts_with("effects: plan PlanId(") && words.iter().all(|w| e.contains(w)))
    }

    /// The hazard check by hand: a copy into row 0 of kv, pinned, so walked first, then an output that reads kv's leaf
    /// and reaches no edge from it: refused; through the copy's output: held. By bytes, not keys: an Ext of its own key
    /// over row 0's bytes (an alias), its reader refused; one over row 1 and one past kv's end held; the copy into row
    /// 2, at its view's offset, met by an alias over row 2's bytes and not by one over row 0's. Two launches' Restoring
    /// counters held, InOut ones refused, one InOut beside a Restoring one held (Restoring is no access). Over an owned
    /// root, by InOut and by OutPart: a launch in place on it (its output within it), pinned, then an output that reads
    /// the root and not it: refused; sunk, so walked after that output: refused too, as a reader before the writer must
    /// be among its ancestors; through it, pinned or sunk: held. A reader of row 0 and a copy into it, no edge either
    /// way, refused with the copy pinned (walked first, the reader after it) and sunk (walked last, the copy after its
    /// reader); the copy after a kda_keep whose Order source is the reader's output held, pinned or sunk
    #[test]
    fn hazards_by_hand() {
        let kv = ext(0x30, Ty::F32, &[64, 16], 0x8000, "kv");
        let read = |r: &Rec, of: Id| {
            let n = r.d(of).nelements();
            r.out(r.made(Lk::Copy, Ty::F32, &[n], &[(of, Eff::In)], Out::New, DstEff::Full, "read").expect("read"));
        };
        let put_at = |offs: usize, of: Option<Ext>, through: bool| {
            let r = Rec::new();
            let (x, c) = (r.input(Ty::F32, &[64]).expect("x"), r.external(&kv));
            let row = r.view_1d(c, 64, offs).expect("a row");
            let src = [(x, Eff::In), (row, Eff::Out)];
            let put = r.made(Lk::Copy, Ty::F32, &[64], &src, Out::Alias(1), DstEff::Full, "put").expect("put");
            r.pin(put);
            read(&r, if through { put } else { of.map_or(c, |e| r.external(&e)) });
            effects_of(&r)
        };
        let put_then = |of, through| put_at(0, of, through);
        let late = ["'read'", "after launch 'put'", "with no edge from the writer"];
        assert!(refused(&put_then(None, false), &[&late[..], &["reads 'kv'"]].concat()), "{:?}", put_then(None, false));
        assert_eq!(put_then(None, true), Ok(()), "through the write");
        let alias = |key, at, name| Some(ext(key, Ty::F32, &[64], at, name));
        assert!(refused(&put_then(alias(0x40, 0x8080, "row"), false), &[&late[..], &["reads 'row'"]].concat()));
        assert_eq!((put_then(alias(0x40, 0x8100, "row 1"), false), put_then(alias(0x40, 0x9000, "past"), false)),
                   (Ok(()), Ok(())), "bytes the write did not touch");
        let row2 = put_at(512, alias(0x40, 0x8200, "row 2"), false);
        assert!(refused(&row2, &[&late[..], &["reads 'row 2'"]].concat()), "{row2:?}");
        assert_eq!(put_at(512, alias(0x40, 0x8000, "row 0"), false), Ok(()), "row 0's bytes, before the view's");
        let counters = ext(0x60, Ty::I32, &[16], 0xa000, "counters");
        let pair = |f: [Eff; 2]| {
            let r = Rec::new();
            let (x, c) = (r.input(Ty::F32, &[64]).expect("x"), r.external(&counters));
            for (k, f) in f.into_iter().enumerate() {
                let src = [(x, Eff::In), (c, f)];
                r.out(r.made(Lk::Exl3Linear, Ty::F32, &[64], &src, Out::New, DstEff::Full, ["a", "b"][k]).expect("a"));
            }
            effects_of(&r)
        };
        assert_eq!(pair([Eff::Restoring; 2]), Ok(()), "exl3_linear's counters");
        assert!(refused(&pair([Eff::InOut; 2]), &["launch 'b'", "writes 'counters'", "after launch 'a'"]));
        assert_eq!((pair([Eff::InOut, Eff::Restoring]), pair([Eff::Restoring, Eff::InOut])), (Ok(()), Ok(())));
        let in_place = |f: Eff, pin: bool, through: bool| {
            let r = Rec::new();
            let x = r.input(Ty::F32, &[64]).expect("x");
            let g = r.made(Lk::Copy, Ty::F32, &[64], &[(x, Eff::In)], Out::New, DstEff::Full, "g").expect("g");
            let down = r.made(Lk::Copy, Ty::F32, &[32], &[(g, f)], Out::Within(0), DstEff::Full, "down");
            let down = down.expect("down");
            if pin { r.pin(down) } else { r.sink(down) }
            read(&r, if through { down } else { g });
            effects_of(&r)
        };
        for f in [Eff::InOut, Eff::OutPart] {
            let (late, early) = (in_place(f, true, false), in_place(f, false, false));
            assert!(refused(&late, &["'read'", "reads 'g'", "after launch 'down'", "from the writer"]), "{late:?}");
            assert!(refused(&early, &["launch 'down'", "writes 'g'", "read 'g'", "with no edge to it"]), "{early:?}");
            assert_eq!((in_place(f, true, true), in_place(f, false, true)), (Ok(()), Ok(())), "through it, {f:?}");
        }
        let war = |order: bool, pin: bool| {
            let r = Rec::new();
            let (x, c) = (r.input(Ty::F32, &[64]).expect("x"), r.external(&kv));
            let row = r.view_1d(c, 64, 0).expect("row 0");
            let src = [(x, Eff::In), (row, Eff::In)];
            let conv = r.made(Lk::Copy, Ty::F32, &[64], &src, Out::New, DstEff::Full, "conv").expect("conv");
            let src = [(x, Eff::In), (conv, Eff::Order)];
            let keep = || r.made(Lk::Copy, Ty::F32, &[64], &src, Out::New, DstEff::Full, "keep");
            let first = if order { keep() } else { Ok(x) };
            let src = [(first.expect("keep"), Eff::In), (row, Eff::Out)];
            let put = r.made(Lk::Copy, Ty::F32, &[64], &src, Out::Alias(1), DstEff::Full, "put").expect("put");
            if pin { r.pin(put) } else { r.sink(put) }
            r.out(conv);
            effects_of(&r)
        };
        assert!(refused(&war(false, true), &["launch 'conv'", "reads 'kv'", "after launch 'put'", "from the writer"]));
        assert!(refused(&war(false, false), &["launch 'put'", "writes 'kv'", "read 'kv'", "with no edge to it"]));
        assert_eq!((war(true, true), war(true, false)), (Ok(()), Ok(())), "ordered by an Order source");
    }

    /// The width rule by hand: a copy in place on kv's row 0 of 64 elements whose output is declared 128 wide, 512 B
    /// over the row's 256, pinned, then a reader of row 1's bytes through an Ext of their own with no edge: refused by
    /// the rule, which names the launch, the root and the bytes the output reaches; 65 wide, one element past the row,
    /// and Unwritten 128 wide refused too; 64 wide, the row's own extent, held, and the reader of row 1 with it (the
    /// write is row 0's); read from the whole of kv, a source that holds the output's bytes but is no write, refused;
    /// written over row 1 and row 0 as two sources, neither holding all of it, refused. In an owned root of four rows,
    /// past its row 1 and inside the root's life (which the lives check holds): refused, also beside a persistent
    /// source the launch writes whose addresses span those offsets (another space); 64 wide held. An output within a
    /// root: an owned one narrower than it (exl3_moe_down's shape) held, a persistent row of 64 written Part 128 wide
    /// refused. Over an import's row 1 (an ordered plan's) 64 wide held, 128 wide refused; on kv's row 0 beside a
    /// source declared Order or Restoring over the whole of kv (no write either) 128 wide refused, as is 64 wide on a
    /// written view of no bytes
    #[test]
    fn outputs_in_place_lie_inside_their_sources() {
        let kv = ext(0x30, Ty::F32, &[64, 16], 0x8000, "kv");
        let put = |wide: i64, dst: DstEff, rows: &[usize]| {
            let r = Rec::new();
            // read from an input, or written Part read from the whole of kv
            let x = (dst != DstEff::Part).then(|| r.input(Ty::F32, &[wide]).expect("x"));
            let c = r.external(&kv);
            let mut src = vec![(x.unwrap_or(c), Eff::In)];
            src.extend(rows.iter().map(|&k| (r.view_1d(c, 64, 256 * k).expect("a row"), Eff::Out)));
            let to = Out::Alias(rows.len() as u8);
            r.pin(r.made(Lk::Copy, Ty::F32, &[wide], &src, to, dst, "put").expect("put"));
            let row1 = r.external(&ext(0x40, Ty::F32, &[64], 0x8100, "row 1"));
            r.out(r.made(Lk::Copy, Ty::F32, &[64], &[(row1, Eff::In)], Out::New, DstEff::Full, "read").expect("read"));
            effects_of(&r)
        };
        let wide = put(128, DstEff::Full, &[0]);
        let words = ["launch 'put' (node 3) at step", "writes its output in place over 'kv' (node 1) 0x8000..0x8200, \
                      past every source it writes"];
        assert!(refused(&wide, &words), "{wide:?}");
        for (got, bytes) in [(put(65, DstEff::Full, &[0]), "0x8000..0x8104"), (put(128, DstEff::Unwritten, &[0]),
                             "0x8000..0x8200"), (put(128, DstEff::Part, &[0]), "0x8000..0x8200")] {
            assert!(refused(&got, &["writes its output in place over 'kv'", bytes, "past every source"]), "{got:?}");
        }
        assert_eq!(put(64, DstEff::Full, &[0]), Ok(()), "the row's own");
        let two = put(128, DstEff::Full, &[1, 0]);
        assert!(refused(&two, &["over 'kv' (node 1) 0x8000..0x8200, past every source"]), "{two:?}");
        let in_root = |wide: i64, beside: Eff| {
            let r = Rec::new();
            let x = r.input(Ty::F32, &[64, 4]).expect("x");
            let g = r.made(Lk::Copy, Ty::F32, &[64, 4], &[(x, Eff::In)], Out::New, DstEff::Full, "g").expect("g");
            let p = r.external(&ext(0x50, Ty::F32, &[256], 0x80, "p"));
            let src = [(p, beside), (r.view_1d(g, 64, 256).expect("g's row 1"), Eff::Out)];
            let put = r.made(Lk::Copy, Ty::F32, &[wide], &src, Out::Alias(1), DstEff::Full, "put").expect("put");
            r.out(r.made(Lk::Copy, Ty::F32, &[wide], &[(put, Eff::In)], Out::New, DstEff::Full, "read").expect("read"));
            effects_of(&r)
        };
        for beside in [Eff::In, Eff::Out] {
            let past = in_root(128, beside);
            assert!(refused(&past, &["launch 'put' (node 4)", "over 'g' (node 1) 0x100..0x300, past every source"]),
                    "{past:?}");
        }
        assert_eq!(in_root(64, Eff::In), Ok(()), "g's row 1");
        let r = Rec::new();
        let x = r.input(Ty::F32, &[64]).expect("x");
        let g = r.made(Lk::Copy, Ty::F32, &[64], &[(x, Eff::In)], Out::New, DstEff::Full, "g").expect("g");
        let down = r.made(Lk::Copy, Ty::F32, &[32], &[(g, Eff::InOut)], Out::Within(0), DstEff::Full, "down");
        r.out(down.expect("down"));
        assert_eq!(effects_of(&r), Ok(()), "within its root, narrower");
        let r = Rec::new();
        let row = r.external(&ext(0x40, Ty::F32, &[64], 0x8100, "row 1"));
        let src = [(row, Eff::OutPart)];
        r.sink(r.made(Lk::Copy, Ty::F32, &[128], &src, Out::Within(0), DstEff::Part, "down").expect("down"));
        let wider = effects_of(&r);
        assert!(refused(&wider, &["launch 'down' (node 1)", "over 'row 1' (node 0) 0x8100..0x8300"]), "{wider:?}");
        let planes = Import { from: PlanId::next(), key: ExtKey(0x40), d: Desc::new(Ty::F32, &[64, 3]), offs: 0x1_0000,
                              name: Name::new("planes") };
        let over = |wide: i64| {
            let r = Rec::new();
            let p = r.import(&planes);
            let x = r.external(&ext(0x60, Ty::F32, &[128], 0x9000, "x"));
            let row = r.view_1d(p, 64, 256).expect("row 1");
            let src = [(x, Eff::In), (row, Eff::Out)];
            let put = r.made(Lk::Copy, Ty::F32, &[wide], &src, Out::Alias(1), DstEff::Full, "put").expect("put");
            let mut q = Planned::default();
            r.finish_ordered(&[row, put], planes.from, &mut q).expect("an ordered plan");
            r.effects(&q, &mut Effects::default())
        };
        assert_eq!(over(64), Ok(()), "an import's row");
        let import = over(128);
        assert!(refused(&import, &["launch 'put'", "writes its output in place over 'planes'", "past every source"]),
                "{import:?}");
        let beside = |n: i64, wide: i64, f: Option<Eff>| {
            let r = Rec::new();
            let x = r.input(Ty::F32, &[wide]).expect("x");
            let c = r.external(&kv);
            let mut src = vec![(x, Eff::In), (r.view_1d(c, n, 0).expect("row 0's first n"), Eff::Out)];
            src.extend(f.map(|f| (c, f)));
            r.pin(r.made(Lk::Copy, Ty::F32, &[wide], &src, Out::Alias(1), DstEff::Full, "put").expect("put"));
            r.out(r.made(Lk::Copy, Ty::F32, &[64], &[(x, Eff::In)], Out::New, DstEff::Full, "y").expect("y"));
            effects_of(&r)
        };
        for f in [Eff::Order, Eff::Restoring] {
            let got = beside(64, 128, Some(f));
            assert!(refused(&got, &["launch 'put'", "over 'kv' (node 1) 0x8000..0x8200, past every source"]),
                    "{got:?}");
        }
        let none = beside(0, 64, None);
        assert!(refused(&none, &["launch 'put'", "over 'kv' (node 1) 0x8000..0x8100, past every source"]), "{none:?}");
        for e in [wide, two] { eprintln!("planted, refused: {}", e.unwrap_err()); }
    }

    /// The definition check by hand: a scratch leaf read (In, InOut, Restoring) before any launch wrote it, refused;
    /// written (Out, OutPart) or a launch's output Part, then read: held; taken as scratch, then read: refused, scratch
    /// read as data, and taken as scratch again: held; an input and an external taken as scratch: refused. kda_put's
    /// Order on a planes leaf no launch wrote yet, a pin walking it first, and its own Unwritten output: held, where
    /// its planes In would be refused
    #[test]
    fn definitions_by_hand() {
        let two = |first: Eff, then: Eff| {
            let r = Rec::new();
            let (x, l) = (r.input(Ty::F32, &[64]).expect("x"), r.leaf(Ty::F32, &[64]).expect("l"));
            r.name(l, "l").expect("named");
            let a = r.made(Lk::Copy, Ty::F32, &[64], &[(x, Eff::In), (l, first)], Out::New, DstEff::Full, "a");
            let b = r.made(Lk::Copy, Ty::F32, &[64], &[(a.expect("a"), Eff::In), (l, then)], Out::New, DstEff::Full,
                           "b").expect("b");
            r.out(b);
            effects_of(&r)
        };
        let unwritten = ["launch 'a'", "reads owned root 'l'", "before any launch wrote it"];
        for f in [Eff::In, Eff::InOut, Eff::Restoring] {
            assert!(refused(&two(f, Eff::In), &unwritten), "{f:?}: {:?}", two(f, Eff::In));
        }
        let held = [two(Eff::Out, Eff::In), two(Eff::OutPart, Eff::In), two(Eff::Scratch, Eff::Scratch)];
        assert_eq!(held, [Ok(()), Ok(()), Ok(())]);
        let scratched = ["launch 'b'", "as data after launch 'a'", "took it as scratch"];
        assert!(refused(&two(Eff::Scratch, Eff::In), &scratched));
        let r = Rec::new();
        let x = r.input(Ty::F32, &[64]).expect("x");
        let part = r.made(Lk::KdaWin { entries: 1 }, Ty::F32, &[64], &[(x, Eff::In)], Out::New, DstEff::Part, "win");
        let src = [(part.expect("win"), Eff::In)];
        r.out(r.made(Lk::Copy, Ty::F32, &[64], &src, Out::New, DstEff::Full, "conv").expect("conv"));
        assert_eq!(effects_of(&r), Ok(()), "an output Part a definition");
        for scratch in [false, true] {
            let r = Rec::new();
            let x = r.input(Ty::F32, &[64]).and_then(|x| r.name(x, "x")).expect("x");
            let of = if scratch { r.external(&ext(0x30, Ty::F32, &[64], 0x8000, "kv")) } else { x };
            r.out(r.made(Lk::Copy, Ty::F32, &[64], &[(x, Eff::In), (of, Eff::Scratch)], Out::New, DstEff::Full, "a")
                .expect("a"));
            let name = if scratch { "takes 'kv'" } else { "takes 'x'" };
            assert!(refused(&effects_of(&r), &[name, "not a scratch leaf the plan owns"]), "{:?}", effects_of(&r));
        }
        let put_first = |planes_eff: Eff| {
            let r = Rec::new();
            let (x, win) = (r.input(Ty::F32, &[64]).expect("x"), r.external(&ext(0x30, Ty::F32, &[64], 0x8000, "win")));
            let planes = r.leaf(Ty::F32, &[64]).and_then(|l| r.name(l, "planes")).expect("planes");
            let lk = Lk::KdaPut { entries: 1, state_len: 64, restore: false };
            let src = [(win, Eff::OutPart), (planes, planes_eff), (x, Eff::In)];
            r.pin(r.made(lk, Ty::F32, &[1], &src, Out::New, DstEff::Unwritten, "kda_put").expect("kda_put"));
            let src = [(x, Eff::In), (planes, Eff::OutPart)];
            r.out(r.made(Lk::Copy, Ty::F32, &[64], &src, Out::New, DstEff::Part, "kda_scan").expect("kda_scan"));
            effects_of(&r)
        };
        assert_eq!(put_first(Eff::Order), Ok(()), "kda_put's Order and Unwritten output");
        assert!(refused(&put_first(Eff::In), &["launch 'kda_put'", "reads owned root 'planes'", "before any launch"]));
    }

    /// The unreached-writer check by hand: a launch that writes kv (Out, OutPart or InOut) and that no output, sink or
    /// pin reaches: refused; an unreached launch whose only persistent source is Restoring (an unused head's
    /// exl3_linear): held. An ordered plan, a rollback's shape, the copies it lists from its producer's planes into a
    /// lane: held, as is a restore's two puts Into one sink, each writing its layer's window (OutPart); a copy its Rec
    /// recorded and the list leaves out, or one of the puts: refused
    #[test]
    fn unreached_writers_by_hand() {
        let kv = ext(0x30, Ty::F32, &[64, 16], 0x8000, "kv");
        let lost = |f: Eff| {
            let r = Rec::new();
            let (x, c) = (r.input(Ty::F32, &[64]).expect("x"), r.external(&kv));
            r.out(r.made(Lk::Copy, Ty::F32, &[64], &[(x, Eff::In)], Out::New, DstEff::Full, "y").expect("y"));
            let row = r.view_1d(c, 64, 0).expect("row 0");
            r.made(Lk::Exl3Linear, Ty::F32, &[64], &[(x, Eff::In), (row, f)], Out::New, DstEff::Full, "lost")
                .expect("lost");
            effects_of(&r)
        };
        for f in [Eff::Out, Eff::OutPart, Eff::InOut] {
            let lost = lost(f);
            assert!(refused(&lost, &["launch 'lost'", "writes 'kv'", &format!("(source 1, {f:?}) and is not in")]));
        }
        assert_eq!(lost(Eff::Restoring), Ok(()), "the dead head's counters");
        let planes = Import { from: PlanId::next(), key: ExtKey(0x40), d: Desc::new(Ty::F32, &[64, 3]), offs: 0x1_0000,
                              name: Name::new("planes") };
        let ordered = |n: usize, listed: bool| {
            let r = Rec::new();
            let p = r.import(&planes);
            let copy = |row: usize, lane: Ext| {
                let (snap, lane) = (r.view_1d(p, 64, 256 * row).expect("a row"), r.external(&lane));
                let src = [(snap, Eff::In), (lane, Eff::Out)];
                let name = if row == 1 { "back" } else { "other" };
                (snap, r.made(Lk::Copy, Ty::F32, &[64], &src, Out::Alias(1), DstEff::Full, name).expect("a copy"))
            };
            let (snap, back) = copy(1, ext(0x60, Ty::F32, &[64], 0x9000, "state"));
            let other = copy(2, ext(0x68, Ty::F32, &[64], 0x9100, "conv"));
            let sink = ext(0x70, Ty::F32, &[1], 0xa000, "sink");
            let lk = Lk::KdaPut { entries: 1, state_len: 64, restore: true };
            let put = |key, at| {
                let src = [(r.external(&ext(key, Ty::F32, &[64], at, "win_all")), Eff::OutPart), (snap, Eff::In)];
                r.made(lk, Ty::F32, &[1], &src, Out::Into(&sink), DstEff::Unwritten, "restore").expect("a put")
            };
            let (puts, other) = ([put(0x78, 0xb000), put(0x80, 0xb100)], [other.0, other.1]);
            let order = [&[snap, back][..], &puts[..n], if listed { &other } else { &[] }].concat();
            let mut q = Planned::default();
            r.finish_ordered(&order, planes.from, &mut q).expect("an ordered plan");
            r.effects(&q, &mut Effects::default())
        };
        assert_eq!(ordered(2, true), Ok(()), "a rollback's copies, a restore's puts into one sink");
        assert!(refused(&ordered(2, false), &["launch 'other'", "writes 'conv'", "is not in the plan"]));
        let lost = ordered(1, true);
        let words = ["launch 'restore'", "writes 'win_all'", "(source 0, OutPart) and is not in the plan"];
        assert!(refused(&lost, &words), "{lost:?}");
    }

    /// The own-bytes rule by hand: `record`'s plan, its cache kv at 0x8000 (4,096 B), resolved where kv lies past its
    /// bytes, where its bytes reach into kv's and where kv reaches into them from below: refused there where `checked`,
    /// kv named by its tape tensor, and linked there without; a plan of no bytes (an ordered plan's shape) at any base
    #[test]
    fn own_bytes_by_hand() {
        let r = Rec::new();
        record(&r, false);
        let mut p = Planned::default();
        r.finish(None, &mut p).expect("a plan");
        let (need, inside) = (p.need(), 0x8000 - 0x400);
        assert!(need > 0x400 && need < 0x8000, "{need}");
        p.checked = true;
        assert_eq!(p.resolve(0x8000 - need, None), Ok(()), "kv just past the plan's bytes");
        let want = format!("tape tensor 7: a persistent tensor's 4096 B at 0x8000, inside the plan's own bytes \
                            {inside:#x}..{:#x}", inside + need);
        assert_eq!((p.resolve(inside, None), p.at()), (Err(want), None));
        let below = format!("tape tensor 7: a persistent tensor's 4096 B at 0x8000, inside the plan's own bytes \
                             0x8100..{:#x}", 0x8100 + need);
        assert_eq!(p.resolve(0x8100, None), Err(below), "kv from below the plan's bytes into them");
        p.checked = false;
        assert_eq!(p.resolve(inside, None), Ok(()), "unchecked, the default path");
        let (o, mut q) = (Rec::new(), Planned::default());
        let c = o.external(&ext(0x30, Ty::F32, &[64, 16], 0x8000, "kv"));
        let (from, to) = (o.view_1d(c, 64, 2048).expect("row 8"), o.view_1d(c, 64, 256).expect("row 1"));
        let back = o.made(Lk::Copy, Ty::F32, &[64], &[(from, Eff::In), (to, Eff::Out)], Out::Alias(1), DstEff::Full,
                          "back").expect("the copy");
        o.finish_ordered(&[from, to, back], PlanId::next(), &mut q).expect("an ordered plan");
        q.checked = true;
        assert_eq!(q.resolve(0x8000, Some(0x8000)), Ok(()), "an ordered plan owns no byte");
    }

    /// `golden` writes a test's lines where its caller says, `dir`/`name` (each crate's goldens their own
    /// target/goldens-new), and a match removes that file again (an earlier run's)
    #[test]
    fn golden_writes_where_its_caller_says() {
        let dir = corpus_dir("golden", process::id());
        let _ = remove_dir_all(&dir);
        let (at, lines) = (dir.join("probe.tsv"), ["a".to_string(), "c".to_string()]);
        let e = golden(dir.to_str().expect("a path"), "probe.tsv", "a\nb\n", &lines).expect_err("a line differs");
        assert!(e.ends_with(&format!("the 2 lines written to {}", at.display())), "{e}");
        assert_eq!(read_to_string(&at).ok().as_deref(), Some("a\nc\n"), "the lines, in the caller's directory");
        assert_eq!(golden(dir.to_str().expect("a path"), "probe.tsv", "a\nc\n", &lines), Ok(()), "they match");
        assert!(read_to_string(&at).is_err(), "the earlier run's file removed");
        let _ = remove_dir_all(&dir);
    }
}
