//! A device tensor as a kernel launch sees it: where it is, of what, its shape and its byte strides. A descriptor: it
//! owns nothing, and a view is pointer arithmetic. The recorder makes them for its tapes (rec.rs's `intern`).

use std::ffi::c_void;
use std::ptr::null_mut;

/// The most sources a launch takes (ggml's GGML_MAX_SRC).
pub const MAX_SRC: usize = 10;

/// The element types the kernels read and write.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ty { F32, F16, I64, I32, I16, I8, Q8_0 }

impl Ty {
    /// Every Ty, in the order declared: a Ty added above is added here too (the tests run over these).
    pub const ALL: [Ty; 7] = [Ty::F32, Ty::F16, Ty::I64, Ty::I32, Ty::I16, Ty::I8, Ty::Q8_0];

    /// Bytes per block, and elements per block (1 but for Q8_0's 32 values in 34 bytes).
    pub fn block(self) -> (usize, usize) {
        match self {
            Ty::F32 | Ty::I32 => (4, 1),
            Ty::F16 | Ty::I16 => (2, 1),
            Ty::I64 => (8, 1),
            Ty::I8 => (1, 1),
            Ty::Q8_0 => (34, 32),
        }
    }

    pub fn size(self) -> usize { self.block().0 }
}

#[derive(Clone, Copy, Debug)]
pub struct T {
    pub data: *mut c_void,
    pub ty: Ty,
    pub ne: [i64; 4],
    pub nb: [usize; 4],
}

impl T {
    /// An absent source.
    pub const NONE: T = T { data: null_mut(), ty: Ty::F32, ne: [0; 4], nb: [0; 4] };

    pub fn is_none(&self) -> bool { self.data.is_null() }

    pub fn nelements(&self) -> i64 { self.ne.iter().product() }

    pub fn f32(&self) -> *const f32 { self.data as *const f32 }
    pub fn f32_mut(&self) -> *mut f32 { self.data as *mut f32 }
    pub fn u16(&self) -> *const u16 { self.data as *const u16 }
    pub fn u16_mut(&self) -> *mut u16 { self.data as *mut u16 }
    pub fn i32(&self) -> *const i32 { self.data as *const i32 }
    pub fn i32_mut(&self) -> *mut i32 { self.data as *mut i32 }
    pub fn u32_mut(&self) -> *mut u32 { self.data as *mut u32 }

    /// The data where it is absent too: null.
    pub fn f32_or_null(&self) -> *const f32 { if self.is_none() { std::ptr::null() } else { self.f32() } }

    /// `f32_or_null` for 16-bit elements.
    pub fn u16_or_null(&self) -> *const u16 { if self.is_none() { std::ptr::null() } else { self.u16() } }
}
