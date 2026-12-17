//! The kernel list's vocabulary: the wrappers an entry's `Args` is written in, what a kernel may do through each
//! pointer (`Kind`), and the facts the list generates per entry (`FieldInfo`, `Kernel`, `Entry`) and over all of them
//! (`abi_hash`). Sealed: a field is a pointer wrapper over an element, or a 4-byte value; nothing else implements
//! `Field`, so nothing else compiles in a list entry.

use crate::KernelId;

mod sealed {
    pub trait Sealed {}
}

/// What a kernel may do through a field, read from its body (helpers followed): its capability, not what one launch
/// does (the node's effect). A pointer is `In` (only read), `Out` (only written), `InOut` (read and
/// written, read-modify-write and atomics included), `Maybe` (`In`, or null: the host may pass none) or `MaybeOut`
/// (`Out`, or null); anything else is a `Value`. The discriminants are what `abi_hash` hashes.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind { In = 0, Out = 1, InOut = 2, Maybe = 3, MaybeOut = 4, Value = 5 }

impl Kind {
    /// whether the field is a pointer: a `global_buffer` argument in the code object's metadata
    pub const fn pointer(self) -> bool { !matches!(self, Kind::Value) }
}

/// An f16 element: `f16` on the device, its bits on the host. An element only: no kernel takes an f16 value.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct F16(pub u16);

/// An element a pointer field points at; `Dev` is what the device entry's parameter points at.
pub trait Elem: sealed::Sealed + Copy {
    type Dev;
}

macro_rules! elems {
    ($($t:ty),*) => { $( impl sealed::Sealed for $t {} impl Elem for $t { type Dev = $t; } )* };
}
elems!(f32, i32, u32, u16, u8, u64);
impl sealed::Sealed for F16 {}
#[cfg(target_arch = "amdgpu")]
impl Elem for F16 {
    type Dev = f16;
}
#[cfg(not(target_arch = "amdgpu"))]
impl Elem for F16 {
    type Dev = u16;
}

/// A pointer the kernel only reads.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct In<T: Elem>(pub *const T);

/// A pointer the kernel only writes.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Out<T: Elem>(pub *mut T);

/// A pointer the kernel reads and writes.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct InOut<T: Elem>(pub *mut T);

/// `In`, or null: the kernel reads it only when it is not null.
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct Maybe<T: Elem>(pub *const T);

/// `Out`, or null: the kernel writes it only when it is not null, or only when a value asks and the host passes null
/// otherwise (exl3_rot's two outputs, lid_select's candidates).
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct MaybeOut<T: Elem>(pub *mut T);

/// One field of an entry's `Args`: a pointer wrapper (8 bytes) or a 4-byte value. `Dev` is the device entry's parameter
/// (a raw pointer, `*mut` where the kernel may write: today's signatures), `from_dev` wraps it.
pub trait Field: sealed::Sealed + Copy {
    const KIND: Kind;
    const SIZE: u8;
    type Dev: Copy;
    fn from_dev(d: Self::Dev) -> Self;
}

macro_rules! pointers {
    ($($w:ident $p:ident),*) => { $(
        impl<T: Elem> sealed::Sealed for $w<T> {}
        impl<T: Elem> Field for $w<T> {
            const KIND: Kind = Kind::$w;
            const SIZE: u8 = 8;
            type Dev = *$p T::Dev;
            #[inline(always)]
            fn from_dev(d: Self::Dev) -> Self { $w(d.cast()) }
        }
    )* };
}
pointers!(In const, Out mut, InOut mut, Maybe const, MaybeOut mut);

macro_rules! values {
    ($($t:ty),*) => { $(
        impl Field for $t {
            const KIND: Kind = Kind::Value;
            const SIZE: u8 = 4;
            type Dev = $t;
            #[inline(always)]
            fn from_dev(d: Self::Dev) -> Self { d }
        }
    )* };
}
values!(u32, i32, f32);

/// One field of an entry: its name, its offset and size in `Args` (the kernarg segment's), and its kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FieldInfo {
    pub name: &'static str,
    pub offset: u8,
    pub size: u8,
    pub kind: Kind,
}

/// A list entry: one argument layout, launched under one or more symbols (`rms_norm_256` and `rms_norm_1024` share
/// one). `abi::k::<entry>::K` is each.
pub trait Kernel {
    /// the arguments, `#[repr(C)]` in the kernel's parameter order: its kernarg segment, padded to 8
    type Args: Copy;
    /// the entry's name in the list
    const NAME: &'static str;
    /// its symbols
    const IDS: &'static [KernelId];
    /// its fields in order, offsets from `offset_of!`
    const FIELDS: &'static [FieldInfo];
    /// the three as data
    const ENTRY: Entry = Entry { name: Self::NAME, ids: Self::IDS, fields: Self::FIELDS };
}

/// An entry as data (`ENTRIES`, `KernelId::entry`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Entry {
    pub name: &'static str,
    pub ids: &'static [KernelId],
    pub fields: &'static [FieldInfo],
}

/// The most fields an entry has (copy_* and set_rows_*, 18): a launch's kernelParams.
pub const FIELDS_MAX: usize = 18;

/// The largest `Args` in bytes (gdn_scan's 17 parameters, 96): a launch's argument bytes.
pub const ARGS_MAX: usize = 96;

/// FNV-1a (64 bits) over entries in order: each entry's name and field count, then each field's name, offset, size and
/// kind (its discriminant). A name ends with a 0 byte, so two different lists never hash the same bytes. The kernels
/// are the code object the runtime's build.rs checked against the list, so the hash identifies the ABI in the build's
/// facts and logs; it is not checked at load.
pub const fn abi_hash(entries: &[Entry]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325;
    let mut e = 0;
    while e < entries.len() {
        let entry = &entries[e];
        h = name(h, entry.name);
        h = byte(h, entry.fields.len() as u8);
        let mut i = 0;
        while i < entry.fields.len() {
            let f = &entry.fields[i];
            h = name(h, f.name);
            h = byte(byte(byte(h, f.offset), f.size), f.kind as u8);
            i += 1;
        }
        e += 1;
    }
    h
}

const fn byte(h: u64, b: u8) -> u64 {
    (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3)
}

const fn name(mut h: u64, s: &str) -> u64 {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        h = byte(h, b[i]);
        i += 1;
    }
    byte(h, 0)
}
