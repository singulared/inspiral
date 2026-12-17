//! The list's abi consumer: per entry `k::<entry>::{Args, K}`, and over the list `KernelId`, `NAMES`, `ENTRIES` and
//! `ABI_HASH`. The gpu crate's entries are generated from the list and their bodies take `Args`; the host builds its
//! launches of listed kernels from the same `Args`.

use core::ffi::CStr;

use crate::{abi_hash, Entry, FieldInfo, Kernel};

macro_rules! kernels {
    ($( $entry:ident [$($sym:ident),+] { $($f:ident : $t:ty),* $(,)? } )*) => {
        /// The list's entries, one module each: `Args`, the entry's arguments in the kernel's parameter order, and `K`,
        /// the entry as a `Kernel`.
        pub mod k { $(
            #[doc = concat!("The list's `", stringify!($entry), "`:", $(" `", stringify!($sym), "`",)+ ".")]
            pub mod $entry {
                use core::mem::{offset_of, size_of};

                use crate::{Field, FieldInfo, Kernel, KernelId, ARGS_MAX, FIELDS_MAX};

                /// The arguments, the kernarg segment's layout.
                #[repr(C)]
                #[derive(Clone, Copy)]
                pub struct Args { $(pub $f: $t),* }

                /// The entry.
                pub struct K;

                impl Kernel for K {
                    type Args = Args;
                    const NAME: &'static str = stringify!($entry);
                    const IDS: &'static [KernelId] = &[$(KernelId::$sym),+];
                    const FIELDS: &'static [FieldInfo] = &[$(FieldInfo {
                        name: stringify!($f), offset: offset_of!(Args, $f) as u8, size: <$t as Field>::SIZE,
                        kind: <$t as Field>::KIND,
                    }),*];
                }

                const _: () = assert!(size_of::<Args>() <= ARGS_MAX && K::FIELDS.len() <= FIELDS_MAX);
            }
        )* }

        /// Every listed symbol, in list order: an index into `NAMES` (and the host's function table).
        #[allow(non_camel_case_types)]
        #[repr(u16)]
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        pub enum KernelId { $($($sym),+),* }

        /// The listed symbols.
        pub const N_KERNELS: usize = [$($(KernelId::$sym),+),*].len();

        /// Each symbol's name, NUL-terminated as hipModuleGetFunction takes it, by `KernelId`.
        pub const NAMES: [&CStr; N_KERNELS] = [$($(cstr(concat!(stringify!($sym), "\0"))),+),*];

        /// The entries in list order.
        pub const ENTRIES: [Entry; [$(stringify!($entry)),*].len()] = [$(<k::$entry::K as Kernel>::ENTRY),*];

        impl KernelId {
            /// the symbol's name
            pub const fn name(self) -> &'static CStr { NAMES[self as usize] }

            /// the entry it is launched as
            pub const fn entry(self) -> Entry {
                match self { $($(KernelId::$sym)|+ => <k::$entry::K as Kernel>::ENTRY),* }
            }

            /// its entry's fields: what a launch's kernelParams point at in its `Args`
            pub const fn fields(self) -> &'static [FieldInfo] { self.entry().fields }
        }
    };
}
crate::for_each_kernel!(kernels);

/// The ABI of the whole list, `abi_hash` over `ENTRIES`.
pub const ABI_HASH: u64 = abi_hash(&ENTRIES);

const fn cstr(s: &'static str) -> &'static CStr {
    match CStr::from_bytes_with_nul(s.as_bytes()) {
        Ok(c) => c,
        Err(_) => panic!("a symbol's name holds a NUL"),
    }
}
