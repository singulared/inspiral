//! The kernel list's layout tests: every entry's `FIELDS` against the compiler's own layout of its
//! `Args` and the kernarg rule, no name twice, the limits, and the ABI hash, pinned. `FIELDS` takes its offsets from
//! the same `offset_of!`, so what can fail here is the rest: a field type's `Field::SIZE` against `size_of`, its kind's
//! class, the order and padding `#[repr(C)]` gives, and a list that changed without its hash. Whether the device lays
//! its parameters out the same way only the code object's `.args` can tell (the runtime's build.rs checks them).

extern crate std;

use core::mem::{align_of, offset_of, size_of};
use std::boxed::Box;
use std::collections::HashSet;
use std::vec;
use std::vec::Vec;

use crate::{abi_hash, k, Entry, FieldInfo, Kind, ABI_HASH, ARGS_MAX, ENTRIES, FIELDS_MAX, LEGACY, NAMES, N_KERNELS};

/// One field as rustc lays out its `Args`: name, offset, size, alignment.
type Laid = (&'static str, usize, usize, usize);

macro_rules! laid {
    ($( $entry:ident [$($sym:ident),+] { $($f:ident : $t:ty),* $(,)? } )*) => {
        /// Every entry's name, fields and `Args` size as rustc lays them out, in list order.
        fn laid() -> Vec<(&'static str, Vec<Laid>, usize)> {
            vec![$((stringify!($entry),
                    vec![$((stringify!($f), offset_of!(k::$entry::Args, $f), size_of::<$t>(), align_of::<$t>())),*],
                    size_of::<k::$entry::Args>())),*]
        }
    };
}
crate::for_each_kernel!(laid);

#[test]
fn fields_are_the_layout() {
    let laid = laid();
    assert_eq!(laid.len(), ENTRIES.len());
    for ((entry, fields, args), e) in laid.iter().zip(&ENTRIES) {
        assert_eq!((*entry, fields.len()), (e.name, e.fields.len()));
        let (mut end, mut widest) = (0usize, 1usize);
        for (&(name, offset, size, align), f) in fields.iter().zip(e.fields) {
            // offset_of! twice (past FieldInfo's u8), and Field::SIZE against the type's own size
            assert_eq!((name, offset, size), (f.name, f.offset as usize, f.size as usize), "{entry}.{name}");
            // the kernarg rule, which an Args without #[repr(C)] could break by reordering: a field at the end of the
            // one before, rounded up to its alignment; a pointer 8 bytes, a value 4, each aligned to its size
            assert_eq!(offset, end.next_multiple_of(align), "{entry}.{name}");
            assert_eq!((size, align), if f.kind.pointer() { (8, 8) } else { (4, 4) }, "{entry}.{name}");
            (end, widest) = (offset + size, widest.max(align));
        }
        // #[repr(C)]'s tail padding: to 8 with a pointer, to 4 with values only (build.rs holds the code object to it)
        assert_eq!(*args, end.next_multiple_of(widest), "{entry}: Args is its last field's end rounded up to its \
                                                         widest field's alignment");
    }
}

#[test]
fn no_entry_or_symbol_twice() {
    let entries: HashSet<_> = ENTRIES.iter().map(|e| e.name).collect();
    assert_eq!(entries.len(), ENTRIES.len());
    let names: HashSet<_> = NAMES.iter().map(|n| n.to_str().unwrap()).collect();
    assert_eq!(names.len(), N_KERNELS);
    let legacy: HashSet<_> = LEGACY.iter().copied().collect();
    assert_eq!(legacy.len(), LEGACY.len());
    assert!(names.is_disjoint(&legacy), "listed and legacy: {:?}", names.intersection(&legacy).collect::<Vec<_>>());
    // every symbol in exactly one entry, the one its KernelId names
    let mut seen = vec![0; N_KERNELS];
    for e in &ENTRIES {
        for &id in e.ids {
            seen[id as usize] += 1;
            assert_eq!((id.entry(), id.fields()), (*e, e.fields));
            assert_eq!(id.name(), NAMES[id as usize]);
        }
    }
    assert!(seen.iter().all(|&n| n == 1), "{seen:?}");
}

#[test]
fn within_the_limits() {
    for (entry, fields, args) in laid() {
        assert!(fields.len() <= FIELDS_MAX && args <= ARGS_MAX, "{entry}: {} fields, {args} bytes", fields.len());
    }
}

/// A list of one entry, leaked: an `Entry` holds `'static` fields.
fn one(name: &'static str, fields: Vec<FieldInfo>) -> [Entry; 1] {
    [Entry { name, ids: &[], fields: Box::leak(fields.into_boxed_slice()) }]
}

fn two_fields() -> Vec<FieldInfo> {
    vec![FieldInfo { name: "x", offset: 0, size: 8, kind: Kind::In },
         FieldInfo { name: "n", offset: 8, size: 4, kind: Kind::Value }]
}

#[test]
fn abi_hash_is_stable() {
    // the encoding, pinned (FNV-1a over "e", 0, 2, "x", 0, 0, 8, 0, "n", 0, 8, 4, 5): a change to it changes every hash
    assert_eq!(abi_hash(&one("e", two_fields())), 0x4119_677f_9ae5_da77);
    assert_eq!(abi_hash(&[]), 0xcbf2_9ce4_8422_2325);
    // the const is the function over the list
    assert_eq!(ABI_HASH, abi_hash(&ENTRIES));
    // and the list's, pinned: adding, removing or renaming an entry, or changing a field's name, kind, offset or size
    // (two fields trading places too), changes it, and the change must be made here too, on purpose (build.rs holds
    // offsets and sizes to the code object; only a reading of the bodies holds the kinds). Until the host launches
    // through the list, this is all that fails when two fields of one size trade places: the device's entries follow
    // the list, build.rs sees no names, and the host's launches spell their arguments out
    assert_eq!(ABI_HASH, 0xe583_93f0_df73_f353, "the kernel list changed: until the host launches through the \
                                                 list, its launchers (crates/runtime/src/kernels.rs) spell their \
                                                 arguments out, so change them with it");
}

#[test]
fn abi_hash_sees_every_change() {
    let base = abi_hash(&one("e", two_fields()));
    let changed: [fn(&mut Vec<FieldInfo>); 6] = [
        |f| f[0].kind = Kind::Out,
        |f| f[0].kind = Kind::Maybe,
        |f| f[1].size = 8,
        |f| f[1].offset = 12,
        |f| f[1].name = "m",
        |f| f.swap(0, 1),
    ];
    for (i, change) in changed.iter().enumerate() {
        let mut f = two_fields();
        change(&mut f);
        assert_ne!(abi_hash(&one("e", f)), base, "change {i}");
    }
    assert_ne!(abi_hash(&one("f", two_fields())), base);
    // and in the list: kda_put's state as InOut, or one word later
    let kda_put = ENTRIES.iter().position(|e| e.name == "kda_put").unwrap();
    for change in [|f: &mut FieldInfo| f.kind = Kind::InOut, |f: &mut FieldInfo| f.offset += 4] {
        let mut list = ENTRIES;
        let mut fields = list[kda_put].fields.to_vec();
        change(&mut fields[1]);
        list[kda_put].fields = Box::leak(fields.into_boxed_slice());
        assert_ne!(abi_hash(&list), ABI_HASH);
    }
}
