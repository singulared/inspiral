//! Named address ranges: every device buffer the program allocates, under a semantic name -- `w:<tensor>`, `dsa[il]`,
//! `idx[il].key`, `kda[il]`, `pool_tables`, `region:scratch` -- so that the corpus (corpus.rs) and the launch capture
//! write an address as a name and an offset in it, the same in every process. Never a size or an allocation order:
//! those change with any version of the code that allocates one buffer more.
//!
//! Filled where each buffer is allocated and emptied where it is freed, only while a dump is on (the corpus or the
//! launch capture: the caller says so, `set_on`); otherwise registering is one flag check and allocates nothing.

use std::cell::Cell;
use std::fmt::{Arguments, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// Address ranges by name: sorted by start, none overlapping.
#[derive(Default)]
pub struct Registry {
    ranges: Vec<Range>,
    /// values the dumps could not name, each written `?`: 0 in a sound corpus
    misses: Cell<u64>,
}

struct Range {
    at: usize,
    end: usize,
    name: String,
}

impl Registry {
    /// `[at, at + len)` is `name`'s. A range it overlaps belonged to a buffer freed without leaving the registry: it
    /// goes, said on stderr and counted as a miss (its name could have reached a record meanwhile).
    pub fn add(&mut self, name: String, at: usize, len: usize) {
        if len == 0 { return; }
        let end = at.saturating_add(len);
        let lo = self.ranges.partition_point(|r| r.end <= at);
        let hi = self.ranges.partition_point(|r| r.at < end);
        for r in &self.ranges[lo..hi] {
            eprintln!("registry: {name} over {}, a buffer freed without leaving the registry", r.name);
            self.miss();
        }
        self.ranges.drain(lo..hi);
        let k = self.ranges.partition_point(|r| r.at < at);
        self.ranges.insert(k, Range { at, end: at + len, name });
    }

    /// Every range overlapping `[at, at + len)` (at least the byte at `at`): its buffer is freed.
    pub fn remove(&mut self, at: usize, len: usize) {
        let end = at.saturating_add(len.max(1));
        // sorted and disjoint, so the ends are sorted too and the overlapping ranges are one run
        let lo = self.ranges.partition_point(|r| r.end <= at);
        let hi = self.ranges.partition_point(|r| r.at < end);
        if lo < hi { self.ranges.drain(lo..hi); }
    }

    /// The name of the range `p` is in, and `p`'s offset from its start.
    pub fn find(&self, p: usize) -> Option<(&str, usize)> {
        let k = self.ranges.partition_point(|r| r.at <= p).checked_sub(1)?;
        let r = &self.ranges[k];
        (p < r.end).then_some((r.name.as_str(), p - r.at))
    }

    /// `p` as the dumps write it: `name+0x<offset>`, or `?` -- counted -- where no range holds it.
    pub fn write(&self, p: usize, out: &mut String) {
        match self.find(p) {
            Some((name, off)) => { let _ = write!(out, "{name}+{off:#x}"); }
            None => { self.miss(); out.push('?'); }
        }
    }

    /// A value a dump could not name (an address in no range, a launch in no table).
    pub fn miss(&self) { self.misses.set(self.misses.get() + 1); }

    /// How many values the dumps could not name so far.
    pub fn misses(&self) -> u64 { self.misses.get() }
}

/// Whether buffers are registered: a dump is on (`set_on`).
pub fn on() -> bool { ON.load(Ordering::Relaxed) }

/// A dump is on, or none: the caller says which once it has opened the dumps, before anything is built or any thread
/// made.
pub fn set_on(on: bool) { ON.store(on, Ordering::Relaxed) }

static ON: AtomicBool = AtomicBool::new(false);

/// The process's registry: every thread's buffers, and every dump's lookups.
pub fn global() -> MutexGuard<'static, Registry> {
    static R: OnceLock<Mutex<Registry>> = OnceLock::new();
    R.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// `[at, at + len)` is `name`'s, if a dump is on.
pub fn add(name: Arguments, at: usize, len: usize) {
    if on() { global().add(name.to_string(), at, len); }
}

/// The ranges overlapping `[at, at + len)` go, if a dump is on: their buffer is freed.
pub fn remove(at: usize, len: usize) {
    if on() { global().remove(at, len); }
}

#[cfg(test)]
mod tests {
    use super::Registry;
    use crate::tests::{crate_sources, non_test};

    fn reg() -> Registry {
        let mut r = Registry::default();
        r.add("w:b".into(), 0x2000, 0x100);
        r.add("w:a".into(), 0x1000, 0x100);
        r.add("region:scratch".into(), 0x10000, 0x8000);
        r
    }

    fn name(r: &Registry, p: usize) -> String {
        let mut s = String::new();
        r.write(p, &mut s);
        s
    }

    /// The flag is named in `on`, `set_on` and its static alone, so `set_on` is its one writer; and no code of the
    /// crate calls it, opens a dump (`corpus::open` or `capture::open`, its blanks squeezed out but between two words)
    /// or names a reader of the dumps' variables or an opener of both (`tape_dump`, `launch_dump`, `open_dumps`): the
    /// program that links this crate turns the dumps on
    #[test]
    fn set_on_is_the_flag_s_one_writer() {
        let word = |c: char| c.is_alphanumeric() || c == '_';
        let registry = non_test(include_str!("registry.rs")).expect("registry.rs's code");
        let flag: Vec<&str> = registry.lines().map(str::trim).filter(|l| l.split(|c: char| !word(c)).any(|w| w == "ON"))
            .collect();
        assert_eq!(flag, ["pub fn on() -> bool { ON.load(Ordering::Relaxed) }",
                          "pub fn set_on(on: bool) { ON.store(on, Ordering::Relaxed) }",
                          "static ON: AtomicBool = AtomicBool::new(false);"], "registry.rs's flag");
        let squeezed = |l: &str| l.split_whitespace().fold(String::new(), |mut s, w| {
            if s.ends_with(word) && w.starts_with(word) { s.push(' '); }
            s + w
        });
        let names = |l: &str| {
            l.split(|c: char| !word(c)).any(|w| ["tape_dump", "launch_dump", "set_on", "open_dumps"].contains(&w))
                || ["corpus::open", "capture::open"].iter().any(|o| squeezed(l).contains(o))
        };
        let named: Vec<String> = crate_sources().iter().flat_map(|(n, text)| {
            let code = non_test(text).unwrap_or_else(|e| panic!("{n}: {e}"));
            code.lines().map(str::trim).filter(|&l| !l.starts_with("//") && names(l))
                .map(|l| format!("{n}: {l}")).collect::<Vec<_>>()
        }).collect();
        assert_eq!(named, ["registry.rs: pub fn set_on(on: bool) { ON.store(on, Ordering::Relaxed) }"],
                   "its setter, and no opener or reader");
    }

    #[test]
    fn a_lookup_names_the_range_and_the_offset() {
        let r = reg();
        assert_eq!(r.find(0x1000), Some(("w:a", 0)));
        assert_eq!(r.find(0x10ff), Some(("w:a", 0xff)));
        assert_eq!(r.find(0x2010), Some(("w:b", 0x10)));
        assert_eq!(r.find(0x17fff), Some(("region:scratch", 0x7fff)));
        assert_eq!(name(&r, 0x10040), "region:scratch+0x40");
        assert_eq!(name(&r, 0x1000), "w:a+0x0");
        assert_eq!(r.misses(), 0);
    }

    #[test]
    fn a_pointer_in_no_range_is_a_counted_question_mark() {
        let r = reg();
        // before every range, in a gap, one past a range's end, past the last
        for p in [0, 0xfff, 0x1100, 0x1fff, 0x2100, 0x18000, usize::MAX] {
            assert_eq!(r.find(p), None, "{p:#x}");
            assert_eq!(name(&r, p), "?");
        }
        assert_eq!(r.misses(), 7);
        assert_eq!(Registry::default().find(0x1000), None);
    }

    #[test]
    fn a_new_buffer_over_a_stale_one_replaces_its_names_and_is_a_miss() {
        let mut r = reg();
        // a buffer at the addresses of weights freed without leaving the registry: both old ranges go, each a miss,
        // and the new one names them
        r.add("region:own".into(), 0x1080, 0x1000);
        assert_eq!(r.misses(), 2);
        assert_eq!(r.find(0x1000), None);
        assert_eq!(r.find(0x1080), Some(("region:own", 0)));
        assert_eq!(r.find(0x2010), Some(("region:own", 0xf90)));
        assert_eq!(r.find(0x10000), Some(("region:scratch", 0)));
        // an empty range names nothing and replaces nothing
        r.add("empty".into(), 0x10000, 0);
        assert_eq!(r.find(0x10000), Some(("region:scratch", 0)));
        // nor does one beside a range, touching it
        r.add("w:c".into(), 0x18000, 0x10);
        assert_eq!(r.misses(), 2);
        assert_eq!(r.find(0x17fff), Some(("region:scratch", 0x7fff)));
    }

    #[test]
    fn a_freed_buffer_names_nothing() {
        let mut r = reg();
        r.remove(0x10000, 0x8000);
        assert_eq!(r.find(0x10000), None);
        // by any byte of it, as a buffer freed by its base alone
        r.remove(0x2040, 1);
        assert_eq!(r.find(0x2000), None);
        assert_eq!(r.find(0x1000), Some(("w:a", 0)));
        r.remove(0, usize::MAX);
        assert_eq!(r.find(0x1000), None);
    }
}
