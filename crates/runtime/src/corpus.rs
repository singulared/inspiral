//! The corpus: a record of what the planner builds, so that two versions of the code can be compared unit for unit,
//! across processes.
//!
//! Call [`open`] and enable [`registry::set_on`] before building plans. Each row in `index.tsv` describes a
//! tape, layout, memory requirement or refusal. It includes the sequence number, kind, FNV-64 digest of the
//! canonical text, facts and the label supplied by the caller (`label!`).
//! With `full` enabled each record's text goes to `full/<number>.<kind>.txt`. The registry replaces addresses
//! with names and offsets for comparison across processes. Labels and names can still contain sensitive text.
//!
//! The labels are the launch capture's too (capture.rs): its units carry them, so they are kept while either dump is
//! on.
//!
//! Off, each hook is one cached flag check and allocates nothing: no host block on a request path. A test instrument,
//! not for use in a service.

use std::cell::{Cell, RefCell};
use std::fmt::{Arguments, Write as _};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write as _};
use std::mem;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::registry;
use crate::exec::Tape;
use crate::layout::{Layout, Life};

/// Conventional environment variable for the corpus directory. Callers pass the directory to [`open`].
pub const TAPE_DUMP: &str = "INSPIRAL_TAPE_DUMP";
/// Conventional environment variable for callers that configure the `full` argument to [`open`].
pub const TAPE_DUMP_FULL: &str = "INSPIRAL_TAPE_DUMP_FULL";

/// The index's first line: the columns (the launch capture's index has them too).
pub const HEADER: &str = "seq\tunit\tfnv64\tfacts\tlabel\n";

struct Dump {
    dir: PathBuf,
    full: bool,
    index: Mutex<Index>,
}

struct Index {
    file: File,
    seq: u64,
}

static DUMP: OnceLock<Dump> = OnceLock::new();

thread_local! {
    /// The label of the records the next planner call on this thread writes (`label!`), taken by that call.
    static LABEL: RefCell<String> = const { RefCell::new(String::new()) };
    /// What the labels set on this thread are part of (`scope`), written before each.
    static SCOPE: Cell<&'static str> = const { Cell::new("") };
}

/// Open the corpus in `dir` before building any plans. Set `full` to save the text of each record too.
/// Creates the directory if needed and refuses one that already holds a dump. A tape names
/// each launch by its Lk, so no two share a name whatever the linker folds.
pub fn open(dir: PathBuf, full: bool) -> Result<(), String> {
    DUMP.set(Dump::create(dir, full)?).map_err(|_| format!("{TAPE_DUMP}: opened twice"))
}

/// Whether the corpus is being written.
pub fn on() -> bool { DUMP.get().is_some() }

/// Whether the call sites' labels are kept: a dump is on (the corpus's records and the launch capture's units carry
/// them), or a test asked for them (`keep_labels`), whose expected Errs name their unit.
pub fn labelled() -> bool { registry::on() || KEEP.load(Ordering::Relaxed) }

/// A test's labels: a test's stay off with its dumps unless it asks (`keep_labels`), and no other process asks.
static KEEP: AtomicBool = AtomicBool::new(false);

/// Keep the labels from now on, as a dump does.
#[cfg(test)]
pub fn keep_labels() { KEEP.store(true, Ordering::Relaxed) }

/// Set the label of the records the next planner call on this thread writes, after the current scope's name. Through
/// `label!`, which calls it only when the labels are kept.
pub fn set_label(args: Arguments) {
    LABEL.with_borrow_mut(|l| {
        l.clear();
        let scope = SCOPE.get();
        if !scope.is_empty() { l.push_str(scope); l.push(' '); }
        let _ = l.write_fmt(args);
    });
}

/// The label for the records of the planner call now starting (the one `label!` set last on this thread), which no
/// later call takes again: one a call site forgot to set reads `-`, not another unit's. Empty, with nothing touched,
/// when no label is kept.
pub fn take_label() -> String {
    if !labelled() { return String::new(); }
    LABEL.with_borrow_mut(mem::take)
}

/// `label!("verify lane={lane} rows={n}")`: the label of the next planner call's records, formatted only when the
/// labels are kept. Exported at the crate's root, for the callers in other crates, and named here too.
#[macro_export]
macro_rules! label {
    ($($arg:tt)*) => {
        if $crate::corpus::labelled() { $crate::corpus::set_label(format_args!($($arg)*)); }
    };
}
pub use crate::label;

/// While it lives, the labels set on this thread begin with `name` (`rehearsal`: the startup rehearsal's chunks).
pub struct Scope(Option<&'static str>);

pub fn scope(name: &'static str) -> Scope {
    if !labelled() { return Scope(None); }
    Scope(Some(SCOPE.replace(name)))
}

impl Drop for Scope {
    fn drop(&mut self) {
        if let Some(prev) = self.0 { SCOPE.set(prev); }
    }
}

/// A tape's record (`Tape::canon`): a chunk's, or a plan's at its first run since it was made or moved. Its facts
/// count the launches and the values no registry range covers (`unk`, 0 in a sound corpus).
pub fn tape(label: &str, t: &Tape) { tape_unit("tape", label, t) }

/// A plan's record as it was made, run or not: its tape where it lives then. A move keeps every offset (its record
/// names where the plan went), so a plan's tape anywhere is this one's in another region.
pub fn plan(label: &str, t: &Tape) { tape_unit("plan", label, t) }

fn tape_unit(unit: &str, label: &str, t: &Tape) {
    let Some(d) = DUMP.get() else { return };
    let reg = registry::global();
    let before = reg.misses();
    let text = t.canon(&reg);
    let unknown = reg.misses() - before;
    drop(reg);
    if unknown > 0 { eprintln!("{TAPE_DUMP}: {unknown} values in no registry range or launch table ({label})"); }
    d.record(unit, &format!("ops={} unk={unknown}", t.ops.len()), label, &text);
}

/// A move's record: `plans` -- each its label and bytes, in order -- into the buffer at `to`, `bytes` long (an arena,
/// the scratch). Its label is the first plan's.
pub fn moved(to: usize, bytes: usize, plans: &[(&str, usize)]) {
    let Some(d) = DUMP.get() else { return };
    let mut text = String::from("move to=");
    let unknown = {
        let reg = registry::global();
        let before = reg.misses();
        reg.write(to, &mut text);
        reg.misses() - before
    };
    let _ = writeln!(text, " bytes={bytes} plans={}", plans.len());
    for (label, b) in plans {
        let _ = writeln!(text, "{b} {}", if label.is_empty() { "-" } else { label });
    }
    let first = plans.first().map_or("", |p| p.0);
    d.record("move", &format!("plans={} bytes={bytes} unk={unknown}", plans.len()), first, &text);
}

/// A layout's record: each tensor's life (bytes, first and last launch) and offset, in the planner's order, and the
/// bytes the plan needs.
pub fn layout(label: &str, lives: &[Life], lay: &Layout) {
    let Some(d) = DUMP.get() else { return };
    d.record("layout", &format!("lives={} need={}", lives.len(), lay.need), label, &layout_text(lives, lay));
}

/// A `measure`'s record: the bytes the graph would need.
pub fn measure(label: &str, need: usize) {
    let Some(d) = DUMP.get() else { return };
    d.record("measure", &format!("need={need}"), label, &format!("measure need={need}\n"));
}

/// A refusal's record: a graph needing more than the room it was given (`plan_within`, a chunk past the scratch).
pub fn refusal(label: &str, need: usize, room: usize) {
    let Some(d) = DUMP.get() else { return };
    d.record("refuse", &format!("need={need} room={room}"), label, &format!("refuse need={need} room={room}\n"));
}

impl Dump {
    /// A dump in `dir` (made if it is not there): `index.tsv` with its header, and `full/` if the texts are kept. A
    /// directory holding either already is refused.
    fn create(dir: PathBuf, full: bool) -> Result<Dump, String> {
        let at = |p: &PathBuf, e: io::Error| format!("{TAPE_DUMP}: {}: {e}", p.display());
        let (path, texts) = (dir.join("index.tsv"), dir.join("full"));
        if path.exists() || texts.exists() {
            return Err(format!("{TAPE_DUMP}: {} holds a dump already (a fresh directory for each run)", dir.display()));
        }
        fs::create_dir_all(&dir).map_err(|e| at(&dir, e))?;
        let mut file = OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e| at(&path, e))?;
        file.write_all(HEADER.as_bytes()).map_err(|e| at(&path, e))?;
        if full { fs::create_dir(&texts).map_err(|e| at(&texts, e))?; }
        Ok(Dump { dir, full, index: Mutex::new(Index { file, seq: 0 }) })
    }

    /// The next record: its line in the index, then its text if the full texts are kept. A write that fails is said on
    /// stderr; the run goes on (a comparison of two dumps then names the missing unit).
    fn record(&self, unit: &str, facts: &str, label: &str, text: &str) {
        let mut ix = self.index.lock().unwrap_or_else(|e| e.into_inner());
        ix.seq += 1;
        let seq = ix.seq;
        let line = index_line(seq, unit, facts, label, text);
        if let Err(e) = ix.file.write_all(line.as_bytes()) { eprintln!("{TAPE_DUMP}: index.tsv: {e}"); }
        if self.full {
            let path = self.dir.join("full").join(format!("{seq:06}.{unit}.txt"));
            if let Err(e) = fs::write(&path, text) { eprintln!("{TAPE_DUMP}: {}: {e}", path.display()); }
        }
    }
}

/// A record's line in the index: its number (from 1, in the order the run made them), its unit, the FNV-64 of its
/// canonical text, its facts and its label (`-` where its call site set none).
fn index_line(seq: u64, unit: &str, facts: &str, label: &str, text: &str) -> String {
    index_row(seq, unit, fnv64(text.as_bytes()), facts, label)
}

/// An index's line from its digest: the corpus's records, and the launch capture's units (capture.rs).
pub fn index_row(seq: u64, unit: &str, fnv: u64, facts: &str, label: &str) -> String {
    let label = if label.is_empty() { "-" } else { label };
    format!("{seq}\t{unit}\t{fnv:016x}\t{facts}\t{label}\n")
}

/// A layout's canonical text: a line per tensor -- bytes, first launch, last launch, offset -- then the need.
pub fn layout_text(lives: &[Life], lay: &Layout) -> String {
    let mut s = format!("layout lives={} need={}\n", lives.len(), lay.need);
    for (l, off) in lives.iter().zip(&lay.offsets) {
        let _ = writeln!(s, "{} {} {} {off}", l.size, l.from, l.to);
    }
    s
}

/// FNV-1a's offset basis: the digest of nothing.
pub const FNV_START: u64 = 0xcbf29ce484222325;

/// FNV-1a, 64 bits: a record's digest.
pub fn fnv64(b: &[u8]) -> u64 { fnv64_more(FNV_START, b) }

/// The digest `h` with `b` after what it covers: a unit's digest, line by line as its lines are written.
pub fn fnv64_more(h: u64, b: &[u8]) -> u64 {
    b.iter().fold(h, |h, &x| (h ^ x as u64).wrapping_mul(0x100000001b3))
}

#[cfg(test)]
pub(crate) mod tests {
    use std::env;
    use std::fs;
    use std::path::PathBuf;
    use std::process;

    use super::{fnv64, fnv64_more, index_line, layout_text, scope, set_label, take_label, Dump, FNV_START, HEADER,
                LABEL, SCOPE};
    use crate::layout::{Layout, Life};
    use crate::registry;

    /// The directory of the corpus a child of the test process `pid` writes. Here and not in plan.rs's tests, whose
    /// children write it, so that their file names no environment
    pub(crate) fn corpus_dir(tag: &str, pid: u32) -> PathBuf {
        env::temp_dir().join(format!("inspiral-{tag}-test-{pid}"))
    }

    #[test]
    fn a_dump_is_an_index_and_the_full_texts_in_a_fresh_directory() {
        let dir = env::temp_dir().join(format!("inspiral-corpus-test-{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        let d = Dump::create(dir.clone(), true).unwrap();
        d.record("measure", "need=4096", "chunk pos0=0 nt=8 phase=dry", "measure need=4096\n");
        d.record("refuse", "need=9 room=8", "", "refuse need=9 room=8\n");
        let index = fs::read_to_string(dir.join("index.tsv")).unwrap();
        assert_eq!(index, format!("{HEADER}{}{}", index_line(1, "measure", "need=4096", "chunk pos0=0 nt=8 phase=dry",
                                                             "measure need=4096\n"),
                                  index_line(2, "refuse", "need=9 room=8", "-", "refuse need=9 room=8\n")));
        assert_eq!(fs::read_to_string(dir.join("full/000002.refuse.txt")).unwrap(), "refuse need=9 room=8\n");
        // a second run into the same directory would interleave: refused
        drop(d);
        assert!(Dump::create(dir.clone(), false).err().unwrap().contains("holds a dump already"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fnv64_is_fnv_1a() {
        // the reference vectors of the FNV page
        assert_eq!(fnv64(b""), 0xcbf29ce484222325);
        assert_eq!(fnv64(b"a"), 0xaf63dc4c8601ec8c);
        assert_eq!(fnv64(b"foobar"), 0x85944171f73967e8);
        // and a digest taken in pieces is the digest of the whole
        assert_eq!(fnv64_more(fnv64_more(FNV_START, b"foo"), b"bar"), fnv64(b"foobar"));
    }

    #[test]
    fn an_index_line_is_number_unit_digest_facts_label() {
        let text = "measure need=4096\n";
        assert_eq!(index_line(7, "measure", "need=4096", "chunk base=0 pos0=0 nt=8 lane=0 phase=dry", text),
                   format!("7\tmeasure\t{:016x}\tneed=4096\tchunk base=0 pos0=0 nt=8 lane=0 phase=dry\n",
                           fnv64(text.as_bytes())));
        assert!(index_line(1, "tape", "ops=0 unk=0", "", "tape ops=0\n").ends_with("\t-\n"));
    }

    #[test]
    fn a_label_follows_its_scope() {
        SCOPE.set("rehearsal");
        set_label(format_args!("chunk pos0={} nt={}", 0, 8));
        SCOPE.set("");
        assert_eq!(LABEL.with_borrow(|l| l.clone()), "rehearsal chunk pos0=0 nt=8");
    }

    #[test]
    fn a_layout_is_its_lives_and_offsets_in_order() {
        let lives = [Life { size: 256, from: 0, to: 3 }, Life { size: 128, from: 2, to: 5 }];
        let lay = Layout { offsets: vec![0, 256], need: 384 };
        assert_eq!(layout_text(&lives, &lay), "layout lives=2 need=384\n256 0 3 0\n128 2 5 256\n");
    }

    #[test]
    fn the_dumps_off_take_no_label_and_keep_no_scope() {
        // no dump in this test process: plan.rs's two corpus children alone turn the registry on, each in a process of
        // its own, and the shell's environment reaches no instrument; nothing is taken, and a scope leaves the labels
        // as they are
        assert!(!registry::on(), "the registry off in a test process");
        set_label(format_args!("verify rows={}", 3));
        assert_eq!(take_label(), "");
        drop(scope("rehearsal"));
        assert_eq!(LABEL.with_borrow(|l| l.clone()), "verify rows=3");
        label!("never formatted {}", unreachable_when_off());
    }

    fn unreachable_when_off() -> u32 { panic!("label! formats only when a dump is on") }
}
