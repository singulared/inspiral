//! Checkpoints that the tests write: reads compared with the bytes written, and each refusal of
//! `Checkpoint::open` and `Checkpoint::read`.

use std::env;
use std::fs::{self, OpenOptions};
use std::io::ErrorKind;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::slice;
use std::sync::OnceLock;
use std::thread;

use inspiral_loader::{Backend, Checkpoint, Dtype, LoaderError, Pending, Span, SpanBytes, Tensor, f32s, i64s};
use serde_json::{Map, Value, json};

/// A tensor to write.
struct Entry {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    data: Vec<u8>,
}

fn entry(name: &str, dtype: &'static str, shape: &[usize], data: Vec<u8>) -> Entry {
    Entry {
        name: name.to_owned(),
        dtype,
        shape: shape.to_vec(),
        data,
    }
}

/// Bytes that do not repeat, from a seed: xorshift.
fn noise(seed: u64, len: usize) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect()
}

/// A directory for one test, in the target directory.
fn directory(test: &str) -> PathBuf {
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR")).join("loader").join(test);
    fs::create_dir_all(&directory).unwrap();
    directory
}

/// A safetensors file: the 8 bytes of the header's length, the header and the data.
fn with_header(header: &[u8], data: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(data);
    bytes
}

/// The bytes of a safetensors file with `entries`, whose data follow one another in this order.
fn file_bytes(entries: &[Entry]) -> Vec<u8> {
    let mut header = Map::new();
    header.insert("__metadata__".to_owned(), json!({ "format": "pt" }));
    let mut data = Vec::new();
    for entry in entries {
        let offsets = [data.len(), data.len() + entry.data.len()];
        header.insert(
            entry.name.clone(),
            json!({ "dtype": entry.dtype, "shape": entry.shape, "data_offsets": offsets }),
        );
        data.extend_from_slice(&entry.data);
    }
    with_header(&serde_json::to_vec(&Value::Object(header)).unwrap(), &data)
}

/// Writes `bytes` to `name` in `directory`, and returns the path.
fn write(directory: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = directory.join(name);
    fs::write(&path, bytes).unwrap();
    path
}

/// Writes an index of `weight_map` (tensor name to shard name).
fn write_index(directory: &Path, weight_map: &[(&str, &str)]) -> PathBuf {
    let map: Map<String, Value> = weight_map
        .iter()
        .map(|&(name, shard)| (name.to_owned(), Value::from(shard)))
        .collect();
    let index = json!({ "metadata": { "total_size": 0 }, "weight_map": map });
    write(
        directory,
        "model.safetensors.index.json",
        &serde_json::to_vec(&index).unwrap(),
    )
}

/// The bytes of `count` rows from row `first` of `entry`.
fn rows_of(entry: &Entry, first: usize, count: usize) -> &[u8] {
    let rows = entry.shape.first().copied().unwrap_or(1);
    let row = entry.data.len() / rows;
    &entry.data[first * row..(first + count) * row]
}

/// Checks that `bytes` are `expected`, span by span.
fn check_bytes(bytes: &SpanBytes, expected: &[&[u8]]) {
    assert_eq!(bytes.len(), expected.len());
    for (index, (bytes, expected)) in bytes.iter().zip(expected).enumerate() {
        assert_eq!(bytes, *expected, "span {index}");
    }
    assert_eq!(bytes.as_slice(), expected.concat());
}

/// The backends that the tests read with: io_uring where it can be used, and `pread`. Each test that reads runs
/// with each of them. If the variable `INSPIRAL_LOADER_REQUIRE_IO_URING` is set, the tests fail where io_uring
/// cannot be used, so that CI cannot pass without it.
fn backends() -> &'static [Backend] {
    static BACKENDS: OnceLock<Vec<Backend>> = OnceLock::new();
    BACKENDS.get_or_init(|| {
        let path = write(
            &directory("probe"),
            "model.safetensors",
            &file_bytes(&[entry("a", "F32", &[1], noise(99, 4))]),
        );
        match Checkpoint::open_with(&path, Backend::IoUring) {
            Ok(_) => vec![Backend::IoUring, Backend::Pread],
            Err(error) if env::var_os("INSPIRAL_LOADER_REQUIRE_IO_URING").is_none() => {
                eprintln!("io_uring cannot be used here ({error}): the tests read with pread only");
                vec![Backend::Pread]
            }
            Err(error) => panic!("io_uring is required, and it cannot be used: {error}"),
        }
    })
}

/// Opens `path` with `backend`, and checks that the checkpoint reads with it.
fn open_with(path: impl AsRef<Path>, backend: Backend) -> Checkpoint {
    let checkpoint = Checkpoint::open_with(path, backend).unwrap();
    assert_eq!(checkpoint.backend(), backend);
    checkpoint
}

/// The error that refuses `path`, the same with each backend.
fn open_refused(path: &Path) -> LoaderError {
    let mut errors = backends()
        .iter()
        .map(|&backend| match Checkpoint::open_with(path, backend) {
            Ok(_) => panic!("`{}` was not refused with {backend:?}", path.display()),
            Err(error) => error,
        });
    let first = errors.next().unwrap();
    for error in errors {
        assert_eq!(error.to_string(), first.to_string());
    }
    first
}

#[test]
fn reads_whole_tensors_rows_and_experts_of_one_file() {
    for &backend in backends() {
        one_file(backend);
    }
}

fn one_file(backend: Backend) {
    let entries = [
        entry("a", "F32", &[3, 4], noise(1, 48)),
        entry("experts", "BF16", &[4, 3, 5], noise(2, 120)),
        entry("ids", "I64", &[3], noise(3, 24)),
        entry("scalar", "F32", &[], noise(4, 4)),
        entry("empty", "F32", &[0, 4], Vec::new()),
    ];
    let path = write(&directory("one_file"), "model.safetensors", &file_bytes(&entries));
    let checkpoint = open_with(&path, backend);
    assert_eq!(checkpoint.tensors().count(), entries.len());

    let a = checkpoint.tensor("a").unwrap();
    assert_eq!(
        (a.dtype(), a.shape(), a.byte_len(), a.rows()),
        (Dtype::F32, &[3, 4][..], 48, 3)
    );
    let experts = checkpoint.tensor("experts").unwrap();
    assert_eq!(
        (experts.dtype(), experts.shape(), experts.rows()),
        (Dtype::BF16, &[4, 3, 5][..], 4)
    );
    let scalar = checkpoint.tensor("scalar").unwrap();
    assert_eq!((scalar.shape(), scalar.rows()), (&[][..], 1));
    let empty = checkpoint.tensor("empty").unwrap();
    assert_eq!((empty.rows(), empty.byte_len()), (0, 0));
    assert_eq!(checkpoint.path(a), Some(path.as_path()));
    assert!(checkpoint.tensor("b").is_none());

    let spans = [
        Span::whole(a),
        Span::row(a, 2),
        Span::row(experts, 1),
        Span::rows(experts, 2, 2),
        Span::whole(checkpoint.tensor("ids").unwrap()),
        Span::whole(scalar),
        Span::whole(empty),
        Span::rows(a, 3, 0),
        Span::rows(scalar, 1, 0),
    ];
    let bytes = checkpoint.read(&spans).unwrap().wait().unwrap();
    check_bytes(
        &bytes,
        &[
            &entries[0].data,
            rows_of(&entries[0], 2, 1),
            rows_of(&entries[1], 1, 1),
            rows_of(&entries[1], 2, 2),
            &entries[2].data,
            &entries[3].data,
            &[],
            &[],
            &[],
        ],
    );
    assert_eq!(&bytes[3], rows_of(&entries[1], 2, 2));
    assert_eq!(bytes.get(9), None);

    assert_eq!(f32s(a.dtype(), &bytes[0]).unwrap().len(), 12);
    assert_eq!(f32s(experts.dtype(), &bytes[3]).unwrap().len(), 30);
    assert_eq!(i64s(Dtype::I64, &bytes[4]).unwrap().len(), 3);

    let none = checkpoint.read(&[]).unwrap().wait().unwrap();
    assert!(none.is_empty() && none.as_slice().is_empty());
    let one = checkpoint.read(&[Span::row(a, 1)]).unwrap().wait().unwrap();
    assert_eq!(one.into_vec(), rows_of(&entries[0], 1, 1));
}

#[test]
fn random_spans_across_shards_in_one_request() {
    for &backend in backends() {
        shards(backend);
    }
}

fn shards(backend: Backend) {
    let directory = directory("shards");
    let shards = [
        vec![
            entry("embed", "BF16", &[50, 16], noise(10, 1600)),
            entry("norm", "F32", &[16], noise(11, 64)),
        ],
        vec![entry("table.part_0", "BF16", &[97, 8], noise(12, 1552))],
        vec![
            entry("table.part_1", "BF16", &[61, 8], noise(13, 976)),
            entry("experts", "F32", &[6, 4, 3], noise(14, 288)),
            entry("hash", "I64", &[5], noise(15, 40)),
        ],
    ];
    let mut weight_map = Vec::new();
    for (shard, entries) in shards.iter().enumerate() {
        let name = format!("model-{:05}-of-00003.safetensors", shard + 1);
        write(&directory, &name, &file_bytes(entries));
        for entry in entries {
            weight_map.push((entry.name.clone(), name.clone()));
        }
    }
    let pairs: Vec<(&str, &str)> = weight_map
        .iter()
        .map(|(name, shard)| (name.as_str(), shard.as_str()))
        .collect();
    let checkpoint = open_with(write_index(&directory, &pairs), backend);
    assert_eq!(checkpoint.tensors().count(), 6);
    assert!(
        checkpoint
            .path(checkpoint.tensor("experts").unwrap())
            .unwrap()
            .ends_with("model-00003-of-00003.safetensors")
    );

    let entries: Vec<&Entry> = shards.iter().flatten().collect();
    let mut state = noise(16, 8 * 3000).into_iter();
    let mut next = |below: usize| {
        let bytes: Vec<u8> = state.by_ref().take(8).collect();
        u64::from_le_bytes(bytes.try_into().unwrap()) as usize % below
    };
    let mut spans = Vec::new();
    let mut expected = Vec::new();
    for _ in 0..1000 {
        let entry = entries[next(entries.len())];
        let tensor = checkpoint.tensor(&entry.name).unwrap();
        let first = next(tensor.rows());
        let count = 1 + next(tensor.rows() - first);
        spans.push(Span::rows(tensor, first, count));
        expected.push(rows_of(entry, first, count));
    }
    // Two requests at once, waited for in the other order.
    let all = checkpoint.read(&spans).unwrap();
    let last = checkpoint
        .read(&[Span::row(checkpoint.tensor("table.part_1").unwrap(), 60)])
        .unwrap();
    check_bytes(&last.wait().unwrap(), &[rows_of(entries[3], 60, 1)]);
    check_bytes(&all.wait().unwrap(), &expected);

    // A request that nobody waits for does not stop the checkpoint from being dropped, and a request can outlive its
    // checkpoint.
    drop(checkpoint.read(&spans).unwrap());
    let outlives = checkpoint.read(&spans).unwrap();
    drop(checkpoint);
    check_bytes(&outlives.wait().unwrap(), &expected);
}

#[test]
fn reads_large_tensors_in_pieces() {
    for &backend in backends() {
        large(backend);
    }
}

fn large(backend: Backend) {
    // 5 rows of a little more than 4 MiB: a whole read is several pieces, and a row starts inside a piece.
    let columns = (1 << 20) + 7;
    let entries = [
        entry("small", "F32", &[2, 2], noise(50, 16)),
        entry("large", "F32", &[5, columns], noise(51, 20 * columns)),
        entry("tail", "BF16", &[3], noise(52, 6)),
    ];
    let path = write(&directory("large"), "model.safetensors", &file_bytes(&entries));
    let checkpoint = open_with(&path, backend);
    let large = checkpoint.tensor("large").unwrap();
    let spans = [
        Span::whole(checkpoint.tensor("small").unwrap()),
        Span::whole(large),
        Span::rows(large, 1, 3),
        Span::whole(checkpoint.tensor("tail").unwrap()),
        Span::row(large, 4),
    ];
    let bytes = checkpoint.read(&spans).unwrap().wait().unwrap();
    check_bytes(
        &bytes,
        &[
            &entries[0].data,
            &entries[1].data,
            rows_of(&entries[1], 1, 3),
            &entries[2].data,
            rows_of(&entries[1], 4, 1),
        ],
    );
}

#[test]
fn reports_a_file_cut_short_after_opening() {
    for &backend in backends() {
        cut_after(backend);
    }
}

fn cut_after(backend: Backend) {
    let entries = [entry("a", "F32", &[4, 4], noise(60, 64))];
    let path = write(
        &directory(&format!("cut_after_{backend:?}")),
        "model.safetensors",
        &file_bytes(&entries),
    );
    let checkpoint = open_with(&path, backend);
    let a = checkpoint.tensor("a").unwrap();
    let length = fs::metadata(&path).unwrap().len();
    OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(length - 10)
        .unwrap();
    let error = checkpoint
        .read(&[Span::row(a, 0), Span::row(a, 3)])
        .unwrap()
        .wait()
        .unwrap_err();
    assert!(
        matches!(&error, LoaderError::Io { path: failed, source } if failed == &path && source.kind() == ErrorKind::UnexpectedEof),
        "{error}"
    );
    // The rows before the cut still read.
    let bytes = checkpoint.read(&[Span::row(a, 1)]).unwrap().wait().unwrap();
    check_bytes(&bytes, &[rows_of(&entries[0], 1, 1)]);

    // A read of several pieces, one of which ends at the cut while the others are in flight: 5 rows of 4 MiB are
    // pieces of 8, 8 and 4 MiB, and the cut is 12 MiB into the data.
    let columns = 1 << 20;
    let entries = [entry("large", "F32", &[5, columns], noise(61, 20 * columns))];
    let path = write(
        &directory(&format!("cut_large_{backend:?}")),
        "model.safetensors",
        &file_bytes(&entries),
    );
    let checkpoint = open_with(&path, backend);
    let large = checkpoint.tensor("large").unwrap();
    let length = fs::metadata(&path).unwrap().len();
    OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(length - (8 << 20))
        .unwrap();
    let error = checkpoint.read(&[Span::whole(large)]).unwrap().wait().unwrap_err();
    assert!(
        matches!(&error, LoaderError::Io { path: failed, source } if failed == &path && source.kind() == ErrorKind::UnexpectedEof),
        "{error}"
    );
    let bytes = checkpoint.read(&[Span::rows(large, 0, 3)]).unwrap().wait().unwrap();
    check_bytes(&bytes, &[rows_of(&entries[0], 0, 3)]);
}

#[test]
fn requests_from_several_threads_at_once() {
    for &backend in backends() {
        threads(backend);
    }
}

fn threads(backend: Backend) {
    // A whole `large` is two pieces.
    let columns = 80_000;
    let entries = [
        entry("large", "F32", &[32, columns], noise(80, 32 * columns * 4)),
        entry("small", "BF16", &[300, 8], noise(81, 4800)),
    ];
    let path = write(
        &directory("threads"),
        &format!("{backend:?}.safetensors"),
        &file_bytes(&entries),
    );
    let checkpoint = open_with(&path, backend);
    let large = checkpoint.tensor("large").unwrap();
    let small = checkpoint.tensor("small").unwrap();
    thread::scope(|scope| {
        for worker in 0..4 {
            let (checkpoint, entries) = (&checkpoint, &entries);
            scope.spawn(move || {
                // Each thread has several requests in flight, and waits for them in the other order.
                let mut requests = Vec::new();
                for round in 0..6 {
                    let first = (worker * 7 + round * 5) % 32;
                    let row = (worker * 31 + round * 17) % 300;
                    let spans = [Span::rows(large, first, 32 - first), Span::row(small, row)];
                    requests.push((checkpoint.read(&spans).unwrap(), first, row));
                }
                for (request, first, row) in requests.into_iter().rev() {
                    check_bytes(
                        &request.wait().unwrap(),
                        &[rows_of(&entries[0], first, 32 - first), rows_of(&entries[1], row, 1)],
                    );
                }
            });
        }
    });
}

#[test]
fn opens_the_layout_of_the_hugging_face_cache() {
    // The cache keeps each file once in `blobs`, and a snapshot is a directory of links to them.
    let directory = directory("cache");
    let blobs = directory.join("blobs");
    let snapshot = directory.join("snapshots").join("0123abcd");
    fs::create_dir_all(&blobs).unwrap();
    fs::create_dir_all(&snapshot).unwrap();
    let entries = [entry("a", "F32", &[2, 2], noise(70, 16))];
    write(&blobs, "1111", &file_bytes(&entries));
    write(&blobs, "2222", &file_bytes(&[entry("b", "BF16", &[2], noise(71, 4))]));
    let index =
        json!({ "weight_map": { "a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors" } });
    write(&blobs, "3333", &serde_json::to_vec(&index).unwrap());
    for (link, blob) in [
        ("model-00001-of-00002.safetensors", "1111"),
        ("model-00002-of-00002.safetensors", "2222"),
        ("model.safetensors.index.json", "3333"),
    ] {
        let link = snapshot.join(link);
        if fs::symlink_metadata(&link).is_err() {
            symlink(Path::new("../../blobs").join(blob), &link).unwrap();
        }
    }
    let checkpoint = Checkpoint::open(snapshot.join("model.safetensors.index.json")).unwrap();
    let a = checkpoint.tensor("a").unwrap();
    assert_eq!(
        checkpoint.path(a),
        Some(snapshot.join("model-00001-of-00002.safetensors").as_path())
    );
    check_bytes(
        &checkpoint.read(&[Span::whole(a)]).unwrap().wait().unwrap(),
        &[&entries[0].data],
    );
}

#[test]
fn refuses_spans_outside_their_tensor_or_from_another_checkpoint() {
    let entries = [
        entry("a", "F32", &[3, 4], noise(20, 48)),
        entry("packed", "F4", &[4, 1], noise(21, 2)),
        entry("scalar", "F32", &[], noise(22, 4)),
    ];
    let path = write(&directory("spans"), "model.safetensors", &file_bytes(&entries));
    let checkpoint = Checkpoint::open(&path).unwrap();
    let other = Checkpoint::open(&path).unwrap();
    let a = checkpoint.tensor("a").unwrap();
    let packed = checkpoint.tensor("packed").unwrap();
    let scalar = checkpoint.tensor("scalar").unwrap();

    let refused = |spans: &[Span]| match checkpoint.read(spans) {
        Ok(_) => panic!("{spans:?} were not refused"),
        Err(error) => error,
    };
    assert!(matches!(
        refused(&[Span::whole(a), Span::rows(a, 2, 2)]),
        LoaderError::Span {
            index: 1,
            first: 2,
            count: 2,
            rows: 3
        }
    ));
    assert!(matches!(
        refused(&[Span::row(a, 3)]),
        LoaderError::Span {
            index: 0,
            first: 3,
            count: 1,
            rows: 3
        }
    ));
    assert!(matches!(
        refused(&[Span::rows(a, 1, usize::MAX)]),
        LoaderError::Span {
            first: 1,
            count: usize::MAX,
            rows: 3,
            ..
        }
    ));
    assert!(matches!(
        refused(&[Span::row(scalar, 1)]),
        LoaderError::Span {
            first: 1,
            count: 1,
            rows: 1,
            ..
        }
    ));
    // Four values of 4 bits are 2 bytes: a row of `packed` is not a whole byte, but the whole tensor is.
    assert!(matches!(
        refused(&[Span::whole(a), Span::whole(a), Span::row(packed, 1)]),
        LoaderError::SubByte {
            index: 2,
            dtype: Dtype::F4
        }
    ));
    check_bytes(
        &checkpoint.read(&[Span::whole(packed)]).unwrap().wait().unwrap(),
        &[&entries[1].data],
    );
    assert!(matches!(
        refused(&[Span::whole(a), Span::whole(other.tensor("a").unwrap())]),
        LoaderError::Foreign { index: 1 }
    ));
    assert_eq!(checkpoint.path(other.tensor("a").unwrap()), None);
}

#[test]
fn refuses_files_that_are_not_safetensors() {
    let directory = directory("files");
    let good = file_bytes(&[entry("a", "F32", &[2, 2], noise(30, 16))]);

    // A header that ends at the end of its file is a checkpoint with no data.
    for header in [
        &b"{}"[..],
        br#"{"__metadata__":{"format":"pt"}}"#,
        br#"{"e":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#,
    ] {
        let path = write(&directory, "no_data.safetensors", &with_header(header, &[]));
        let checkpoint = Checkpoint::open(&path).unwrap();
        assert_eq!(checkpoint.tensors().count(), usize::from(header.starts_with(b"{\"e\"")));
    }

    let path = write(&directory, "short.safetensors", &[1, 0, 0, 0, 0]);
    assert!(matches!(open_refused(&path), LoaderError::Short { length: 5, .. }));

    let mut past_the_end = good.clone();
    past_the_end[..8].copy_from_slice(&(good.len() as u64 - 7).to_le_bytes());
    let path = write(&directory, "past.safetensors", &past_the_end);
    let length = good.len() as u64;
    assert!(matches!(
        open_refused(&path),
        LoaderError::HeaderLength { header, file, .. } if header == length - 7 && file == length
    ));

    // A header of more than 100 MB is refused before anything reads it, also inside a file long enough to hold it.
    // The file is sparse: it takes almost no space on the disk.
    let path = write(&directory, "sparse.safetensors", &100_000_001u64.to_le_bytes());
    OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(108_000_000)
        .unwrap();
    assert!(matches!(
        open_refused(&path),
        LoaderError::HeaderLength {
            header: 100_000_001,
            file: 108_000_000,
            ..
        }
    ));

    let path = write(&directory, "json.safetensors", &with_header(b"{\"a\": ", &[0; 16]));
    assert!(matches!(open_refused(&path), LoaderError::Header { .. }));

    let gap = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[12,20]}}"#;
    let path = write(&directory, "gap.safetensors", &with_header(gap, &[0; 20]));
    assert!(matches!(open_refused(&path), LoaderError::Header { .. }));

    let size = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,12]}}"#;
    let path = write(&directory, "size.safetensors", &with_header(size, &[0; 12]));
    assert!(matches!(open_refused(&path), LoaderError::Header { .. }));

    let dtype = br#"{"a":{"dtype":"F12","shape":[2],"data_offsets":[0,4]}}"#;
    let path = write(&directory, "dtype.safetensors", &with_header(dtype, &[0; 4]));
    assert!(matches!(open_refused(&path), LoaderError::Header { .. }));

    let path = write(&directory, "cut.safetensors", &good[..good.len() - 1]);
    assert!(matches!(
        open_refused(&path),
        LoaderError::DataLength {
            header: 16,
            file: 15,
            ..
        }
    ));
    let mut longer = good.clone();
    longer.push(0);
    let path = write(&directory, "longer.safetensors", &longer);
    assert!(matches!(
        open_refused(&path),
        LoaderError::DataLength {
            header: 16,
            file: 17,
            ..
        }
    ));

    let missing = directory.join("missing.safetensors");
    assert!(matches!(open_refused(&missing), LoaderError::Io { path, .. } if path == missing));
}

#[test]
fn refuses_indexes_that_do_not_match_their_shards() {
    let directory = directory("indexes");
    write(
        &directory,
        "one.safetensors",
        &file_bytes(&[entry("a", "F32", &[2], noise(40, 8))]),
    );
    write(
        &directory,
        "two.safetensors",
        &file_bytes(&[
            entry("b", "F32", &[2], noise(41, 8)),
            entry("c", "F32", &[1], noise(42, 4)),
        ]),
    );
    write(
        &directory,
        "again.safetensors",
        &file_bytes(&[entry("a", "F32", &[2], noise(43, 8))]),
    );

    let index = write_index(
        &directory,
        &[
            ("a", "one.safetensors"),
            ("b", "two.safetensors"),
            ("c", "two.safetensors"),
        ],
    );
    assert_eq!(Checkpoint::open(&index).unwrap().tensors().count(), 3);

    let index = write_index(
        &directory,
        &[
            ("a", "two.safetensors"),
            ("b", "two.safetensors"),
            ("c", "two.safetensors"),
        ],
    );
    assert!(matches!(
        open_refused(&index),
        LoaderError::Missing { name, path } if name == "a" && path.ends_with("two.safetensors")
    ));

    // Each tensor is in a shard, but not in the one that the index names.
    let index = write_index(
        &directory,
        &[
            ("a", "two.safetensors"),
            ("b", "one.safetensors"),
            ("c", "two.safetensors"),
        ],
    );
    assert!(matches!(
        open_refused(&index),
        LoaderError::Missing { name, path } if name == "a" && path.ends_with("two.safetensors")
    ));

    let index = write_index(&directory, &[("a", "one.safetensors"), ("b", "two.safetensors")]);
    assert!(matches!(
        open_refused(&index),
        LoaderError::Unindexed { name, path } if name == "c" && path.ends_with("two.safetensors")
    ));

    let index = write_index(&directory, &[("a", "one.safetensors"), ("b", "again.safetensors")]);
    assert!(matches!(
        open_refused(&index),
        LoaderError::Duplicate { name, first, second }
            if name == "a" && first.ends_with("again.safetensors") && second.ends_with("one.safetensors")
    ));

    let index = write_index(&directory, &[("a", "absent.safetensors")]);
    assert!(matches!(
        open_refused(&index),
        LoaderError::Io { path, .. } if path.ends_with("absent.safetensors")
    ));

    for shard in ["../one.safetensors", "sub/one.safetensors", "/one.safetensors", "", "."] {
        let index = write_index(&directory, &[("a", shard)]);
        assert!(matches!(open_refused(&index), LoaderError::Index { .. }), "{shard:?}");
    }

    let index = write_index(&directory, &[]);
    assert!(matches!(open_refused(&index), LoaderError::Index { reason, .. } if reason.contains("no tensors")));

    let index = write(&directory, "broken.index.json", b"{\"weight_map\": [1, 2]}");
    assert!(matches!(open_refused(&index), LoaderError::Index { .. }));
}

#[test]
fn chooses_io_uring_where_it_can() {
    let path = write(
        &directory("auto"),
        "model.safetensors",
        &file_bytes(&[entry("a", "F32", &[1], noise(90, 4))]),
    );
    let ring = Checkpoint::open_with(&path, Backend::IoUring).is_ok();
    if env::var_os("INSPIRAL_LOADER_BACKEND").is_none() {
        let expected = if ring { Backend::IoUring } else { Backend::Pread };
        assert_eq!(Checkpoint::open(&path).unwrap().backend(), expected);
    }
    open_with(&path, Backend::Pread);
}

#[test]
fn checkpoints_and_requests_move_between_threads() {
    fn send_sync<T: Send + Sync>() {}
    fn send<T: Send>() {}
    send_sync::<Checkpoint>();
    send_sync::<Tensor>();
    send_sync::<Span>();
    send_sync::<SpanBytes>();
    send_sync::<Backend>();
    send_sync::<LoaderError>();
    send::<Pending>();
}

#[test]
fn opens_files_that_the_index_does_not_name() {
    let directory = directory("more_files");
    let one = entry("a", "F32", &[2], noise(90, 8));
    let two = entry("b", "F32", &[3], noise(91, 12));
    let shard = write(&directory, "one.safetensors", &file_bytes(slice::from_ref(&one)));
    let more = write(&directory, "two.safetensors", &file_bytes(slice::from_ref(&two)));
    let index = write_index(&directory, &[("a", "one.safetensors")]);

    // The file of the index is one of its shards, so it is opened once.
    let checkpoint = Checkpoint::open_files(&index, &[more.clone(), shard.clone()], Backend::Auto).unwrap();
    assert_eq!(checkpoint.tensors().count(), 2);
    let (a, b) = (checkpoint.tensor("a").unwrap(), checkpoint.tensor("b").unwrap());
    assert_eq!((checkpoint.path(a), checkpoint.path(b)), (Some(&*shard), Some(&*more)));
    let bytes = checkpoint
        .read(&[Span::whole(b), Span::whole(a)])
        .unwrap()
        .wait()
        .unwrap();
    check_bytes(&bytes, &[&two.data, &one.data]);

    // The same beside one file without an index.
    let checkpoint = Checkpoint::open_files(&shard, &[more], Backend::Auto).unwrap();
    assert_eq!(checkpoint.tensors().count(), 2);

    let again = write(&directory, "again.safetensors", &file_bytes(&[one]));
    assert!(matches!(
        Checkpoint::open_files(&index, &[again], Backend::Auto).unwrap_err(),
        LoaderError::Duplicate { name, .. } if name == "a"
    ));
    assert!(matches!(
        Checkpoint::open_files(&index, &[directory.join("absent.safetensors")], Backend::Auto).unwrap_err(),
        LoaderError::Io { path, .. } if path.ends_with("absent.safetensors")
    ));

    // The index names a tensor in the shard, and the file beside the shard has it.
    let index = write_index(&directory, &[("b", "one.safetensors")]);
    assert!(matches!(
        Checkpoint::open_files(&index, &[directory.join("two.safetensors")], Backend::Auto).unwrap_err(),
        LoaderError::Missing { name, .. } if name == "b"
    ));
}
