//! The thread that reads, the reads that it has to do, and the bytes that it gives. The thread reads with io_uring
//! ([`uring`](crate::uring)), or with `pread` on up to [`WORKERS`] threads where io_uring cannot be used.

use std::env;
use std::fs::File;
use std::mem;
use std::ops::Index;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Weak};
use std::thread::{self, Builder, JoinHandle};

use crate::error::LoaderError;
use crate::uring;

/// The number of threads among which `pread` divides the reads of a request, the thread that reads among them.
const WORKERS: usize = 4;

/// The largest piece of a read, in bytes.
pub(crate) const PIECE: usize = 8 << 20;

/// The variable of the environment that chooses the backend when the caller leaves the choice to the crate.
pub(crate) const BACKEND_VARIABLE: &str = "INSPIRAL_LOADER_BACKEND";

/// How a checkpoint reads its files.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Backend {
    /// The variable `INSPIRAL_LOADER_BACKEND` chooses, if it is set: `io_uring` or `pread`. If it is not set,
    /// io_uring where the kernel can read with it, and `pread` where it cannot.
    #[default]
    Auto,
    /// io_uring (Linux 5.6 or later). Opening refuses the checkpoint if io_uring cannot be used.
    IoUring,
    /// `pread`, on up to 4 threads.
    Pread,
}

/// The backend that `backend` and the value of [`BACKEND_VARIABLE`] choose: [`Backend::Auto`] if they leave the
/// choice to the kernel.
fn chosen(backend: Backend, variable: Option<&str>) -> Result<Backend, LoaderError> {
    match (backend, variable) {
        (Backend::Auto, None | Some("")) => Ok(Backend::Auto),
        (Backend::Auto, Some("io_uring")) => Ok(Backend::IoUring),
        (Backend::Auto, Some("pread")) => Ok(Backend::Pread),
        (Backend::Auto, Some(value)) => Err(LoaderError::Backend {
            value: value.to_owned(),
        }),
        (backend, _) => Ok(backend),
    }
}

/// One read: `len` bytes at `offset` in a file of the checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Request {
    /// The file, as an index into the checkpoint's files.
    pub(crate) file: usize,
    /// The first byte, from the start of the file.
    pub(crate) offset: u64,
    /// The number of bytes.
    pub(crate) len: usize,
}

/// A piece of a request: at most [`PIECE`] bytes at `offset` in a file, into the request's buffer from `start`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Piece {
    /// The file, as an index into the checkpoint's files.
    pub(crate) file: usize,
    /// The first byte, from the start of the file.
    pub(crate) offset: u64,
    /// The first byte, from the start of the request's buffer.
    pub(crate) start: usize,
    /// The number of bytes: never 0.
    pub(crate) len: usize,
}

/// The buffer of a request, and the pieces that fill it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    /// The length of the buffer.
    pub(crate) len: usize,
    /// Where the bytes of each request end in the buffer.
    pub(crate) ends: Vec<usize>,
    /// The pieces, in the order of the buffer: each starts where the one before it ends, and together they fill it.
    pub(crate) pieces: Vec<Piece>,
}

/// Cuts `requests` into pieces of at most [`PIECE`] bytes, one after another in one buffer.
pub(crate) fn plan(requests: &[Request]) -> Plan {
    let mut len: usize = 0;
    let mut ends = Vec::with_capacity(requests.len());
    let mut pieces = Vec::new();
    for request in requests {
        // Checked, so that every piece is inside the buffer whatever the requests: the reads of io_uring rely on it.
        let end = len
            .checked_add(request.len)
            .expect("the requests ask for more bytes than memory has");
        let mut done = 0;
        while done < request.len {
            let piece = PIECE.min(request.len - done);
            pieces.push(Piece {
                file: request.file,
                offset: request.offset + done as u64,
                start: len + done,
                len: piece,
            });
            done += piece;
        }
        len = end;
        ends.push(len);
    }
    Plan { len, ends, pieces }
}

/// The bytes of one request to a [`Checkpoint`](crate::Checkpoint): the bytes of each span, one after another in
/// one buffer, in the order of the spans. [`len`](Self::len) and indexing count spans, not bytes: `bytes[2]` is the
/// bytes of span 2.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpanBytes {
    data: Vec<u8>,
    /// Where the bytes of each span end in `data`.
    ends: Vec<usize>,
}

impl SpanBytes {
    /// The bytes `data` of spans that end at `ends`.
    pub(crate) fn new(data: Vec<u8>, ends: Vec<usize>) -> Self {
        Self { data, ends }
    }

    /// The number of spans.
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// Whether the request had no spans.
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// The bytes of span `index`, or `None` if the request had fewer spans.
    pub fn get(&self, index: usize) -> Option<&[u8]> {
        let end = *self.ends.get(index)?;
        let start = index.checked_sub(1).map_or(0, |before| self.ends[before]);
        Some(&self.data[start..end])
    }

    /// The bytes of each span, in the order of the spans.
    pub fn iter(&self) -> impl Iterator<Item = &[u8]> {
        self.ends.iter().scan(0, |start, &end| {
            let span = &self.data[*start..end];
            *start = end;
            Some(span)
        })
    }

    /// The bytes of all the spans, one after another.
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    /// The bytes of all the spans, one after another.
    pub fn into_vec(self) -> Vec<u8> {
        self.data
    }
}

impl Index<usize> for SpanBytes {
    type Output = [u8];

    /// The bytes of span `index`.
    ///
    /// # Panics
    ///
    /// Panics if the request had fewer spans.
    fn index(&self, index: usize) -> &[u8] {
        match self.get(index) {
            Some(bytes) => bytes,
            None => panic!("span {index} of a request of {} spans", self.len()),
        }
    }
}

/// The result of a request.
pub(crate) type Reply = Result<SpanBytes, LoaderError>;

/// A request to the thread, with the channel for its reply.
pub(crate) struct Job {
    pub(crate) requests: Vec<Request>,
    pub(crate) reply: SyncSender<Reply>,
    /// Dead when the request's [`Pending`] was dropped.
    pub(crate) wanted: Weak<()>,
}

impl Job {
    /// Whether the caller still waits for the reply.
    pub(crate) fn wanted(&self) -> bool {
        self.wanted.strong_count() > 0
    }
}

/// The thread that reads the files of a checkpoint. Dropping it waits until the thread has done every request that
/// it has.
pub(crate) struct Reader {
    jobs: Option<Sender<Job>>,
    thread: Option<JoinHandle<()>>,
    backend: Backend,
}

impl Reader {
    /// Starts the thread, which owns `files`. `paths` are the paths of the files, for the errors.
    pub(crate) fn new(files: Vec<File>, paths: Vec<PathBuf>, backend: Backend) -> Result<Self, LoaderError> {
        let variable = env::var_os(BACKEND_VARIABLE);
        let backend = chosen(
            backend,
            variable.as_ref().map(|value| value.to_string_lossy()).as_deref(),
        )?;
        let ring = match backend {
            Backend::Auto => uring::ring().ok(),
            Backend::IoUring => Some(uring::ring().map_err(|source| LoaderError::Ring { source })?),
            Backend::Pread => None,
        };
        let (jobs, received) = mpsc::channel::<Job>();
        let builder = Builder::new().name("inspiral-loader".to_owned());
        let (thread, backend) = match ring {
            Some(ring) => (
                builder.spawn(move || uring::run(ring, files, paths, received)),
                Backend::IoUring,
            ),
            None => (builder.spawn(move || pread(&files, &paths, received)), Backend::Pread),
        };
        let thread = thread.map_err(|source| LoaderError::Spawn { source })?;
        Ok(Self {
            jobs: Some(jobs),
            thread: Some(thread),
            backend,
        })
    }

    /// The backend that the thread reads with: [`Backend::IoUring`] or [`Backend::Pread`].
    pub(crate) fn backend(&self) -> Backend {
        self.backend
    }

    /// Gives `requests` to the thread.
    pub(crate) fn submit(&self, requests: Vec<Request>) -> Pending {
        let (reply, received) = mpsc::sync_channel(1);
        let wanted = Arc::new(());
        if let Some(jobs) = &self.jobs {
            // If the thread has stopped, the job and its `reply` are dropped here, and `Pending::wait` reports it.
            let _ = jobs.send(Job {
                requests,
                reply,
                wanted: Arc::downgrade(&wanted),
            });
        }
        Pending {
            reply: received,
            _wanted: wanted,
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        // The thread stops when its channel closes and it has done the requests that it has.
        self.jobs.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// The reads of one request to a [`Checkpoint`](crate::Checkpoint), which continue while the caller does other
/// work. Dropping it cancels the reads of the request that have not started. It can outlive its checkpoint.
#[derive(Debug)]
#[must_use = "the bytes come from `Pending::wait`, and dropping it cancels the reads that have not started"]
pub struct Pending {
    reply: Receiver<Reply>,
    _wanted: Arc<()>,
}

impl Pending {
    /// Waits for the reads, and gives the bytes of the spans.
    pub fn wait(self) -> Result<SpanBytes, LoaderError> {
        self.reply.recv().unwrap_or(Err(LoaderError::Stopped))
    }
}

/// The thread with `pread`: one request at a time, in the order of the requests.
fn pread(files: &[File], paths: &[PathBuf], jobs: Receiver<Job>) {
    for job in jobs {
        if job.wanted() {
            // The caller may have dropped its `Pending` since; then nobody wants the reply.
            let _ = job.reply.send(read_all(files, paths, &job.requests));
        }
    }
}

/// Does `requests` into one buffer, with `pread`.
fn read_all(files: &[File], paths: &[PathBuf], requests: &[Request]) -> Reply {
    let Plan { len, ends, pieces } = plan(requests);
    let mut data = vec![0; len];
    let mut rest = data.as_mut_slice();
    let mut buffers = Vec::with_capacity(pieces.len());
    for piece in pieces {
        let (buffer, after) = mem::take(&mut rest).split_at_mut(piece.len);
        rest = after;
        buffers.push((piece, buffer));
    }
    read_pieces(files, paths, buffers)?;
    Ok(SpanBytes::new(data, ends))
}

/// A piece, and its part of the request's buffer.
type Buffer<'a> = (Piece, &'a mut [u8]);

/// Reads `pieces`, divided among up to [`WORKERS`] threads by their bytes. The thread that reads does the first
/// share itself.
fn read_pieces(files: &[File], paths: &[PathBuf], pieces: Vec<Buffer<'_>>) -> Result<(), LoaderError> {
    let total: usize = pieces.iter().map(|(piece, _)| piece.len).sum();
    let share = total.div_ceil(WORKERS).max(1);
    // Each share but the last has at least `share` bytes, and a piece is never empty, so there are at most
    // `WORKERS` shares.
    let mut shares: Vec<Vec<Buffer<'_>>> = Vec::new();
    let mut filled = 0;
    for piece in pieces {
        let len = piece.0.len;
        match shares.last_mut() {
            Some(last) if filled < share => last.push(piece),
            _ => {
                shares.push(vec![piece]);
                filled = 0;
            }
        }
        filled += len;
    }

    thread::scope(|scope| {
        let mut shares = shares.into_iter();
        let first = shares.next();
        let workers: Vec<_> = shares
            .map(|share| {
                Builder::new()
                    .name("inspiral-loader".to_owned())
                    .spawn_scoped(scope, move || read_share(files, paths, share))
                    .map_err(|source| LoaderError::Spawn { source })
            })
            .collect();
        let mut result = first.map_or(Ok(()), |share| read_share(files, paths, share));
        // Every worker is joined, so a panic in one of them does not end the scope with a panic.
        for worker in workers {
            let outcome = worker.and_then(|worker| worker.join().unwrap_or(Err(LoaderError::Stopped)));
            if result.is_ok() {
                result = outcome;
            }
        }
        result
    })
}

/// Reads the pieces of one share, one after another.
fn read_share(files: &[File], paths: &[PathBuf], share: Vec<Buffer<'_>>) -> Result<(), LoaderError> {
    share.into_iter().try_for_each(|(piece, buffer)| {
        files[piece.file]
            .read_exact_at(buffer, piece.offset)
            .map_err(|source| LoaderError::Io {
                path: paths[piece.file].clone(),
                source,
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plans_pieces_that_fill_the_buffer() {
        let requests = [
            Request {
                file: 0,
                offset: 100,
                len: 2 * PIECE + 5,
            },
            Request {
                file: 1,
                offset: 7,
                len: 0,
            },
            Request {
                file: 2,
                offset: 0,
                len: 3,
            },
            Request {
                file: 0,
                offset: 9,
                len: PIECE,
            },
        ];
        let piece = |file, offset, start, len| Piece {
            file,
            offset,
            start,
            len,
        };
        let big = PIECE as u64;
        assert_eq!(
            plan(&requests),
            Plan {
                len: 3 * PIECE + 8,
                ends: vec![2 * PIECE + 5, 2 * PIECE + 5, 2 * PIECE + 8, 3 * PIECE + 8],
                pieces: vec![
                    piece(0, 100, 0, PIECE),
                    piece(0, 100 + big, PIECE, PIECE),
                    piece(0, 100 + 2 * big, 2 * PIECE, 5),
                    piece(2, 0, 2 * PIECE + 5, 3),
                    piece(0, 9, 2 * PIECE + 8, PIECE),
                ],
            }
        );
        assert_eq!(
            plan(&[]),
            Plan {
                len: 0,
                ends: Vec::new(),
                pieces: Vec::new()
            }
        );
    }

    #[test]
    fn the_variable_chooses_only_when_the_caller_does_not() {
        assert_eq!(chosen(Backend::Auto, None).unwrap(), Backend::Auto);
        assert_eq!(chosen(Backend::Auto, Some("")).unwrap(), Backend::Auto);
        assert_eq!(chosen(Backend::Auto, Some("io_uring")).unwrap(), Backend::IoUring);
        assert_eq!(chosen(Backend::Auto, Some("pread")).unwrap(), Backend::Pread);
        assert!(matches!(
            chosen(Backend::Auto, Some("Pread")),
            Err(LoaderError::Backend { value }) if value == "Pread"
        ));
        assert_eq!(chosen(Backend::Pread, Some("io_uring")).unwrap(), Backend::Pread);
        assert_eq!(chosen(Backend::IoUring, Some("nonsense")).unwrap(), Backend::IoUring);
    }
}
