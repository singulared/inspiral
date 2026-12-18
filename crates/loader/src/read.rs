//! The thread that reads, the reads that it has to do, and the bytes that it gives.

use std::fs::File;
use std::mem;
use std::ops::Index;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Weak};
use std::thread::{self, Builder, JoinHandle};

use crate::error::LoaderError;

/// The number of threads among which a request divides its reads, the thread that reads among them.
const WORKERS: usize = 4;

/// The largest piece of a read, in bytes.
const PIECE: usize = 8 << 20;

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
type Reply = Result<SpanBytes, LoaderError>;

/// A request to the thread, with the channel for its reply.
struct Job {
    requests: Vec<Request>,
    reply: SyncSender<Reply>,
    /// Dead when the request's [`Pending`] was dropped.
    wanted: Weak<()>,
}

/// The thread that reads the files of a checkpoint. Dropping it waits until the thread has done every request that
/// it has.
pub(crate) struct Reader {
    jobs: Option<Sender<Job>>,
    thread: Option<JoinHandle<()>>,
}

impl Reader {
    /// Starts the thread, which owns `files`. `paths` are the paths of the files, for the errors.
    pub(crate) fn new(files: Vec<File>, paths: Vec<PathBuf>) -> Result<Self, LoaderError> {
        let (jobs, received) = mpsc::channel::<Job>();
        let thread = Builder::new()
            .name("inspiral-loader".to_owned())
            .spawn(move || {
                for job in received {
                    if job.wanted.strong_count() == 0 {
                        continue;
                    }
                    // The caller may have dropped its `Pending` since; then nobody wants the reply.
                    let _ = job.reply.send(read_all(&files, &paths, &job.requests));
                }
            })
            .map_err(|source| LoaderError::Spawn { source })?;
        Ok(Self {
            jobs: Some(jobs),
            thread: Some(thread),
        })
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
/// work. Dropping it before the request starts cancels the request. It can outlive its checkpoint.
#[derive(Debug)]
#[must_use = "the bytes come from `Pending::wait`, and dropping it cancels a request that has not started"]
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

/// A piece of a read: at most [`PIECE`] bytes, into its part of the request's buffer.
struct Piece<'a> {
    file: usize,
    offset: u64,
    buffer: &'a mut [u8],
}

/// Does `requests` into one buffer.
fn read_all(files: &[File], paths: &[PathBuf], requests: &[Request]) -> Reply {
    let mut data = vec![0; requests.iter().map(|request| request.len).sum()];
    let mut ends = Vec::with_capacity(requests.len());
    let mut pieces = Vec::new();
    let mut rest = data.as_mut_slice();
    for request in requests {
        let (buffer, after) = mem::take(&mut rest).split_at_mut(request.len);
        rest = after;
        ends.push(ends.last().copied().unwrap_or(0) + request.len);
        for (index, buffer) in buffer.chunks_mut(PIECE).enumerate() {
            pieces.push(Piece {
                file: request.file,
                offset: request.offset + (index * PIECE) as u64,
                buffer,
            });
        }
    }
    read_pieces(files, paths, pieces)?;
    Ok(SpanBytes { data, ends })
}

/// Reads `pieces`, divided among up to [`WORKERS`] threads by their bytes. The thread that reads does the first
/// share itself.
fn read_pieces(files: &[File], paths: &[PathBuf], pieces: Vec<Piece<'_>>) -> Result<(), LoaderError> {
    let total: usize = pieces.iter().map(|piece| piece.buffer.len()).sum();
    let share = total.div_ceil(WORKERS).max(1);
    // Each share but the last has at least `share` bytes, and a piece is never empty, so there are at most
    // `WORKERS` shares.
    let mut shares: Vec<Vec<Piece<'_>>> = Vec::new();
    let mut filled = 0;
    for piece in pieces {
        let len = piece.buffer.len();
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
fn read_share(files: &[File], paths: &[PathBuf], share: Vec<Piece<'_>>) -> Result<(), LoaderError> {
    share.into_iter().try_for_each(|piece| {
        files[piece.file]
            .read_exact_at(piece.buffer, piece.offset)
            .map_err(|source| LoaderError::Io {
                path: paths[piece.file].clone(),
                source,
            })
    })
}
