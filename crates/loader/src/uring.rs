//! The thread with io_uring: the only module of the crate with `unsafe` code.
//!
//! # Scheduling
//!
//! The thread keeps up to [`DEPTH`] reads and [`BYTES_IN_FLIGHT`] bytes in flight, and always at least one read. Each
//! free slot goes to the request with the fewest reads in flight, and of those to the oldest ([`pick`]): a request
//! that comes while others read gets the next free slot, and requests that read at the same time share the slots.
//! The thread waits for completions [`TICK`] at a time (Linux 5.11 or later), and then takes the requests that came
//! meanwhile. On an older kernel, a request that comes waits until a read completes. A read that is interrupted or
//! short starts again for the bytes that it did not read.
//!
//! A read of at least [`ASYNC_FROM`] bytes goes to the kernel's worker threads at once (`IOSQE_ASYNC`), of which a
//! ring has at most [`KERNEL_WORKERS`] (Linux 5.15 or later). Without it, the thread that submits the read copies
//! the bytes: at once if they are in memory, and if they are not, after the disk has read them (Linux 5.9 or later,
//! for most local file systems). So one thread would copy every byte. A read of fewer bytes is copied at once, which
//! costs less than a worker. The constants are not measured on a disk yet. Many reads at different offsets suit an
//! SSD, not a hard disk or a network file system.
//!
//! # Safety
//!
//! The kernel writes into the buffer of a read from when the read is pushed until its completion is taken. These
//! rules make sure that nothing frees, moves or uses that memory meanwhile:
//!
//! 1. A request's buffer stays in the table of requests ([`Ring::jobs`]) while a read into it is in flight:
//!    [`Ring::finish`] removes only a request with no read in flight. The buffer is a `Vec<u8>` that is never grown
//!    or shrunk, so its bytes do not move when the request moves in the table. While reads are in flight, the thread
//!    takes only pointers into the buffer, with `Vec::as_mut_ptr`, which makes no reference to the bytes. It reads
//!    the bytes only when the request is done.
//! 2. The files stay open in the [`Ring`] while a read of them is in flight.
//! 3. Dropping a [`Ring`] waits for every read in flight, also during a panic. A read leaves the table of reads
//!    ([`Ring::reads`]) only when its completion is taken, so the table names every read in flight. If the ring
//!    cannot wait, the buffers and the files are leaked: never freed or closed.
//! 4. Each read has its own number, never used again, and one entry in the table of reads. A completion removes at
//!    most that entry.

#![allow(unsafe_code)]
#![warn(clippy::undocumented_unsafe_blocks)]

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
use std::io::{self, ErrorKind};
use std::mem;
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError};
use std::thread;
use std::time::Duration;

use io_uring::squeue::Flags;
use io_uring::types::{Fd, SubmitArgs, Timespec};
use io_uring::{IoUring, Probe, opcode};

use crate::error::LoaderError;
use crate::read::{Job, Piece, Plan, SpanBytes, plan};

/// The number of entries of the submission queue, and the largest number of reads in flight.
const DEPTH: u32 = 32;

/// The largest number of bytes in flight, unless one read is longer.
const BYTES_IN_FLIGHT: usize = 64 << 20;

/// The length from which a read goes to the kernel's worker threads at once, in bytes.
const ASYNC_FROM: usize = 64 << 10;

/// The largest number of the kernel's worker threads that read for a ring.
const KERNEL_WORKERS: u32 = 8;

/// The longest that the thread waits for completions before it takes the requests that came.
const TICK: Duration = Duration::from_millis(1);

/// Sets up a ring, and checks that the kernel can read with it (`IORING_OP_READ`, Linux 5.6).
pub(crate) fn ring() -> io::Result<IoUring> {
    let ring = IoUring::new(DEPTH)?;
    let mut probe = Probe::new();
    ring.submitter().register_probe(&mut probe)?;
    if !probe.is_supported(opcode::Read::CODE) {
        return Err(io::Error::new(
            ErrorKind::Unsupported,
            "the kernel cannot read with io_uring",
        ));
    }
    // Linux 5.15 or later. An older kernel keeps its own limit.
    let _ = ring.submitter().register_iowq_max_workers(&mut [KERNEL_WORKERS, 0]);
    Ok(ring)
}

/// Does the requests that come from `jobs` with `ring`, until the channel closes and every request is done.
pub(crate) fn run(ring: IoUring, files: Vec<File>, paths: Vec<PathBuf>, jobs: Receiver<Job>) {
    let tick = ring.params().is_feature_ext_arg().then(|| Timespec::from(TICK));
    let mut ring = Ring {
        ring,
        tick,
        files,
        paths,
        jobs: BTreeMap::new(),
        reads: HashMap::new(),
        bytes_in_flight: 0,
        next_job: 0,
        next_read: 0,
    };
    ring.serve(&jobs);
}

/// The request that the next read is for. Of the requests that have pieces to read, given as (number, reads in
/// flight), the one with the fewest reads in flight, and of those the oldest: the one with the lowest number.
fn pick(requests: impl Iterator<Item = (u64, usize)>) -> Option<u64> {
    requests
        .min_by_key(|&(number, in_flight)| (in_flight, number))
        .map(|(number, _)| number)
}

/// A request whose reads have started.
struct Started {
    job: Job,
    /// The buffer of the request. It is never grown or shrunk (rule 1).
    data: Vec<u8>,
    /// Where the bytes of each span end in `data`.
    ends: Vec<usize>,
    /// The pieces still to push, in order.
    pieces: VecDeque<Piece>,
    /// The number of reads into `data` that are in flight.
    in_flight: usize,
    /// The first error of the reads.
    error: Option<LoaderError>,
}

impl Started {
    /// Whether no read of the request is in flight, and none will start.
    fn done(&self) -> bool {
        self.in_flight == 0 && (self.pieces.is_empty() || self.error.is_some() || !self.job.wanted())
    }
}

/// A read in flight: the request that it is for, and its piece.
struct InFlight {
    job: u64,
    piece: Piece,
}

/// The ring, the files, and the reads in flight.
struct Ring {
    ring: IoUring,
    /// How long a wait for completions lasts, if the kernel can end a wait after a time.
    tick: Option<Timespec>,
    /// The files of the checkpoint (rule 2).
    files: Vec<File>,
    /// The paths of the files, for the errors.
    paths: Vec<PathBuf>,
    /// The requests whose reads have started, by their numbers (rule 1).
    jobs: BTreeMap<u64, Started>,
    /// The reads in flight, by their numbers (rules 3 and 4).
    reads: HashMap<u64, InFlight>,
    /// The bytes that the reads in flight ask for.
    bytes_in_flight: usize,
    next_job: u64,
    next_read: u64,
}

impl Ring {
    /// Does the requests that come from `jobs`, until the channel closes and every request is done.
    fn serve(&mut self, jobs: &Receiver<Job>) {
        let mut open = true;
        loop {
            if self.jobs.is_empty() {
                match jobs.recv() {
                    Ok(job) => self.start(job),
                    Err(_) => return,
                }
            }
            while open {
                match jobs.try_recv() {
                    Ok(job) => self.start(job),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => open = false,
                }
            }
            self.push();
            self.finish();
            // With no read in flight, `push` had a free slot for each piece, so every request is done, and `finish`
            // removed it: no request is left.
            if self.reads.is_empty() {
                continue;
            }
            if let Err(source) = self.wait() {
                self.fail(&source);
                return;
            }
            self.complete();
            self.finish();
        }
    }

    /// Starts a request: makes its buffer and its pieces.
    fn start(&mut self, job: Job) {
        if !job.wanted() {
            return;
        }
        let Plan { len, ends, pieces } = plan(&job.requests);
        self.jobs.insert(
            self.next_job,
            Started {
                job,
                data: vec![0; len],
                ends,
                pieces: pieces.into(),
                in_flight: 0,
                error: None,
            },
        );
        self.next_job += 1;
    }

    /// Pushes reads while a slot is free, each for the request that [`pick`] gives.
    fn push(&mut self) {
        let Self {
            ring,
            files,
            jobs,
            reads,
            bytes_in_flight,
            next_read,
            ..
        } = self;
        for job in jobs.values_mut() {
            if job.error.is_some() || !job.job.wanted() {
                job.pieces.clear();
            }
        }
        let mut submission = ring.submission();
        while reads.len() < DEPTH as usize {
            let waiting = jobs
                .iter()
                .filter(|(_, job)| !job.pieces.is_empty())
                .map(|(&id, job)| (id, job.in_flight));
            let Some(id) = pick(waiting) else {
                return;
            };
            let Some(job) = jobs.get_mut(&id) else {
                return;
            };
            let Some(&piece) = job.pieces.front() else {
                return;
            };
            if *bytes_in_flight + piece.len > BYTES_IN_FLIGHT && !reads.is_empty() {
                return;
            }
            // A piece is at most 8 MiB. If it were longer, the kernel would read less, and the rest would be read
            // again as a short read.
            let len = u32::try_from(piece.len).unwrap_or(u32::MAX);
            let read = opcode::Read::new(
                Fd(files[piece.file].as_raw_fd()),
                job.data.as_mut_ptr().wrapping_add(piece.start),
                len,
            )
            .offset(piece.offset)
            .build()
            .user_data(*next_read)
            .flags(if piece.len >= ASYNC_FROM {
                Flags::ASYNC
            } else {
                Flags::empty()
            });
            // SAFETY: The read writes at most `piece.len` bytes into `job.data` from `piece.start`, which the plan
            // keeps inside the buffer. The pointer comes from `Vec::as_mut_ptr`, which makes no reference to the
            // bytes, so it stays valid while other reads write into the same buffer. The buffer stays in `jobs`,
            // and the thread does not read it, while the read is in flight (rule 1), also when the thread panics
            // (rule 3). The file stays open in `files` (rule 2). The read has a new number (rule 4), and enters
            // `reads` before anything that can panic.
            if unsafe { submission.push(&read) }.is_err() {
                // The queue is full. It cannot be: there are fewer reads in flight than entries.
                return;
            }
            let earlier = reads.insert(*next_read, InFlight { job: id, piece });
            debug_assert!(earlier.is_none(), "read {next_read} has two entries");
            job.pieces.pop_front();
            job.in_flight += 1;
            *bytes_in_flight += piece.len;
            *next_read += 1;
        }
    }

    /// Submits the reads that were pushed, and waits until a read is complete or the tick ends. An error that
    /// passes also ends the wait: an interrupted call, and, after a pause, a kernel that is short of memory or
    /// busy. Another error is returned.
    fn wait(&self) -> io::Result<()> {
        let result = match &self.tick {
            Some(tick) => self
                .ring
                .submitter()
                .submit_with_args(1, &SubmitArgs::new().timespec(tick)),
            None => self.ring.submit_and_wait(1),
        };
        match result.map_err(|error| (error.raw_os_error(), error)) {
            Ok(_) | Err((Some(libc::EINTR | libc::ETIME), _)) => Ok(()),
            Err((Some(libc::EAGAIN | libc::EBUSY | libc::ENOMEM), _)) => {
                thread::sleep(TICK);
                Ok(())
            }
            Err((_, error)) => Err(error),
        }
    }

    /// Takes the completions: a read that failed fails its request, and a read that was interrupted or short starts
    /// again for the bytes that it did not read.
    fn complete(&mut self) {
        // Each read leaves `reads` as its completion is taken, before anything that can panic (rule 3).
        let mut completed = Vec::new();
        for completion in self.ring.completion() {
            if let Some(read) = self.reads.remove(&completion.user_data()) {
                completed.push((read, completion.result()));
            }
        }
        for (InFlight { job: id, piece }, result) in completed {
            self.bytes_in_flight -= piece.len;
            let Some(job) = self.jobs.get_mut(&id) else {
                continue;
            };
            job.in_flight -= 1;
            let error = match usize::try_from(result) {
                Err(_) => {
                    let error = io::Error::from_raw_os_error(result.wrapping_neg());
                    if error.kind() == ErrorKind::Interrupted {
                        job.pieces.push_front(piece);
                        continue;
                    }
                    error
                }
                Ok(0) => io::Error::new(ErrorKind::UnexpectedEof, "failed to fill whole buffer"),
                Ok(read) if read < piece.len => {
                    job.pieces.push_front(Piece {
                        offset: piece.offset + read as u64,
                        start: piece.start + read,
                        len: piece.len - read,
                        ..piece
                    });
                    continue;
                }
                Ok(_) => continue,
            };
            if job.error.is_none() {
                job.error = Some(LoaderError::Io {
                    path: self.paths[piece.file].clone(),
                    source: error,
                });
            }
        }
    }

    /// Gives the reply of each request that is done, and removes it.
    fn finish(&mut self) {
        let done: Vec<u64> = self
            .jobs
            .iter()
            .filter(|(_, job)| job.done())
            .map(|(&id, _)| id)
            .collect();
        for id in done {
            debug_assert!(
                !self.reads.values().any(|read| read.job == id),
                "request {id} is done with a read in flight"
            );
            // No read into its buffer is in flight (rule 1).
            let Some(job) = self.jobs.remove(&id) else {
                continue;
            };
            // A request that nobody waits for may not have all its bytes.
            if !job.job.wanted() {
                continue;
            }
            let reply = match job.error {
                Some(error) => Err(error),
                None => Ok(SpanBytes::new(job.data, job.ends)),
            };
            // The caller may have dropped its `Pending` since; then nobody wants the reply.
            let _ = job.job.reply.send(reply);
        }
    }

    /// Fails every request that has started, after the ring failed. The buffers stay in `jobs` for [`Drop`].
    fn fail(&mut self, source: &io::Error) {
        for job in self.jobs.values() {
            let source = source.raw_os_error().map_or_else(
                || io::Error::new(source.kind(), source.to_string()),
                io::Error::from_raw_os_error,
            );
            let _ = job.job.reply.send(Err(LoaderError::Ring { source }));
        }
    }
}

impl Drop for Ring {
    /// Waits for every read in flight (rule 3), also during a panic. If the ring cannot wait, leaks the buffers and
    /// the files, and only those: the channels of the replies close, so no caller waits without end.
    fn drop(&mut self) {
        while !self.reads.is_empty() {
            if self.wait().is_err() {
                for job in self.jobs.values_mut() {
                    mem::forget(mem::take(&mut job.data));
                }
                mem::forget(mem::take(&mut self.files));
                return;
            }
            for completion in self.ring.completion() {
                self.reads.remove(&completion.user_data());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::sync::{Arc, mpsc};

    use super::*;

    #[test]
    fn picks_the_request_with_the_fewest_reads_in_flight() {
        assert_eq!(pick([(3, 2), (5, 0), (7, 0)].into_iter()), Some(5));
        assert_eq!(pick([(1, 4), (2, 5)].into_iter()), Some(1));
        assert_eq!(pick([(1, 4), (2, 3)].into_iter()), Some(2));
        assert_eq!(pick([(9, 1)].into_iter()), Some(9));
        assert_eq!(pick([].into_iter()), None);
    }

    #[test]
    fn a_ring_that_cannot_wait_closes_the_replies() {
        let ring = match ring() {
            Ok(ring) => ring,
            Err(error) => {
                assert!(env::var_os("INSPIRAL_LOADER_REQUIRE_IO_URING").is_none(), "{error}");
                return;
            }
        };
        let null = File::open("/dev/null").unwrap();
        // SAFETY: both descriptors are open. After this, the ring's descriptor is `/dev/null`, so each wait fails. The
        // ring closes it as its own.
        assert_ne!(unsafe { libc::dup2(null.as_raw_fd(), ring.as_raw_fd()) }, -1);
        let (reply, received) = mpsc::sync_channel(1);
        let wanted = Arc::new(());
        let piece = Piece {
            file: 0,
            offset: 0,
            start: 0,
            len: 8,
        };
        let started = Started {
            job: Job {
                requests: Vec::new(),
                reply,
                wanted: Arc::downgrade(&wanted),
            },
            data: vec![0; piece.len],
            ends: vec![piece.len],
            pieces: VecDeque::new(),
            in_flight: 1,
            error: None,
        };
        // As after a panic of the thread: a read is in flight, and no reply was sent.
        drop(Ring {
            ring,
            tick: None,
            files: vec![null],
            paths: Vec::new(),
            jobs: BTreeMap::from([(0, started)]),
            reads: HashMap::from([(0, InFlight { job: 0, piece })]),
            bytes_in_flight: piece.len,
            next_job: 1,
            next_read: 1,
        });
        assert!(matches!(received.try_recv(), Err(TryRecvError::Disconnected)));
    }
}
