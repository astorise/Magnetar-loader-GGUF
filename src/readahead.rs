//! Read-ahead of the routed experts' tables with direct reads (`support-qwen38-flash-next`
//! task 4.2, design D12).
//!
//! A prompt of thousands of tokens reads about 29 GB of experts, layer after layer, from files
//! larger than the machine's memory. Hinting the pages (`madvise(WILLNEED)`) and copying them out
//! of the mapping reads at 0.5 to 0.9 GB/s on the GPU runner while the drive gives 1.9 GB/s
//! when it is asked for 4 to 16 MiB at a time with `O_DIRECT`: the page cache, full and
//! reclaiming for every page it takes in, is the slow part. This module reads a hinted span
//! (a whole table) in blocks on a few threads of its own, with `O_DIRECT`, into buffers it owns
//! and keeps for as long as its budget allows; [`crate::mapping::FileMapping::read_at`] copies
//! out of them, and out of the file's mapping as before for anything they do not hold. It is off
//! unless `MAGNETAR_GGUF_READAHEAD_BYTES` gives it a budget, never changes a byte a read
//! returns, and gives way to the mapping on any error (a file system without `O_DIRECT`
//! included).
//!
//! The buffers are taken, and every page of them touched, on a thread of their own when the first
//! file is mapped, before any prompt asks for them (`MAGNETAR_GGUF_READAHEAD_PREFAULT=0` leaves
//! that to the first reads): a container held to its memory limit with a full page cache reclaims
//! page cache for every anonymous page it hands out, and the first 4K prompt of a process that had
//! not read ahead before measured about 5 s longer than the next two (24.3 s against 18.9 and
//! 18.7 s on the GPU runner, the container stalled 2.1 s on memory and hit its limit 918 times)
//! for the same bytes read.

use std::collections::VecDeque;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// What `O_DIRECT` asks of an offset, a length and a buffer's address.
const ALIGN: u64 = 4096;

/// A hinted span shorter than this is left to `madvise`: the hints the arena makes for the
/// misses of one layer are a few experts each, and a direct read of them would cost more than it
/// saves.
pub(crate) const MIN_SPAN: u64 = 8 << 20;

/// Spans of one hint closer than this are one read: a table's experts hinted one by one are a
/// single run of the file.
pub(crate) const SPAN_GAP: u64 = 1 << 20;

fn round_down(value: u64) -> u64 {
    value / ALIGN * ALIGN
}

fn round_up(value: u64) -> u64 {
    value.div_ceil(ALIGN) * ALIGN
}

/// The read-ahead's settings.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Config {
    /// The bytes of buffers it may hold at a time.
    pub(crate) budget: u64,
    /// The threads reading.
    pub(crate) threads: usize,
    /// The bytes a read asks for (a multiple of 4096).
    pub(crate) chunk: u64,
}

impl Config {
    /// The settings the environment gives, or `None` when read-ahead is off
    /// (`MAGNETAR_GGUF_READAHEAD_BYTES` unset or zero).
    fn from_env() -> Option<Self> {
        let number = |name: &str| std::env::var(name).ok()?.trim().parse::<u64>().ok();
        let budget = number("MAGNETAR_GGUF_READAHEAD_BYTES").filter(|bytes| *bytes > 0)?;
        let threads =
            number("MAGNETAR_GGUF_READAHEAD_THREADS").map_or(2, |count| count.clamp(1, 16));
        let chunk_mib =
            number("MAGNETAR_GGUF_READAHEAD_CHUNK_MIB").map_or(8, |mib| mib.clamp(1, 64));
        Some(Self {
            budget,
            threads: threads as usize,
            chunk: chunk_mib << 20,
        })
    }
}

/// One buffer: a read's bytes, from a 4096-aligned address of a larger `Vec`.
struct Block {
    bytes: Vec<u8>,
    offset: usize,
    /// How many bytes the read returned (fewer than asked at the end of the file).
    len: usize,
}

impl Block {
    fn data(&self) -> &[u8] {
        &self.bytes[self.offset..self.offset + self.len]
    }
}

fn new_buffer(chunk: u64) -> Vec<u8> {
    vec![0; (chunk + ALIGN) as usize]
}

enum Slot {
    /// Not read yet, or being read.
    Pending,
    Ready(Arc<Block>),
    /// A read failed: the mapping serves these bytes.
    Failed,
    /// The span was evicted: the mapping serves these bytes.
    Gone,
}

/// A span of a file read ahead, in blocks of `chunk` bytes from a 4096-aligned `start`.
pub(crate) struct Entry {
    file: Arc<File>,
    /// The first byte read (4096-aligned) and the first byte wanted past the span.
    start: u64,
    end: u64,
    /// The end of the last read (4096-aligned).
    padded_end: u64,
    chunk: u64,
    state: Mutex<Vec<Slot>>,
    arrived: Condvar,
    claimed: AtomicUsize,
    evicted: AtomicBool,
}

impl std::fmt::Debug for Entry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Entry")
            .field("start", &self.start)
            .field("end", &self.end)
            .finish_non_exhaustive()
    }
}

impl Entry {
    /// A span of `file`'s bytes `from..to`.
    pub(crate) fn new(file: Arc<File>, from: u64, to: u64, chunk: u64) -> Self {
        let start = round_down(from);
        let padded_end = round_up(to.max(from + 1));
        let count = (padded_end - start).div_ceil(chunk) as usize;
        Self {
            file,
            start,
            end: to,
            padded_end,
            chunk,
            state: Mutex::new((0..count).map(|_| Slot::Pending).collect()),
            arrived: Condvar::new(),
            claimed: AtomicUsize::new(0),
            evicted: AtomicBool::new(false),
        }
    }

    fn chunks(&self) -> usize {
        (self.padded_end - self.start).div_ceil(self.chunk) as usize
    }

    /// The bytes of buffers the span holds once read.
    fn bytes(&self) -> u64 {
        self.padded_end - self.start
    }

    /// Whether the span is still held and covers the file's bytes `from..to`.
    pub(crate) fn covers(&self, from: u64, to: u64) -> bool {
        !self.evicted.load(Ordering::Acquire) && from >= self.start && to <= self.end
    }

    pub(crate) fn is_evicted(&self) -> bool {
        self.evicted.load(Ordering::Acquire)
    }

    /// The block `index`, waiting for its read; `None` when it failed, was evicted or is past the
    /// span.
    fn block(&self, index: usize) -> Option<Arc<Block>> {
        let mut slots = self.state.lock().unwrap();
        loop {
            match slots.get(index) {
                Some(Slot::Ready(block)) => return Some(block.clone()),
                Some(Slot::Pending) => slots = self.arrived.wait(slots).unwrap(),
                _ => return None,
            }
        }
    }

    /// Copies the file's bytes `from..from + out.len()` out of the buffers, waiting for the reads
    /// that have not finished; `false` when the buffers do not hold them (nothing about `out` is
    /// then to be relied on).
    pub(crate) fn copy_to(&self, from: u64, out: &mut [u8]) -> bool {
        let mut position = from;
        let mut written = 0;
        while written < out.len() {
            if position < self.start {
                return false;
            }
            let index = ((position - self.start) / self.chunk) as usize;
            let Some(block) = self.block(index) else {
                return false;
            };
            let inner = (position - self.start - index as u64 * self.chunk) as usize;
            if inner >= block.len {
                return false;
            }
            let take = (block.len - inner).min(out.len() - written);
            out[written..written + take].copy_from_slice(&block.data()[inner..inner + take]);
            written += take;
            position += take as u64;
        }
        true
    }

    /// Reads the block `index` into `buffer` (a `Vec` from [`new_buffer`]).
    fn read_block(&self, index: usize, buffer: Vec<u8>) -> (Vec<u8>, Option<usize>) {
        let offset = buffer.as_ptr().align_offset(ALIGN as usize);
        if offset == usize::MAX || offset + self.chunk as usize > buffer.len() {
            return (buffer, None);
        }
        let from = self.start + index as u64 * self.chunk;
        let want = (self.padded_end - from).min(self.chunk) as usize;
        let mut buffer = buffer;
        let mut done = 0;
        while done < want {
            match self.file.read_at(
                &mut buffer[offset + done..offset + want],
                from + done as u64,
            ) {
                Ok(0) => break,
                Ok(count) => {
                    done += count;
                    // A short read leaves an offset `O_DIRECT` cannot continue from: it is the
                    // end of the file.
                    if done % ALIGN as usize != 0 {
                        break;
                    }
                }
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(_) => return (buffer, None),
            }
        }
        (buffer, Some(done))
    }
}

struct State {
    /// The spans held, oldest first.
    live: VecDeque<Arc<Entry>>,
    /// The spans with blocks not yet claimed by a thread.
    queue: VecDeque<Arc<Entry>>,
    /// The bytes of the spans held.
    bytes: u64,
    /// Buffers kept for the next reads.
    pool: Vec<Vec<u8>>,
    started: bool,
    shutdown: bool,
}

struct Shared {
    config: Config,
    state: Mutex<State>,
    work: Condvar,
    /// The bytes copied out of the buffers, for the diagnostics and the tests.
    served: AtomicU64,
}

/// The threads and the buffers of the read-ahead: one for the process, or one a test makes.
pub(crate) struct Ring {
    shared: Arc<Shared>,
}

impl std::fmt::Debug for Ring {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Ring")
            .field("config", &self.shared.config)
            .finish_non_exhaustive()
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        self.shared.state.lock().unwrap().shutdown = true;
        self.shared.work.notify_all();
    }
}

impl Ring {
    pub(crate) fn new(config: Config) -> Self {
        let chunk = config.chunk.max(ALIGN) / ALIGN * ALIGN;
        Self {
            shared: Arc::new(Shared {
                config: Config { chunk, ..config },
                state: Mutex::new(State {
                    live: VecDeque::new(),
                    queue: VecDeque::new(),
                    bytes: 0,
                    pool: Vec::new(),
                    started: false,
                    shutdown: false,
                }),
                work: Condvar::new(),
                served: AtomicU64::new(0),
            }),
        }
    }

    /// The process's read-ahead, or `None` when the environment gives it no budget. The buffers
    /// its budget allows are taken in the background from here, unless
    /// `MAGNETAR_GGUF_READAHEAD_PREFAULT` is `0`.
    pub(crate) fn global() -> Option<Arc<Ring>> {
        static RING: OnceLock<Option<Arc<Ring>>> = OnceLock::new();
        RING.get_or_init(|| {
            let ring = Arc::new(Self::new(Config::from_env()?));
            let off = matches!(
                std::env::var("MAGNETAR_GGUF_READAHEAD_PREFAULT")
                    .as_deref()
                    .map(str::trim),
                Ok("0")
            );
            if !off {
                ring.prefault_in_background();
            }
            Some(ring)
        })
        .clone()
    }

    /// Takes the pool's buffers on a thread of their own. No thread, no pre-faulting: the first
    /// reads take their buffers as they did.
    fn prefault_in_background(&self) {
        let shared = self.shared.clone();
        let _ = std::thread::Builder::new()
            .name("magnetar-gguf-readahead-prefault".to_string())
            .spawn(move || Self::prefault(&shared));
    }

    /// Fills the pool with the budget's worth of buffers, every page of them touched (a zeroed
    /// allocation maps its pages on the first write), so the reads find them taken.
    fn prefault(shared: &Shared) {
        let chunk = shared.config.chunk;
        let room = |state: &State| {
            !state.shutdown && (state.pool.len() as u64 + 1) * chunk <= shared.config.budget
        };
        while room(&shared.state.lock().unwrap()) {
            let mut buffer = new_buffer(chunk);
            for page in (0..buffer.len()).step_by(ALIGN as usize) {
                buffer[page] = 1;
            }
            std::hint::black_box(&buffer);
            let mut state = shared.state.lock().unwrap();
            if !room(&state) {
                return;
            }
            state.pool.push(buffer);
        }
    }

    pub(crate) fn chunk(&self) -> u64 {
        self.shared.config.chunk
    }

    /// The bytes copied out of the buffers so far.
    #[cfg(test)]
    pub(crate) fn served(&self) -> u64 {
        self.shared.served.load(Ordering::Relaxed)
    }

    pub(crate) fn count_served(&self, bytes: usize) {
        self.shared
            .served
            .fetch_add(bytes as u64, Ordering::Relaxed);
    }

    /// Queues `entry` for reading, evicting the oldest spans to stay within the budget; `false`
    /// when it cannot fit (the mapping serves it).
    pub(crate) fn submit(&self, entry: &Arc<Entry>) -> bool {
        let shared = &self.shared;
        let bytes = entry.bytes();
        if bytes > shared.config.budget {
            return false;
        }
        let mut state = shared.state.lock().unwrap();
        if state.shutdown {
            return false;
        }
        while state.bytes + bytes > shared.config.budget {
            let Some(oldest) = state.live.pop_front() else {
                break;
            };
            state.bytes -= oldest.bytes();
            Self::evict(&mut state, &oldest, shared.config.budget);
        }
        state.bytes += bytes;
        state.live.push_back(entry.clone());
        state.queue.push_back(entry.clone());
        if !state.started {
            state.started = true;
            for number in 0..shared.config.threads {
                let shared = shared.clone();
                let spawned = std::thread::Builder::new()
                    .name(format!("magnetar-gguf-readahead-{number}"))
                    .spawn(move || Self::work(&shared));
                if spawned.is_err() {
                    // No thread, no read-ahead: the reads that wait on nothing find the span empty.
                    break;
                }
            }
        }
        drop(state);
        shared.work.notify_all();
        true
    }

    /// Drops `entry`'s buffers into the pool and has its readers fall back to the mapping.
    fn evict(state: &mut State, entry: &Arc<Entry>, budget: u64) {
        entry.evicted.store(true, Ordering::Release);
        let mut slots = entry.state.lock().unwrap();
        for slot in slots.iter_mut() {
            if let Slot::Ready(block) = std::mem::replace(slot, Slot::Gone) {
                // The buffer returns to the pool unless a reader is still copying out of it.
                if let Ok(block) = Arc::try_unwrap(block)
                    && (state.pool.len() as u64 + 1) * entry.chunk <= budget
                {
                    state.pool.push(block.bytes);
                }
            }
        }
        entry.arrived.notify_all();
    }

    fn work(shared: &Arc<Shared>) {
        loop {
            let (entry, index, spare) = {
                let mut state = shared.state.lock().unwrap();
                loop {
                    if state.shutdown {
                        return;
                    }
                    let mut found = None;
                    while let Some(front) = state.queue.front() {
                        if front.is_evicted() {
                            state.queue.pop_front();
                            continue;
                        }
                        let index = front.claimed.fetch_add(1, Ordering::AcqRel);
                        if index >= front.chunks() {
                            state.queue.pop_front();
                            continue;
                        }
                        found = Some((front.clone(), index));
                        break;
                    }
                    if let Some((entry, index)) = found {
                        break (entry, index, state.pool.pop());
                    }
                    state = shared.work.wait(state).unwrap();
                }
            };
            let buffer = spare.unwrap_or_else(|| new_buffer(entry.chunk));
            let (buffer, read) = entry.read_block(index, buffer);
            let mut slots = entry.state.lock().unwrap();
            let evicted = entry.is_evicted();
            match (read, evicted) {
                (Some(len), false) => {
                    let offset = buffer.as_ptr().align_offset(ALIGN as usize);
                    slots[index] = Slot::Ready(Arc::new(Block {
                        bytes: buffer,
                        offset,
                        len,
                    }));
                }
                (None, false) => slots[index] = Slot::Failed,
                (_, true) => {
                    // The span was evicted while this block was being read: the buffer is free.
                    drop(slots);
                    let mut state = shared.state.lock().unwrap();
                    if (state.pool.len() as u64 + 1) * entry.chunk <= shared.config.budget {
                        state.pool.push(buffer);
                    }
                    continue;
                }
            }
            entry.arrived.notify_all();
        }
    }
}

/// Opens `path` for direct reads, or `None` when the file system does not allow them.
pub(crate) fn open_direct(path: &std::path::Path) -> Option<Arc<File>> {
    rustix::fs::open(
        path,
        rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::DIRECT | rustix::fs::OFlags::CLOEXEC,
        rustix::fs::Mode::empty(),
    )
    .ok()
    .map(|descriptor| Arc::new(File::from(descriptor)))
}

/// Sorts `spans` and joins those closer than [`SPAN_GAP`].
pub(crate) fn coalesce(mut spans: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    spans.sort_unstable();
    let mut joined: Vec<(u64, u64)> = Vec::new();
    for (offset, length) in spans {
        let end = offset + length;
        match joined.last_mut() {
            Some((last_offset, last_length))
                if offset <= *last_offset + *last_length + SPAN_GAP =>
            {
                *last_length = (*last_offset + *last_length).max(end) - *last_offset;
            }
            _ => joined.push((offset, length)),
        }
    }
    joined
}

/// The read-ahead of one mapped file: the spans of it held, and the direct descriptor reading them.
#[derive(Debug)]
pub(crate) struct Ahead {
    ring: Arc<Ring>,
    path: std::path::PathBuf,
    file: OnceLock<Option<Arc<File>>>,
    entries: std::sync::RwLock<Vec<Arc<Entry>>>,
}

impl Ahead {
    pub(crate) fn new(ring: Arc<Ring>, path: std::path::PathBuf) -> Self {
        Self {
            ring,
            path,
            file: OnceLock::new(),
            entries: std::sync::RwLock::new(Vec::new()),
        }
    }

    /// Has the file's bytes `from..from + length` read ahead; `false` when they will not be (the
    /// caller then hints them to the kernel as before).
    pub(crate) fn submit(&self, from: u64, length: u64) -> bool {
        let Some(file) = self.file.get_or_init(|| open_direct(&self.path)).clone() else {
            return false;
        };
        let to = from + length;
        if self
            .entries
            .read()
            .unwrap()
            .iter()
            .any(|entry| entry.covers(from, to))
        {
            return true;
        }
        let entry = Arc::new(Entry::new(file, from, to, self.ring.chunk()));
        if !self.ring.submit(&entry) {
            return false;
        }
        let mut entries = self.entries.write().unwrap();
        entries.retain(|held| !held.is_evicted());
        entries.push(entry);
        true
    }

    /// Copies the file's bytes `from..from + out.len()` out of the spans held; `false` when they
    /// do not hold them.
    pub(crate) fn read(&self, from: u64, out: &mut [u8]) -> bool {
        let to = from + out.len() as u64;
        let entry = self
            .entries
            .read()
            .unwrap()
            .iter()
            .find(|entry| entry.covers(from, to))
            .cloned();
        match entry {
            Some(entry) if entry.copy_to(from, out) => {
                self.ring.count_served(out.len());
                true
            }
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pool is filled with the budget's worth of buffers before any read asks for one, and
    /// no more than that, however often it is asked.
    #[test]
    fn the_pool_is_filled_up_to_the_budget_and_no_further() {
        let ring = Ring::new(Config {
            budget: 64 << 20,
            threads: 1,
            chunk: 8 << 20,
        });
        Ring::prefault(&ring.shared);
        assert_eq!(ring.shared.state.lock().unwrap().pool.len(), 8);
        Ring::prefault(&ring.shared);
        assert_eq!(ring.shared.state.lock().unwrap().pool.len(), 8);
    }

    /// A ring that is shutting down takes no buffers.
    #[test]
    fn a_ring_shutting_down_takes_no_buffers() {
        let ring = Ring::new(Config {
            budget: 64 << 20,
            threads: 1,
            chunk: 8 << 20,
        });
        ring.shared.state.lock().unwrap().shutdown = true;
        Ring::prefault(&ring.shared);
        assert!(ring.shared.state.lock().unwrap().pool.is_empty());
    }
}
