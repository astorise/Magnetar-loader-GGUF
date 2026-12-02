//! Read-only mappings of weight ranges (`support-qwen38-flash-next` task 4.4,
//! design D8), as `loaders/huggingface` makes them for Safetensors.
//!
//! A table too large to hold, such as Qwen4-Exp's n-gram embedding table (28.8
//! GB in the second file of the ISTA-DASLab export), is never read whole: the
//! Runtime asks this source for a [`MappedPayload`] and copies out the few
//! rows a step names. The mapping belongs to this crate, which already owns
//! the files: the Runtime never sees a path, a handle or a pointer, and has no
//! `unsafe`.
//!
//! This module holds the crate's only `unsafe` code: the memory map itself.

use magnetar_runtime::model::ModelDigest;
use magnetar_runtime::production_model_ingestion::{MappedPayload, ProductionIngestionError};
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::{fs::File, path::Path};

/// Bytes hashed at a time when a mapping's digest is verified: the table is
/// read once, in blocks, never held.
const DIGEST_CHUNK: usize = 1 << 20;

fn out_of_bounds(identity: &str) -> ProductionIngestionError {
    ProductionIngestionError::PayloadOutOfBounds {
        identity: identity.to_string(),
    }
}

/// Threads that read the spans a large hint names, in the background.
#[cfg(unix)]
const PREFETCH_THREADS: usize = 8;

/// From this many spans a hint is read by the background threads (one request the size of
/// a span each, several in flight at once): `madvise(WILLNEED)` on each of a layer's
/// 1,500 experts left the storage reading them as it pleased, and a 4K-token prompt's
/// reads gained nothing from hints given two layers ahead (runs 46850353188, 46861274306).
/// A few spans (a decode step's) keep the `madvise`.
#[cfg(unix)]
const PREFETCH_BACKGROUND_FROM: usize = 32;

/// A span of a file to read into the page cache.
#[cfg(unix)]
type PrefetchJob = (Arc<File>, u64, usize);

/// The sender of the background readers, started at the first large hint.
#[cfg(unix)]
fn prefetcher() -> &'static mpsc::Sender<PrefetchJob> {
    use std::os::unix::fs::FileExt;
    static PREFETCHER: OnceLock<mpsc::Sender<PrefetchJob>> = OnceLock::new();
    PREFETCHER.get_or_init(|| {
        let (sender, receiver) = mpsc::channel::<PrefetchJob>();
        let receiver = Arc::new(Mutex::new(receiver));
        for _ in 0..PREFETCH_THREADS {
            let receiver = Arc::clone(&receiver);
            // A reader that cannot start only means fewer readers.
            let _ = std::thread::Builder::new()
                .name("gguf-prefetch".into())
                .spawn(move || {
                    let mut scratch: Vec<u8> = Vec::new();
                    loop {
                        let job = receiver.lock().ok().and_then(|queue| queue.recv().ok());
                        let Some((file, offset, length)) = job else {
                            return;
                        };
                        scratch.resize(length, 0);
                        // A hint: a failed read is read again when it is needed.
                        let _ = file.read_exact_at(&mut scratch, offset);
                    }
                });
        }
        sender
    })
}

/// A byte range of one file, mapped read-only.
#[derive(Debug)]
pub(crate) struct FileMapping {
    map: Mmap,
    /// The same file, for the reads that fill the page cache in the background.
    #[cfg(unix)]
    file: Arc<File>,
    start: usize,
    len: usize,
}

impl FileMapping {
    /// Maps `length` bytes at `start` of the file at `path`.
    #[allow(unsafe_code)]
    pub(crate) fn open(
        path: &Path,
        start: u64,
        length: u64,
        identity: &str,
    ) -> Result<Self, ProductionIngestionError> {
        let unavailable = |error: std::io::Error| ProductionIngestionError::PayloadUnavailable {
            identity: format!("{identity}: {error}"),
        };
        let file = File::open(path).map_err(unavailable)?;
        // SAFETY: the file is opened read-only and the mapping is never
        // written through. The one way to break a read-only mapping is for
        // another process to truncate the file while it is mapped (a read
        // past the new end is a bus error), which is the same race any
        // reader of a weight file has with a writer replacing it under it;
        // the weight files of an authorized bundle are not modified while a
        // model is loaded.
        let map = unsafe { Mmap::map(&file) }.map_err(unavailable)?;
        let range = usize::try_from(start)
            .ok()
            .zip(usize::try_from(length).ok())
            .filter(|(start, length)| {
                start
                    .checked_add(*length)
                    .is_some_and(|end| end <= map.len())
            });
        let Some((start, len)) = range else {
            return Err(out_of_bounds(identity));
        };
        Ok(Self {
            map,
            #[cfg(unix)]
            file: Arc::new(file),
            start,
            len,
        })
    }
}

impl MappedPayload for FileMapping {
    fn len(&self) -> u64 {
        self.len as u64
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), ProductionIngestionError> {
        let span = usize::try_from(offset)
            .ok()
            .and_then(|offset| Some((offset, offset.checked_add(out.len())?)))
            .filter(|&(_, end)| end <= self.len)
            .ok_or_else(|| out_of_bounds("mapped payload"))?;
        out.copy_from_slice(&self.map[self.start + span.0..self.start + span.1]);
        Ok(())
    }

    fn prefetch(&self, spans: &[(u64, u64)]) {
        // A hint: it never blocks, and a failure only means no read-ahead.
        #[cfg(unix)]
        {
            let inside = |&(offset, length): &(u64, u64)| {
                usize::try_from(offset)
                    .ok()
                    .zip(usize::try_from(length).ok())
                    .filter(|(offset, length)| {
                        offset
                            .checked_add(*length)
                            .is_some_and(|end| end <= self.len)
                    })
            };
            if spans.len() >= PREFETCH_BACKGROUND_FROM {
                let sender = prefetcher();
                for (offset, length) in spans.iter().filter_map(inside) {
                    let _ =
                        sender.send((Arc::clone(&self.file), (self.start + offset) as u64, length));
                }
                return;
            }
            for (offset, length) in spans.iter().filter_map(inside) {
                let _ =
                    self.map
                        .advise_range(memmap2::Advice::WillNeed, self.start + offset, length);
            }
        }
        #[cfg(not(unix))]
        let _ = spans;
    }
}

/// Checks `mapping` against the digest its range declares, hashing it in
/// blocks of [`DIGEST_CHUNK`] bytes: the same check
/// [`ModelDigest::verify_bytes`] makes of bytes held whole.
pub(crate) fn verify_digest(
    mapping: &dyn MappedPayload,
    expected: &ModelDigest,
    identity: &str,
) -> Result<(), ProductionIngestionError> {
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; DIGEST_CHUNK.min(mapping.len() as usize)];
    let mut offset = 0u64;
    while offset < mapping.len() {
        let take = (mapping.len() - offset).min(buffer.len() as u64) as usize;
        mapping.read_at(offset, &mut buffer[..take])?;
        hasher.update(&buffer[..take]);
        offset += take as u64;
    }
    let hex: String = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let computed = ModelDigest {
        algorithm: "sha256".into(),
        value: format!("sha256:{hex}"),
    };
    if &computed == expected {
        Ok(())
    } else {
        Err(ProductionIngestionError::IntegrityMismatch {
            identity: format!(
                "{identity}: declared {}, computed {}",
                expected.value, computed.value
            ),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A large hint is read in the background without disturbing the mapping: spans inside
    /// the range, past it and overlapping are all accepted, and a read after it returns the
    /// file's bytes.
    #[test]
    fn a_large_hint_is_read_in_the_background_and_reads_still_agree() {
        let bytes: Vec<u8> = (0..4_000_000u32)
            .map(|index| (index.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        file.flush().unwrap();
        let (start, length) = (1_000usize, 3_000_000usize);
        let mapping =
            FileMapping::open(file.path(), start as u64, length as u64, "the table").unwrap();
        let mut spans: Vec<(u64, u64)> = (0..200).map(|i| (i * 10_000, 40_000)).collect();
        spans.push((length as u64 - 10, 100)); // past the range: ignored
        spans.push((u64::MAX - 5, 10)); // overflowing: ignored
        mapping.prefetch(&spans);
        // A few spans keep the madvise.
        mapping.prefetch(&spans[..3]);
        std::thread::sleep(std::time::Duration::from_millis(50));
        for (offset, count) in [(0usize, 16usize), (12_345, 300_000), (length - 5, 5)] {
            let mut out = vec![0u8; count];
            mapping.read_at(offset as u64, &mut out).unwrap();
            assert_eq!(out, bytes[start + offset..start + offset + count]);
        }
    }
}
