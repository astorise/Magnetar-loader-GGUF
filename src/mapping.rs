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
use std::{fs::File, path::Path};

/// Bytes hashed at a time when a mapping's digest is verified: the table is
/// read once, in blocks, never held.
const DIGEST_CHUNK: usize = 1 << 20;

fn out_of_bounds(identity: &str) -> ProductionIngestionError {
    ProductionIngestionError::PayloadOutOfBounds {
        identity: identity.to_string(),
    }
}

/// Whether the pages of a verified payload are dropped from the page cache
/// (`MAGNETAR_GGUF_DROP_VERIFIED=1`): the load's digest check reads every tensor of every file
/// once, and on a machine whose memory holds less than the files it leaves the page cache with
/// the last of them (the n-gram table's 28 GB) and no expert.
pub(crate) fn drop_verified() -> bool {
    static DROP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DROP.get_or_init(|| std::env::var("MAGNETAR_GGUF_DROP_VERIFIED").as_deref() == Ok("1"))
}

/// The advice given to the mapped experts (`MAGNETAR_GGUF_MAP_ADVICE=sequential`): when the
/// experts are much larger than the page cache the kernel can stop reading ahead on a mapping,
/// and each fault then reads one 4 KiB page; `MADV_SEQUENTIAL` has it read the drive's window.
fn sequential_experts() -> bool {
    static SEQUENTIAL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SEQUENTIAL
        .get_or_init(|| std::env::var("MAGNETAR_GGUF_MAP_ADVICE").as_deref() == Ok("sequential"))
}

/// A byte range of one file, mapped read-only.
#[derive(Debug)]
pub(crate) struct FileMapping {
    map: Mmap,
    /// The same file, for dropping verified pages from the page cache.
    #[cfg(unix)]
    file: File,
    start: usize,
    len: usize,
    /// The experts' spans read ahead with direct reads (`MAGNETAR_GGUF_READAHEAD_BYTES`).
    #[cfg(target_os = "linux")]
    ahead: Option<crate::readahead::Ahead>,
}

impl FileMapping {
    /// Maps `length` bytes at `start` of the file at `path`.
    pub(crate) fn open(
        path: &Path,
        start: u64,
        length: u64,
        identity: &str,
    ) -> Result<Self, ProductionIngestionError> {
        #[cfg(target_os = "linux")]
        let ring = crate::readahead::Ring::global();
        #[cfg(not(target_os = "linux"))]
        let ring = None::<()>;
        Self::open_with(path, start, length, identity, ring)
    }

    /// [`FileMapping::open`] with the read-ahead `ring` it uses for the experts' tables (none:
    /// the mapping alone).
    #[allow(unsafe_code)]
    pub(crate) fn open_with(
        path: &Path,
        start: u64,
        length: u64,
        identity: &str,
        #[cfg(target_os = "linux")] ring: Option<std::sync::Arc<crate::readahead::Ring>>,
        #[cfg(not(target_os = "linux"))] _ring: Option<()>,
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
        // The routed experts are read a whole expert at a time, in an order the kernel cannot
        // see; the n-gram table's rows are read at random and keep the default.
        #[cfg(unix)]
        if sequential_experts() && identity.contains("experts") {
            let _ = map.advise_range(memmap2::Advice::Sequential, start, len);
        }
        // Only the routed experts' tables are read ahead: the n-gram table's rows are read at
        // random, a few at a time.
        #[cfg(target_os = "linux")]
        let ahead = ring
            .filter(|_| identity.contains("experts"))
            .map(|ring| crate::readahead::Ahead::new(ring, path.to_path_buf()));
        Ok(Self {
            map,
            #[cfg(unix)]
            file,
            start,
            len,
            #[cfg(target_os = "linux")]
            ahead,
        })
    }

    /// Drops this payload's pages from the page cache: unmaps them from this process first
    /// (a mapped page is not dropped), then asks the kernel to forget them. A hint: a
    /// failure leaves the pages where they are.
    #[cfg(unix)]
    #[allow(unsafe_code)]
    pub(crate) fn drop_cached(&self) {
        // SAFETY: a read-only shared mapping of a file: `MADV_DONTNEED` only unmaps its pages,
        // which fault back in from the file the next time they are read.
        let _ = unsafe {
            self.map.unchecked_advise_range(
                memmap2::UncheckedAdvice::DontNeed,
                self.start,
                self.len,
            )
        };
        let _ = rustix::fs::fadvise(
            &self.file,
            self.start as u64,
            std::num::NonZeroU64::new(self.len as u64),
            rustix::fs::Advice::DontNeed,
        );
    }

    #[cfg(not(unix))]
    pub(crate) fn drop_cached(&self) {}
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
        #[cfg(target_os = "linux")]
        if let Some(ahead) = &self.ahead
            && ahead.read((self.start + span.0) as u64, out)
        {
            return Ok(());
        }
        out.copy_from_slice(&self.map[self.start + span.0..self.start + span.1]);
        Ok(())
    }

    fn prefetch(&self, spans: &[(u64, u64)]) {
        // A hint: it never blocks, and a failure only means no read-ahead.
        let in_range = |&(offset, length): &(u64, u64)| {
            usize::try_from(offset)
                .ok()
                .zip(usize::try_from(length).ok())
                .filter(|(offset, length)| {
                    offset
                        .checked_add(*length)
                        .is_some_and(|end| end <= self.len)
                })
        };
        // The runs long enough to be worth direct reads go to the read-ahead; the rest, and
        // every run it declines, are hinted to the kernel.
        #[cfg(target_os = "linux")]
        if let Some(ahead) = &self.ahead {
            let runs = crate::readahead::coalesce(
                spans
                    .iter()
                    .filter_map(in_range)
                    .map(|(offset, length)| (offset as u64, length as u64))
                    .collect(),
            );
            for (offset, length) in runs {
                if length >= crate::readahead::MIN_SPAN
                    && ahead.submit(self.start as u64 + offset, length)
                {
                    continue;
                }
                let _ = self.map.advise_range(
                    memmap2::Advice::WillNeed,
                    self.start + offset as usize,
                    length as usize,
                );
            }
            return;
        }
        #[cfg(unix)]
        for span in spans {
            if let Some((offset, length)) = in_range(span) {
                let _ =
                    self.map
                        .advise_range(memmap2::Advice::WillNeed, self.start + offset, length);
            }
        }
        #[cfg(not(unix))]
        let _ = (spans, in_range);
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

    /// Dropping a payload's pages from the page cache leaves its bytes as they were: the next
    /// read faults them in from the file again.
    #[test]
    fn a_payload_read_after_its_pages_were_dropped_is_unchanged() {
        let bytes: Vec<u8> = (0..3_000_000u32)
            .map(|index| (index.wrapping_mul(2_654_435_761) >> 11) as u8)
            .collect();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        file.flush().unwrap();
        let (start, length) = (4_096usize, 2_000_000usize);
        let mapping =
            FileMapping::open(file.path(), start as u64, length as u64, "the table").unwrap();
        let mut whole = vec![0u8; length];
        mapping.read_at(0, &mut whole).unwrap();
        assert_eq!(whole, bytes[start..start + length]);
        mapping.drop_cached();
        let mut again = vec![0u8; length];
        mapping.read_at(0, &mut again).unwrap();
        assert_eq!(again, whole);
    }

    #[cfg(target_os = "linux")]
    mod read_ahead {
        use super::*;
        use crate::readahead::{Config, Ring, coalesce, open_direct};
        use std::sync::Arc;

        const EXPERTS: &str = "model.layers.3.mlp.experts.up_proj.weight";

        fn pattern(length: usize) -> Vec<u8> {
            (0..length as u64)
                .map(|index| (index.wrapping_mul(2_654_435_761) >> 11) as u8)
                .collect()
        }

        /// A file of `bytes` on a file system that allows direct reads if one is at hand, and
        /// whether it does (a temporary directory is often a `tmpfs`, which does not).
        fn file_with(bytes: &[u8]) -> (tempfile::NamedTempFile, bool) {
            for candidate in [
                tempfile::NamedTempFile::new_in("."),
                tempfile::NamedTempFile::new(),
            ] {
                let Ok(mut file) = candidate else { continue };
                file.write_all(bytes).unwrap();
                file.flush().unwrap();
                if open_direct(file.path()).is_some() {
                    return (file, true);
                }
            }
            let mut file = tempfile::NamedTempFile::new().unwrap();
            file.write_all(bytes).unwrap();
            file.flush().unwrap();
            (file, false)
        }

        fn ring(budget: u64, chunk: u64) -> Arc<Ring> {
            Arc::new(Ring::new(Config {
                budget,
                threads: 2,
                chunk,
            }))
        }

        /// The hint the arena makes for a table: one span an expert, side by side.
        fn expert_spans(first: u64, experts: u64, size: u64) -> Vec<(u64, u64)> {
            (0..experts)
                .map(|index| (first + index * size, size))
                .collect()
        }

        /// Whatever way the reads are served, the bytes are the file's: a table hinted whole, read
        /// back by experts that cross the blocks' edges, unaligned, and up to the file's last byte.
        #[test]
        fn a_table_read_ahead_reads_back_the_files_bytes() {
            let bytes = pattern(40 * 1024 * 1024 + 777);
            let (file, direct) = file_with(&bytes);
            let ring = ring(64 << 20, 256 << 10);
            // The table starts off a page boundary and runs to the end of the file.
            let start = 5_001u64;
            let length = bytes.len() as u64 - start;
            let mapping =
                FileMapping::open_with(file.path(), start, length, EXPERTS, Some(ring.clone()))
                    .unwrap();
            mapping.prefetch(&expert_spans(0, 128, length / 128));
            let size = length as usize / 128;
            let mut out = vec![0u8; size];
            for expert in [0usize, 1, 17, 63, 64, 126, 127] {
                mapping.read_at((expert * size) as u64, &mut out).unwrap();
                let from = start as usize + expert * size;
                assert_eq!(out, bytes[from..from + size], "expert {expert}");
            }
            // The last bytes of the file, which no whole block holds.
            let mut tail = vec![0u8; 3_000];
            mapping.read_at(length - 3_000, &mut tail).unwrap();
            assert_eq!(tail, bytes[bytes.len() - 3_000..]);
            // The table whole.
            let mut whole = vec![0u8; length as usize];
            mapping.read_at(0, &mut whole).unwrap();
            assert_eq!(whole, bytes[start as usize..]);
            if direct {
                assert!(ring.served() > 0, "the direct reads served nothing");
            } else {
                assert_eq!(ring.served(), 0);
            }
        }

        /// A span the budget cannot hold and spans it evicts are served by the mapping, byte for
        /// byte the same.
        #[test]
        fn spans_beyond_the_budget_are_served_by_the_mapping() {
            let bytes = pattern(48 * 1024 * 1024);
            let (file, _) = file_with(&bytes);
            // Room for one 10 MiB span at a time.
            let ring = ring(12 << 20, 1 << 20);
            let mapping = FileMapping::open_with(
                file.path(),
                0,
                bytes.len() as u64,
                EXPERTS,
                Some(ring.clone()),
            )
            .unwrap();
            let span = 10 << 20;
            for first in 0..4u64 {
                mapping.prefetch(&[(first * span, span)]);
            }
            // A span larger than the whole budget.
            mapping.prefetch(&[(0, 20 << 20)]);
            let mut out = vec![0u8; 1 << 20];
            for at in [0u64, 3 << 20, 10 << 20, 25 << 20, 39 << 20, 47 << 20] {
                mapping.read_at(at, &mut out).unwrap();
                assert_eq!(out, bytes[at as usize..at as usize + out.len()], "at {at}");
            }
        }

        /// Short hints and the tables that are not experts are left to the kernel's hints and the
        /// mapping: the read-ahead serves none of them.
        #[test]
        fn short_hints_and_other_tables_are_not_read_ahead() {
            let bytes = pattern(24 * 1024 * 1024);
            let (file, _) = file_with(&bytes);
            let ring = ring(64 << 20, 1 << 20);
            let experts = FileMapping::open_with(
                file.path(),
                0,
                bytes.len() as u64,
                EXPERTS,
                Some(ring.clone()),
            )
            .unwrap();
            // Four experts of a layer's misses, 2 MiB apart: no run reaches 8 MiB.
            experts.prefetch(&[(0, 600 << 10), (4 << 20, 600 << 10), (9 << 20, 600 << 10)]);
            let other = FileMapping::open_with(
                file.path(),
                0,
                bytes.len() as u64,
                "model.embed_tokens.weight",
                Some(ring.clone()),
            )
            .unwrap();
            other.prefetch(&[(0, 16 << 20)]);
            let mut out = vec![0u8; 600 << 10];
            experts.read_at(0, &mut out).unwrap();
            other.read_at(1 << 20, &mut out).unwrap();
            assert_eq!(out, bytes[1 << 20..(1 << 20) + out.len()]);
            assert_eq!(ring.served(), 0);
        }

        /// Readers on many threads, with spans evicted under them, still read the file's bytes.
        #[test]
        fn readers_on_many_threads_read_the_files_bytes_while_spans_are_evicted() {
            let bytes = Arc::new(pattern(64 * 1024 * 1024));
            let (file, _) = file_with(&bytes);
            let ring = ring(24 << 20, 512 << 10);
            let mapping = Arc::new(
                FileMapping::open_with(
                    file.path(),
                    0,
                    bytes.len() as u64,
                    EXPERTS,
                    Some(ring.clone()),
                )
                .unwrap(),
            );
            let readers: Vec<_> = (0..8u64)
                .map(|number| {
                    let (mapping, bytes) = (mapping.clone(), bytes.clone());
                    std::thread::spawn(move || {
                        let mut out = vec![0u8; 300 << 10];
                        for round in 0..24u64 {
                            let layer = (round + number) % 6;
                            mapping.prefetch(&[(layer * (10 << 20), 10 << 20)]);
                            for expert in 0..8u64 {
                                let at = layer * (10 << 20) + expert * (1 << 20) + number * 1_000;
                                mapping.read_at(at, &mut out).unwrap();
                                assert_eq!(out, bytes[at as usize..at as usize + out.len()]);
                            }
                        }
                    })
                })
                .collect();
            for reader in readers {
                reader.join().unwrap();
            }
        }

        #[test]
        fn hinted_experts_side_by_side_are_one_run() {
            let runs = coalesce(expert_spans(1_000, 4, 600_000));
            assert_eq!(runs, vec![(1_000, 2_400_000)]);
            // A gap past a megabyte starts another; the unsorted and the overlapping are joined.
            let runs = coalesce(vec![
                (5_000_000, 100),
                (0, 100),
                (50, 100),
                (3_000_000, 100),
            ]);
            assert_eq!(runs, vec![(0, 150), (3_000_000, 100), (5_000_000, 100)]);
        }
    }
}
