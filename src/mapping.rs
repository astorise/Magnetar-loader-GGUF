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
        // The routed experts are read a whole expert at a time, in an order the kernel cannot
        // see; the n-gram table's rows are read at random and keep the default.
        #[cfg(unix)]
        if sequential_experts() && identity.contains("experts") {
            let _ = map.advise_range(memmap2::Advice::Sequential, start, len);
        }
        Ok(Self {
            map,
            #[cfg(unix)]
            file,
            start,
            len,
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
        out.copy_from_slice(&self.map[self.start + span.0..self.start + span.1]);
        Ok(())
    }

    fn prefetch(&self, spans: &[(u64, u64)]) {
        // A hint: it never blocks, and a failure only means no read-ahead.
        #[cfg(unix)]
        for &(offset, length) in spans {
            let span = usize::try_from(offset)
                .ok()
                .zip(usize::try_from(length).ok())
                .filter(|(offset, length)| {
                    offset
                        .checked_add(*length)
                        .is_some_and(|end| end <= self.len)
                });
            if let Some((offset, length)) = span {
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
}
