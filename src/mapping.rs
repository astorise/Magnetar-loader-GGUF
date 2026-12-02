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

/// From this many bytes a read is one `pread` of the file instead of a copy out of the
/// mapping: a copy faults the pages in a few at a time (the kernel reads ahead a few
/// dozen kilobytes per fault), where one request the size of an expert (1.2 to 1.5 MB)
/// lets the storage work at its sequential speed.
#[cfg(unix)]
const PREAD_FROM_BYTES: usize = 128 << 10;

/// A byte range of one file, mapped read-only.
#[derive(Debug)]
pub(crate) struct FileMapping {
    map: Mmap,
    /// The same file, for the large reads that go through `pread`.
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
        Ok(Self {
            map,
            #[cfg(unix)]
            file,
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
        #[cfg(unix)]
        if out.len() >= PREAD_FROM_BYTES {
            use std::os::unix::fs::FileExt;
            return self
                .file
                .read_exact_at(out, (self.start + span.0) as u64)
                .map_err(|error| ProductionIngestionError::PayloadUnavailable {
                    identity: format!("mapped payload: {error}"),
                });
        }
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

    /// A read of any length returns the file's bytes: the small ones copied out of the
    /// mapping, those of `PREAD_FROM_BYTES` or more through `pread`, at the start, in
    /// the middle and at the end of the range, which starts past the file's beginning.
    #[test]
    fn reads_agree_whether_they_go_through_the_mapping_or_pread() {
        let bytes: Vec<u8> = (0..1_500_000u32)
            .map(|index| (index.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        file.flush().unwrap();
        let (start, length) = (1_000usize, 1_200_000usize);
        let mapping =
            FileMapping::open(file.path(), start as u64, length as u64, "the table").unwrap();
        assert_eq!(mapping.len(), length as u64);
        for (offset, count) in [
            (0usize, 16usize),
            (7, 4_096),
            (0, 131_071),
            (0, 131_072),
            (12_345, 300_000),
            (length - 1_310_720.min(length), 1_310_720.min(length)),
            (length - 5, 5),
            (length - 200_000, 200_000),
        ] {
            let mut out = vec![0u8; count];
            mapping.read_at(offset as u64, &mut out).unwrap();
            assert_eq!(
                out,
                bytes[start + offset..start + offset + count],
                "{count} bytes at {offset}"
            );
        }
        // Past the range is refused, whichever way the read would go.
        for (offset, count) in [(length as u64 - 3, 4usize), (length as u64 - 100, 200_000)] {
            let mut out = vec![0u8; count];
            assert!(mapping.read_at(offset, &mut out).is_err());
        }
    }
}
