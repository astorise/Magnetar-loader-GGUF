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

/// Bytes of the experts' pages the page cache keeps (`MAGNETAR_GGUF_RETAIN_EXPERT_BYTES`; unset
/// or `0`, none). A prompt reads every layer's experts once, in order: when the experts are
/// larger than the page cache the kernel's least-recently-used order has dropped each page by
/// the time the next prompt comes round to it, and every prompt reads them all from the drive
/// (29 GB at 1.3 GB/s, the whole of a 4K prompt's 28 s on the CI runner). The first mappings
/// opened (the load's digest check reads them, so their pages are cached already) up to this
/// many bytes keep their pages; the others drop each expert's pages as soon as it is read, so
/// they do not push the kept ones out.
fn retain_budget() -> u64 {
    static BUDGET: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        std::env::var("MAGNETAR_GGUF_RETAIN_EXPERT_BYTES")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// The bytes of experts' mappings that keep their pages so far.
static RETAINED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What a mapping of `length` bytes of `identity` does with its pages once they are read, given
/// the `budget` of bytes that keep theirs and the `retained` bytes that do so far.
fn choose_pages(
    identity: &str,
    length: u64,
    budget: u64,
    retained: &std::sync::atomic::AtomicU64,
) -> Pages {
    use std::sync::atomic::Ordering::Relaxed;
    if budget == 0 || !identity.contains("experts") {
        return Pages::Default;
    }
    let claimed = retained.try_update(Relaxed, Relaxed, |held| {
        held.checked_add(length).filter(|total| *total <= budget)
    });
    if claimed.is_ok() {
        Pages::Kept
    } else {
        Pages::Dropped
    }
}

/// What an experts' mapping does with its pages once they are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pages {
    /// Left to the kernel (the default, and every mapping that is not an experts' one).
    Default,
    /// Kept: the experts that come first (see [`retain_budget`]).
    Kept,
    /// Dropped from the page cache as soon as they are read.
    Dropped,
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
    pages: Pages,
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
        let pages = choose_pages(identity, len as u64, retain_budget(), &RETAINED);
        Ok(Self {
            map,
            #[cfg(unix)]
            file,
            start,
            len,
            pages,
        })
    }

    /// What this mapping does with its pages once they are read.
    pub(crate) fn pages(&self) -> Pages {
        self.pages
    }

    /// Drops the pages that lie wholly inside `from..to` (offsets in the payload) from the page
    /// cache, as [`Self::drop_cached`] does for all of it.
    #[cfg(unix)]
    #[allow(unsafe_code)]
    fn drop_span(&self, from: usize, to: usize) {
        let page = rustix::param::page_size();
        let from = (self.start + from).next_multiple_of(page);
        let to = (self.start + to) / page * page;
        if to <= from {
            return;
        }
        // SAFETY: a read-only shared mapping of a file: `MADV_DONTNEED` only unmaps its pages,
        // which fault back in from the file the next time they are read.
        let _ = unsafe {
            self.map
                .unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, from, to - from)
        };
        let _ = rustix::fs::fadvise(
            &self.file,
            from as u64,
            std::num::NonZeroU64::new((to - from) as u64),
            rustix::fs::Advice::DontNeed,
        );
    }

    #[cfg(not(unix))]
    fn drop_span(&self, _from: usize, _to: usize) {}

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
        if self.pages == Pages::Dropped {
            self.drop_span(span.0, span.1);
        }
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

    /// The experts that come first keep their pages, up to the budget; the rest drop theirs; what
    /// is not an experts' tensor, or with no budget, is left to the kernel.
    #[test]
    fn experts_keep_their_pages_up_to_the_budget_and_the_rest_drop_theirs() {
        let retained = std::sync::atomic::AtomicU64::new(0);
        let choose = |identity: &str, length: u64, budget: u64| {
            choose_pages(identity, length, budget, &retained)
        };
        assert_eq!(
            choose("model.layers.0.mlp.experts.gate_proj.weight", 100, 0),
            Pages::Default
        );
        assert_eq!(choose("token_embd.weight", 100, 250), Pages::Default);
        assert_eq!(
            choose("model.layers.0.mlp.experts.gate_proj.weight", 100, 250),
            Pages::Kept
        );
        assert_eq!(
            choose("model.layers.0.mlp.experts.up_proj.weight", 100, 250),
            Pages::Kept
        );
        // 50 bytes are left: a tensor of 100 does not fit, one of 50 does.
        assert_eq!(
            choose("model.layers.0.mlp.experts.down_proj.weight", 100, 250),
            Pages::Dropped
        );
        assert_eq!(
            choose("model.layers.1.mlp.experts.gate_proj.weight", 50, 250),
            Pages::Kept
        );
        assert_eq!(
            choose("model.layers.1.mlp.experts.up_proj.weight", 1, 250),
            Pages::Dropped
        );
    }

    /// An experts' payload whose pages are dropped as it is read gives the same bytes, read in
    /// pieces that begin and end inside pages, and again.
    #[test]
    fn a_payload_that_drops_its_pages_as_it_is_read_is_unchanged() {
        let bytes: Vec<u8> = (0..3_000_000u32)
            .map(|index| (index.wrapping_mul(2_654_435_761) >> 11) as u8)
            .collect();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        file.flush().unwrap();
        let (start, length) = (4_100usize, 2_000_000usize);
        let mut mapping =
            FileMapping::open(file.path(), start as u64, length as u64, "the table").unwrap();
        mapping.pages = Pages::Dropped;
        for _ in 0..2 {
            for (from, to) in [
                (0, 1),
                (1, 5_000),
                (4_090, 70_000),
                (70_000, 70_000),
                (70_000, length),
            ] {
                let mut part = vec![0u8; to - from];
                mapping.read_at(from as u64, &mut part).unwrap();
                assert_eq!(part, bytes[start + from..start + to], "{from}..{to}");
            }
        }
    }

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
