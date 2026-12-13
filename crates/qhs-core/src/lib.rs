//! Foundation shared by every crate of the `qhs` engine.
//!
//! * [`error`] — the error taxonomy every stage reports through.
//! * [`profile`] — the [`EngineProfile`] precision/speed trade-off.
//! * [`lang`] — the [`Iso639_1`] and [`NllbLangCode`] language identifiers and
//!   the table that maps between them.
//! * [`blake3`] — the pure-Rust BLAKE3 hasher used for job keys.
//! * [`job`] — the BLAKE3 [`JobKey`](job::JobKey) that names a job's checkpoint
//!   directory.
//! * [`paths`] — the XDG directories `qhs` stores its state in.
//! * [`wal`] — the append-only `wal.jsonl` checkpoint log.
//! * [`contracts`] — the data types exchanged between the pipeline stages.
//! * [`threading`] — the physical-core worker pool helper.

#![forbid(unsafe_code)]

pub mod blake3;
pub mod contracts;
pub mod error;
pub mod job;
pub mod lang;
pub mod paths;
pub mod profile;
pub mod threading;
pub mod time;
pub mod wal;

pub use error::{Error, Result};
pub use lang::{Iso639_1, NllbLangCode, Script};
pub use profile::EngineProfile;
pub use time::{RationalOffset, RationalTime};

#[cfg(test)]
pub(crate) mod test_support {
    //! Directories for tests that write files to disk.

    use std::{
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
    };

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    /// A uniquely named directory under the system temporary directory.
    ///
    /// The directory is removed, with everything in it, when the value is dropped.
    pub(crate) struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        /// Creates the directory. `tag` must be a plain file-name fragment.
        pub(crate) fn new(tag: &str) -> Self {
            let base = std::env::temp_dir();
            loop {
                let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
                let path = base.join(format!("qhs-{tag}-{}-{id}", std::process::id()));
                match std::fs::create_dir(&path) {
                    Ok(()) => return Self { path },
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("cannot create {}: {error}", path.display()),
                }
            }
        }

        /// The path of the directory.
        pub(crate) fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}
