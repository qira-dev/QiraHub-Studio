//! Filesystem locations of `qhsub` state, resolved through the XDG base directories.
//!
//! Models live under the data home and job checkpoints under the cache home
//! (`plan/01`, section 4): `$XDG_DATA_HOME/qhsub/models/` and
//! `$XDG_CACHE_HOME/qhsub/jobs/<job key>/wal.jsonl`.

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

use crate::{
    error::{Error, Result},
    job::JobKey,
};

/// The directories `qhsub` reads and writes its state in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BaseDirs {
    cache_home: PathBuf,
    data_home: PathBuf,
}

impl BaseDirs {
    /// Resolves the directories from the process environment.
    pub fn from_env() -> Result<Self> {
        Self::resolve(|name| std::env::var_os(name))
    }

    /// The cache home: `$XDG_CACHE_HOME`, or `$HOME/.cache`.
    pub fn cache_home(&self) -> &Path {
        &self.cache_home
    }

    /// The data home: `$XDG_DATA_HOME`, or `$HOME/.local/share`.
    pub fn data_home(&self) -> &Path {
        &self.data_home
    }

    /// The directory of one job: `<cache home>/qhsub/jobs/<job key>`.
    pub fn job_dir(&self, key: &JobKey) -> PathBuf {
        self.cache_home
            .join("qhsub")
            .join("jobs")
            .join(key.to_string())
    }

    /// The checkpoint log of one job.
    pub fn wal_path(&self, key: &JobKey) -> PathBuf {
        self.job_dir(key).join("wal.jsonl")
    }

    /// The directory model files are stored in: `<data home>/qhsub/models`.
    pub fn models_dir(&self) -> PathBuf {
        self.data_home.join("qhsub").join("models")
    }

    fn resolve(get: impl Fn(&str) -> Option<OsString>) -> Result<Self> {
        Ok(Self {
            cache_home: base_dir("XDG_CACHE_HOME", &get, |home| home.join(".cache"))?,
            data_home: base_dir("XDG_DATA_HOME", &get, |home| {
                home.join(".local").join("share")
            })?,
        })
    }
}

/// Applies the XDG base directory rules to one variable.
///
/// A variable that is unset or empty falls back to a path under `HOME`; a
/// relative path is rejected as the specification requires.
fn base_dir(
    var: &'static str,
    get: &impl Fn(&str) -> Option<OsString>,
    default: impl FnOnce(PathBuf) -> PathBuf,
) -> Result<PathBuf> {
    if let Some(value) = get(var).filter(|value| !value.is_empty()) {
        let path = PathBuf::from(value);
        if !path.is_absolute() {
            return Err(Error::XdgVarNotAbsolute {
                var,
                value: path.display().to_string(),
            });
        }
        return Ok(path);
    }
    let home = get("HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .ok_or(Error::HomeDirUnset { var })?;
    Ok(default(home))
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use super::*;
    use crate::job::JobKey;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> + 'static {
        let owned: Vec<(String, OsString)> = pairs
            .iter()
            .map(|(name, value)| ((*name).to_owned(), OsString::from(*value)))
            .collect();
        move |name| {
            owned
                .iter()
                .find(|(known, _)| known == name)
                .map(|(_, value)| value.clone())
        }
    }

    #[test]
    fn without_xdg_variables_the_directories_live_under_home() {
        let dirs = BaseDirs::resolve(env(&[("HOME", "/home/u")])).unwrap();
        assert_eq!(dirs.cache_home(), Path::new("/home/u/.cache"));
        assert_eq!(dirs.data_home(), Path::new("/home/u/.local/share"));
    }

    #[test]
    fn empty_xdg_variables_count_as_unset() {
        let dirs = BaseDirs::resolve(env(&[
            ("HOME", "/home/u"),
            ("XDG_CACHE_HOME", ""),
            ("XDG_DATA_HOME", ""),
        ]))
        .unwrap();
        assert_eq!(dirs.cache_home(), Path::new("/home/u/.cache"));
        assert_eq!(dirs.data_home(), Path::new("/home/u/.local/share"));
    }

    #[test]
    fn absolute_xdg_variables_win_over_the_defaults() {
        let dirs = BaseDirs::resolve(env(&[
            ("HOME", "/home/u"),
            ("XDG_CACHE_HOME", "/cache"),
            ("XDG_DATA_HOME", "/data"),
        ]))
        .unwrap();
        assert_eq!(dirs.cache_home(), Path::new("/cache"));
        assert_eq!(dirs.data_home(), Path::new("/data"));
    }

    #[test]
    fn a_relative_xdg_path_is_rejected() {
        let error = BaseDirs::resolve(env(&[("HOME", "/home/u"), ("XDG_CACHE_HOME", "cache")]))
            .unwrap_err();
        assert!(
            matches!(&error, Error::XdgVarNotAbsolute { var, value } if *var == "XDG_CACHE_HOME" && value == "cache")
        );
        assert!(error.to_string().contains("must be an absolute path"));
    }

    #[test]
    fn without_home_the_directories_cannot_be_resolved() {
        let error = BaseDirs::resolve(env(&[])).unwrap_err();
        assert!(matches!(&error, Error::HomeDirUnset { var } if *var == "XDG_CACHE_HOME"));
        assert!(error.to_string().contains("XDG_CACHE_HOME"));
    }

    #[test]
    fn a_relative_home_is_not_a_directory_home() {
        assert!(matches!(
            BaseDirs::resolve(env(&[("HOME", "home/u")])),
            Err(Error::HomeDirUnset { .. })
        ));
    }

    #[test]
    fn job_and_model_paths_follow_the_layout_of_the_blueprint() {
        let dirs = BaseDirs::resolve(env(&[("HOME", "/home/u")])).unwrap();
        let key: JobKey = "ab".repeat(32).parse().unwrap();
        assert_eq!(
            dirs.job_dir(&key),
            Path::new("/home/u/.cache/qhsub/jobs").join(key.to_string())
        );
        assert_eq!(dirs.wal_path(&key), dirs.job_dir(&key).join("wal.jsonl"));
        assert_eq!(
            dirs.models_dir(),
            Path::new("/home/u/.local/share/qhsub/models")
        );
    }
}
