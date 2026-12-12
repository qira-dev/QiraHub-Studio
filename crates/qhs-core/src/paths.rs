//! Filesystem locations of `qhs` state across Linux, macOS, and Windows.
//!
//! Models live under the data home and job checkpoints under the cache home
//! (`plan/01`, section 4):
//! - Linux: `$XDG_DATA_HOME/qhs/models/` (`$HOME/.local/share`) and
//!   `$XDG_CACHE_HOME/qhs/jobs/<job key>/wal.jsonl` (`$HOME/.cache`).
//! - macOS: `$XDG_*` if set, else `$HOME/Library/Application Support/qhs/models/`
//!   and `$HOME/Library/Caches/qhs/jobs/<job key>/wal.jsonl`.
//! - Windows: `$XDG_*` if set, else `%APPDATA%\qhs\models` and
//!   `%LOCALAPPDATA%\qhs\jobs\<job key>\wal.jsonl` (falling back to `%USERPROFILE%`).

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

use crate::{
    error::{Error, Result},
    job::JobKey,
};

/// The directories `qhs` reads and writes its state in.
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

    /// The cache home: `$XDG_CACHE_HOME`, or the OS-native user cache directory.
    pub fn cache_home(&self) -> &Path {
        &self.cache_home
    }

    /// The data home: `$XDG_DATA_HOME`, or the OS-native user data directory.
    pub fn data_home(&self) -> &Path {
        &self.data_home
    }

    /// The directory of one job: `<cache home>/qhs/jobs/<job key>`.
    pub fn job_dir(&self, key: &JobKey) -> PathBuf {
        self.cache_home
            .join("qhs")
            .join("jobs")
            .join(key.to_string())
    }

    /// The checkpoint log of one job.
    pub fn wal_path(&self, key: &JobKey) -> PathBuf {
        self.job_dir(key).join("wal.jsonl")
    }

    /// The directory model files are stored in: `<data home>/qhs/models`.
    pub fn models_dir(&self) -> PathBuf {
        self.data_home.join("qhs").join("models")
    }

    fn resolve(get: impl Fn(&str) -> Option<OsString>) -> Result<Self> {
        Ok(Self {
            cache_home: resolve_cache_home(&get)?,
            data_home: resolve_data_home(&get)?,
        })
    }
}

fn resolve_xdg_override(
    var: &'static str,
    get: &impl Fn(&str) -> Option<OsString>,
) -> Result<Option<PathBuf>> {
    if let Some(value) = get(var).filter(|value| !value.is_empty()) {
        let path = PathBuf::from(value);
        if !path.is_absolute() {
            return Err(Error::XdgVarNotAbsolute {
                var,
                value: path.display().to_string(),
            });
        }
        return Ok(Some(path));
    }
    Ok(None)
}

fn resolve_abs_env(var: &str, get: &impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    get(var)
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
}

fn resolve_cache_home(get: &impl Fn(&str) -> Option<OsString>) -> Result<PathBuf> {
    if let Some(path) = resolve_xdg_override("XDG_CACHE_HOME", get)? {
        return Ok(path);
    }
    #[cfg(target_os = "macos")]
    {
        let home = resolve_abs_env("HOME", get).ok_or(Error::HomeDirUnset {
            var: "XDG_CACHE_HOME",
        })?;
        Ok(home.join("Library").join("Caches"))
    }
    #[cfg(windows)]
    {
        if let Some(local) = resolve_abs_env("LOCALAPPDATA", get) {
            return Ok(local);
        }
        let home = resolve_abs_env("USERPROFILE", get)
            .or_else(|| resolve_abs_env("HOME", get))
            .ok_or(Error::HomeDirUnset {
                var: "XDG_CACHE_HOME",
            })?;
        Ok(home.join("AppData").join("Local"))
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        let home = resolve_abs_env("HOME", get).ok_or(Error::HomeDirUnset {
            var: "XDG_CACHE_HOME",
        })?;
        Ok(home.join(".cache"))
    }
}

fn resolve_data_home(get: &impl Fn(&str) -> Option<OsString>) -> Result<PathBuf> {
    if let Some(path) = resolve_xdg_override("XDG_DATA_HOME", get)? {
        return Ok(path);
    }
    #[cfg(target_os = "macos")]
    {
        let home = resolve_abs_env("HOME", get).ok_or(Error::HomeDirUnset {
            var: "XDG_DATA_HOME",
        })?;
        Ok(home.join("Library").join("Application Support"))
    }
    #[cfg(windows)]
    {
        if let Some(roaming) = resolve_abs_env("APPDATA", get) {
            return Ok(roaming);
        }
        let home = resolve_abs_env("USERPROFILE", get)
            .or_else(|| resolve_abs_env("HOME", get))
            .ok_or(Error::HomeDirUnset {
                var: "XDG_DATA_HOME",
            })?;
        Ok(home.join("AppData").join("Roaming"))
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        let home = resolve_abs_env("HOME", get).ok_or(Error::HomeDirUnset {
            var: "XDG_DATA_HOME",
        })?;
        Ok(home.join(".local").join("share"))
    }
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

    #[cfg(windows)]
    const HOME_DIR: &str = r"C:\Users\u";
    #[cfg(not(windows))]
    const HOME_DIR: &str = "/home/u";

    #[cfg(windows)]
    const CACHE_DIR: &str = r"C:\cache";
    #[cfg(not(windows))]
    const CACHE_DIR: &str = "/cache";

    #[cfg(windows)]
    const DATA_DIR: &str = r"C:\data";
    #[cfg(not(windows))]
    const DATA_DIR: &str = "/data";

    fn expected_default_cache(home: &str) -> PathBuf {
        let home = Path::new(home);
        #[cfg(target_os = "macos")]
        {
            home.join("Library").join("Caches")
        }
        #[cfg(windows)]
        {
            home.join("AppData").join("Local")
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        {
            home.join(".cache")
        }
    }

    fn expected_default_data(home: &str) -> PathBuf {
        let home = Path::new(home);
        #[cfg(target_os = "macos")]
        {
            home.join("Library").join("Application Support")
        }
        #[cfg(windows)]
        {
            home.join("AppData").join("Roaming")
        }
        #[cfg(not(any(target_os = "macos", windows)))]
        {
            home.join(".local").join("share")
        }
    }

    #[test]
    fn without_xdg_variables_the_directories_live_under_home() {
        let dirs = BaseDirs::resolve(env(&[("HOME", HOME_DIR)])).unwrap();
        assert_eq!(dirs.cache_home(), expected_default_cache(HOME_DIR));
        assert_eq!(dirs.data_home(), expected_default_data(HOME_DIR));
    }

    #[test]
    fn empty_xdg_variables_count_as_unset() {
        let dirs = BaseDirs::resolve(env(&[
            ("HOME", HOME_DIR),
            ("XDG_CACHE_HOME", ""),
            ("XDG_DATA_HOME", ""),
        ]))
        .unwrap();
        assert_eq!(dirs.cache_home(), expected_default_cache(HOME_DIR));
        assert_eq!(dirs.data_home(), expected_default_data(HOME_DIR));
    }

    #[test]
    fn absolute_xdg_variables_win_over_the_defaults() {
        let dirs = BaseDirs::resolve(env(&[
            ("HOME", HOME_DIR),
            ("XDG_CACHE_HOME", CACHE_DIR),
            ("XDG_DATA_HOME", DATA_DIR),
        ]))
        .unwrap();
        assert_eq!(dirs.cache_home(), Path::new(CACHE_DIR));
        assert_eq!(dirs.data_home(), Path::new(DATA_DIR));
    }

    #[test]
    fn a_relative_xdg_path_is_rejected() {
        let error =
            BaseDirs::resolve(env(&[("HOME", HOME_DIR), ("XDG_CACHE_HOME", "cache")])).unwrap_err();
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
        let dirs = BaseDirs::resolve(env(&[("HOME", HOME_DIR)])).unwrap();
        let key: JobKey = "ab".repeat(32).parse().unwrap();
        assert_eq!(
            dirs.job_dir(&key),
            expected_default_cache(HOME_DIR)
                .join("qhs")
                .join("jobs")
                .join(key.to_string())
        );
        assert_eq!(dirs.wal_path(&key), dirs.job_dir(&key).join("wal.jsonl"));
        assert_eq!(
            dirs.models_dir(),
            expected_default_data(HOME_DIR).join("qhs").join("models")
        );
    }
}
