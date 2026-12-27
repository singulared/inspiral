//! The directory of the new pack.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

use inspiral_qwen4::checkpoint::TABLES;

use crate::write::{AHEAD, Stored, write};

/// The name of the file with the tensors.
const TENSORS: &str = "model.safetensors";

/// The names of the files of a pack that are only true of its own tensors: the tensors, their index and their list.
const OWN: [&str; 3] = [TENSORS, "model.safetensors.index.json", "quantization_config.json"];

/// The directory of a pack that is not whole yet. It has the end `.part` until [`NewPack::finish`], and it is removed if
/// that does not come.
#[derive(Debug)]
pub struct NewPack {
    path: PathBuf,
    part: PathBuf,
    whole: bool,
}

impl NewPack {
    /// Makes the directory for the pack `path`.
    ///
    /// # Errors
    ///
    /// Returns an error if there is something with the name of the directory or of its part, or if the part cannot be made.
    pub fn take(path: &Path) -> Result<Self, String> {
        let name = path
            .file_name()
            .ok_or_else(|| format!("{} is not a name for a directory", path.display()))?;
        // Without a slash or a dot at the end, which would make a link at the path something else than its name says.
        let path = path.with_file_name(name);
        let mut name = name.to_owned();
        name.push(".part");
        let part = path.with_file_name(name);
        if path.symlink_metadata().is_ok() {
            return Err(format!("{} is there already", path.display()));
        }
        if let Err(error) = fs::create_dir(&part) {
            let what = if part.symlink_metadata().is_ok() {
                "is there: another run writes it, or a run that was stopped left it".to_owned()
            } else {
                format!("could not be made: {error}")
            };
            return Err(format!("{} {what}", part.display()));
        }
        Ok(Self {
            path,
            part,
            whole: false,
        })
    }

    /// The directory while the pack is not whole.
    pub fn part(&self) -> &Path {
        &self.part
    }

    /// Copies the files of the directory `pack` but for the `shards`, the files that are only true of them, and hidden
    /// files. The file of the n-gram tables is linked to.
    ///
    /// # Errors
    ///
    /// Returns an error that names the file.
    pub fn take_others<'a>(&self, pack: &Path, shards: impl Iterator<Item = &'a Path>) -> Result<(), String> {
        let wrong = |path: &Path, error| format!("{} could not be copied or linked: {error}", path.display());
        let shards: BTreeSet<_> = shards.filter_map(Path::file_name).collect();
        for entry in fs::read_dir(pack).map_err(|error| wrong(pack, error))? {
            let path = entry.map_err(|error| wrong(pack, error))?.path();
            let Some(name) = path.file_name() else { continue };
            let left_out = shards.contains(name) || OWN.iter().any(|&own| name == own);
            if left_out || name.as_encoded_bytes().starts_with(b".") {
                continue;
            }
            let new = self.part.join(name);
            let take = || {
                if !fs::metadata(&path)?.is_file() {
                    Ok(())
                } else if name == TABLES {
                    symlink(fs::canonicalize(&path)?, new)
                } else {
                    fs::copy(&path, new).map(|_| ())
                }
            };
            take().map_err(|error| wrong(&path, error))?;
        }
        Ok(())
    }

    /// Writes `model.safetensors` with `tensors`, and gives the number of the bytes of the tensors.
    ///
    /// # Errors
    ///
    /// Returns an error that names the file.
    pub fn write(&self, tensors: &BTreeMap<&str, Stored<'_>>) -> Result<usize, String> {
        let file = self.part.join(TENSORS);
        write(&file, tensors, AHEAD).map_err(|error| format!("{} could not be written: {error}", file.display()))
    }

    /// Gives the directory its name.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory cannot get the name. The pack is whole then, and it stays where it is.
    pub fn finish(mut self) -> Result<(), String> {
        self.whole = true;
        let (part, path) = (self.part.display(), self.path.display());
        fs::rename(&self.part, &self.path).map_err(|error| {
            format!("the pack is whole, but it is at {part} and could not get the name {path}: {error}")
        })
    }
}

impl Drop for NewPack {
    /// Removes the part of a pack that is not whole.
    fn drop(&mut self) {
        if !self.whole {
            let _ = fs::remove_dir_all(&self.part);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;
    use std::path::{Path, PathBuf};
    use std::{env, fs, process};

    use super::{NewPack, TABLES};

    /// A new directory for a test.
    fn directory(test: &str) -> PathBuf {
        let directory = env::temp_dir().join(format!("inspiral-mix-{}-{test}", process::id()));
        fs::create_dir(&directory).unwrap();
        directory
    }

    #[test]
    fn a_part_that_is_not_finished_is_removed_but_not_the_file_of_its_link() {
        let directory = directory("part");
        let pack = directory.join("pack");
        fs::create_dir(&pack).unwrap();
        fs::write(pack.join("config.json"), "{}").unwrap();
        fs::write(pack.join(TABLES), "tables").unwrap();

        let new = NewPack::take(&directory.join("new/")).unwrap();
        assert_eq!(new.part(), directory.join("new.part"));
        new.take_others(&pack, [].into_iter()).unwrap();
        assert!(!new.part().join("config.json").is_symlink());
        assert!(new.part().join(TABLES).is_symlink());
        drop(new);
        assert!(!directory.join("new.part").exists() && !directory.join("new").exists());
        assert_eq!(fs::read_to_string(pack.join(TABLES)).unwrap(), "tables");
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_whole_pack_that_cannot_get_its_name_stays() {
        let directory = directory("name");
        let new = NewPack::take(&directory.join("new")).unwrap();
        fs::create_dir_all(directory.join("new/other")).unwrap();
        let error = new.finish().unwrap_err();
        assert!(error.starts_with("the pack is whole, but it is at "), "{error}");
        assert!(directory.join("new.part").exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn what_is_at_the_path_is_found_with_any_end_of_the_path() {
        let directory = directory("ends");
        symlink("nowhere", directory.join("new")).unwrap();
        for end in ["new", "new/", "new/."] {
            let error = NewPack::take(&directory.join(end)).unwrap_err();
            assert!(error.ends_with("/new is there already"), "{end}: {error}");
        }
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_file_that_cannot_be_read_is_an_error() {
        let directory = directory("broken");
        let pack = directory.join("pack");
        fs::create_dir(&pack).unwrap();
        symlink("nowhere", pack.join("tokenizer.json")).unwrap();
        let new = NewPack::take(&directory.join("new")).unwrap();
        let error = new.take_others(&pack, [].into_iter()).unwrap_err();
        assert!(
            error.contains("pack/tokenizer.json could not be copied or linked: "),
            "{error}"
        );
        drop(new);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_path_without_a_name_is_refused() {
        let error = NewPack::take(Path::new("..")).unwrap_err();
        assert_eq!(error, ".. is not a name for a directory");
    }
}
