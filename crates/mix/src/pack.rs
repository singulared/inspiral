//! The directory of the new pack.
//!
//! Each step of the program takes the pack from the step before it, so a pack gets its name only after all of them:
//! [`NewPack`] (an empty directory), [`CopiedPack`] (the other files are there), [`WrittenPack`] (the tensors too) and
//! [`CheckedPack`] (the reference opens it).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::{fs, io};

use inspiral_qwen4::checkpoint::{CheckpointSource, TABLES};

use crate::write::{AHEAD, Stored, write};

/// The name of the file with the tensors.
const TENSORS: &str = "model.safetensors";

/// The names of the files of a pack that are only true of its own tensors: the tensors, their index and their list.
const OWN: [&str; 3] = [TENSORS, "model.safetensors.index.json", "quantization_config.json"];

/// The directory of a pack that is not whole yet. It has the end `.part` until [`CheckedPack::finish`], and it is removed
/// if that does not come. A whole pack that cannot get its name keeps the end.
#[derive(Debug)]
struct Part {
    path: PathBuf,
    part: PathBuf,
    whole: bool,
}

impl Drop for Part {
    /// Removes the part of a pack that is not whole.
    fn drop(&mut self) {
        if !self.whole {
            let _ = fs::remove_dir_all(&self.part);
        }
    }
}

/// A new pack with nothing in its directory.
#[derive(Debug)]
pub struct NewPack(Part);

/// A new pack with the files that are not its tensors.
#[derive(Debug)]
pub struct CopiedPack(Part);

/// A new pack with all of its files, which nobody has read yet.
#[derive(Debug)]
pub struct WrittenPack {
    part: Part,
    bytes: usize,
}

/// A new pack that [`CheckpointSource`] opens: it has every tensor of the model, in its type and shape. The values are not
/// read.
#[derive(Debug)]
pub struct CheckedPack {
    part: Part,
    bytes: usize,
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
        Ok(Self(Part {
            path,
            part,
            whole: false,
        }))
    }

    /// Copies the files of the directory `pack` but for the `shards`, the files that are only true of them, and hidden
    /// files. The file of the n-gram tables is linked to.
    ///
    /// # Errors
    ///
    /// Returns an error that names the file.
    pub fn take_others<'a>(self, pack: &Path, shards: impl Iterator<Item = &'a Path>) -> Result<CopiedPack, String> {
        let wrong = |path: &Path, error| format!("{} could not be copied or linked: {error}", path.display());
        let shards: BTreeSet<_> = shards.filter_map(Path::file_name).collect();
        for entry in fs::read_dir(pack).map_err(|error| wrong(pack, error))? {
            let path = entry.map_err(|error| wrong(pack, error))?.path();
            let Some(name) = path.file_name() else { continue };
            let left_out = shards.contains(name) || OWN.iter().any(|&own| name == own);
            if left_out || name.as_encoded_bytes().starts_with(b".") {
                continue;
            }
            let new = self.0.part.join(name);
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
        Ok(CopiedPack(self.0))
    }
}

impl CopiedPack {
    /// Writes `model.safetensors` with `tensors`.
    ///
    /// # Errors
    ///
    /// Returns an error that names the file.
    pub fn write(self, tensors: &BTreeMap<&str, Stored<'_>>) -> Result<WrittenPack, String> {
        let file = self.0.part.join(TENSORS);
        let bytes = write(&file, tensors, AHEAD)
            .map_err(|error| format!("{} could not be written: {error}", file.display()))?;
        Ok(WrittenPack { part: self.0, bytes })
    }
}

impl WrittenPack {
    /// Opens the pack as the reference does.
    ///
    /// # Errors
    ///
    /// Returns an error if the reference refuses the pack.
    pub fn check(self) -> Result<CheckedPack, String> {
        let Self { part, bytes } = self;
        CheckpointSource::open(&part.part).map_err(|error| format!("{}: {error}", part.part.display()))?;
        Ok(CheckedPack { part, bytes })
    }
}

impl CheckedPack {
    /// Gives the directory its name, and gives the number of the bytes of the tensors.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory cannot get the name, because something has it now or for another reason. The pack
    /// is whole then, and it stays where it is.
    pub fn finish(self) -> Result<usize, String> {
        let Self { mut part, bytes } = self;
        part.whole = true;
        rename_new(&part.part, &part.path).map_err(|error| {
            let (part, path) = (part.part.display(), part.path.display());
            format!("the pack is whole, but it is at {part} and could not get the name {path}: {error}")
        })?;
        Ok(bytes)
    }
}

/// Gives what is at `from` the name `to`, which nothing may have. [`fs::rename`] would replace an empty directory. Not all
/// file systems can do this. It is an error on the others.
fn rename_new(from: &Path, to: &Path) -> io::Result<()> {
    let [from, to] = [from, to].map(|path| CString::new(path.as_os_str().as_bytes()));
    let (from, to) = (from?, to?);
    // SAFETY: both are strings with a zero at the end, and they live until the call returns.
    let result = unsafe {
        libc::renameat2(
            libc::AT_FDCWD,
            from.as_ptr(),
            libc::AT_FDCWD,
            to.as_ptr(),
            libc::RENAME_NOREPLACE,
        )
    };
    if result == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::os::unix::fs::{MetadataExt, symlink};
    use std::path::{Path, PathBuf};
    use std::{env, fs, process};

    use super::{CheckedPack, CopiedPack, NewPack, TABLES, TENSORS, WrittenPack};

    /// A new directory for a test.
    fn directory(test: &str) -> PathBuf {
        let directory = env::temp_dir().join(format!("inspiral-mix-{}-{test}", process::id()));
        fs::create_dir(&directory).unwrap();
        directory
    }

    /// A pack for the name `path` that counts as checked, with one file in it.
    fn checked(path: &Path) -> CheckedPack {
        let NewPack(part) = NewPack::take(path).unwrap();
        fs::write(part.part.join("whole"), "whole").unwrap();
        CheckedPack { part, bytes: 7 }
    }

    #[test]
    fn a_part_that_is_not_finished_is_removed_but_not_the_file_of_its_link() {
        let directory = directory("part");
        let pack = directory.join("pack");
        fs::create_dir(&pack).unwrap();
        fs::write(pack.join("config.json"), "{}").unwrap();
        fs::write(pack.join(TABLES), "tables").unwrap();

        let new = NewPack::take(&directory.join("new/")).unwrap();
        let part = directory.join("new.part");
        assert!(part.is_dir());
        let copied = new.take_others(&pack, [].into_iter()).unwrap();
        assert!(part.join("config.json").is_file() && !part.join("config.json").is_symlink());
        assert!(part.join(TABLES).is_symlink());
        drop(copied);
        assert!(!directory.join("new.part").exists() && !directory.join("new").exists());
        assert_eq!(fs::read_to_string(pack.join(TABLES)).unwrap(), "tables");
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_whole_pack_that_cannot_get_its_name_stays() {
        let directory = directory("name");
        let (path, part) = (directory.join("new"), directory.join("new.part"));
        type Make = fn(&Path);
        // What gets the name while the program writes. An empty directory is what a rename would replace.
        let others: [(&str, Make); 4] = [
            ("a directory", |path| fs::create_dir_all(path.join("other")).unwrap()),
            ("an empty directory", |path| fs::create_dir(path).unwrap()),
            ("a file", |path| fs::write(path, "other").unwrap()),
            ("a link to nothing", |path| symlink("nowhere", path).unwrap()),
        ];
        for (what, make) in others {
            let new = checked(&path);
            make(&path);
            let before = path.symlink_metadata().unwrap();
            let error = new.finish().unwrap_err();
            assert!(error.starts_with("the pack is whole, but it is at "), "{what}: {error}");
            assert_eq!(fs::read(part.join("whole")).unwrap(), b"whole", "{what}");
            let after = path.symlink_metadata().unwrap();
            assert_eq!(
                (after.ino(), after.file_type()),
                (before.ino(), before.file_type()),
                "{what}"
            );
            if after.is_dir() {
                fs::remove_dir_all(&path).unwrap();
            } else {
                fs::remove_file(&path).unwrap();
            }
            fs::remove_dir_all(&part).unwrap();
        }
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_checked_pack_gets_its_name() {
        let directory = directory("whole");
        let path = directory.join("new");
        assert_eq!(checked(&path).finish(), Ok(7));
        assert_eq!(fs::read(path.join("whole")).unwrap(), b"whole");
        assert!(!directory.join("new.part").exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_pack_whose_tensors_cannot_be_written_is_removed() {
        let directory = directory("tensors");
        let NewPack(part) = NewPack::take(&directory.join("new")).unwrap();
        fs::write(part.part.join(TENSORS), "other").unwrap();
        let error = CopiedPack(part).write(&BTreeMap::new()).unwrap_err();
        assert!(
            error.contains("new.part/model.safetensors could not be written: "),
            "{error}"
        );
        assert!(!directory.join("new.part").exists() && !directory.join("new").exists());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_pack_that_the_reference_refuses_is_removed() {
        let directory = directory("refused");
        let NewPack(part) = NewPack::take(&directory.join("new")).unwrap();
        fs::write(directory.join("new.part/config.json"), "{}").unwrap();
        let error = WrittenPack { part, bytes: 0 }.check().unwrap_err();
        assert!(error.contains("new.part: "), "{error}");
        assert!(!directory.join("new.part").exists() && !directory.join("new").exists());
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
        assert!(!directory.join("new.part").exists());
        assert!(
            error.contains("pack/tokenizer.json could not be copied or linked: "),
            "{error}"
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_path_without_a_name_is_refused() {
        let error = NewPack::take(Path::new("..")).unwrap_err();
        assert_eq!(error, ".. is not a name for a directory");
    }
}
