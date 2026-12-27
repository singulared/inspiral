//! A choice of some experts of each layer, from a file: those that keep more bits than the others, for example.

use std::error::Error;
use std::fmt::{self, Display, Formatter};
use std::path::{Path, PathBuf};
use std::{fs, io};

use crate::config::Config;

/// Some of the experts of each layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertTable(Vec<Vec<bool>>);

impl ExpertTable {
    /// The table with no expert.
    pub fn empty(config: &Config) -> Self {
        Self(vec![vec![false; config.experts]; config.layers.len()])
    }

    /// Reads a table from the file `path`: a JSON array that has, for each layer, an array of the numbers of its experts.
    /// The numbers can be in any order, and a number that is there twice counts once.
    ///
    /// # Errors
    ///
    /// Returns an [`ExpertTableError`] if the file cannot be read or is not such an array, if it has another number of
    /// layers than the model of `config`, or if a layer has no expert with one of the numbers.
    pub fn read(path: impl AsRef<Path>, config: &Config) -> Result<Self, ExpertTableError> {
        let path = path.as_ref();
        let refused = |reason| ExpertTableError {
            path: path.to_owned(),
            reason,
        };
        let text = fs::read(path).map_err(|error| refused(Reason::Io(error)))?;
        let layers: Vec<Vec<usize>> = serde_json::from_slice(&text).map_err(|error| refused(Reason::Json(error)))?;
        let mut table = Self::empty(config);
        if layers.len() != table.0.len() {
            return Err(refused(Reason::Layers {
                found: layers.len(),
                expected: table.0.len(),
            }));
        }
        for (layer, (numbers, experts)) in layers.iter().zip(&mut table.0).enumerate() {
            for &expert in numbers {
                let place = experts.get_mut(expert);
                *place.ok_or_else(|| refused(Reason::Expert { layer, expert }))? = true;
            }
        }
        Ok(table)
    }

    /// Whether the table has expert `expert` of layer `layer`. It has no expert that the model does not have.
    pub fn has(&self, layer: usize, expert: usize) -> bool {
        let experts = self.0.get(layer);
        experts.and_then(|experts| experts.get(expert)).is_some_and(|&has| has)
    }

    /// The number of experts in the table.
    pub fn len(&self) -> usize {
        self.0.iter().flatten().filter(|&&has| has).count()
    }

    /// Whether the table has no expert.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The reason why a file is not an [`ExpertTable`] of a model.
#[derive(Debug)]
pub struct ExpertTableError {
    path: PathBuf,
    reason: Reason,
}

#[derive(Debug)]
enum Reason {
    Io(io::Error),
    Json(serde_json::Error),
    Layers { found: usize, expected: usize },
    Expert { layer: usize, expert: usize },
}

impl Display for ExpertTableError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.path.display())?;
        match &self.reason {
            Reason::Io(error) => write!(f, "the table could not be read: {error}"),
            Reason::Json(error) => write!(f, "this is not a table of experts: {error}"),
            Reason::Layers { found, expected } => {
                write!(f, "the table has {found} layers, and the model has {expected}")
            }
            Reason::Expert { layer, expert } => write!(f, "{expert} is not an expert of layer {layer}"),
        }
    }
}

impl Error for ExpertTableError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match &self.reason {
            Reason::Io(error) => Some(error),
            Reason::Json(error) => Some(error),
            Reason::Layers { .. } | Reason::Expert { .. } => None,
        }
    }
}
