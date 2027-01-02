use std::error;
use std::fmt::{self, Display, Formatter};

use inspiral_loader::LoaderError;
use inspiral_qwen4::checkpoint::SourceError;

/// The reason why the model could not be put on the device, or could not take the tokens of a text.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The pack could not be opened, or it does not fit its configuration.
    Source(SourceError),
    /// The pack could not be read.
    Loader(LoaderError),
    /// The configuration asks for something that the kernels do not do. The CPU reference may still do it.
    Model(String),
    /// A tensor of the pack has a form that the kernels do not take, for example another number of bits. The CPU
    /// reference may still read it.
    Form {
        /// The tensor, or the first of those that one tensor of the device holds.
        name: String,
        /// What is wrong.
        reason: String,
    },
    /// The tokens do not go on with the text.
    Text(String),
    /// The runtime refused: no memory, or a copy that failed.
    Runtime(String),
}

impl Display for Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source(error) => write!(f, "{error}"),
            Self::Loader(error) => write!(f, "{error}"),
            Self::Model(reason) => write!(f, "the model: {reason}"),
            Self::Form { name, reason } => write!(f, "the tensor `{name}`: {reason}"),
            Self::Text(reason) => write!(f, "the text: {reason}"),
            Self::Runtime(reason) => write!(f, "the runtime: {reason}"),
        }
    }
}

impl error::Error for Error {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Self::Source(error) => Some(error),
            Self::Loader(error) => Some(error),
            Self::Model(_) | Self::Form { .. } | Self::Text(_) | Self::Runtime(_) => None,
        }
    }
}

impl From<SourceError> for Error {
    fn from(error: SourceError) -> Self {
        Self::Source(error)
    }
}

impl From<LoaderError> for Error {
    fn from(error: LoaderError) -> Self {
        Self::Loader(error)
    }
}

/// The runtime's own errors are texts.
impl From<String> for Error {
    fn from(reason: String) -> Self {
        Self::Runtime(reason)
    }
}
