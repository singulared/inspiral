//! The weights of the model on the device, from an EXL3 pack.
//!
//! The quantized matrices stay as the pack has them: the bits of a `trellis` are the same bytes on the device, and the
//! scales `suh` and `svh` are widened to `f32`. The other tensors are in the type that their kernels read: as they are
//! in `f16`, or widened to `f32`. Some of those also get the form that their kernels read, computed in `f32`: the 1 that
//! is added to the weight of a norm, and −exp(`A_log`).
//!
//! Each layer is one region of device memory. Some tensors of a region hold several of the pack:
//!
//! - The matrices of a layer's experts are three stacks, of the gates, the `up` and the `down` matrices, with the
//!   experts in their order. All the matrices of a stack have the same number of bits.
//! - The matrix of the router has the gate of the shared expert as its last row, so one product gives both.
//! - The key and the value of the n-gram embedding are one matrix, and so are the two small ones of a Gated DeltaNet.
//!
//! [`WeightPlan::new`] checks that there are kernels for the type and the number of bits of every tensor, and knows the
//! size of all the memory, before a layer is read or memory is allocated. [`WeightPlan::load`] then reads the pack one
//! layer at a time. Some kernels are also made for the sizes of the published model, for example for its 256 experts;
//! the builders of the runtime refuse other sizes when a layer is recorded.
//!
//! The dims of a tensor on the device are in the opposite order of its shape in the files: the first one is that of the
//! values that lie side by side. So a matrix of a linear layer is `[inputs, outputs]` here.

use std::ops::Range;

use inspiral_loader::{Checkpoint, Dtype, Span, f32s};
use inspiral_qwen4::checkpoint::{CheckpointSource, HEAD, TEXT};
use inspiral_qwen4::config::{AttentionKind, Config, Layout};
use inspiral_qwen4::gated_delta_net::OutputGate;
use inspiral_runtime::backend::Backend;
use inspiral_runtime::mem::{Packed, h2d, pack};
use inspiral_runtime::ops::ngram::NgramEmbedding;
use inspiral_runtime::ops::residual;
use inspiral_runtime::ops::weights::{Exl3Matrix, Exl3Stack};
use inspiral_runtime::rec::{Desc, Ext, Rec};
use inspiral_runtime::tensor::Ty;

use crate::error::Error;

/// The bits of a weight for which there are kernels: of a matrix alone.
const MATRIX_BITS: [usize; 5] = [2, 3, 4, 5, 8];

/// And of a stack of experts.
const STACK_BITS: [usize; 4] = [2, 3, 4, 5];

/// A quantized matrix: the trellis I16 [16·bits, outputs/16, inputs/16], and its scales F32 `[inputs]` and `[outputs]`.
pub struct Matrix {
    /// The bits.
    pub trellis: Ext,
    /// The scales of the inputs.
    pub suh: Ext,
    /// The scales of the outputs.
    pub svh: Ext,
}

impl Matrix {
    /// The matrix in the recording `r`.
    ///
    /// # Errors
    ///
    /// Returns the runtime's reason if the tensors are not those of a matrix.
    pub fn of(&self, r: &Rec) -> Result<Exl3Matrix, String> {
        let [trellis, suh, svh] = [&self.trellis, &self.suh, &self.svh].map(|e| r.external(e));
        Exl3Matrix::new(r, trellis, suh, svh)
    }
}

/// The same matrix of all experts of a layer: a [`Matrix`] with the experts as one more dim.
pub struct Stack {
    /// The bits.
    pub trellis: Ext,
    /// The scales of the inputs.
    pub suh: Ext,
    /// The scales of the outputs.
    pub svh: Ext,
}

impl Stack {
    /// The stack in the recording `r`.
    ///
    /// # Errors
    ///
    /// Returns the runtime's reason if the tensors are not those of a stack.
    pub fn of(&self, r: &Rec) -> Result<Exl3Stack, String> {
        let [trellis, suh, svh] = [&self.trellis, &self.suh, &self.svh].map(|e| r.external(e));
        Exl3Stack::new(r, trellis, suh, svh)
    }
}

/// What turns the stream into one vector for each token: the norm F16 `[width]`, `down` F16 [width, rank] and `up` F16
/// [rank, width], for a width of all branches together.
pub struct Mixer {
    /// The weight of the norm, without the 1 that is added to it.
    pub norm: Ext,
    /// The first of the two small matrices.
    pub down: Ext,
    /// The second.
    pub up: Ext,
}

impl Mixer {
    /// The mixer in the recording `r`.
    ///
    /// # Errors
    ///
    /// Returns the runtime's reason if the tensors are not those of a mixer.
    pub fn of(&self, r: &Rec, eps: f32) -> Result<residual::Mixer, String> {
        let [norm, down, up] = [&self.norm, &self.down, &self.up].map(|e| r.external(e));
        residual::Mixer::new(r, norm, down, up, eps)
    }
}

/// A gated residual: its mixer, and `inject` F16 [width, branches], which gives the scales of a block's output.
pub struct GatedResidual {
    /// The mixer.
    pub mixer: Mixer,
    /// The matrix of the scales.
    pub inject: Ext,
}

impl GatedResidual {
    /// The gated residual in the recording `r`.
    ///
    /// # Errors
    ///
    /// Returns the runtime's reason if the tensors are not those of a gated residual.
    pub fn of(&self, r: &Rec, eps: f32) -> Result<residual::GatedResidual, String> {
        residual::GatedResidual::new(r, self.mixer.of(r, eps)?, r.external(&self.inject))
    }
}

/// A Gated DeltaNet.
pub struct DeltaNet {
    /// The matrix of the queries, the keys and the values, whose outputs are the channels of the convolution.
    pub qkv: Matrix,
    /// The matrix of the output gate.
    pub z: Matrix,
    /// The matrix of the output.
    pub out: Matrix,
    /// The matrices of the two gates of the state, F32 [inputs, 2·heads]: the decay's rows, then the rate's.
    pub gates: Ext,
    /// The taps of the convolution, F32 [taps, channels], the token's own last.
    pub conv: Ext,
    /// The bias of the decay's gate, F32 `[heads]`.
    pub dt_bias: Ext,
    /// −exp(`A_log`), F32 `[heads]`.
    pub decay: Ext,
    /// The weight of the output's norm, F32, one for each value of a head.
    pub norm: Ext,
}

/// The block indexer of a sparse attention.
pub struct Indexer {
    /// The matrix of the queries and, as its last head, of the keys.
    pub qk: Matrix,
    /// The weight of the queries' norm, with its 1 added, F32.
    pub q_norm: Ext,
    /// That of the keys' norm.
    pub k_norm: Ext,
}

/// A sparse attention with its indexer.
pub struct Sparse {
    /// The matrix of the queries and their gates.
    pub q: Matrix,
    /// The matrix of the keys.
    pub k: Matrix,
    /// The matrix of the values.
    pub v: Matrix,
    /// The matrix of the output.
    pub o: Matrix,
    /// The weight of the queries' norm, with its 1 added, F32.
    pub q_norm: Ext,
    /// That of the keys' norm.
    pub k_norm: Ext,
    /// The indexer.
    pub indexer: Indexer,
}

/// The attention of a layer.
#[expect(clippy::large_enum_variant, reason = "a model has some tens of them")]
pub enum Attention {
    /// A Gated DeltaNet.
    DeltaNet(DeltaNet),
    /// A sparse attention.
    Sparse(Sparse),
}

impl Attention {
    /// Its quantized matrices.
    pub(crate) fn matrices(&self) -> Vec<&Matrix> {
        match self {
            Self::DeltaNet(net) => vec![&net.qkv, &net.z, &net.out],
            Self::Sparse(sparse) => vec![&sparse.q, &sparse.k, &sparse.v, &sparse.o, &sparse.indexer.qk],
        }
    }
}

/// A mixture of experts.
pub struct Moe {
    /// The matrix of the router, F32 [inputs, experts + 1]: the last row is the gate of the shared expert.
    pub router: Ext,
    /// The same in F16.
    pub router_f16: Ext,
    /// The gates of the experts.
    pub gate: Stack,
    /// Their `up` matrices.
    pub up: Stack,
    /// Their `down` matrices.
    pub down: Stack,
    /// The gate, `up` and `down` of the shared expert.
    pub shared: [Matrix; 3],
}

/// The n-gram embedding of a layer, without its table.
pub struct Ngram {
    /// The key's matrix and then the value's, F16 [inputs, outputs of both].
    pub key_value: Ext,
    /// The weights of the three norms, without the 1 that is added to them, F32: of the query,
    pub query_norm: Ext,
    /// of the key,
    pub key_norm: Ext,
    /// and before the convolution.
    pub conv_norm: Ext,
    /// The taps of the convolution, F16 [taps, width], the token's own last.
    pub conv: Ext,
}

impl Ngram {
    /// The layer's weights but for its matrix, in the recording `r`.
    ///
    /// # Errors
    ///
    /// Returns the runtime's reason if the tensors are not those of an n-gram embedding.
    pub fn of(&self, r: &Rec, eps: f32) -> Result<NgramEmbedding, String> {
        let norms = [&self.query_norm, &self.key_norm, &self.conv_norm];
        let [query, key, conv] = norms.map(|e| r.external(e));
        NgramEmbedding::new(r, query, key, conv, r.external(&self.conv), eps)
    }
}

/// A layer.
pub struct Layer {
    /// The n-gram embedding, in the layers that have one.
    pub ngram: Option<Ngram>,
    /// The gated residual of the attention.
    pub attention_residual: GatedResidual,
    /// The attention.
    pub attention: Attention,
    /// The gated residual of the mixture of experts.
    pub moe_residual: GatedResidual,
    /// The mixture of experts.
    pub moe: Moe,
}

/// What the model has beside its layers.
struct Ends {
    mixer: Mixer,
    head: Matrix,
    rates: Ext,
}

/// The weights of the model on the device. The embedding and the table of the n-gram embedding are not among them: the
/// CPU reads their rows from the pack.
pub struct Weights {
    /// The layers, in their order.
    pub layers: Vec<Layer>,
    /// The mixer after the last layer.
    pub mixer: Mixer,
    /// The output head.
    pub head: Matrix,
    /// The rates of the rotary position embedding, F32, one for each pair.
    pub rates: Ext,
    memory: Vec<Packed>,
}

impl Weights {
    /// The bytes of the memory of all weights.
    pub fn bytes(&self) -> usize {
        self.memory.iter().map(Packed::size).sum()
    }
}

/// The types and shapes of the tensors of a pack, which is all that a plan needs of it.
trait Tensors {
    fn tensor(&self, name: &str) -> Option<(Dtype, &[usize])>;
}

impl Tensors for Checkpoint {
    fn tensor(&self, name: &str) -> Option<(Dtype, &[usize])> {
        Checkpoint::tensor(self, name).map(|tensor| (tensor.dtype(), tensor.shape()))
    }
}

/// How the values of a tensor of the device come from those of the pack.
enum Values {
    /// The same bytes.
    Same,
    /// Widened to `f32`, then changed.
    F32(fn(f32) -> f32),
    /// Not from the pack.
    Given(Vec<f32>),
}

/// A tensor of a region: where it is, and the tensors of the pack that fill it, one after another.
struct Entry {
    names: Vec<String>,
    values: Values,
    at: usize,
    d: Desc,
}

/// Takes the tensors of a region from its memory.
type Place<T> = Box<dyn FnOnce(&Packed) -> T>;

/// What a region will hold, before it has memory.
struct Region<T> {
    what: String,
    entries: Vec<Entry>,
    place: Place<T>,
}

impl<T> Region<T> {
    fn new(
        what: String,
        tensors: &dyn Tensors,
        parts: impl FnOnce(&mut Shelf) -> Result<Place<T>, Error>,
    ) -> Result<Self, Error> {
        let mut shelf = Shelf {
            tensors,
            entries: Vec::new(),
            end: 0,
        };
        let place = parts(&mut shelf)?;
        let entries = shelf.entries;
        Ok(Self { what, entries, place })
    }

    fn bytes(&self) -> usize {
        self.entries.iter().fold(0, |at, entry| pack(at, &entry.d))
    }
}

/// The entries of a region while it is planned. Each part of a layer adds its tensors, and gives back what takes them
/// from the memory once that is there, so the order of the entries is written once.
struct Shelf<'a> {
    tensors: &'a dyn Tensors,
    entries: Vec<Entry>,
    end: usize,
}

/// The identity, for values that are only widened.
fn same(value: f32) -> f32 {
    value
}

/// A weight of a norm that the kernels take with its 1 added.
fn with_one(weight: f32) -> f32 {
    1.0 + weight
}

impl Shelf<'_> {
    fn form<T>(name: &str, reason: String) -> Result<T, Error> {
        Err(Error::Form {
            name: name.to_owned(),
            reason,
        })
    }

    /// The type and the shape of the tensor `name`.
    fn shape(&self, name: &str) -> Result<(Dtype, &[usize]), Error> {
        if let Some(tensor) = self.tensors.tensor(name) {
            return Ok(tensor);
        }
        let quantized = name
            .strip_suffix(".weight")
            .is_some_and(|matrix| self.tensors.tensor(&format!("{matrix}.trellis")).is_some());
        let reason = match quantized {
            true => "the matrix is quantized, and its kernel takes it as it was",
            false => "the pack has no such tensor",
        };
        Self::form(name, reason.to_owned())
    }

    /// Adds a tensor `d`, filled by `names`, whose values are as many.
    fn add(
        &mut self,
        names: Vec<String>,
        values: Values,
        d: Desc,
    ) -> Result<impl FnOnce(&Packed) -> Ext + use<>, Error> {
        let mut count = match &values {
            Values::Given(values) => values.len(),
            Values::Same | Values::F32(_) => 0,
        };
        for name in &names {
            let (dtype, shape) = self.shape(name)?;
            let fits = match values {
                Values::Same => matches!((dtype, d.ty), (Dtype::I16, Ty::I16) | (Dtype::F16, Ty::F16)),
                Values::F32(_) => matches!(dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32),
                Values::Given(_) => false,
            };
            if !fits {
                return Self::form(
                    name,
                    format!("the type {dtype:?}, for a tensor {:?} of the device", d.ty),
                );
            }
            count += shape.iter().product::<usize>();
        }
        if count as i64 != d.nelements() {
            let name = names.first().map_or("", String::as_str);
            return Self::form(name, format!("{count} values, for a tensor of the dims {:?}", d.ne));
        }
        let at = self.end;
        self.end = pack(at, &d);
        self.entries.push(Entry { names, values, at, d });
        Ok(move |memory: &Packed| memory.ext(at, d))
    }

    /// The tensors `names`, one after another, as they are: a matrix of `inputs` values a row.
    fn rows(&mut self, names: &[String], inputs: usize) -> Result<impl FnOnce(&Packed) -> Ext + use<>, Error> {
        let d = Desc::new(Ty::F16, &[inputs as i64, self.outputs(names, inputs)?]);
        self.add(names.to_vec(), Values::Same, d)
    }

    /// The same in `f32`.
    fn rows_f32(&mut self, names: &[String], inputs: usize) -> Result<impl FnOnce(&Packed) -> Ext + use<>, Error> {
        let d = Desc::new(Ty::F32, &[inputs as i64, self.outputs(names, inputs)?]);
        self.add(names.to_vec(), Values::F32(same), d)
    }

    /// The rows of the matrices `names` together, each of `inputs` values a row.
    fn outputs(&self, names: &[String], inputs: usize) -> Result<i64, Error> {
        let mut outputs = 0;
        for name in names {
            match self.shape(name)?.1 {
                &[rows, columns] if columns == inputs => outputs += rows,
                shape => return Self::form(name, format!("the shape {shape:?}, for rows of {inputs} values")),
            }
        }
        Ok(outputs as i64)
    }

    /// The vector `name` in `f32`, each value changed by `change`.
    fn vector(&mut self, name: String, change: fn(f32) -> f32) -> Result<impl FnOnce(&Packed) -> Ext + use<>, Error> {
        let values = self.shape(&name)?.1.iter().product::<usize>();
        let d = Desc::new(Ty::F32, &[values as i64]);
        self.add(vec![name], Values::F32(change), d)
    }

    /// The weight `name` of a convolution, `[channels, 1, taps]` in the files, as [taps, channels] of type `ty`.
    fn conv(&mut self, name: String, ty: Ty) -> Result<impl FnOnce(&Packed) -> Ext + use<>, Error> {
        let &[channels, 1, taps] = self.shape(&name)?.1 else {
            return Self::form(
                &name,
                "not the weight of a convolution of each channel alone".to_owned(),
            );
        };
        let d = Desc::new(ty, &[taps as i64, channels as i64]);
        let values = if ty == Ty::F32 { Values::F32(same) } else { Values::Same };
        self.add(vec![name], values, d)
    }

    /// The tensors of the quantized matrices `names`, all of one size and one number of bits, which must be one of
    /// `rates`. `names` are those of the matrices, without `.weight`.
    fn quantized(
        &mut self,
        names: &[String],
        rates: &[usize],
        stack: bool,
    ) -> Result<impl FnOnce(&Packed) -> [Ext; 3] + use<>, Error> {
        let of = |tensor: &str| -> Vec<String> { names.iter().map(|name| format!("{name}.{tensor}")).collect() };
        let trellis = of("trellis");
        if self.tensors.tensor(&trellis[0]).is_none() {
            return Self::form(&names[0], "the matrix is not quantized in EXL3".to_owned());
        }
        let &[inputs, outputs, words] = self.shape(&trellis[0])?.1 else {
            return Self::form(&trellis[0], "not the bits of a matrix".to_owned());
        };
        if !words.is_multiple_of(16) || !rates.contains(&(words / 16)) {
            let bits = words as f64 / 16.0;
            let what = if stack { "the experts" } else { "a matrix" };
            return Self::form(
                &trellis[0],
                format!("{bits} bits, and there are kernels of {what} for {rates:?}"),
            );
        }
        for name in &trellis[1..] {
            let (_, shape) = self.shape(name)?;
            if shape != [inputs, outputs, words] {
                let reason = format!("the shape {shape:?}, and the first expert has [{inputs}, {outputs}, {words}]");
                return Self::form(name, reason);
            }
        }
        // A stack has the experts as one more dim.
        let dims = |ne: &[usize]| -> Vec<i64> {
            let experts = stack.then_some(names.len());
            ne.iter().copied().chain(experts).map(|n| n as i64).collect()
        };
        let trellis = self.add(
            trellis,
            Values::Same,
            Desc::new(Ty::I16, &dims(&[words, outputs, inputs])),
        )?;
        let suh = self.add(of("suh"), Values::F32(same), Desc::new(Ty::F32, &dims(&[16 * inputs])))?;
        let svh = self.add(of("svh"), Values::F32(same), Desc::new(Ty::F32, &dims(&[16 * outputs])))?;
        Ok(move |memory: &Packed| [trellis(memory), suh(memory), svh(memory)])
    }

    fn matrix(&mut self, name: String) -> Result<impl FnOnce(&Packed) -> Matrix + use<>, Error> {
        let tensors = self.quantized(&[name], &MATRIX_BITS, false)?;
        Ok(move |memory: &Packed| {
            let [trellis, suh, svh] = tensors(memory);
            Matrix { trellis, suh, svh }
        })
    }

    fn stack(&mut self, names: &[String]) -> Result<impl FnOnce(&Packed) -> Stack + use<>, Error> {
        let tensors = self.quantized(names, &STACK_BITS, true)?;
        Ok(move |memory: &Packed| {
            let [trellis, suh, svh] = tensors(memory);
            Stack { trellis, suh, svh }
        })
    }

    /// The mixer whose names start with `prefix`, for a stream of `width` values a token.
    fn mixer(&mut self, prefix: &str, width: usize) -> Result<impl FnOnce(&Packed) -> Mixer + use<>, Error> {
        let norm = format!("{prefix}hc_norm.weight");
        let norm = self.add(vec![norm], Values::Same, Desc::new(Ty::F16, &[width as i64]))?;
        let down = self.rows(&[format!("{prefix}input_mix_weight_down.weight")], width)?;
        let up = format!("{prefix}input_mix_weight_up.weight");
        let &[_, rank] = self.shape(&up)?.1 else {
            return Self::form(&up, "not a matrix".to_owned());
        };
        let up = self.rows(&[up], rank)?;
        Ok(move |memory: &Packed| Mixer {
            norm: norm(memory),
            down: down(memory),
            up: up(memory),
        })
    }

    fn gated_residual(
        &mut self,
        prefix: &str,
        width: usize,
    ) -> Result<impl FnOnce(&Packed) -> GatedResidual + use<>, Error> {
        let mixer = self.mixer(prefix, width)?;
        let inject = self.rows(&[format!("{prefix}block_inject_weight.weight")], width)?;
        Ok(move |memory: &Packed| GatedResidual {
            mixer: mixer(memory),
            inject: inject(memory),
        })
    }

    fn delta_net(&mut self, prefix: &str, hidden: usize) -> Result<impl FnOnce(&Packed) -> DeltaNet + use<>, Error> {
        let qkv = self.matrix(format!("{prefix}in_proj_qkv"))?;
        let z = self.matrix(format!("{prefix}in_proj_z"))?;
        let out = self.matrix(format!("{prefix}out_proj"))?;
        let gates = ["a", "b"].map(|gate| format!("{prefix}in_proj_{gate}.weight"));
        let gates = self.rows_f32(&gates, hidden)?;
        let conv = self.conv(format!("{prefix}conv1d.weight"), Ty::F32)?;
        let dt_bias = self.vector(format!("{prefix}dt_bias"), same)?;
        let decay = self.vector(format!("{prefix}A_log"), |log| -log.exp())?;
        let norm = self.vector(format!("{prefix}norm.weight"), same)?;
        Ok(move |memory: &Packed| DeltaNet {
            qkv: qkv(memory),
            z: z(memory),
            out: out(memory),
            gates: gates(memory),
            conv: conv(memory),
            dt_bias: dt_bias(memory),
            decay: decay(memory),
            norm: norm(memory),
        })
    }

    fn sparse(&mut self, prefix: &str) -> Result<impl FnOnce(&Packed) -> Sparse + use<>, Error> {
        let q = self.matrix(format!("{prefix}q_proj"))?;
        let k = self.matrix(format!("{prefix}k_proj"))?;
        let v = self.matrix(format!("{prefix}v_proj"))?;
        let o = self.matrix(format!("{prefix}o_proj"))?;
        let q_norm = self.vector(format!("{prefix}q_norm.weight"), with_one)?;
        let k_norm = self.vector(format!("{prefix}k_norm.weight"), with_one)?;
        let index_qk = self.matrix(format!("{prefix}indexer.index_qk_proj"))?;
        let index_q_norm = self.vector(format!("{prefix}indexer.q_layernorm.weight"), with_one)?;
        let index_k_norm = self.vector(format!("{prefix}indexer.k_layernorm.weight"), with_one)?;
        Ok(move |memory: &Packed| Sparse {
            q: q(memory),
            k: k(memory),
            v: v(memory),
            o: o(memory),
            q_norm: q_norm(memory),
            k_norm: k_norm(memory),
            indexer: Indexer {
                qk: index_qk(memory),
                q_norm: index_q_norm(memory),
                k_norm: index_k_norm(memory),
            },
        })
    }

    fn moe(&mut self, prefix: &str, config: &Config) -> Result<impl FnOnce(&Packed) -> Moe + use<>, Error> {
        let router = ["gate", "shared_expert_gate"].map(|name| format!("{prefix}{name}.weight"));
        let router_f32 = self.rows_f32(&router, config.hidden())?;
        let router_f16 = self.rows(&router, config.hidden())?;
        let mut stack = |name: &str| {
            let names = (0..config.experts()).map(|expert| format!("{prefix}experts.{expert}.{name}_proj"));
            self.stack(&names.collect::<Vec<_>>())
        };
        let (gate, up, down) = (stack("gate")?, stack("up")?, stack("down")?);
        let mut shared = |name: &str| self.matrix(format!("{prefix}shared_expert.{name}_proj"));
        let (shared_gate, shared_up, shared_down) = (shared("gate")?, shared("up")?, shared("down")?);
        Ok(move |memory: &Packed| Moe {
            router: router_f32(memory),
            router_f16: router_f16(memory),
            gate: gate(memory),
            up: up(memory),
            down: down(memory),
            shared: [shared_gate(memory), shared_up(memory), shared_down(memory)],
        })
    }

    fn ngram(&mut self, prefix: &str) -> Result<impl FnOnce(&Packed) -> Ngram + use<>, Error> {
        let matrices = ["key", "value"].map(|name| format!("{prefix}{name}_proj.weight"));
        let &[_, inputs] = self.shape(&matrices[0])?.1 else {
            return Self::form(&matrices[0], "not a matrix".to_owned());
        };
        let key_value = self.rows(&matrices, inputs)?;
        let query_norm = self.vector(format!("{prefix}norm_query.weight"), same)?;
        let key_norm = self.vector(format!("{prefix}norm_key.weight"), same)?;
        let conv_norm = self.vector(format!("{prefix}norm_conv.weight"), same)?;
        let conv = self.conv(format!("{prefix}conv1d.weight"), Ty::F16)?;
        Ok(move |memory: &Packed| Ngram {
            key_value: key_value(memory),
            query_norm: query_norm(memory),
            key_norm: key_norm(memory),
            conv_norm: conv_norm(memory),
            conv: conv(memory),
        })
    }

    fn layer(&mut self, config: &Config, index: usize) -> Result<Place<Layer>, Error> {
        let (kind, prefix) = (config.layers()[index], format!("{TEXT}layers.{index}."));
        let (hidden, width) = (config.hidden(), config.gated_residual().branches * config.hidden());
        let ngram = match kind.ngram {
            true => Some(self.ngram(&format!("{prefix}ple."))?),
            false => None,
        };
        let attention_residual = self.gated_residual(&format!("{prefix}attn_hyper_connection."), width)?;
        let attention: Place<Attention> = match kind.attention {
            AttentionKind::GatedDeltaNet => {
                let part = self.delta_net(&format!("{prefix}linear_attn."), hidden)?;
                Box::new(move |memory| Attention::DeltaNet(part(memory)))
            }
            AttentionKind::Sparse => {
                let part = self.sparse(&format!("{prefix}self_attn."))?;
                Box::new(move |memory| Attention::Sparse(part(memory)))
            }
        };
        let moe_residual = self.gated_residual(&format!("{prefix}mlp_hyper_connection."), width)?;
        let moe = self.moe(&format!("{prefix}mlp."), config)?;
        Ok(Box::new(move |memory| Layer {
            ngram: ngram.map(|ngram| ngram(memory)),
            attention_residual: attention_residual(memory),
            attention: attention(memory),
            moe_residual: moe_residual(memory),
            moe: moe(memory),
        }))
    }

    /// The mixer after the last layer, the output head and the rates of the positions.
    fn ends(&mut self, config: &Config) -> Result<Place<Ends>, Error> {
        let width = config.gated_residual().branches * config.hidden();
        let mixer = self.mixer(&format!("{TEXT}hyper_connection_mixer."), width)?;
        let head = self.matrix(HEAD.trim_end_matches(".weight").to_owned())?;
        let rates = config.rope().rates().to_vec();
        let d = Desc::new(Ty::F32, &[rates.len() as i64]);
        let rates = self.add(Vec::new(), Values::Given(rates), d)?;
        Ok(Box::new(move |memory| Ends {
            mixer: mixer(memory),
            head: head(memory),
            rates: rates(memory),
        }))
    }
}

/// The weights of a pack before they have memory: what each region holds, and from which tensors.
pub struct WeightPlan<'a> {
    source: &'a CheckpointSource,
    regions: Regions,
}

impl<'a> WeightPlan<'a> {
    /// Plans the weights of the pack that `source` opened.
    ///
    /// # Errors
    ///
    /// Returns an [`Error::Model`] for a model that is not an EXL3 pack, whose output head is the embedding, or whose
    /// Gated DeltaNet has another output gate than `sigmoid`. Returns an [`Error::Form`] for the first tensor that the
    /// kernels do not take as it is: a matrix that is not quantized or has a number of bits for which there is no
    /// kernel, the experts of a layer with different numbers of bits, or another type.
    pub fn new(source: &'a CheckpointSource) -> Result<Self, Error> {
        let regions = Regions::new(source.checkpoint(), source.config())?;
        Ok(Self { source, regions })
    }

    /// The bytes of the device's memory that the weights will take.
    pub fn bytes(&self) -> usize {
        self.regions.bytes()
    }

    /// Allocates the memory, and fills it from the pack. It reads one layer at a time, so beside what the source of the
    /// plan holds, the host has the bytes of one layer at once.
    ///
    /// # Errors
    ///
    /// Returns the error of a read, or an [`Error::Runtime`] if the device has no memory or refuses a copy.
    pub fn load(self, be: &Backend) -> Result<Weights, Error> {
        let checkpoint = self.source.checkpoint();
        self.regions.place(|what, entries| {
            let memory = be.packed(entries.iter().map(|entry| entry.d), what, true)?;
            fill(&memory, entries, checkpoint)?;
            Ok(memory)
        })
    }
}

/// The regions of a [`WeightPlan`]: one for each layer, and one for what comes after them.
struct Regions {
    layers: Vec<Region<Layer>>,
    ends: Region<Ends>,
}

impl Regions {
    fn new(tensors: &dyn Tensors, config: &Config) -> Result<Self, Error> {
        let refused = |reason: &str| Err(Error::Model(reason.to_owned()));
        if config.layout() != Layout::Exl3 {
            return refused("it is not a pack in the EXL3 format");
        }
        if config.tied_head() {
            return refused("its output head is the embedding, for which there is no kernel");
        }
        // No size of a tensor shows this one.
        if config.gated_delta_net().output_gate != OutputGate::Sigmoid {
            return refused("the output gate of its Gated DeltaNet is not `sigmoid`, the one that the kernel has");
        }
        let layer = |index| {
            let what = format!("the weights of layer {index}");
            Region::new(what, tensors, |shelf| shelf.layer(config, index))
        };
        Ok(Self {
            layers: (0..config.layers().len()).map(layer).collect::<Result<_, _>>()?,
            ends: Region::new("the weights after the layers".to_owned(), tensors, |shelf| {
                shelf.ends(config)
            })?,
        })
    }

    fn bytes(&self) -> usize {
        self.layers.iter().map(Region::bytes).sum::<usize>() + self.ends.bytes()
    }

    /// The weights in the memory that `make` gives for each region.
    fn place(self, mut make: impl FnMut(&str, &[Entry]) -> Result<Packed, Error>) -> Result<Weights, Error> {
        let mut memory = Vec::with_capacity(self.layers.len() + 1);
        let mut layers = Vec::with_capacity(self.layers.len());
        for Region { what, entries, place } in self.layers {
            let region = make(&what, &entries)?;
            layers.push(place(&region));
            memory.push(region);
        }
        let Region { what, entries, place } = self.ends;
        let region = make(&what, &entries)?;
        let Ends { mixer, head, rates } = place(&region);
        memory.push(region);
        Ok(Weights {
            layers,
            mixer,
            head,
            rates,
            memory,
        })
    }
}

/// Reads the tensors of `entries` from the pack, and writes them to their places in `memory`.
fn fill(memory: &Packed, entries: &[Entry], checkpoint: &Checkpoint) -> Result<(), Error> {
    let tensor = |name: &String| checkpoint.tensor(name).expect("a plan names only tensors of its pack");
    let names = || entries.iter().flat_map(|entry| &entry.names);
    let spans: Vec<Span> = names().map(|name| Span::whole(tensor(name))).collect();
    let bytes = checkpoint.read(&spans)?.wait()?;
    // The bytes of the spans follow one another, so those of an entry are in one piece.
    let mut read = 0;
    for entry in entries {
        let tensors: Vec<(Dtype, Range<usize>)> = entry
            .names
            .iter()
            .map(|name| {
                let tensor = tensor(name);
                let first = read;
                read += tensor.byte_len();
                (tensor.dtype(), first..read)
            })
            .collect();
        let to = memory.ext(entry.at, entry.d);
        let all = bytes.as_slice();
        match &entry.values {
            Values::Same => {
                let first = tensors.first().map_or(read, |(_, range)| range.start);
                h2d(&to, 0, &all[first..read])?;
            }
            Values::F32(change) => {
                let mut values = Vec::with_capacity(entry.d.nbytes());
                for (dtype, range) in tensors {
                    let widened = f32s(dtype, &all[range])?;
                    values.extend(widened.into_iter().flat_map(|value| change(value).to_le_bytes()));
                }
                h2d(&to, 0, &values)?;
            }
            Values::Given(values) => {
                let values: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
                h2d(&to, 0, &values)?;
            }
        }
    }
    Ok(())
}

/// The published pack without its bytes, for the tests of this crate: the list of its tensors, and weights at addresses
/// that nothing reads.
#[cfg(test)]
pub(crate) mod published {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;

    use inspiral_loader::Dtype;
    use inspiral_qwen4::config::Config;
    use inspiral_runtime::mem::{Packed, pack};
    use serde_json::{Value, json};

    use super::{Regions, Tensors, Weights};
    use crate::error::Error;

    pub(crate) type List = BTreeMap<String, (Dtype, Vec<usize>)>;

    impl Tensors for List {
        fn tensor(&self, name: &str) -> Option<(Dtype, &[usize])> {
            self.get(name).map(|(dtype, shape)| (*dtype, shape.as_slice()))
        }
    }

    fn read(file: &str) -> String {
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../qwen4/tests/data");
        fs::read_to_string(data.join(file)).unwrap()
    }

    /// The published configuration as that of a pack, with `change` made to it.
    pub(crate) fn config(change: impl FnOnce(&mut Value)) -> Config {
        let mut value: Value = serde_json::from_str(&read("qwen4/config.json")).unwrap();
        value["quantization_config"] = json!({ "quant_method": "exl3", "bits": 4.17 });
        change(&mut value);
        Config::from_json(&value.to_string()).unwrap()
    }

    /// The tensors of the published pack. The list has one line for the same tensor of all experts of a layer.
    pub(crate) fn list() -> List {
        let mut list = List::new();
        for line in read("pack/tensors.txt").lines().filter(|line| !line.starts_with('#')) {
            let fields: Vec<&str> = line.split('\t').collect();
            let [name, dtype, shape] = fields[..] else {
                panic!("not three fields: {line}")
            };
            let dtype = match dtype {
                "BF16" => Dtype::BF16,
                "F16" => Dtype::F16,
                "I16" => Dtype::I16,
                "I32" => Dtype::I32,
                "I64" => Dtype::I64,
                other => panic!("a type that the list does not have: {other}"),
            };
            let sizes = shape.split(',').filter(|size| !size.is_empty());
            let tensor = (dtype, sizes.map(|size| size.parse().unwrap()).collect::<Vec<usize>>());
            match name.split_once(".*.") {
                Some((layer, rest)) => {
                    list.extend((0..256).map(|expert| (format!("{layer}.{expert}.{rest}"), tensor.clone())));
                }
                None => {
                    list.insert(name.to_owned(), tensor);
                }
            }
        }
        list
    }

    pub(super) fn plan(list: &List, config: &Config) -> Result<Regions, Error> {
        Regions::new(list, config)
    }

    /// The weights of the published pack, each region at an address of its own.
    pub(crate) fn weights() -> Weights {
        weights_of(&list())
    }

    /// The same for a pack with the tensors of `list`.
    pub(crate) fn weights_of(list: &List) -> Weights {
        let mut at = 1 << 40;
        let place = plan(list, &config(|_| ())).unwrap().place(|_, entries| {
            let size = entries.iter().fold(0, |end, entry| pack(end, &entry.d));
            // SAFETY: the tests record over these weights, and nothing reads or runs them.
            let region = unsafe { Packed::fake(at, size) };
            at += 1 << 36;
            Ok(region)
        });
        place.unwrap()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use inspiral_loader::Dtype;
    use inspiral_qwen4::checkpoint::TEXT;
    use inspiral_runtime::ops::ngram::ngram_embedding;
    use inspiral_runtime::ops::residual::spread;
    use inspiral_runtime::rec::{Desc, Rec};
    use inspiral_runtime::tensor::Ty::{self, F16, F32, I16};
    use serde_json::json;

    use super::published::{List, config, list, plan, weights};
    use super::{Attention, Matrix, Stack};
    use crate::error::Error;

    /// The error of the plan of the published pack after `change`: the tensor and the reason.
    fn refused(change: impl FnOnce(&mut List)) -> (String, String) {
        let mut list = list();
        change(&mut list);
        match plan(&list, &config(|_| ())).err() {
            Some(Error::Form { name, reason }) => (name, reason),
            other => panic!("expected a refused tensor, got {other:?}"),
        }
    }

    #[test]
    fn the_memory_is_known_before_the_pack_is_read() {
        let (plan, weights) = (plan(&list(), &config(|_| ())).unwrap(), weights());
        // Computed from the list apart from this crate, each tensor rounded up to 128 bytes: 17.73 GiB.
        assert_eq!(plan.bytes(), 19_036_839_552);
        assert_eq!(weights.bytes(), plan.bytes());
        let of = |stack: &Stack| {
            [&stack.trellis, &stack.suh, &stack.svh]
                .map(|e| e.d.nbytes())
                .iter()
                .sum::<usize>()
        };
        let experts = weights.layers.iter().map(|layer| &layer.moe);
        let experts: usize = experts.map(|moe| of(&moe.gate) + of(&moe.up) + of(&moe.down)).sum();
        assert_eq!(experts, 16_420_700_160);
    }

    #[test]
    fn every_tensor_of_the_text_model_has_its_place() {
        let (list, config) = (list(), config(|_| ()));
        let plan = plan(&list, &config).unwrap();
        let entries = plan.layers.iter().flat_map(|region| &region.entries);
        let mut planned: Vec<&str> = entries
            .chain(&plan.ends.entries)
            .flat_map(|entry| &entry.names)
            .map(String::as_str)
            .collect();
        planned.sort_unstable();
        // The matrix of each router is there in two types, and nothing else is there twice.
        let twice = planned.windows(2).filter(|pair| pair[0] == pair[1]).map(|pair| pair[0]);
        assert!(
            twice
                .clone()
                .all(|name| name.ends_with(".mlp.gate.weight") || name.ends_with(".shared_expert_gate.weight"))
        );
        assert_eq!(twice.count(), 2 * 40);
        // What stays on the CPU: the embedding, the n-gram table with its hash, and the tensors that name the codebook.
        let left = |name: &str| {
            name.ends_with(".mul1") || name.contains(".ngram_embedding.") || name.contains(".embed_tokens.")
        };
        let text = list.keys().map(String::as_str);
        let text: BTreeSet<&str> = text
            .filter(|name| (name.starts_with(TEXT) || name.starts_with("lm_head.")) && !left(name))
            .collect();
        assert_eq!(planned.into_iter().collect::<BTreeSet<_>>(), text);
    }

    #[test]
    fn the_builders_take_every_weight() {
        let (weights, r, eps) = (weights(), Rec::new(), 1e-6);
        let matrix = |matrix: &Matrix, bits, inputs, outputs| {
            let dims = matrix.of(&r).unwrap().dims();
            assert_eq!((dims.k, 16 * dims.kts, 16 * dims.nts), (bits, inputs, outputs));
        };
        let is = |e: &super::Ext, ty: Ty, ne: &[i64]| assert_eq!(e.d, Desc::new(ty, ne));
        assert_eq!(weights.layers.len(), 40);
        for (index, layer) in weights.layers.iter().enumerate() {
            assert_eq!(layer.ngram.is_some(), index == 1);
            if let Some(ngram) = &layer.ngram {
                ngram.of(&r, eps).unwrap();
                is(&ngram.key_value, F16, &[2048, 4 * 2048 + 2048]);
            }
            layer.attention_residual.of(&r, eps).unwrap();
            layer.moe_residual.of(&r, eps).unwrap();
            match &layer.attention {
                Attention::DeltaNet(net) => {
                    assert_ne!(index % 4, 3);
                    matrix(&net.qkv, 8, 2048, 8192);
                    matrix(&net.z, 8, 2048, 4096);
                    matrix(&net.out, 8, 4096, 2048);
                    is(&net.gates, F32, &[2048, 2 * 32]);
                    is(&net.conv, F32, &[4, 8192]);
                    is(&net.dt_bias, F32, &[32]);
                    is(&net.decay, F32, &[32]);
                    is(&net.norm, F32, &[128]);
                }
                Attention::Sparse(sparse) => {
                    assert_eq!(index % 4, 3);
                    matrix(&sparse.q, 8, 2048, 8192);
                    matrix(&sparse.k, 8, 2048, 512);
                    matrix(&sparse.v, 8, 2048, 512);
                    matrix(&sparse.o, 8, 4096, 2048);
                    matrix(&sparse.indexer.qk, 8, 2048, 5 * 128);
                    is(&sparse.q_norm, F32, &[256]);
                    is(&sparse.k_norm, F32, &[256]);
                    is(&sparse.indexer.q_norm, F32, &[128]);
                    is(&sparse.indexer.k_norm, F32, &[128]);
                }
            }
            let moe = &layer.moe;
            is(&moe.router, F32, &[2048, 257]);
            is(&moe.router_f16, F16, &[2048, 257]);
            for (stack, inputs, outputs) in [(&moe.gate, 2048, 512), (&moe.up, 2048, 512), (&moe.down, 512, 2048)] {
                let stack = stack.of(&r).unwrap();
                let dims = stack.dims();
                assert_eq!((dims.k, 16 * dims.kts, 16 * dims.nts), (4, inputs, outputs));
                assert_eq!(stack.experts(), 256);
            }
            let [gate, up, down] = &moe.shared;
            matrix(gate, 8, 2048, 512);
            matrix(up, 8, 2048, 512);
            matrix(down, 8, 512, 2048);
        }
        weights.mixer.of(&r, eps).unwrap();
        matrix(&weights.head, 5, 2048, 248_320);
        is(&weights.head.trellis, I16, &[80, 15_520, 128]);
        is(&weights.rates, F32, &[32]);
    }

    #[test]
    fn the_three_norms_of_the_ngram_embedding_keep_their_places() {
        // They have the same type and size, so no builder can tell them apart.
        let (weights, r) = (weights(), Rec::new());
        let ngram = weights.layers[1].ngram.as_ref().unwrap();
        let input = |ne: &[i64]| r.input(F32, ne).unwrap();
        let stream = spread(&r, input(&[2048, 3])).unwrap();
        let (key, value, window) = (input(&[8192, 3]), input(&[2048, 3]), input(&[9, 2056]));
        let of = ngram.of(&r, 1e-6).unwrap();
        let (stream, _) = ngram_embedding(&r, stream, key, value, &of, window).unwrap();
        // The convolution reads the stream, the rows, the taps and the norm before it. The rows are the window's, then
        // those of the gates, which read the stream, the key, the value and the norms of the query and of the key.
        let convolution = stream.tensor();
        let gates = r.src(r.src(convolution, 1).unwrap(), 1).unwrap();
        assert_eq!(r.src(gates, 1), Some(key));
        assert_eq!(r.src(gates, 3), Some(r.external(&ngram.query_norm)));
        assert_eq!(r.src(gates, 4), Some(r.external(&ngram.key_norm)));
        assert_eq!(r.src(convolution, 2), Some(r.external(&ngram.conv)));
        assert_eq!(r.src(convolution, 3), Some(r.external(&ngram.conv_norm)));
    }

    #[test]
    fn a_form_without_a_kernel_is_refused_before_anything_is_read() {
        let layer = format!("{TEXT}layers.3.");
        let (expert, query) = (
            format!("{layer}mlp.experts.7.up_proj"),
            format!("{layer}self_attn.q_proj"),
        );
        // Experts with other bits than the first of their layer, and all of them with 6 or with 2.5.
        let other = refused(|list| list.get_mut(&format!("{expert}.trellis")).unwrap().1[2] = 48);
        let reason = "the shape [128, 32, 48], and the first expert has [128, 32, 64]";
        assert_eq!(other, (format!("{expert}.trellis"), reason.to_owned()));
        for (words, bits) in [(96, "6"), (40, "2.5"), (128, "8")] {
            let all = refused(|list| {
                let up = |name: &str| name.starts_with(&layer) && name.ends_with(".up_proj.trellis");
                let experts = list
                    .iter_mut()
                    .filter(|(name, _)| up(name) && name.contains(".experts."));
                experts.for_each(|(_, (_, shape))| shape[2] = words);
            });
            let reason = format!("{bits} bits, and there are kernels of the experts for [2, 3, 4, 5]");
            assert_eq!(all, (format!("{layer}mlp.experts.0.up_proj.trellis"), reason));
        }
        let matrix = refused(|list| list.get_mut(&format!("{query}.trellis")).unwrap().1[2] = 112);
        let reason = "7 bits, and there are kernels of a matrix for [2, 3, 4, 5, 8]";
        assert_eq!(matrix, (format!("{query}.trellis"), reason.to_owned()));
        // A matrix that is not quantized, and a gated residual in another type.
        let dense = refused(|list| {
            for tensor in ["trellis", "suh", "svh", "mul1"] {
                list.remove(&format!("{query}.{tensor}"));
            }
            list.insert(format!("{query}.weight"), (Dtype::F16, vec![8192, 2048]));
        });
        assert_eq!(dense, (query, "the matrix is not quantized in EXL3".to_owned()));
        let norm = format!("{layer}mlp_hyper_connection.hc_norm.weight");
        let narrow = refused(|list| list.get_mut(&norm).unwrap().0 = Dtype::BF16);
        assert_eq!(
            narrow,
            (norm, "the type BF16, for a tensor F16 of the device".to_owned())
        );
        let scales = format!("{layer}mlp.experts.7.up_proj.svh");
        let short = refused(|list| list.get_mut(&scales).unwrap().1[0] = 496);
        let reason = "131056 values, for a tensor of the dims [512, 256, 1, 1]";
        assert_eq!(short, (format!("{layer}mlp.experts.0.up_proj.svh"), reason.to_owned()));
        let missing = format!("{layer}mlp.gate.weight");
        let gone = refused(|list| drop(list.remove(&missing)));
        assert_eq!(gone, (missing.clone(), "the pack has no such tensor".to_owned()));
        let quantized = refused(|list| {
            list.remove(&missing);
            list.insert(format!("{layer}mlp.gate.trellis"), (Dtype::I16, vec![128, 16, 128]));
        });
        let reason = "the matrix is quantized, and its kernel takes it as it was";
        assert_eq!(quantized, (missing, reason.to_owned()));
    }

    #[test]
    fn another_model_is_refused() {
        let reason = |config| match plan(&list(), &config).err() {
            Some(Error::Model(reason)) => reason,
            other => panic!("expected a refused model, got {other:?}"),
        };
        let published = config(|value| drop(value.as_object_mut().unwrap().remove("quantization_config")));
        assert_eq!(reason(published), "it is not a pack in the EXL3 format");
        let tied = config(|value| value["tie_word_embeddings"] = json!(true));
        assert_eq!(
            reason(tied),
            "its output head is the embedding, for which there is no kernel"
        );
        // `silu` is also what a file without the value means.
        for gate in [json!("silu"), json!(null)] {
            let other = config(|value| value["text_config"]["output_gate_type"] = gate);
            let expected = "the output gate of its Gated DeltaNet is not `sigmoid`, the one that the kernel has";
            assert_eq!(reason(other), expected);
        }
    }
}
