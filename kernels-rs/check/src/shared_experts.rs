//! The experts' products where several rows use one expert: the table of `exl3_share` against one that is built here,
//! and `exl3_linear_shared` against `exl3_linear_ids`, which decodes an expert for each slot, bit for bit, and that one
//! against the CPU model.

use std::error::Error;
use std::fmt::{self, Display, Formatter};

use inspiral_kernel_abi::exl3_share::{BLOCK, LDS_BYTES, MAX_SLOTS, PER, PLACE};
use inspiral_kernel_abi::k::{exl3_linear_ids, exl3_linear_shared, exl3_share};
use inspiral_kernel_abi::{self as abi, In, InOut, KernelId, Out, exl3_linear as linear};

use crate::cases::{Layer, Random, distance};
use crate::hip::{Buffer, Device, HipError, Launch};
use crate::{Guarded, LDS, MARK, Outcome, TOLERANCE, model};

/// How the rows of a launch choose their experts.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Choice {
    /// No expert twice.
    Apart,
    /// Every row the same ones, in the same order.
    Same,
    /// Out of a few more than a row takes, so that an expert has from 1 slot to one in each row.
    Mixed,
    /// One expert in every slot, which no router gives.
    One,
}

impl Display for Choice {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Apart => "no expert twice",
            Self::Same => "the same experts",
            Self::Mixed => "some experts twice or more",
            Self::One => "one expert in all slots",
        })
    }
}

/// Each slot's expert, out of `experts`, for `rows` rows of `used`.
fn choose(choice: Choice, random: &mut Random, experts: usize, rows: usize, used: usize) -> Vec<i32> {
    let mut pick = |from: usize, count: usize| -> Vec<i32> {
        let mut all: Vec<i32> = (0..from as i32).collect();
        for place in 0..count {
            let other = place + (random.next() >> 20) as usize % (from - place);
            all.swap(place, other);
        }
        all.truncate(count);
        all
    };
    match choice {
        Choice::Apart => pick(experts, rows * used),
        Choice::Same => pick(experts, used).repeat(rows),
        Choice::Mixed => (0..rows)
            .flat_map(|_| pick(experts.min(used + used / 2), used))
            .collect(),
        Choice::One => vec![pick(experts, 1)[0]; rows * used],
    }
}

/// The table that `exl3_share` makes of `ids`.
fn table(ids: &[i32]) -> Vec<i32> {
    let mut places: Vec<(i32, Vec<i32>)> = Vec::new();
    for (slot, &expert) in (0..).zip(ids) {
        match places
            .iter_mut()
            .find(|(of, slots)| *of == expert && slots.len() < PER as usize)
        {
            Some((_, slots)) => slots.push(slot),
            None => places.push((expert, vec![slot])),
        }
    }
    places.resize(ids.len(), (-1, Vec::new()));
    places
        .into_iter()
        .flat_map(|(expert, mut slots)| {
            let count = slots.len() as i32;
            slots.resize(PER as usize, -1);
            [expert, count].into_iter().chain(slots)
        })
        .collect()
}

/// The table of `ids` by the kernel.
fn share(device: &Device, ids: &[i32]) -> Result<Vec<i32>, Box<dyn Error>> {
    let given = device.buffer(ids)?;
    let found = Guarded::new(device, &vec![MARK as i32; ids.len() * PLACE as usize], MARK as i32)?;
    let args = exl3_share::Args {
        ids: In(given.as_ptr()),
        table: Out(found.as_ptr()),
        slots: u32::try_from(ids.len())?,
    };
    let launch = Launch {
        blocks: [1; 3],
        threads: BLOCK,
        lds: LDS_BYTES,
    };
    // SAFETY: the buffers have `slots` ids and `slots` places.
    unsafe { device.run::<exl3_share::K>(KernelId::exl3_share, &args, launch) }?;
    found.read(KernelId::exl3_share)
}

/// A stack of experts on the device, and some rows of activations.
struct Stack<'a> {
    device: &'a Device,
    layers: Vec<Layer>,
    trellis: Buffer<'a, u16>,
    suh: Buffer<'a, f32>,
    svh: Buffer<'a, f32>,
    /// A row for each slot.
    x: Vec<f32>,
    given: Buffer<'a, f32>,
}

/// The slots of a launch, `to` of them to an input.
#[derive(Clone, Copy)]
struct Slots<'a> {
    ids: &'a [i32],
    to: u32,
    split: u32,
}

impl<'a> Stack<'a> {
    fn random(device: &'a Device, [inputs, outputs]: [usize; 2], k: u32, experts: usize) -> Result<Self, HipError> {
        let mut random = Random(7 + u64::from(k));
        // One layer's bits, turned by another number of tiles for each expert, and scales of its own.
        let first = Layer::random(inputs, outputs, k);
        let layers: Vec<Layer> = (0..experts).map(|expert| first.turned(expert, &mut random)).collect();
        let x = first.activations(MAX_SLOTS as usize / 4);
        Ok(Self {
            trellis: device.buffer(
                &layers
                    .iter()
                    .flat_map(|layer| &layer.trellis)
                    .copied()
                    .collect::<Vec<_>>(),
            )?,
            suh: device.buffer(&layers.iter().flat_map(|layer| &layer.suh).copied().collect::<Vec<_>>())?,
            svh: device.buffer(&layers.iter().flat_map(|layer| &layer.svh).copied().collect::<Vec<_>>())?,
            given: device.buffer(&x)?,
            x,
            layers,
            device,
        })
    }

    /// The tile rows and columns, and the rate.
    fn sizes(&self) -> (u32, u32, u32) {
        let layer = &self.layers[0];
        ((layer.suh.len() / 16) as u32, (layer.svh.len() / 16) as u32, layer.k)
    }

    /// The splits that both kernels can have.
    fn splits(&self) -> impl Iterator<Item = u32> {
        let (kts, ..) = self.sizes();
        let fits = move |split: u32| {
            abi::exl3_linear_shared::lds_bytes(kts / split).max(linear::lds_bytes(kts / split, 1)) <= LDS
        };
        (1..=kts / 8).filter(move |split| (kts / 8).is_multiple_of(*split) && fits(*split))
    }

    /// The bits of each slot's output: by `exl3_linear_ids`, or with a table by `exl3_linear_shared`.
    fn product(&self, slots: Slots<'_>, table: Option<&[i32]>) -> Result<Vec<u32>, Box<dyn Error>> {
        let (kts, nts, k) = self.sizes();
        let (groups, count) = (nts.div_ceil(linear::COLS), u32::try_from(slots.ids.len())?);
        let part = vec![MARK; (count * groups * slots.split * linear::COLS * 16) as usize];
        let part = Guarded::new(self.device, &part, MARK)?;
        let counters = Guarded::new(self.device, &vec![0; (count * groups) as usize], MARK)?;
        let y = Guarded::new(self.device, &vec![MARK; (count * nts * 16) as usize], MARK)?;
        let list = self.device.buffer(table.unwrap_or(slots.ids))?;
        let args = exl3_linear_ids::Args {
            x: In(self.given.as_ptr()),
            trellis: In(self.trellis.as_ptr()),
            suh: In(self.suh.as_ptr()),
            svh: In(self.svh.as_ptr()),
            y: Out(y.as_ptr().cast()),
            part: InOut(part.as_ptr().cast()),
            counters: InOut(counters.as_ptr()),
            ids: In(list.as_ptr()),
            kts,
            nts,
            k,
            x_div: slots.to,
        };
        let launch = |lds| Launch {
            blocks: [groups, slots.split, count],
            threads: linear::BLOCK,
            lds,
        };
        let id = match table {
            None => {
                let id = KernelId::exl3_linear_ids;
                // SAFETY: the buffers have the sizes that the kernel's description gives for these numbers, and each
                // id is an expert of the stack.
                unsafe {
                    self.device
                        .run::<exl3_linear_ids::K>(id, &args, launch(linear::lds_bytes(kts / slots.split, 1)))
                }?;
                id
            }
            Some(_) => {
                let id = KernelId::exl3_linear_shared;
                let args = exl3_linear_shared::Args {
                    x: args.x,
                    trellis: args.trellis,
                    suh: args.suh,
                    svh: args.svh,
                    y: args.y,
                    part: args.part,
                    counters: args.counters,
                    table: args.ids,
                    kts,
                    nts,
                    k,
                    x_div: slots.to,
                };
                let lds = abi::exl3_linear_shared::lds_bytes(kts / slots.split);
                // SAFETY: as above, and the table has a place for each slot, with slots that there are.
                unsafe { self.device.run::<exl3_linear_shared::K>(id, &args, launch(lds)) }?;
                id
            }
        };
        part.read(id)?;
        if counters.read(id)?.iter().any(|&count| count != 0) {
            return Err(format!("{id:?} did not reset its counters").into());
        }
        y.read(id)
    }

    /// The largest distance of a slot's output from the model's.
    fn furthest(&self, slots: Slots<'_>, found: &[u32]) -> f64 {
        let (kts, nts, _) = self.sizes();
        let (inputs, outputs) = (kts as usize * 16, nts as usize * 16);
        let far = slots
            .ids
            .iter()
            .zip(found.chunks_exact(outputs))
            .enumerate()
            .map(|(slot, (&expert, found))| {
                let layer = &self.layers[expert as usize];
                let x = &self.x[slot / slots.to as usize * inputs..][..inputs];
                let expected = model::linear(&layer.linear(), &layer.suh, &layer.svh, x);
                let found: Vec<f64> = found.iter().map(|&bits| f32::from_bits(bits).into()).collect();
                distance(&found, &expected)
            });
        // `max` would drop a NaN.
        far.fold(
            0.0,
            |max: f64, far| if far.is_nan() { f64::INFINITY } else { max.max(far) },
        )
    }
}

/// The values of two outputs that do not have the same bits.
fn others(found: &[u32], expected: &[u32]) -> usize {
    assert_eq!(found.len(), expected.len());
    found
        .iter()
        .zip(expected)
        .filter(|(found, expected)| found != expected)
        .count()
}

/// All checks of the products with shared experts.
pub fn check(device: &Device) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let mut outcomes = vec![check_tables(device)?];
    // The experts of GLM's shape and of Qwen4's, and two with a group that is not full.
    for (sizes, k, experts) in [
        ([4096, 2048], 2, 26),
        ([2048, 4096], 3, 26),
        ([2048, 512], 4, 66),
        ([512, 2048], 5, 66),
        ([1152, 384], 2, 66),
        ([128, 640], 3, 66),
        // Up to the 512 tile rows whose two slots fill the LDS of a block.
        ([8192, 256], 2, 26),
    ] {
        let stack = Stack::random(device, sizes, k, experts)?;
        outcomes.extend(check_stack(&stack)?);
    }
    Ok(outcomes)
}

/// Tables of 1 to all slots that there can be.
fn check_tables(device: &Device) -> Result<Outcome, Box<dyn Error>> {
    let mut random = Random(11);
    let (mut tables, mut wrong) = (0, 0);
    for slots in [1, 2, 3, 7, 8, 16, 24, 63, 64, 65, 128, 255, MAX_SLOTS as usize] {
        // From one expert in all slots to more experts than slots.
        for experts in [1, 2, 5, 18, 288] {
            let ids: Vec<i32> = (0..slots).map(|_| ((random.next() >> 20) % experts) as i32).collect();
            tables += 1;
            wrong += usize::from(share(device, &ids)? != table(&ids));
        }
    }
    let what = "exl3_share, 1 to 256 slots".to_owned();
    Ok((
        what,
        wrong == 0,
        format!("{wrong} of {tables} tables are not those of the CPU"),
    ))
}

fn check_stack(stack: &Stack<'_>) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let (kts, nts, k) = stack.sizes();
    let shape = format!("experts {} x {}, {k} bits", 16 * kts, 16 * nts);
    let mut random = Random(13);
    let (mut worst, mut controls) = (0.0_f64, 0);
    let mut differ = [(0, 0); 4];
    let choices = [Choice::Apart, Choice::Same, Choice::Mixed, Choice::One];
    for split in stack.splits() {
        for rows in [1, 2, 3, 4, 5, 8] {
            for (choice, (launches, wrong)) in choices.into_iter().zip(&mut differ) {
                // Three experts a row in some launches: a count of slots that is not a multiple of anything.
                let used = if rows == 5 { 3 } else { 8 };
                if choice == Choice::Apart && rows * used > stack.layers.len() {
                    continue;
                }
                let ids = choose(choice, &mut random, stack.layers.len(), rows, used);
                // An input for each row, as of the experts' gate and up, or for each slot, as of their down.
                for to in [used as u32, 1] {
                    let slots = Slots { ids: &ids, to, split };
                    let expected = stack.product(slots, None)?;
                    // The model is slow, and the other launches have the same bits or are wrong.
                    if rows == 2 && choice == Choice::Mixed && stack.layers.len() > 26 {
                        worst = worst.max(stack.furthest(slots, &expected));
                    }
                    let mut table = table(&ids);
                    *launches += 1;
                    *wrong += others(&stack.product(slots, Some(&table))?, &expected);
                    // A check that cannot fail shows nothing: two slots of two experts in each other's place.
                    if rows == 2 && choice == Choice::Apart && split == 1 {
                        table.swap(2, PLACE as usize + 2);
                        controls += usize::from(others(&stack.product(slots, Some(&table))?, &expected) > 0);
                    }
                }
            }
        }
    }
    let mut outcomes = Vec::new();
    for (choice, (launches, wrong)) in choices.into_iter().zip(differ) {
        outcomes.push((
            format!("exl3_linear_shared, {shape}, {choice}"),
            wrong == 0 && launches > 0,
            format!("{wrong} values have other bits than by exl3_linear_ids, in {launches} launches"),
        ));
    }
    if worst > 0.0 {
        let detail = format!("a slot off by {worst:.1e} at most");
        outcomes.push((
            format!("exl3_linear_ids, {shape}, against the model"),
            worst <= TOLERANCE,
            detail,
        ));
    }
    let detail = format!("{controls} of 2 launches differ");
    outcomes.push((
        format!("control: {shape}, two slots exchanged must differ"),
        controls == 2,
        detail,
    ));
    Ok(outcomes)
}
