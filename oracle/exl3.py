"""Writes the fixtures of the EXL3 decoder: `uv run --locked exl3.py` in this directory.

Any bits are a valid EXL3 ring, so the tensors are random bits with random scales. Two decoders in PyTorch, which run
on the CPU, give the expected values. The script downloads them at fixed commits and checks their hashes:

- `ref/frac_reconstruct.py` of Kyojin, for linear layers;
- `ngram_codec.py` of ExLlamaV3, for the rows of embeddings and n-gram tables.

`crates/exl3/tests/fixtures/linear.safetensors` has:

- `K.trellis` and `K.rotated` [128, 128], for each rate `K`: a layer of one block and its values before the Hadamard
  transforms, which the tests compare bit for bit;
- `layer.trellis`, `layer.suh`, `layer.svh`, `layer.rotated` [inputs, outputs] and `layer.weight` [outputs, inputs]: a
  layer of 2 by 3 blocks, so that the order of the blocks, the inputs and the outputs all show.

`crates/exl3/tests/fixtures/rows.safetensors` has:

- `ngram.K.trellis` and `ngram.K.rows` [3, 128], for each rate `K`: three rows of an n-gram table, without a bias;
- `NAME.trellis`, `NAME.signs` and `NAME.rows` [3, width], for the embeddings of `EMBEDDINGS`.
"""

import hashlib
import math
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import torch
from safetensors.torch import save_file

OUT = Path(__file__).resolve().parent.parent / "crates" / "exl3" / "tests" / "fixtures"

DECODERS = {
    "frac_reconstruct": (
        "https://raw.githubusercontent.com/Yamz-Labs/kyojin/94a6bb2eb7499e9cae77cd291de35185807ab1a2/ref/frac_reconstruct.py",
        "f86c63dd402f13dedfa9f0fad99aca9eb5b68de4cff390917eba9e35792b5b88",
    ),
    "ngram_codec": (
        "https://raw.githubusercontent.com/turboderp-org/exllamav3/01194eba7a506a160ec9e05c8e172f2361a0b519/exllamav3/modules/quant/exl3_lib/ngram_codec.py",
        "61b006490d62da3aacc7e49463479bf64458e1996b58bff83feacc3018bcdf9d",
    ),
}

RATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8)

# The inputs, the outputs and the rate of the layer.
LAYER = (256, 384, 2.5)

# The width of a row, the number of groups and the rate of each embedding. The second fills its last group with zeros.
EMBEDDINGS = {"whole": (512, 2, 6), "filled": (300, 2, 3)}


def decoders():
    """The two modules."""
    with TemporaryDirectory() as directory:
        for name, (url, digest) in DECODERS.items():
            with urlopen(url, timeout=60) as response:
                source = response.read()
            found = hashlib.sha256(source).hexdigest()
            # Not an `assert`, which `python -O` leaves out: this code runs next.
            if found != digest:
                raise RuntimeError(f"{url} has the hash {found}, expected {digest}")
            (Path(directory) / f"{name}.py").write_bytes(source)
        sys.path.insert(0, directory)
        try:
            return [import_module(name) for name in DECODERS]
        finally:
            sys.path.remove(directory)


def bits(*shape: int) -> torch.Tensor:
    return torch.randint(-(2**15), 2**15, shape, dtype=torch.int16)


def scales(*shape: int) -> torch.Tensor:
    """Scales of both signs, with absolute values from 1/64 to 1."""
    signs = torch.randint(0, 2, shape) * 2 - 1
    return (signs * 2 ** (-6 * torch.rand(shape))).half()


def hadamard(blocks: int) -> torch.Tensor:
    """The normalised Hadamard transform of each of `blocks` blocks of 128 values, as one matrix."""
    matrix = torch.ones(1, 1, dtype=torch.float64)
    for _ in range(7):
        matrix = torch.kron(torch.tensor([[1, 1], [1, -1]], dtype=torch.float64), matrix)
    return torch.kron(torch.eye(blocks, dtype=torch.float64), matrix / math.sqrt(128))


def dense(reconstruct, trellis: torch.Tensor, rate: float, suh: torch.Tensor, svh: torch.Tensor) -> torch.Tensor:
    """The weight [outputs, inputs] of a linear layer, computed in f64."""
    inputs, outputs = len(suh), len(svh)
    weight = hadamard(inputs // 128) @ reconstruct(trellis, rate).double() @ hadamard(outputs // 128)
    weight = suh.double()[:, None] * weight * svh.double()
    # The decoder's own weight is the same one, rounded to f16.
    rounded = reconstruct(trellis, rate, suh=suh, svh=svh, had=True).double()
    assert torch.allclose(weight, rounded, rtol=2**-10, atol=1e-5)
    return weight.T.float().contiguous()


def linear(reconstruct) -> dict[str, torch.Tensor]:
    tensors = {}
    for rate in RATES:
        trellis = bits(8, 8, int(16 * rate))
        tensors[f"{rate}.trellis"] = trellis
        tensors[f"{rate}.rotated"] = reconstruct(trellis, rate)
    inputs, outputs, rate = LAYER
    trellis, suh, svh = bits(inputs // 16, outputs // 16, int(16 * rate)), scales(inputs), scales(outputs)
    # The converter gives an output that is always zero the scale zero.
    svh[5] = 0
    tensors.update({"layer.trellis": trellis, "layer.suh": suh, "layer.svh": svh})
    tensors["layer.rotated"] = reconstruct(trellis, rate)
    tensors["layer.weight"] = dense(reconstruct, trellis, rate, suh, svh)
    return tensors


def rings(count: int, width: int, rate: int) -> torch.Tensor:
    """`count` rings of random bits, with a scale before each."""
    return torch.cat((scales(count, 1).view(torch.int16), bits(count, width * rate // 16)), dim=1)


def rows(codec) -> dict[str, torch.Tensor]:
    codebook = codec.mul1_codebook("cpu")
    tensors = {}
    for rate in range(1, 9):
        trellis = rings(3, 128, rate)
        tensors[f"ngram.{rate}.trellis"] = trellis
        tensors[f"ngram.{rate}.rows"] = codec.dequant_rows(trellis, rate, codebook)
    for name, (width, groups, rate) in EMBEDDINGS.items():
        trellis = rings(3 * groups, 256, rate)
        signs = (torch.randint(0, 2, (groups, 256)) * 2 - 1).half()
        values = codec.dequant_rows(trellis, rate, codebook, signs=signs.repeat(3, 1))
        tensors[f"{name}.trellis"] = trellis.reshape(3, -1)
        tensors[f"{name}.signs"] = signs
        tensors[f"{name}.rows"] = values.reshape(3, -1)[:, :width].contiguous()
    return tensors


def main() -> None:
    torch.manual_seed(0)
    frac_reconstruct, ngram_codec = decoders()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, tensors in (("linear", linear(frac_reconstruct.reconstruct)), ("rows", rows(ngram_codec))):
        save_file(tensors, OUT / f"{name}.safetensors")
        print(name, {key: tuple(value.shape) for key, value in tensors.items()})


if __name__ == "__main__":
    main()
