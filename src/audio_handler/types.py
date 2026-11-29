"""Audio block type aliases shared by every backend."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

# torch is an optional dependency; `type` aliases are evaluated lazily, so importing it only for
# type checking keeps this module importable without the torchcodec extra.
if TYPE_CHECKING:
    import torch

type NumpyAudioBlock = NDArray[np.float32]
type TensorAudioBlock = torch.Tensor
type AudioBlock = NumpyAudioBlock | TensorAudioBlock
