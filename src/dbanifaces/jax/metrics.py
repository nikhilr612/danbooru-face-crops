"""Evaluator with the JAX DINOv2 extractor and a GPU memorisation search."""
import jax
import jax.numpy as jnp
import numpy as np

from dbanifaces import weights as W
from dbanifaces.jax.dino import DinoV2
from dbanifaces.metrics import Evaluator as _Evaluator
from dbanifaces.metrics import Reference


@jax.jit
def _best(q, b):
    return jnp.matmul(q, b.T, precision="highest").max(1)


def _unit(x):
    a = jnp.asarray(np.asarray(x, np.float32))
    return a / jnp.maximum(jnp.linalg.norm(a, axis=1, keepdims=True), 1e-8)


def max_cosine(query, bank, chunk: int = 4096) -> np.ndarray:
    unit = _unit
    b = unit(bank)  # float32 throughout: float16 similarities near 1 are spaced 5e-4 apart, which would make the memorisation threshold a coarse grid
    return np.concatenate([np.asarray(_best(unit(query[i:i + chunk]), b), np.float32) for i in range(0, len(query), chunk)])


class Evaluator(_Evaluator):
    """`Evaluator(Reference.load())`. `base`: score with the original DINOv2-L weights, against a reference built with them."""

    def __init__(self, reference: Reference | None = None, size: int = 128, batch: int = 128, base: bool = False):
        reference = reference or Reference.load()
        W.check_reference(reference.meta, base)
        super().__init__(DinoV2(size, batch, base).features, reference, max_cosine)
