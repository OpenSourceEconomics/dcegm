"""Save and load the solution containers ``value``, ``policy`` and ``endog_grid``.

The format follows the file extension. ``.npz`` stores plain numpy arrays, which load on
any platform without jax or pickle; ``.pkl`` is kept so that existing pickled solutions
still load.

"""

import pickle as pkl
from pathlib import Path

import numpy as np

SOLUTION_KEYS = ("value", "policy", "endog_grid")


def save_solution(sol_dict, path):
    """Store the solution dict at ``path`` (``.npz`` or ``.pkl``).

    A missing ``endog_grid`` (``None`` when its storage is skipped) is not written and
    loads as ``None``.

    """
    suffix = Path(path).suffix
    if suffix == ".npz":
        arrays = {
            key: np.asarray(sol_dict[key])
            for key in SOLUTION_KEYS
            if sol_dict[key] is not None
        }
        np.savez(path, **arrays)
    elif suffix == ".pkl":
        with open(path, "wb") as file:
            pkl.dump(sol_dict, file)
    else:
        raise ValueError(
            f"Solution file must end in .npz or .pkl, got {suffix!r} ({path})."
        )


def load_solution(path):
    """Load the solution dict stored at ``path`` (``.npz`` or ``.pkl``).

    ``.npz`` arrays come back as numpy arrays on the host.

    """
    suffix = Path(path).suffix
    if suffix == ".npz":
        with np.load(path) as file:
            return {key: file[key] if key in file else None for key in SOLUTION_KEYS}
    elif suffix == ".pkl":
        with open(path, "rb") as file:
            return pkl.load(file)
    raise ValueError(
        f"Solution file must end in .npz or .pkl, got {suffix!r} ({path})."
    )
