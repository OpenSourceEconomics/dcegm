import inspect
from functools import partial
from typing import Callable

import jax
import numpy as np
from jax import numpy as jnp

from dcegm.law_of_motion import compute_own_continuous_grid_combos
from dcegm.pre_processing.model_structure.shared import span_subspace
from dcegm.pre_processing.shared import (
    determine_function_arguments_and_partial_model_specs,
)


def create_stochastic_transition_function(
    stochastic_states_transitions, model_config, model_specs
):
    """Create the stochastic process transition function.

    The output function takes a state-choice vector, params and model_specs as input. It
    creates a transition vector over cartesian product of exogenous states.

    """
    if "stochastic_states" not in model_config:
        model_config["stochastic_states"] = {"dummy_stochastic": [0]}
        comp_stoch_trans_vec = return_dummy_stochastic_transition
        func_dict = {}
    else:
        func_dict = process_stochastic_transitions(
            stochastic_states_transitions,
            model_config=model_config,
            model_specs=model_specs,
        )

        trans_func_list = [func_dict[name] for name in func_dict.keys()]

        comp_stoch_trans_vec = partial(
            get_stochastic_transition_vec, transition_funcs=trans_func_list
        )

    return comp_stoch_trans_vec, func_dict


def process_stochastic_transitions(
    stochastic_states_transitions, model_config, model_specs
):
    """Process stochastic functions.

    Args:
        options (dict): Options dictionary.

    """
    func_list = []
    func_dict = {}

    # What about vectors instead of callables supplied?
    for name in model_config["stochastic_states"].keys():
        func = stochastic_states_transitions[name]
        if isinstance(func, Callable):
            processed_exog_func = determine_function_arguments_and_partial_model_specs(
                func=func,
                model_specs=model_specs,
                not_allowed_state_choices=[],
            )
            func_list += [processed_exog_func]
            func_dict[name] = processed_exog_func
        else:
            raise ValueError(f"Stochastic transition function {name} is not callable. ")

    return func_dict


def get_stochastic_transition_vec(transition_funcs, params, **state_choice_vars):
    """Return Kron product of stochastic transition functions."""
    trans_vector = transition_funcs[0](**state_choice_vars, params=params)

    for func in transition_funcs[1:]:
        # options already partialled in
        trans_vector = jnp.kron(trans_vector, func(**state_choice_vars, params=params))

    return trans_vector


def return_dummy_stochastic_transition(*args, **kwargs):
    return jnp.array([1])


def create_stochastic_state_mapping(stochastic_state_space, stochastic_state_names):
    def stochastic_state_mapping(state_idx):
        # Caution: JAX does not throw an error if the state_idx is out of bounds
        # If the index is out of bounds, the last element of the array is returned.
        stochastic_state = jnp.take(stochastic_state_space, state_idx, axis=0)
        stochastic_states_dict = {
            key: jnp.take(stochastic_state, i)
            for i, key in enumerate(stochastic_state_names)
        }
        return stochastic_states_dict

    return stochastic_state_mapping


def process_stochastic_model_specifications(model_config):
    if "stochastic_states" in model_config:
        stochastic_state_names = list(model_config["stochastic_states"].keys())
        dict_of_only_states = {
            key: model_config["stochastic_states"][key]
            for key in stochastic_state_names
        }

        stochastic_state_space = span_subspace(
            subdict_of_space=dict_of_only_states,
            states_names=stochastic_state_names,
        )
    else:
        stochastic_state_names = ["dummy_stochastic"]
        stochastic_state_space = np.array([[0]], dtype=np.uint8)

    return stochastic_state_names, stochastic_state_space


# Children of transitions without params below this probability are dropped from
# the child map (they may still be reached in the simulation, see
# check_reachable_children_valid).
SPARSITY_THRESHOLD = 1e-6
# Transitions with params are evaluated at params_stoch_sparse and at this many
# perturbed copies; a child is zero by construction if it is zero in all of them.
N_PERTURBED_PARAMS = 3
PERTURBATION_SEED = 0
PERTURBATION_SCALE = 0.1
# State-choices evaluated at once.
SUPPORT_BLOCK_SIZE = 10_000


def compute_stochastic_support(
    model_structure,
    model_funcs,
    model_config_processed,
    non_params_stoch_sparse,
    params_stoch_sparse,
):
    """Support of every stochastic transition on the state-choice space.

    For each stochastic state, returns two boolean arrays of shape
    (n_state_choices, n_values):

    - ``keep``: the child is kept in the child map.
    - ``zero``: the probability is exactly zero, so the child can never be reached,
      neither in the solution nor in the simulation. Only such children may be
      invalid states.

    Rules:

    - Transitions without params, with ``non_params_stoch_sparse``: evaluated at
      every state-choice. ``keep`` if the probability is at least
      ``SPARSITY_THRESHOLD``, ``zero`` if it is exactly 0.
    - Transitions with params, with ``params_stoch_sparse``: evaluated at these
      params and at ``N_PERTURBED_PARAMS`` perturbed copies. ``zero`` (and not
      ``keep``) only if the probability is exactly 0 in every evaluation, i.e. zero
      by construction and not because of the params.
    - Transitions taking an additional continuous state (e.g. experience) are
      evaluated on each state-choice's own continuous grid, where the solution
      evaluates them. A child is kept if it is kept at some grid point and zero if
      it is zero at all grid points.
    - All other transitions are dense: every child is kept, none is zero.

    """
    state_choice_dict = model_structure["state_choice_space_dict"]
    n_state_choices = model_structure["state_choice_space"].shape[0]
    continuous_states_info = model_config_processed["continuous_states_info"]
    additional_continuous_state_names = continuous_states_info[
        "additional_continuous_state_names"
    ]
    transition_funcs = model_funcs["processed_stochastic_funcs"]

    if params_stoch_sparse is None:
        params_list = None
    else:
        perturbed_params = create_perturbed_params(params_stoch_sparse)
        params_list = [params_stoch_sparse] + perturbed_params

    support = {}
    for stoch_name, stoch_states in model_config_processed["stochastic_states"].items():
        if stoch_name == "dummy_stochastic":
            continue
        n_values = len(stoch_states)
        trans_func = transition_funcs[stoch_name]
        signature = inspect.signature(trans_func).parameters
        has_params = "params" in signature
        has_continuous = any(
            name in signature for name in additional_continuous_state_names
        )
        evaluate = (has_params and params_list is not None) or (
            not has_params and non_params_stoch_sparse
        )
        if not evaluate:
            support[stoch_name] = {
                "keep": np.ones((n_state_choices, n_values), dtype=bool),
                "zero": np.zeros((n_state_choices, n_values), dtype=bool),
            }
            continue

        eval_one = create_eval_on_own_grid(
            trans_func=trans_func,
            has_params=has_params,
            has_continuous=has_continuous,
            continuous_grid_functions=model_funcs["continuous_grid_functions"],
            additional_continuous_state_names=additional_continuous_state_names,
        )
        eval_block_vmapped = jax.vmap(eval_one, in_axes=(0, None))
        eval_block = jax.jit(eval_block_vmapped)

        keep_blocks = []
        zero_blocks = []
        for start in range(0, n_state_choices, SUPPORT_BLOCK_SIZE):
            stop = min(start + SUPPORT_BLOCK_SIZE, n_state_choices)
            block = {key: var[start:stop] for key, var in state_choice_dict.items()}
            if has_params:
                # Shape (n_params, n_block, n_grid, n_values)
                probs_by_params = []
                for params in params_list:
                    probs_params = eval_block(block, params)
                    probs_by_params.append(probs_params)
                probs = np.stack(probs_by_params)
                zero = np.all(probs == 0, axis=(0, 2))
                keep = ~zero
            else:
                probs = eval_block(block, None)
                zero = np.all(probs == 0, axis=1)
                keep = np.any(probs >= SPARSITY_THRESHOLD, axis=1)
            keep_blocks.append(keep)
            zero_blocks.append(zero)

        support[stoch_name] = {
            "keep": np.concatenate(keep_blocks),
            "zero": np.concatenate(zero_blocks),
        }

    return support


def create_eval_on_own_grid(
    trans_func,
    has_params,
    has_continuous,
    continuous_grid_functions,
    additional_continuous_state_names,
):
    """Transition of one state-choice, shape (n_grid_points, n_values).

    Without an additional continuous state the grid has one point.

    """

    def eval_one(state_choice, params):
        params_kwargs = {"params": params} if has_params else {}
        if not has_continuous:
            return trans_func(**state_choice, **params_kwargs)[None, :]
        own_grid = compute_own_continuous_grid_combos(
            state_choice,
            continuous_grid_functions,
            additional_continuous_state_names,
        )
        return jax.vmap(
            lambda grid_point: trans_func(**state_choice, **grid_point, **params_kwargs)
        )(own_grid)

    return eval_one


def create_perturbed_params(params):
    """Copies of params with every float shifted additively and relatively.

    The additive shift also moves params that are exactly 0. Fixed seed, so the support
    is reproducible.

    """
    rng = np.random.default_rng(PERTURBATION_SEED)
    perturbed = []
    for _ in range(N_PERTURBED_PARAMS):

        def shift(value):
            value = np.asarray(value)
            if not np.issubdtype(value.dtype, np.floating):
                return value
            relative = rng.normal(size=value.shape)
            additive = rng.normal(size=value.shape)
            return (
                value * (1 + PERTURBATION_SCALE * relative)
                + PERTURBATION_SCALE * additive
            )

        params_shifted = jax.tree.map(shift, params)
        perturbed.append(params_shifted)
    return perturbed


def check_reachable_children_valid(model_structure, support, n_periods):
    """Every child that may be reached must be a valid or proxied state.

    A child may be reached unless one of its stochastic values has probability exactly
    zero (``support[...]["zero"]``). Children dropped only by ``SPARSITY_THRESHOLD``
    count as reachable: the simulation draws from the full transition. So
    ``sparsity_condition`` may delete (return ``False`` for) a state only if it is
    reached with probability exactly zero.

    """
    map_child = model_structure["map_state_choice_to_child_states"]
    n_states = model_structure["state_space"].shape[0]
    # State-choices of the last period have no children.
    has_children = model_structure["state_choice_space_dict"]["period"] < n_periods - 1
    stochastic_names = list(support)
    if len(stochastic_names) == 0:
        reachable = np.broadcast_to(has_children[:, None], map_child.shape)
        _raise_if_invalid_reachable(model_structure, map_child, reachable, n_states)
        return

    for start in range(0, map_child.shape[0], SUPPORT_BLOCK_SIZE):
        stop = min(start + SUPPORT_BLOCK_SIZE, map_child.shape[0])
        # Kronecker product over the stochastic states, in the order of the
        # stochastic state space (the columns of the child map).
        reachable = ~support[stochastic_names[0]]["zero"][start:stop]
        for name in stochastic_names[1:]:
            reachable_next = ~support[name]["zero"][start:stop]
            reachable = (reachable[:, :, None] & reachable_next[:, None, :]).reshape(
                stop - start, -1
            )
        _raise_if_invalid_reachable(
            model_structure,
            map_child[start:stop],
            reachable & has_children[start:stop, None],
            n_states,
            row_offset=start,
        )


def _raise_if_invalid_reachable(
    model_structure, map_child, reachable, n_states, row_offset=0
):
    invalid_reachable = reachable & (map_child >= n_states)
    if not np.any(invalid_reachable):
        return
    row, col = np.argwhere(invalid_reachable)[0]
    state_choice_space = model_structure["state_choice_space"]
    names = list(model_structure["discrete_states_names"])
    state_choice_row = state_choice_space[row + row_offset]
    state_choice = {
        name: state_choice_row[i] for i, name in enumerate(names + ["choice"])
    }
    stochastic_row = model_structure["stochastic_state_space"][col]
    stochastic_values = {
        name: stochastic_row[i]
        for i, name in enumerate(model_structure["stochastic_states_names"])
    }
    raise ValueError(
        f"\n\nThe state-choice\n\n{state_choice}\n\nreaches the child with the "
        f"stochastic states\n\n{stochastic_values}\n\nwith a probability that is "
        f"not exactly zero, but this child is declared invalid by the sparsity "
        f"condition. A state may only be invalid if it is reached with probability "
        f"exactly zero (for transitions with params: zero by construction, see "
        f"params_stoch_sparse). Otherwise proxy it to another state in the sparsity "
        f"condition."
    )


def create_sparse_child_maps(model_structure, rows):
    """Sparse child maps for a set of state-choices (a batch segment).

    Each stochastic state gets one width for the given state-choices: the largest
    number of kept values (``model_structure["stochastic_sparse_keep"]``) among them.
    A state-choice with fewer kept values is padded. In the child map a padded slot
    holds the invalid sentinel; the batch dedup turns it into an out-of-range child
    position, so in the solve its child value is NaN and ``jnp.nansum`` skips it.
    In ``idxs`` a padded slot repeats the first kept value, so the transition
    function can index the full transition vector with it.

    Args:
        model_structure: Holds the full child maps (all stochastic combinations,
            invalid children as sentinel) and the kept values.
        rows: Boolean array over the state-choice space; the state-choices to map.
            They must be contiguous (a range of periods).

    Returns:
        tuple:

        - map_child: sparse child map, shape (n_state_choices, width). Rows outside
          ``rows`` hold the invalid sentinel and must not be used.
        - map_child_actual: the same for the actual (non-proxy) children.
        - stochastic_sparse: ``idxs`` (per stochastic state the kept values, shape
          (n_rows, width of the state)) and ``offset`` (state-choice index of the
          first row). Read by ``create_comp_stoch_trans_vec``.

    """
    keep_by_state = model_structure["stochastic_sparse_keep"]
    full_map = model_structure["map_state_choice_to_child_states"]
    full_map_actual = model_structure["map_state_choice_to_child_states_actual"]
    n_state_choices = full_map.shape[0]
    row_idxs = np.flatnonzero(rows)
    offset = row_idxs[0]
    if not np.array_equal(row_idxs, np.arange(offset, offset + len(row_idxs))):
        raise ValueError(
            "Internal error: the state-choices of a batch segment are not contiguous."
        )

    idxs_by_state = {}
    columns = None
    is_padding = None
    for name, keep in keep_by_state.items():
        keep_rows = keep[row_idxs]
        n_values = keep_rows.shape[1]
        value_idxs, padding = pad_kept_values_by_repetition(keep_rows, name)
        idxs_by_state[name] = value_idxs

        # Columns of the full child map, in the order of the Kronecker product (the
        # full child map is ordered like the stochastic state space: the last state
        # varies fastest). A combined slot is padding if any of its states is.
        if columns is None:
            columns = value_idxs.astype(np.int64)
            is_padding = padding
        else:
            columns = columns[:, :, None] * n_values + value_idxs[:, None, :]
            columns = columns.reshape(len(row_idxs), -1)
            is_padding = is_padding[:, :, None] | padding[:, None, :]
            is_padding = is_padding.reshape(len(row_idxs), -1)

    width = columns.shape[1]
    invalid_idx = np.iinfo(full_map.dtype).max
    invalid_idx_actual = np.iinfo(full_map_actual.dtype).max
    map_child = np.full((n_state_choices, width), invalid_idx, dtype=full_map.dtype)
    map_child_actual = np.full(
        (n_state_choices, width), invalid_idx_actual, dtype=full_map_actual.dtype
    )
    children = np.take_along_axis(full_map[row_idxs], columns, axis=1)
    children_actual = np.take_along_axis(full_map_actual[row_idxs], columns, axis=1)
    map_child[row_idxs] = np.where(is_padding, invalid_idx, children)
    map_child_actual[row_idxs] = np.where(
        is_padding, invalid_idx_actual, children_actual
    )

    # Kept children are reachable, so check_reachable_children_valid has made sure
    # they are valid.
    n_states_valid = model_structure["state_space"].shape[0]
    if np.any(children[~is_padding] >= n_states_valid):
        raise ValueError(
            "Internal error: the sparse child map contains an invalid child state."
        )
    stochastic_sparse = {"idxs": idxs_by_state, "offset": int(offset)}
    return map_child, map_child_actual, stochastic_sparse


def pad_kept_values_by_repetition(keep, stoch_name):
    """Kept values of every state-choice, padded to the largest count.

    Returns the value indices, shape (n_state_choices, n_keep), in ascending order with
    the padding repeating the first kept value, and the padding mask.

    """
    n_kept = keep.sum(axis=1)
    if np.any(n_kept == 0):
        row = np.flatnonzero(n_kept == 0)[0]
        raise ValueError(
            f"Stochastic state {stoch_name} keeps no value for the {row}-th "
            f"state-choice of a batch segment: every probability is below the "
            f"sparsity threshold."
        )
    n_keep = n_kept.max()
    # Kept values first, in ascending order (stable sort of the dropped flag)
    order = np.argsort(~keep, axis=1, kind="stable")[:, :n_keep]
    slot = np.arange(n_keep)[None, :]
    is_padding = slot >= n_kept[:, None]
    value_idxs = np.where(is_padding, order[:, :1], order)
    return value_idxs, is_padding


def create_comp_stoch_trans_vec(model_funcs, model_config, stochastic_sparse):
    """Transition function of one batch segment.

    Without stochastic sparsity (``stochastic_sparse`` is None) it is the full
    Kronecker product, ``model_funcs["comp_stoch_trans_vec"]``. With it, every
    stochastic state's vector is restricted to the segment's kept values of the row,
    ``idxs[index - offset]``. The row's state-choice index ``index`` is part of the
    state-choice dict (``state_choice_space_dict``, see ``setup_model``). Padded
    slots carry the probability of the repeated value; their child is out of range,
    so the solve skips them.

    Each state's kept probabilities are rescaled to sum to 1 (padded slots
    excluded). A value dropped below ``SPARSITY_THRESHOLD`` would otherwise leave
    its mass out of the expectation in every period; the rescaling hands it to the
    kept values instead. Values that are exactly zero change nothing.

    """
    if stochastic_sparse is None:
        return model_funcs["comp_stoch_trans_vec"]

    transition_funcs = model_funcs["processed_stochastic_funcs"]
    names = list(model_config["stochastic_states"])
    # Device arrays: indexed with the traced state-choice index inside the solve
    idxs = [jnp.asarray(stochastic_sparse["idxs"][name]) for name in names]
    # Kept slots: the kept values are ascending and the padding repeats the first
    # one (pad_kept_values_by_repetition), so a later slot equal to the first is
    # padding.
    kept_slots = []
    for name in names:
        idxs_np = np.asarray(stochastic_sparse["idxs"][name])
        is_padding = (np.arange(idxs_np.shape[1]) > 0)[None, :] & (
            idxs_np == idxs_np[:, :1]
        )
        kept_slots.append(jnp.asarray(~is_padding))
    funcs = [transition_funcs[name] for name in names]
    offset = stochastic_sparse["offset"]

    def sparse_transition_vec(params, **state_choice_vars):
        row = state_choice_vars["index"] - offset
        trans_vector = None
        for func, idxs_state, kept_state in zip(funcs, idxs, kept_slots):
            vec_full = func(**state_choice_vars, params=params)
            vec = vec_full[idxs_state[row]]
            vec = vec / jnp.sum(jnp.where(kept_state[row], vec, 0.0))
            if trans_vector is None:
                trans_vector = vec
            else:
                trans_vector = jnp.kron(trans_vector, vec)
        return trans_vector

    return sparse_transition_vec


def create_comp_stoch_trans_vecs_for_batches(model_funcs, model_config, batch_info):
    """Transition functions of the second last period and every batch segment.

    Built at setup and again when loading a saved model: functions are not saved,
    the kept values in ``batch_info`` are.

    """
    second_last = create_comp_stoch_trans_vec(
        model_funcs=model_funcs,
        model_config=model_config,
        stochastic_sparse=batch_info["last_two_period_info"]["stochastic_sparse"],
    )
    by_segment = []
    if not batch_info["two_period_model"]:
        for id_segment in range(batch_info["n_segments"]):
            segment_info = batch_info[f"batches_info_segment_{id_segment}"]
            segment_func = create_comp_stoch_trans_vec(
                model_funcs=model_funcs,
                model_config=model_config,
                stochastic_sparse=segment_info["stochastic_sparse"],
            )
            by_segment.append(segment_func)
    return second_last, by_segment


def mask_child_map_to_kept(map_child, support):
    """The child map with every child of a dropped stochastic value (not ``keep`` in the
    support) set to the invalid index.

    These are the children the batches deduplicate and compute once for all parents
    (``create_sparse_child_maps``): a child a parent reaches only through a dropped
    value (e.g. with probability exactly zero) is not shared with that parent, so the
    grid-consistency check runs on this map. Without sparsity every child is kept and
    the map is unchanged.

    """
    names = list(support)
    if len(names) == 0:
        return map_child
    invalid_idx = np.iinfo(map_child.dtype).max
    masked = np.array(map_child, copy=True)
    for start in range(0, masked.shape[0], SUPPORT_BLOCK_SIZE):
        stop = min(start + SUPPORT_BLOCK_SIZE, masked.shape[0])
        # Kronecker product over the stochastic states, in the order of the
        # stochastic state space (the columns of the child map).
        kept = support[names[0]]["keep"][start:stop]
        for name in names[1:]:
            kept_next = support[name]["keep"][start:stop]
            kept = (kept[:, :, None] & kept_next[:, None, :]).reshape(stop - start, -1)
        block = masked[start:stop]
        block[~kept] = invalid_idx
    return masked
