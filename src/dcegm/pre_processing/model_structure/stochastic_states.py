import inspect
from functools import partial
from typing import Callable

import jax
import numpy as np
from jax import numpy as jnp

from dcegm.law_of_motion import compute_own_continuous_grid_combos
from dcegm.pre_processing.model_structure.shared import span_subspace
from dcegm.pre_processing.shared import (
    create_array_with_smallest_int_dtype,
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
        compute_stochastic_transition_vec = return_dummy_stochastic_transition
        func_dict = {}
    else:
        func_dict = process_stochastic_transitions(
            stochastic_states_transitions,
            model_config=model_config,
            model_specs=model_specs,
        )

        trans_func_list = [func_dict[name] for name in func_dict.keys()]

        compute_stochastic_transition_vec = partial(
            get_stochastic_transition_vec, transition_funcs=trans_func_list
        )

    return compute_stochastic_transition_vec, func_dict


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
    n_state_choices = len(state_choice_dict[next(iter(state_choice_dict))])
    continuous_states_info = model_config_processed["continuous_states_info"]
    additional_continuous_state_names = continuous_states_info[
        "additional_continuous_state_names"
    ]
    transition_funcs = model_funcs["processed_stochastic_funcs"]

    if params_stoch_sparse is None:
        params_list = None
    else:
        params_list = [params_stoch_sparse] + create_perturbed_params(
            params_stoch_sparse
        )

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

        eval_one = _create_eval_on_own_grid(
            trans_func=trans_func,
            has_params=has_params,
            has_continuous=has_continuous,
            continuous_grid_functions=model_funcs["continuous_grid_functions"],
            additional_continuous_state_names=additional_continuous_state_names,
        )
        eval_block = jax.jit(jax.vmap(eval_one, in_axes=(0, None)))

        keep_blocks = []
        zero_blocks = []
        for start in range(0, n_state_choices, SUPPORT_BLOCK_SIZE):
            stop = min(start + SUPPORT_BLOCK_SIZE, n_state_choices)
            block = {key: var[start:stop] for key, var in state_choice_dict.items()}
            if has_params:
                # Shape (n_params, n_block, n_grid, n_values)
                probs = np.stack(
                    [np.asarray(eval_block(block, params)) for params in params_list]
                )
                zero = np.all(probs == 0, axis=(0, 2))
                keep = ~zero
            else:
                probs = np.asarray(eval_block(block, None))
                zero = np.all(probs == 0, axis=1)
                keep = np.any(probs >= SPARSITY_THRESHOLD, axis=1)
            keep_blocks.append(keep)
            zero_blocks.append(zero)

        support[stoch_name] = {
            "keep": np.concatenate(keep_blocks),
            "zero": np.concatenate(zero_blocks),
        }

    return support


def _create_eval_on_own_grid(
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

        perturbed.append(jax.tree.map(shift, params))
    return perturbed


def check_reachable_children_valid(model_structure, support, n_periods):
    """Every child that may be reached must be a valid or proxied state.

    A child may be reached unless one of its stochastic values has probability exactly
    zero (``support[...]["zero"]``). Children dropped only by ``SPARSITY_THRESHOLD``
    count as reachable: the simulation draws from the full transition. So
    ``sparsity_condition`` may delete (return ``False`` for) a state only if it is
    reached with probability exactly zero.

    """
    map_child = np.asarray(model_structure["map_state_choice_to_child_states"])
    n_states = model_structure["state_space"].shape[0]
    # State-choices of the last period have no children.
    has_children = (
        np.asarray(model_structure["state_choice_space_dict"]["period"]) < n_periods - 1
    )
    stochastic_names = list(support.keys())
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
    state_choice_space = np.asarray(model_structure["state_choice_space"])
    names = list(model_structure["discrete_states_names"])
    state_choice = dict(zip(names + ["choice"], state_choice_space[row + row_offset]))
    stochastic_values = dict(
        zip(
            model_structure["stochastic_states_names"],
            np.asarray(model_structure["stochastic_state_space"])[col],
        )
    )
    raise ValueError(
        f"\n\nThe state-choice\n\n{state_choice}\n\nreaches the child with the "
        f"stochastic states\n\n{stochastic_values}\n\nwith a probability that is "
        f"not exactly zero, but this child is declared invalid by the sparsity "
        f"condition. A state may only be invalid if it is reached with probability "
        f"exactly zero (for transitions with params: zero by construction, see "
        f"params_stoch_sparse). Otherwise proxy it to another state in the sparsity "
        f"condition."
    )


def create_sparse_stochastic_trans_map(
    model_structure,
    model_funcs,
    model_config_processed,
    keep_by_state,
    from_saved,
):
    """Create sparse mapping from state-choice to stochastic states.

    ``keep_by_state`` holds, per stochastic state, the children kept in the child map
    (``keep`` of ``compute_stochastic_support``). When loading a saved model it comes
    from the saved model structure.

    """
    state_choice_dict = model_structure["state_choice_space_dict"]
    stochastic_transitions_dict = model_funcs["processed_stochastic_funcs"]

    # Add index to state_choice_dict
    n_state_choices = len(state_choice_dict[next(iter(state_choice_dict))])
    sparse_index_functions = []
    spares_stoch_trans_funcs = []
    trans_func_dict = {}

    for stoch_name, stoch_states in model_config_processed["stochastic_states"].items():
        if stoch_name == "dummy_stochastic":
            continue

        n_states = len(stoch_states)
        trans_func = stochastic_transitions_dict[stoch_name]
        zero_mask = ~np.asarray(keep_by_state[stoch_name])

        max_n_zeros = zero_mask.sum(axis=1).min()
        if max_n_zeros == 0:
            # No sparsity for this state
            index_eval = lambda index, n=n_states: np.ones(n) / n
            sparse_index_functions.append(index_eval)
            spares_stoch_trans_funcs += [trans_func]
            trans_func_dict[stoch_name] = trans_func
            continue
        n_keep = zero_mask.shape[1] - max_n_zeros

        keep_mask = ~zero_mask
        keep_indices = np.where(keep_mask, np.arange(keep_mask.shape[1]), -1)

        # Get sorted positions and the original indices
        sort_order = np.argsort(keep_indices, axis=1)
        indices_to_keep = np.take_along_axis(keep_indices, sort_order, axis=1)[
            :, -n_keep:
        ]

        # For positions with -1, use the original position from sort_order
        original_positions = sort_order[:, -n_keep:]
        indices_to_keep = np.where(
            indices_to_keep == -1, original_positions, indices_to_keep
        )
        # Sort again to get indices in ascending order
        indices_to_keep = np.sort(indices_to_keep, axis=1)
        indices_to_keep = jnp.asarray(indices_to_keep)
        indices_to_keep = create_array_with_smallest_int_dtype(indices_to_keep)

        def create_sparse_func(trans_f, indices_keep):
            def sparse_trans_func(**kwargs):
                index_to_keep = indices_keep[kwargs["index"]]
                return trans_f(**kwargs)[index_to_keep]

            return sparse_trans_func

        sparse_trans_func = create_sparse_func(trans_func, indices_to_keep)

        spares_stoch_trans_funcs += [sparse_trans_func]
        trans_func_dict[stoch_name] = sparse_trans_func

        # Create sparse eval function that returns NaN for deleted states
        def create_nan_padded_eval(indices_keep, n_total):
            def nan_padded_eval(index):
                result = jnp.full(n_total, jnp.nan)
                result = result.at[indices_keep[index]].set(1.0)
                return result

            return nan_padded_eval

        index_eval = create_nan_padded_eval(indices_to_keep, n_states)
        sparse_index_functions.append(index_eval)

    compute_stochastic_transition_vec = partial(
        get_stochastic_transition_vec, transition_funcs=spares_stoch_trans_funcs
    )
    if from_saved:
        return compute_stochastic_transition_vec, trans_func_dict

    # Evaluate kronecker product with NaNs
    def kronecker_with_index(idx):
        trans_vector = sparse_index_functions[0](idx)
        for func in sparse_index_functions[1:]:
            trans_vector = jnp.kron(trans_vector, func(idx))
        return trans_vector

    # Only the NaN pattern is used below, so evaluate in blocks and keep booleans.
    block_size = 10_000
    keep_mask = np.concatenate(
        [
            ~np.isnan(
                np.asarray(
                    jax.vmap(kronecker_with_index)(
                        jnp.arange(start, min(start + block_size, n_state_choices))
                    )
                )
            )
            for start in range(0, n_state_choices, block_size)
        ]
    )

    # Select non-NaN child states directly
    sparse_child_states_mapping = model_structure["map_state_choice_to_child_states"][
        keep_mask
    ].reshape(keep_mask.shape[0], -1)
    sparse_child_states_mapping_actual = model_structure[
        "map_state_choice_to_child_states_actual"
    ][keep_mask].reshape(keep_mask.shape[0], -1)

    # Short rows are padded with dropped children. Until padding repeats a kept
    # child, a padded child must not be an invalid state. State-choices of the last
    # period have no children (only invalid entries) and are skipped.
    n_states_valid = model_structure["state_space"].shape[0]
    sparse_invalid = np.asarray(sparse_child_states_mapping) >= n_states_valid
    has_children = ~np.all(
        np.asarray(model_structure["map_state_choice_to_child_states"])
        >= n_states_valid,
        axis=1,
    )
    if np.any(sparse_invalid[has_children]):
        raise ValueError(
            "The sparse child map pads a state-choice with a child that is an "
            "invalid state. Padding with invalid states is not supported yet."
        )

    state_choice_dict_with_idx = {
        **state_choice_dict,
        "index": jnp.arange(n_state_choices),
    }
    return (
        sparse_child_states_mapping,
        sparse_child_states_mapping_actual,
        state_choice_dict_with_idx,
        compute_stochastic_transition_vec,
        trans_func_dict,
    )
