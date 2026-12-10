"""Interface functions."""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import numpy as jnp

from dcegm.interfaces.index_functions import (
    get_state_choice_index_per_discrete_states_and_choices,
)
from dcegm.interfaces.interface_checks import check_states_and_choices
from dcegm.interpolation.interp_interfaces import (
    interpolate_policy_and_value_for_state_and_choice,
    interpolate_policy_for_state_and_choice,
    interpolate_value_for_state_and_choice,
)
from dcegm.pre_processing.model_structure.stochastic_states import (
    SUPPORT_BLOCK_SIZE,
    create_eval_on_own_grid,
)


def get_n_state_choice_period(model_structure):
    """Get the number of state-choice periods from the model.

    Args:
        model (dict): A dictionary containing model information. Must include
            'model_structure' with a 'state_choice_space' key.

    Returns:
        pd.Series: A pandas Series with value counts of the first column of
        'state_choice_space', sorted by index.

    """
    return (
        pd.Series(model_structure["state_choice_space"][:, 0])
        .value_counts()
        .sort_index()
    )


def _endog_grid_placeholder(shape):
    """A stand-in for the endogenous grid when it is not stored.

    Under ``skip_endog_grid_storage`` the endogenous grid is never written: every
    state-choice's "endogenous" grid is by construction its fixed
    Druedahl-Jorgensen wealth grid, which each reader recomputes from that
    state-choice's own identity (``_dj_wealth_grid_for_state_choice`` and
    ``_interp_policy_and_value_multidim_dj_for_state_choice`` in
    ``interpolation/interp_interfaces.py``).

    So nothing downstream reads these values -- only the shape matters, to keep the
    ``in_axes=None`` contract of the vmaps below, which must not batch the wealth
    grid over the (possibly large) query dimension.

    """
    return jnp.zeros(shape)


def policy_and_value_for_states_and_choices(
    states,
    choices,
    params,
    endog_grid_solved,
    value_solved,
    policy_solved,
    model_config,
    model_structure,
    model_funcs,
):
    """Get policy and value for a given state and choice vector.

    Args:
        endog_grid_solved (jnp.ndarray): Endogenous wealth grid for all states
            and choices.
        value_solved (jnp.ndarray): Value array for all states and choices.
        policy_solved (jnp.ndarray): Policy array for all states and choices.
        params (dict): Dictionary containing model parameters.
        model (dict): Dictionary containing model information and settings.
        state_choice_vec (dict): Dictionary containing a single state and choice.
        wealth (float): The wealth level at which to interpolate.
        compute_utility (Callable): Function to compute utility given the state,
            choice, and parameters.
        second_continuous (float, optional): An additional continuous state
            dimension. If provided, interpolation is done in two dimensions.

    Returns:
        Tuple[float, float]: A tuple of (policy, value) at the given state and
        choice.

    """
    state_choices = check_states_and_choices(
        states=states, choices=choices, model_structure=model_structure
    )

    state_choice_idx = get_state_choice_index_per_discrete_states_and_choices(
        states=state_choices, choices=choices, model_structure=model_structure
    )
    value_grid_state_choice = jnp.take(
        value_solved,
        state_choice_idx,
        axis=0,
        mode="fill",
        fill_value=jnp.nan,
    )
    policy_grid_state_choice = jnp.take(
        policy_solved,
        state_choice_idx,
        axis=0,
        mode="fill",
        fill_value=jnp.nan,
    )
    if model_config["upper_envelope"]["skip_endog_grid_storage"]:
        # DJ-constant: never batch the wealth grid over the (possibly large) query
        # dimension. Broadcast only across the (small) continuous combo axis and let
        # vmap treat it as invariant via in_axes=None.
        endog_grid_state_choice = _endog_grid_placeholder(
            value_grid_state_choice.shape[1:]
        )
        endog_grid_in_axes = None
    else:
        endog_grid_state_choice = jnp.take(
            endog_grid_solved,
            state_choice_idx,
            axis=0,
            mode="fill",
            fill_value=jnp.nan,
        )
        endog_grid_in_axes = 0

    policy, value = jax.vmap(
        interpolate_policy_and_value_for_state_and_choice,
        in_axes=(0, 0, endog_grid_in_axes, 0, None, None, None, None),
    )(
        value_grid_state_choice,
        policy_grid_state_choice,
        endog_grid_state_choice,
        state_choices,
        params,
        model_config,
        model_funcs,
        model_structure,
    )
    return (
        jnp.squeeze(policy),
        jnp.squeeze(value),
    )


def value_for_state_and_choice(
    states,
    choices,
    params,
    endog_grid_solved,
    value_solved,
    model_config,
    model_structure,
    model_funcs,
):
    """Get the value function for a given state and choice vector.

    Args:
        endog_grid_solved (jnp.ndarray): Endogenous wealth grid for all states
            and choices.
        value_solved (jnp.ndarray): Value array for all states and choices.
        params (dict): Dictionary containing model parameters.
        model (dict): Dictionary containing model information and settings.
        state_choice_vec (dict): Dictionary containing a single state and choice.
        wealth (float): The wealth level at which to interpolate.
        second_continuous (float, optional): An additional continuous state
            dimension. If provided, interpolation is done in two dimensions.

    Returns:
        float: The value at the given state and choice.

    """
    state_choices = check_states_and_choices(
        states=states, choices=choices, model_structure=model_structure
    )

    state_choice_idx = get_state_choice_index_per_discrete_states_and_choices(
        states=state_choices, choices=choices, model_structure=model_structure
    )
    value_grid_state_choice = jnp.take(
        value_solved,
        state_choice_idx,
        axis=0,
        mode="fill",
        fill_value=jnp.nan,
    )
    if model_config["upper_envelope"]["skip_endog_grid_storage"]:
        endog_grid_state_choice = _endog_grid_placeholder(
            value_grid_state_choice.shape[1:]
        )
        endog_grid_in_axes = None
    else:
        endog_grid_state_choice = jnp.take(
            endog_grid_solved,
            state_choice_idx,
            axis=0,
            mode="fill",
            fill_value=jnp.nan,
        )
        endog_grid_in_axes = 0

    value = jax.vmap(
        interpolate_value_for_state_and_choice,
        in_axes=(0, endog_grid_in_axes, 0, None, None, None, None),
    )(
        value_grid_state_choice,
        endog_grid_state_choice,
        state_choices,
        params,
        model_config,
        model_funcs,
        model_structure,
    )
    return jnp.squeeze(value)


def policy_for_state_choice_vec(
    states,
    choices,
    params,
    endog_grid_solved,
    policy_solved,
    value_solved,
    model_funcs,
    model_structure,
    model_config,
):
    """Get the policy function for a given state and choice vector.

    Args:
        endog_grid_solved (jnp.ndarray): Endogenous wealth grid for all states
            and choices.
        policy_solved (jnp.ndarray): Policy array for all states and choices.
        model (dict): Dictionary containing model information and settings.
        state_choice_vec (dict): Dictionary containing a single state and choice.
        wealth (float): The wealth level at which to interpolate.
        second_continuous (float, optional): An additional continuous state
            dimension. If provided, interpolation is done in two dimensions.

    Returns:
        float: The policy at the given state and choice.

    """
    state_choices = check_states_and_choices(
        states=states, choices=choices, model_structure=model_structure
    )

    state_choice_idx = get_state_choice_index_per_discrete_states_and_choices(
        states=state_choices, choices=choices, model_structure=model_structure
    )
    policy_grid_state_choice = jnp.take(
        policy_solved,
        state_choice_idx,
        axis=0,
        mode="fill",
        fill_value=jnp.nan,
    )
    value_grid_state_choice = jnp.take(
        value_solved,
        state_choice_idx,
        axis=0,
        mode="fill",
        fill_value=jnp.nan,
    )
    if model_config["upper_envelope"]["skip_endog_grid_storage"]:
        endog_grid_state_choice = _endog_grid_placeholder(
            value_grid_state_choice.shape[1:]
        )
        endog_grid_in_axes = None
    else:
        endog_grid_state_choice = jnp.take(
            endog_grid_solved,
            state_choice_idx,
            axis=0,
            mode="fill",
            fill_value=jnp.nan,
        )
        endog_grid_in_axes = 0

    policy = jax.vmap(
        interpolate_policy_for_state_and_choice,
        in_axes=(0, 0, endog_grid_in_axes, 0, None, None, None, None),
    )(
        policy_grid_state_choice,
        value_grid_state_choice,
        endog_grid_state_choice,
        state_choices,
        params,
        model_config,
        model_funcs,
        model_structure,
    )
    return jnp.squeeze(policy)


def validate_stochastic_transition(params, model_config, model_funcs, model_structure):
    """Validate the stochastic transitions at params.

    For every stochastic state and every state-choice, the transition must be a
    probability vector: float, non-negative, at most 1, one entry per value of the
    state, summing to 1. Transitions taking an additional continuous state are
    checked on each state-choice's own continuous grid, where the solution evaluates
    them.

    With stochastic sparsity, a transition with params must also put no mass outside
    the support stored with the model (``stochastic_sparse_keep``): those children
    are dropped from the solution and may be deleted from the state space. This
    catches params far from ``params_stoch_sparse``, for example a probability that
    is exactly zero by construction at ``params_stoch_sparse`` but not at params.

    Args:
        params (dict): Processed model parameters.
        model_config (dict): Processed model config.
        model_funcs (dict): Model functions with ``processed_stochastic_funcs`` and
            ``continuous_grid_functions``.
        model_structure (dict): Model structure with ``state_choice_space_dict``.

    Returns:
        bool: True if all stochastic transitions are valid; otherwise a ValueError
        is raised.

    """
    state_choice_space_dict = model_structure["state_choice_space_dict"]
    n_state_choices = model_structure["state_choice_space"].shape[0]
    additional_continuous_state_names = model_config["continuous_states_info"][
        "additional_continuous_state_names"
    ]
    use_stochastic_sparsity = model_structure["stochastic_sparsity"]

    for name, func in model_funcs["processed_stochastic_funcs"].items():
        n_values = len(model_config["stochastic_states"][name])
        signature = inspect.signature(func).parameters
        has_params = "params" in signature
        has_continuous = any(
            state_name in signature for state_name in additional_continuous_state_names
        )
        check_support = use_stochastic_sparsity and has_params
        eval_one = create_eval_on_own_grid(
            trans_func=func,
            has_params=has_params,
            has_continuous=has_continuous,
            continuous_grid_functions=model_funcs["continuous_grid_functions"],
            additional_continuous_state_names=additional_continuous_state_names,
        )
        eval_block_vmapped = jax.vmap(eval_one, in_axes=(0, None))
        eval_block = jax.jit(eval_block_vmapped)

        for start in range(0, n_state_choices, SUPPORT_BLOCK_SIZE):
            stop = min(start + SUPPORT_BLOCK_SIZE, n_state_choices)
            block = {
                key: var[start:stop] for key, var in state_choice_space_dict.items()
            }
            # Shape (n_block, n_grid_points, n_values)
            probs = eval_block(block, params)
            if check_support:
                outside_support = ~model_structure["stochastic_sparse_keep"][name][
                    start:stop
                ]
            else:
                outside_support = None
            _check_transition_block(
                name=name,
                probs=probs,
                n_values=n_values,
                outside_support=outside_support,
                state_choice_space_dict=state_choice_space_dict,
                start=start,
            )

    return True


def _check_transition_block(
    name, probs, n_values, outside_support, state_choice_space_dict, start
):
    """Raise if a block of transitions is not a valid probability vector."""
    if probs.dtype != jnp.float64:
        raise ValueError(
            f"Stochastic state {name} does not return float "
            f"transition probabilities. Got {probs.dtype}"
        )

    if probs.shape[-1] != n_values:
        raise ValueError(
            f"Stochastic state {name} does not return the correct "
            f"number of transitions. Expected {n_values}, got {probs.shape[-1]}."
        )

    probs = np.asarray(probs)
    negative = np.any(probs < 0, axis=(1, 2))
    if negative.any():
        _raise_with_example(
            f"Stochastic state {name} returns one or more negative "
            f"transition probabilities.",
            probs,
            negative,
            state_choice_space_dict,
            start,
        )

    above_one = np.any(probs > 1, axis=(1, 2))
    if above_one.any():
        _raise_with_example(
            f"Stochastic state {name} returns one or more transition "
            f"probabilities > 1.",
            probs,
            above_one,
            state_choice_space_dict,
            start,
        )

    summed = probs.sum(axis=2)
    not_one = ~np.all(np.isclose(summed, 1), axis=1)
    if not_one.any():
        _raise_with_example(
            f"Stochastic state {name} transition probabilities do not sum to 1.",
            probs,
            not_one,
            state_choice_space_dict,
            start,
        )

    if outside_support is not None:
        mass_outside = np.any((probs > 0) & outside_support[:, None, :], axis=(1, 2))
        if mass_outside.any():
            _raise_with_example(
                f"Stochastic state {name} puts mass outside the support stored "
                f"with the model. The support was computed at params_stoch_sparse, "
                f"where these probabilities are zero by construction. Rebuild the "
                f"model with params_stoch_sparse closer to these params, or proxy "
                f"the children instead of deleting them.",
                probs,
                mass_outside,
                state_choice_space_dict,
                start,
            )


def _raise_with_example(message, probs, failed, state_choice_space_dict, start):
    """Raise ``message`` with the first failing state-choice of the block."""
    first_failed = np.flatnonzero(failed)[0]
    example_state_choice = {
        key: int(value[start + first_failed])
        for key, value in state_choice_space_dict.items()
    }
    raise ValueError(
        f"{message} An example state choice combination is "
        f"\n\n{pd.Series(example_state_choice)}"
        f"\n\nwith transitions (one row per continuous grid point)"
        f"\n{probs[first_failed]}"
    )


def choice_values_for_states(
    value_solved,
    endog_grid_solved,
    state_choice_indexes,
    params,
    states,
    model_config,
    model_funcs,
    model_structure,
):
    value_grid_states = jnp.take(
        value_solved,
        state_choice_indexes,
        axis=0,
        mode="fill",
        fill_value=jnp.nan,
    )
    if model_config["upper_envelope"]["skip_endog_grid_storage"]:
        # Broadcast only across the combo axis, never across the (states, choices)
        # batch axes that the double vmap below maps over.
        endog_grid_states = _endog_grid_placeholder(value_grid_states.shape[2:])
        endog_grid_in_axes = None
    else:
        endog_grid_states = jnp.take(
            endog_grid_solved,
            state_choice_indexes,
            axis=0,
            mode="fill",
            fill_value=jnp.nan,
        )
        endog_grid_in_axes = 0

    def wrapper_interp_value_for_choice(
        state,
        value_grid_state_choice,
        endog_grid_state_choice,
        choice,
    ):
        state_choice_vec = {**state, "choice": choice}

        return interpolate_value_for_state_and_choice(
            value_grid_state_choice=value_grid_state_choice,
            endog_grid_state_choice=endog_grid_state_choice,
            state_choice_vec=state_choice_vec,
            params=params,
            model_config=model_config,
            model_funcs=model_funcs,
            model_structure=model_structure,
        )

    # Read out choice range to loop over
    choice_range = model_config["choices"]

    choice_values_per_state = jax.vmap(
        jax.vmap(
            wrapper_interp_value_for_choice,
            in_axes=(None, 0, endog_grid_in_axes, 0),
        ),
        in_axes=(0, 0, endog_grid_in_axes, None),
    )(
        states,
        value_grid_states,
        endog_grid_states,
        choice_range,
    )
    return choice_values_per_state


def choice_policies_for_states(
    policy_solved,
    value_solved,
    endog_grid_solved,
    state_choice_indexes,
    states,
    params,
    model_config,
    model_funcs,
    model_structure,
):
    policy_grid_states = jnp.take(
        policy_solved,
        state_choice_indexes,
        axis=0,
        mode="fill",
        fill_value=jnp.nan,
    )
    value_grid_states = jnp.take(
        value_solved,
        state_choice_indexes,
        axis=0,
        mode="fill",
        fill_value=jnp.nan,
    )
    if model_config["upper_envelope"]["skip_endog_grid_storage"]:
        endog_grid_states = _endog_grid_placeholder(value_grid_states.shape[2:])
        endog_grid_in_axes = None
    else:
        endog_grid_states = jnp.take(
            endog_grid_solved,
            state_choice_indexes,
            axis=0,
            mode="fill",
            fill_value=jnp.nan,
        )
        endog_grid_in_axes = 0

    def wrapper_interp_value_for_choice(
        state,
        policy_grid_state_choice,
        value_grid_state_choice,
        endog_grid_state_choice,
        choice,
    ):
        state_choice_vec = {**state, "choice": choice}

        return interpolate_policy_for_state_and_choice(
            policy_grid_state_choice=policy_grid_state_choice,
            value_grid_state_choice=value_grid_state_choice,
            endog_grid_state_choice=endog_grid_state_choice,
            state_choice_vec=state_choice_vec,
            params=params,
            model_config=model_config,
            model_funcs=model_funcs,
            model_structure=model_structure,
        )

    # Read out choice range to loop over
    choice_range = model_config["choices"]

    choice_values_per_state = jax.vmap(
        jax.vmap(
            wrapper_interp_value_for_choice,
            in_axes=(None, 0, 0, endog_grid_in_axes, 0),
        ),
        in_axes=(0, 0, 0, endog_grid_in_axes, None),
    )(
        states,
        policy_grid_states,
        value_grid_states,
        endog_grid_states,
        choice_range,
    )
    return choice_values_per_state
