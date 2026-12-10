"""Padding of the sparse child map.

The stochastic state ``s`` moves from 0 to 0 or 1, stays at 1, and never reaches 2
after the first period (states with ``s == 2`` after period 0 are deleted). The
width of ``s`` in the sparse child map is 2, so state-choices with ``s == 1`` keep
one value and are padded.

Tests:

- ``test_padding_marks_child_out_of_range``: in the batch arrays, the padded slot
  of a state-choice with ``s == 1`` has an out-of-range child position (in the
  solve its child value is NaN and ``jnp.nansum`` skips it), and the real slot has
  probability 1. The probabilities of the real children sum to 1 for every
  state-choice of the batches (segment transition function).
- ``test_padded_solution_equals_dense``: the solution with the padded sparse map
  equals the solution of the dense model (``s == 2`` proxied, no sparsity).
- ``test_width_per_segment``: ``s`` reaches 2 only from periods before 3. With a
  batch segment boundary at period 3, the later segment has 2 children per
  state-choice and the earlier one 3; the solution equals the dense model.
- ``test_partial_solve_with_segments``: solving only the last periods
  (``solve_partially``, which uses shifted indices for its smaller solution
  arrays) gives the same solution as the full solve. The part ends inside the
  later segment: with a part reaching into the earlier segment,
  ``solve_partially`` differs from the full solve also for dense models (an
  existing issue, independent of the sparsity).

"""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_array_almost_equal as aaae

import dcegm
from dcegm.toy_models.cons_ret_model_dcegm_paper import (
    budget_constraint,
    create_final_period_utility_function_dict,
    create_state_space_function_dict,
    create_utility_function_dict,
)

PARAMS = {
    "rho": 2,
    "delta": 0.5,
    "discount_factor": 0.95,
    "taste_shock_scale": 1,
    "income_shock_std": 1,
    "income_shock_mean": 0.0,
    "interest_rate": 0.05,
    "constant": 1,
    "exp": 0.1,
    "exp_squared": -0.01,
    "consumption_floor": 0.5,
}

MODEL_SPECS = {"n_choices": 2, "taste_shock_scale": 1, "min_age": 20}

MODEL_CONFIG = {
    "n_quad_points": 5,
    "n_periods": 6,
    "choices": np.arange(2),
    "deterministic_states": {"married": [0, 1]},
    "continuous_states": {"assets_end_of_period": np.linspace(0, 50, 100)},
    "stochastic_states": {"s": [0, 1, 2]},
}


def prob_s(s):
    """From 0 to 0 or 1, 1 is absorbing, 2 is never reached."""
    return (
        (s == 0) * jnp.array([0.6, 0.4, 0.0])
        + (s == 1) * jnp.array([0.0, 1.0, 0.0])
        + (s == 2) * jnp.array([0.5, 0.5, 0.0])
    )


def sparsity_delete(period, s):
    if (s == 2) & (period > 0):
        return False
    return True


def sparsity_proxy(period, lagged_choice, married, s):
    if (s == 2) & (period > 0):
        return {
            "period": period,
            "lagged_choice": lagged_choice,
            "married": married,
            "s": 0,
        }
    return True


def _setup(sparsity_condition, **kwargs):
    return dcegm.setup_model(
        model_config=MODEL_CONFIG,
        model_specs=MODEL_SPECS,
        state_space_functions={
            **create_state_space_function_dict(),
            "sparsity_condition": sparsity_condition,
        },
        utility_functions=create_utility_function_dict(),
        utility_functions_final_period=create_final_period_utility_function_dict(),
        budget_constraint=budget_constraint,
        stochastic_states_transitions={"s": prob_s},
        **kwargs,
    )


def _batch_rows(model):
    """Rows of all batches: state-choices, children, transition vector.

    The transition vector comes from the transition function of the row's segment, which
    finds the row by the state-choice index in the state-choice dict.

    """
    rows = []
    for id_segment in range(model.batch_info["n_segments"]):
        segment = model.batch_info[f"batches_info_segment_{id_segment}"]
        transition_vec = model.model_funcs["comp_stoch_trans_vec_by_segment"][
            id_segment
        ]
        batches = [
            (
                segment["state_choices"],
                segment["child_states_to_integrate_stochastic"],
            )
        ]
        if not segment["batches_cover_all"]:
            last = segment["last_batch_info"]
            batches.append(
                (last["state_choices"], last["child_states_to_integrate_stochastic"])
            )
        for state_choices, children in batches:
            n_lead = children.ndim - 1
            state_choices = jax.tree.map(
                lambda x, n_lead=n_lead: x.reshape(-1, *x.shape[n_lead:]),
                state_choices,
            )
            children = children.reshape(-1, children.shape[-1])
            trans_vecs = jax.vmap(
                lambda state_choice, func=transition_vec: func(
                    params=PARAMS, **state_choice
                )
            )(state_choices)
            rows.append((state_choices, children, trans_vecs))
    state_choices = jax.tree.map(lambda *x: jnp.concatenate(x), *[r[0] for r in rows])
    children = jnp.concatenate([r[1] for r in rows])
    trans_vecs = jnp.concatenate([r[2] for r in rows])
    return state_choices, children, trans_vecs


def test_padding_marks_child_out_of_range():
    model = _setup(sparsity_delete, non_params_stoch_sparse=True)
    state_choices, children, trans_vecs = _batch_rows(model)
    assert children.shape[1] == 2

    n_state_choices = model.model_structure["state_choice_space"].shape[0]
    out_of_range = n_state_choices + 1
    is_child = children != out_of_range
    # The probability of the real children sums to 1 in every row
    aaae(jnp.where(is_child, trans_vecs, 0).sum(axis=1), np.ones(children.shape[0]))

    padded = state_choices["s"] == 1
    assert padded.any()
    # s == 1 keeps only value 1: the padded slot has no child (out of range), and
    # the real slot has probability 1
    assert is_child[padded, 0].all()
    assert (~is_child[padded, 1]).all()
    aaae(trans_vecs[padded, 0], np.ones(padded.sum()))


def test_padded_solution_equals_dense():
    model_sparse = _setup(sparsity_delete, non_params_stoch_sparse=True)
    model_dense = _setup(sparsity_proxy)
    solved_sparse = model_sparse.solve(PARAMS)
    solved_dense = model_dense.solve(PARAMS)
    aaae(solved_sparse.value, solved_dense.value)
    aaae(solved_sparse.policy, solved_dense.policy)
    aaae(solved_sparse.endog_grid, solved_dense.endog_grid)


def prob_s_early_2(s, period):
    """As prob_s, but 2 is reached with probability 0.1 before period 3."""
    to_2 = 0.1 * (period < 3)
    return (1 - to_2) * prob_s(s) + to_2 * jnp.array([0.0, 0.0, 1.0])


def sparsity_delete_late(period, s):
    if (s == 2) & (period > 3):
        return False
    return True


def sparsity_proxy_late(period, lagged_choice, married, s):
    if (s == 2) & (period > 3):
        return {
            "period": period,
            "lagged_choice": lagged_choice,
            "married": married,
            "s": 0,
        }
    return True


def _setup_segments(sparsity_condition, **kwargs):
    model_config = {
        **MODEL_CONFIG,
        "n_periods": 9,
        "min_period_batch_segments": [3],
    }
    return dcegm.setup_model(
        model_config=model_config,
        model_specs=MODEL_SPECS,
        state_space_functions={
            **create_state_space_function_dict(),
            "sparsity_condition": sparsity_condition,
        },
        utility_functions=create_utility_function_dict(),
        utility_functions_final_period=create_final_period_utility_function_dict(),
        budget_constraint=budget_constraint,
        stochastic_states_transitions={"s": prob_s_early_2},
        **kwargs,
    )


def test_width_per_segment():
    model_sparse = _setup_segments(sparsity_delete_late, non_params_stoch_sparse=True)
    batch_info = model_sparse.batch_info
    # Segment 0 holds the late periods (segments are numbered from the end)
    widths = [
        batch_info[f"batches_info_segment_{id_segment}"][
            "child_states_to_integrate_stochastic"
        ].shape[-1]
        for id_segment in range(batch_info["n_segments"])
    ]
    assert widths == [2, 3]

    model_dense = _setup_segments(sparsity_proxy_late)
    solved_sparse = model_sparse.solve(PARAMS)
    solved_dense = model_dense.solve(PARAMS)
    aaae(solved_sparse.value, solved_dense.value)
    aaae(solved_sparse.policy, solved_dense.policy)
    aaae(solved_sparse.endog_grid, solved_dense.endog_grid)


def test_partial_solve_with_segments():
    model = _setup_segments(sparsity_delete_late, non_params_stoch_sparse=True)
    solved = model.solve(PARAMS)
    n_periods_partial = 5
    partial = model.solve_partially(params=PARAMS, n_periods=n_periods_partial)

    periods = model.model_structure["state_choice_space"][:, 0]
    relevant = periods >= 9 - n_periods_partial
    aaae(solved.value[relevant], partial["value"])
    aaae(solved.policy[relevant], partial["policy"])
