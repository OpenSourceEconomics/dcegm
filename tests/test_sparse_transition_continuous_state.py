"""A stochastic transition that depends on an additional continuous state.

A transition taking a continuous state (here experience) is evaluated on each state-
choice's own continuous grid, where the solution evaluates it. A child is kept if it is
kept at some grid point. The probability of the bonus is zero at experience 0, so
evaluating it at one point would wrongly drop the child state.

Tests:

- ``test_sparse_map_keeps_children_of_continuous_transition``: both bonus children
  are kept, also at state-choices whose own grid starts at experience 0; the sparse
  solution equals the dense one.
- ``test_sparse_map_drops_child_zero_on_the_whole_grid``: a third bonus value with
  probability 0 on the whole grid is dropped (width 2 in every segment); the sparse
  solution equals the dense one.
- ``test_validate_on_own_grid``: ``validate_exogenous`` evaluates the transition on
  each state-choice's own grid. It passes for the valid transition and raises a
  ``ValueError`` ("do not sum to 1") for a transition that sums to 1 only at
  experience 0.

"""

import jax.numpy as jnp
import pytest
from numpy.testing import assert_array_almost_equal as aaae

import dcegm
import dcegm.toy_models as toy_models


def prob_bonus(experience):
    """Probability of the bonus rises with experience, zero at experience 0."""
    prob = jnp.clip(experience, 0.0, 1.0)
    return jnp.array([1 - prob, prob])


def budget_with_bonus(
    period,
    lagged_choice,
    experience,
    bonus,
    asset_end_of_previous_period,
    income_shock,
    params,
    model_specs,
):
    wealth = toy_models.cons_ret_model_with_cont_exp.budget_constraint_cont_exp(
        period=period,
        lagged_choice=lagged_choice,
        experience=experience,
        asset_end_of_previous_period=asset_end_of_previous_period,
        income_shock=income_shock,
        params=params,
        model_specs=model_specs,
    )
    return wealth + bonus


def prob_bonus_never_2(experience):
    """As prob_bonus, with a third value that is never reached."""
    prob = jnp.clip(experience, 0.0, 1.0)
    return jnp.array([1 - prob, prob, 0.0])


def _setup(non_params_stoch_sparse, transition=prob_bonus, bonus_values=(0, 1)):
    model_funcs = toy_models.load_example_model_functions("with_cont_exp")
    _, model_specs, model_config = (
        toy_models.load_example_params_model_specs_and_config("with_cont_exp")
    )
    model_config = {
        **model_config,
        "stochastic_states": {"bonus": list(bonus_values)},
    }
    return dcegm.setup_model(
        model_config=model_config,
        model_specs=model_specs,
        state_space_functions=model_funcs["state_space_functions"],
        utility_functions=model_funcs["utility_functions"],
        utility_functions_final_period=model_funcs["utility_functions_final_period"],
        budget_constraint=budget_with_bonus,
        stochastic_states_transitions={"bonus": transition},
        non_params_stoch_sparse=non_params_stoch_sparse,
    )


def test_sparse_map_keeps_children_of_continuous_transition():
    params, _, _ = toy_models.load_example_params_model_specs_and_config(
        "with_cont_exp"
    )
    model_dense = _setup(non_params_stoch_sparse=False)
    model_sparse = _setup(non_params_stoch_sparse=True)

    # Both bonus children are kept, also where experience 0 gives the bonus
    # probability 0
    state_choice = {
        name: values[0]
        for name, values in model_sparse.model_structure[
            "state_choice_space_dict"
        ].items()
    }
    trans_vec = model_sparse.model_funcs["comp_stoch_trans_vec"](
        params=params, **state_choice, experience=jnp.array(0.5)
    )
    aaae(trans_vec, jnp.array([0.5, 0.5]))

    solved_dense = model_dense.solve(params)
    solved_sparse = model_sparse.solve(params)
    aaae(solved_dense.value, solved_sparse.value)
    aaae(solved_dense.policy, solved_sparse.policy)
    aaae(solved_dense.endog_grid, solved_sparse.endog_grid)


def test_sparse_map_drops_child_zero_on_the_whole_grid():
    params, _, _ = toy_models.load_example_params_model_specs_and_config(
        "with_cont_exp"
    )
    model_dense = _setup(
        non_params_stoch_sparse=False,
        transition=prob_bonus_never_2,
        bonus_values=(0, 1, 2),
    )
    model_sparse = _setup(
        non_params_stoch_sparse=True,
        transition=prob_bonus_never_2,
        bonus_values=(0, 1, 2),
    )
    keep = model_sparse.model_structure["stochastic_sparse_keep"]["bonus"]
    assert keep[:, :2].any(axis=0).all()
    assert not keep[:, 2].any()
    # Two children per state-choice in every batch segment
    for id_segment in range(model_sparse.batch_info["n_segments"]):
        segment = model_sparse.batch_info[f"batches_info_segment_{id_segment}"]
        assert segment["child_states_to_integrate_stochastic"].shape[-1] == 2

    solved_dense = model_dense.solve(params)
    solved_sparse = model_sparse.solve(params)
    aaae(solved_dense.value, solved_sparse.value)
    aaae(solved_dense.policy, solved_sparse.policy)


def prob_bonus_sum_below_one(experience):
    """Sums to 1 only at experience 0."""
    prob = jnp.clip(experience, 0.0, 1.0)
    return jnp.array([1 - prob, prob / 2])


def test_validate_on_own_grid():
    params, _, _ = toy_models.load_example_params_model_specs_and_config(
        "with_cont_exp"
    )
    model = _setup(non_params_stoch_sparse=True)
    assert model.validate_exogenous(params)

    model_invalid = _setup(
        non_params_stoch_sparse=False, transition=prob_bonus_sum_below_one
    )
    with pytest.raises(ValueError, match="do not sum to 1"):
        model_invalid.validate_exogenous(params)
