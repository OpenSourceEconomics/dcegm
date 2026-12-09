"""A stochastic transition that depends on an additional continuous state.

The sparse stochastic map evaluates transitions on the discrete state-choice space only.
A transition taking a continuous state (here experience) is therefore not evaluated
there: every child state counts as reachable, as for transitions taking params. The
probability of the bonus is zero at experience 0, so evaluating it at one point would
wrongly drop the child state.

"""

import jax.numpy as jnp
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


def _setup(use_stochastic_sparsity):
    model_funcs = toy_models.load_example_model_functions("with_cont_exp")
    _, model_specs, model_config = (
        toy_models.load_example_params_model_specs_and_config("with_cont_exp")
    )
    model_config = {**model_config, "stochastic_states": {"bonus": [0, 1]}}
    return dcegm.setup_model(
        model_config=model_config,
        model_specs=model_specs,
        state_space_functions=model_funcs["state_space_functions"],
        utility_functions=model_funcs["utility_functions"],
        utility_functions_final_period=model_funcs["utility_functions_final_period"],
        budget_constraint=budget_with_bonus,
        stochastic_states_transitions={"bonus": prob_bonus},
        use_stochastic_sparsity=use_stochastic_sparsity,
    )


def test_sparse_map_keeps_children_of_continuous_transition():
    params, _, _ = toy_models.load_example_params_model_specs_and_config(
        "with_cont_exp"
    )
    model_dense = _setup(use_stochastic_sparsity=False)
    model_sparse = _setup(use_stochastic_sparsity=True)

    # Both bonus children are kept, also where experience 0 gives the bonus
    # probability 0
    state_choice = {
        name: values[0]
        for name, values in model_sparse.model_structure[
            "state_choice_space_dict"
        ].items()
    }
    trans_vec = model_sparse.model_funcs["compute_stochastic_transition_vec"](
        params=params, **state_choice, experience=jnp.array(0.5)
    )
    aaae(trans_vec, jnp.array([0.5, 0.5]))

    solved_dense = model_dense.solve(params)
    solved_sparse = model_sparse.solve(params)
    aaae(solved_dense.value, solved_sparse.value)
    aaae(solved_dense.policy, solved_sparse.policy)
    aaae(solved_dense.endog_grid, solved_sparse.endog_grid)
