"""Deleting states that are reached only with probability exactly zero.

The stochastic state ``s`` never moves to 2 after the first period. States with
``s == 2`` after period 0 are therefore either proxied or deleted (``False`` in the
sparsity condition). Deleting is allowed only if the probability is exactly zero
(transitions without params) or zero by construction (transitions with params,
``params_stoch_sparse``).

Tests:

- ``test_delete_zero_probability_state_without_params``: transition without params
  that is exactly zero for ``s == 2``; deleting gives the same solution as proxying.
- ``test_delete_raises_if_transition_not_evaluated``: the same model, but with
  neither ``non_params_stoch_sparse`` nor ``params_stoch_sparse``. The transition is
  then never evaluated, so dcegm cannot know that ``s == 2`` has probability zero
  and must treat it as reachable. Building the model raises a ``ValueError`` from
  ``check_reachable_children_valid``: a reachable child is an invalid state.
- ``test_delete_zero_by_construction_with_params``: transition with params that is
  zero by construction; the child is dropped from the child map, and deleting gives
  the same solution as proxying (dense).
- ``test_zero_by_params_is_kept``: the probability is zero only because a param is
  0; the perturbed params move it, so the child is kept. Deleting it makes building
  the model raise the same ``ValueError`` (reachable child is an invalid state).
- ``test_below_threshold_is_dropped_but_not_deletable``: probability below 1e-6
  but not zero; the child is dropped from the child map, but the simulation can
  still reach it. Deleting it makes building the model raise the same
  ``ValueError`` (reachable child is an invalid state).
- ``test_below_threshold_mass_is_rescaled``: probability 9e-7 for ``s == 2``,
  dropped from the child map. The kept probabilities are rescaled to sum to 1, so
  the solution equals the dense one of the transition with the 9e-7 spread over the
  kept values, and differs from the dense one with the 9e-7 dropped.
- ``test_mass_outside_support_raises``: transition with params that is zero
  for ``s == 2`` at ``params_stoch_sparse`` and at its perturbed copies, but not at
  params far from them. The child is deleted. ``validate_exogenous`` passes at
  ``params_stoch_sparse`` and raises a ``ValueError`` ("mass outside the support")
  at the far params.
- ``test_simulation_into_deleted_state_raises``: the model of the previous test,
  simulated at ``params_stoch_sparse`` and at the far params, via ``simulate``,
  ``solve_and_simulate`` and ``get_solve_and_simulate_func``. At
  ``params_stoch_sparse`` no agent reaches ``s == 2``. At the far params agents are
  drawn into the deleted state, so each of the three raises a ``ValueError`` ("not
  in the state space") after the simulation.
- ``test_likelihood_observed_state_deleted_raises``: building the likelihood
  (``create_experimental_ll_func``) with observations in valid states works and
  gives finite contributions. An observation in the deleted state ``s == 2`` makes
  building it raise a ``ValueError`` ("not in the state space").
- ``test_likelihood_unobserved_state_needs_one_valid_combination``: ``s`` is
  unobserved for some observations. Integrating over all values of ``s`` works,
  although ``s == 2`` is deleted. If the only value integrated over is the deleted
  ``s == 2``, building the likelihood raises the same ``ValueError``.
- ``test_setup_validates_at_params_stoch_sparse``: with ``params_stoch_sparse``,
  building the model validates the transitions at these params. A transition that
  does not sum to 1 makes building raise a ``ValueError`` ("do not sum to 1").
- ``test_saved_model_keeps_support``: the support is stored with a saved model; the
  loaded model gives the same solution. Passing ``params_stoch_sparse`` together
  with ``model_load_path`` raises a ``ValueError`` in ``setup_model``: the sparsity
  is read from the saved model.

"""

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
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
    "s_logit": 0.3,
    "s_to_2": 0.0,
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
    """Never 2, without params."""
    prob_0 = 0.6 + 0.1 * (s == 1)
    return jnp.array([prob_0, 1 - prob_0, 0.0])


def prob_s_params(s, params):
    """Never 2 by construction, with params."""
    prob_0 = jax.nn.sigmoid(params["s_logit"] + s)
    return jnp.array([prob_0, 1 - prob_0, 0.0])


def prob_s_zero_by_params(s, params):
    """2 has probability zero only because s_to_2 is 0 in PARAMS."""
    prob_2 = 0.1 * params["s_to_2"]
    return jnp.array([0.5, 0.5 - prob_2, prob_2])


def prob_s_below_threshold(s):
    """2 has a probability below the sparsity threshold, but not zero."""
    return jnp.array([0.6, 0.4 - 1e-8, 1e-8])


def sparsity_proxy(period, lagged_choice, married, s):
    if (s == 2) & (period > 0):
        return {
            "period": period,
            "lagged_choice": lagged_choice,
            "married": married,
            "s": 0,
        }
    return True


def sparsity_delete(period, lagged_choice, married, s):
    if (s == 2) & (period > 0):
        return False
    return True


def _setup(transition, sparsity_condition, **kwargs):
    state_space_functions = {
        **create_state_space_function_dict(),
        "sparsity_condition": sparsity_condition,
    }
    return dcegm.setup_model(
        model_config=MODEL_CONFIG,
        model_specs=MODEL_SPECS,
        state_space_functions=state_space_functions,
        utility_functions=create_utility_function_dict(),
        utility_functions_final_period=create_final_period_utility_function_dict(),
        budget_constraint=budget_constraint,
        stochastic_states_transitions={"s": transition},
        **kwargs,
    )


def _assert_same_solution(model_a, model_b):
    solved_a = model_a.solve(PARAMS)
    solved_b = model_b.solve(PARAMS)
    aaae(solved_a.value, solved_b.value)
    aaae(solved_a.policy, solved_b.policy)
    aaae(solved_a.endog_grid, solved_b.endog_grid)


def test_delete_zero_probability_state_without_params():
    model_proxy = _setup(prob_s, sparsity_proxy, non_params_stoch_sparse=True)
    model_delete = _setup(prob_s, sparsity_delete, non_params_stoch_sparse=True)
    _assert_same_solution(model_proxy, model_delete)


def test_delete_raises_if_transition_not_evaluated():
    # Without sparsity the transition is not evaluated, so every child counts as
    # reachable and must be valid or proxied.
    with pytest.raises(ValueError, match="exactly zero"):
        _setup(prob_s, sparsity_delete)


def test_delete_zero_by_construction_with_params():
    model_proxy = _setup(prob_s_params, sparsity_proxy)
    model_delete = _setup(prob_s_params, sparsity_delete, params_stoch_sparse=PARAMS)
    # The structural zero is dropped from the child map
    support = model_delete.model_structure["stochastic_sparse_keep"]["s"]
    assert not support[:, 2].any()
    _assert_same_solution(model_proxy, model_delete)


def test_zero_by_params_is_kept():
    model = _setup(prob_s_zero_by_params, sparsity_proxy, params_stoch_sparse=PARAMS)
    support = model.model_structure["stochastic_sparse_keep"]["s"]
    assert support[:, 2].all()
    with pytest.raises(ValueError, match="exactly zero"):
        _setup(prob_s_zero_by_params, sparsity_delete, params_stoch_sparse=PARAMS)


def test_below_threshold_is_dropped_but_not_deletable():
    model = _setup(prob_s_below_threshold, sparsity_proxy, non_params_stoch_sparse=True)
    support = model.model_structure["stochastic_sparse_keep"]["s"]
    assert not support[:, 2].any()
    with pytest.raises(ValueError, match="exactly zero"):
        _setup(prob_s_below_threshold, sparsity_delete, non_params_stoch_sparse=True)


TAIL = 9e-7


def prob_s_small_tail(s):
    """2 has a probability below the sparsity threshold."""
    return jnp.array([0.6, 0.4 - TAIL, TAIL])


def prob_s_small_tail_rescaled(s):
    """prob_s_small_tail with the mass of 2 spread over 0 and 1."""
    return jnp.array([0.6, 0.4 - TAIL, 0.0]) / (1 - TAIL)


def prob_s_small_tail_dropped(s):
    """prob_s_small_tail with the mass of 2 left out (sums to 1 - TAIL)."""
    return jnp.array([0.6, 0.4 - TAIL, 0.0])


def test_below_threshold_mass_is_rescaled():
    sparse = _setup(prob_s_small_tail, sparsity_proxy, non_params_stoch_sparse=True)
    assert not sparse.model_structure["stochastic_sparse_keep"]["s"][:, 2].any()
    value_sparse = np.asarray(sparse.solve(PARAMS).value)
    value_rescaled = np.asarray(
        _setup(prob_s_small_tail_rescaled, sparsity_proxy).solve(PARAMS).value
    )
    value_dropped = np.asarray(
        _setup(prob_s_small_tail_dropped, sparsity_proxy).solve(PARAMS).value
    )
    finite = np.isfinite(value_sparse)
    np.testing.assert_allclose(
        value_sparse[finite], value_rescaled[finite], rtol=1e-12, atol=1e-12
    )
    assert np.abs(value_sparse[finite] - value_dropped[finite]).max() > 1e-9


def prob_s_far_params(s, params):
    """2 is reached only for s_to_2 above 1, far from PARAMS (s_to_2 = 0)."""
    prob_2 = 0.1 * jnp.maximum(params["s_to_2"] - 1, 0)
    return jnp.array([0.5, 0.5 - prob_2, prob_2])


def test_mass_outside_support_raises():
    model = _setup(prob_s_far_params, sparsity_delete, params_stoch_sparse=PARAMS)
    support = model.model_structure["stochastic_sparse_keep"]["s"]
    assert not support[:, 2].any()
    assert model.validate_exogenous(PARAMS)

    params_far = {**PARAMS, "s_to_2": 2.0}
    with pytest.raises(ValueError, match="mass outside the support"):
        model.validate_exogenous(params_far)


def test_simulation_into_deleted_state_raises():
    model = _setup(prob_s_far_params, sparsity_delete, params_stoch_sparse=PARAMS)
    n_agents = 100
    states_initial = {
        "period": np.zeros(n_agents, dtype=int),
        "lagged_choice": np.zeros(n_agents, dtype=int),
        "married": np.zeros(n_agents, dtype=int),
        "s": np.zeros(n_agents, dtype=int),
        "assets_end_of_previous_period": np.full(n_agents, 10.0),
    }
    df = model.solve(PARAMS).simulate(states_initial=states_initial, seed=0)
    assert (df["s"] != 2).all()

    params_far = {**PARAMS, "s_to_2": 9.0}
    solved_far = model.solve(params_far)
    with pytest.raises(ValueError, match="not in the state space"):
        solved_far.simulate(states_initial=states_initial, seed=0)
    with pytest.raises(ValueError, match="not in the state space"):
        model.solve_and_simulate(
            params=params_far, states_initial=states_initial, seed=0
        )
    solve_and_simulate = model.get_solve_and_simulate_func(
        states_initial=states_initial, seed=0
    )
    with pytest.raises(ValueError, match="not in the state space"):
        solve_and_simulate(params_far)


def _observations(s_observed):
    n_obs = len(s_observed)
    observed_states = {
        "period": np.ones(n_obs, dtype=int),
        "lagged_choice": np.zeros(n_obs, dtype=int),
        "married": np.zeros(n_obs, dtype=int),
        "s": np.asarray(s_observed),
        "assets_begin_of_period": np.full(n_obs, 10.0),
    }
    observed_choices = np.arange(n_obs) % 2
    return observed_states, observed_choices


def test_likelihood_observed_state_deleted_raises():
    model = _setup(prob_s, sparsity_delete, non_params_stoch_sparse=True)
    observed_states, observed_choices = _observations([0, 1, 0, 1])
    ll_func = model.create_experimental_ll_func(
        params_all=PARAMS,
        observed_states=observed_states,
        observed_choices=observed_choices,
    )
    assert np.isfinite(ll_func(PARAMS)).all()

    observed_states, observed_choices = _observations([0, 1, 2, 1])
    with pytest.raises(ValueError, match="not in the state space"):
        model.create_experimental_ll_func(
            params_all=PARAMS,
            observed_states=observed_states,
            observed_choices=observed_choices,
        )


def weight_s(s_new, params, model_specs):
    return jnp.where(s_new == 2, 0.0, 0.5)


def test_likelihood_unobserved_state_needs_one_valid_combination():
    model = _setup(prob_s, sparsity_delete, non_params_stoch_sparse=True)
    s_is_observed = np.array([True, True, False, False])

    def unobserved_state_specs(**custom):
        return {
            "observed_bools_states": {"s": s_is_observed},
            "weighting_vars": {},
            "weight_func": weight_s,
            **custom,
        }

    observed_states, observed_choices = _observations([0, 1, 0, 0])
    ll_func = model.create_experimental_ll_func(
        params_all=PARAMS,
        observed_states=observed_states,
        observed_choices=observed_choices,
        unobserved_state_specs=unobserved_state_specs(),
    )
    assert np.isfinite(ll_func(PARAMS)).all()

    observed_states, observed_choices = _observations([0, 1, 0, 0])
    with pytest.raises(ValueError, match="not in the state space"):
        model.create_experimental_ll_func(
            params_all=PARAMS,
            observed_states=observed_states,
            observed_choices=observed_choices,
            unobserved_state_specs=unobserved_state_specs(
                custom_unobserved_states={"s": [2]}
            ),
        )


def prob_s_params_sum_below_one(s, params):
    """Sums to 0.9."""
    prob_0 = jax.nn.sigmoid(params["s_logit"] + s)
    return 0.9 * jnp.array([prob_0, 1 - prob_0, 0.0])


def test_setup_validates_at_params_stoch_sparse():
    with pytest.raises(ValueError, match="do not sum to 1"):
        _setup(prob_s_params_sum_below_one, sparsity_proxy, params_stoch_sparse=PARAMS)


def test_saved_model_keeps_support(tmp_path):
    path = str(tmp_path / "model_support.pkl")
    model_built = _setup(
        prob_s_params,
        sparsity_delete,
        params_stoch_sparse=PARAMS,
        model_save_path=path,
    )
    model_loaded = _setup(prob_s_params, sparsity_delete, model_load_path=path)
    _assert_same_solution(model_built, model_loaded)

    with pytest.raises(ValueError, match="stored with the saved model"):
        _setup(
            prob_s_params,
            sparsity_delete,
            params_stoch_sparse=PARAMS,
            model_load_path=path,
        )
    os.remove(path)
