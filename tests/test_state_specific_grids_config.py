"""Tests for state-specific continuous state grids: config plumbing and the child-
sharing consistency check.

Grids live on the state-choice space, not the bare state space -- that's where the
solution itself lives (value_solved/policy_solved/endog_grid_solved are indexed by
state-choice). A grid may therefore depend on the discrete state *and* on "choice".

"""

import numpy as np
import pytest

from dcegm.pre_processing.check_model_config import check_model_config_and_process
from dcegm.pre_processing.model_functions.process_model_functions import (
    process_continuous_grid_functions,
    process_sparsity_condition,
)
from dcegm.pre_processing.model_structure.continuous_state_grids import (
    check_continuous_grid_consistency_across_shared_children,
    evaluate_state_specific_continuous_grids,
)
from dcegm.pre_processing.model_structure.state_choice_space import (
    create_state_choice_space_and_child_state_mapping,
)
from dcegm.pre_processing.model_structure.state_space import create_state_space
from dcegm.pre_processing.model_structure.stochastic_states import (
    mask_child_map_to_kept,
)


def _base_model_config():
    return {
        "n_periods": 3,
        "n_quad_points": 1,
        "choices": [0, 1],
        "deterministic_states": {"group": [0, 1, 2]},
        "continuous_states": {
            "assets_end_of_period": np.linspace(0, 1, 10),
            "experience": np.linspace(0, 1, 4),
        },
    }


# =====================================================================================
# continuous_grid_functions plumbing
#
# continuous_grid_functions is a top-level argument to create_model_dict, following
# the same convention as shock_functions/stochastic_states_transitions -- functions
# are never nested inside model_config, which holds data/config only.
# =====================================================================================


def test_continuous_grid_functions_absent_defaults_to_constant_grids():
    # Both "assets_end_of_period" and "experience" go through the constant-wrapper
    # branch here (neither is state-specific), with two *different* default grids
    # -- a regression test for a late-binding-closure-in-a-loop bug where every
    # constant wrapper would have ended up returning the last-processed default
    # grid instead of its own (see process_continuous_grid_functions).
    processed = check_model_config_and_process(_base_model_config())
    continuous_grid_functions, state_specific_names = process_continuous_grid_functions(
        continuous_grid_functions=None, model_config=processed, model_specs={}
    )
    assert state_specific_names == []
    np.testing.assert_allclose(
        continuous_grid_functions["experience"](period=0, lagged_choice=0, group=1),
        np.linspace(0, 1, 4),
    )
    np.testing.assert_allclose(
        continuous_grid_functions["assets_end_of_period"](
            period=0, lagged_choice=0, group=1
        ),
        np.linspace(0, 1, 10),
    )


def test_continuous_grid_functions_must_be_a_dict():
    processed = check_model_config_and_process(_base_model_config())
    with pytest.raises(ValueError, match="must be a dictionary"):
        process_continuous_grid_functions(
            continuous_grid_functions=[1, 2], model_config=processed, model_specs={}
        )


def test_continuous_grid_functions_rejects_unknown_state_name():
    processed = check_model_config_and_process(_base_model_config())
    with pytest.raises(ValueError, match="not a continuous state"):
        process_continuous_grid_functions(
            continuous_grid_functions={"not_a_state": lambda group: group},
            model_config=processed,
            model_specs={},
        )


def test_continuous_grid_functions_rejects_non_callable():
    processed = check_model_config_and_process(_base_model_config())
    with pytest.raises(ValueError, match="must be a callable"):
        process_continuous_grid_functions(
            continuous_grid_functions={"experience": np.zeros(4)},
            model_config=processed,
            model_specs={},
        )


def test_none_grid_without_matching_grid_function_raises():
    # A `None` grid means there is no default to fall back to -- it must be paired
    # with a continuous_grid_functions entry, or there is nothing to build the grid
    # from at all.
    config = _base_model_config()
    config["continuous_states"]["experience"] = None
    processed = check_model_config_and_process(config)
    with pytest.raises(ValueError, match="no matching continuous_grid_functions"):
        process_continuous_grid_functions(
            continuous_grid_functions=None, model_config=processed, model_specs={}
        )


def test_array_declared_grid_with_grid_function_raises():
    """The other direction of the None convention.

    A declared array is unused once a grid function takes over -- only its length ever
    mattered, and that is now pinned by evaluating the grid function against a
    representative state-choice (see continuous_state_grids.py). Leaving a real array
    there is rejected rather than silently ignored, so the two directions together make
    the convention unambiguous.

    """
    processed = check_model_config_and_process(_base_model_config())
    with pytest.raises(ValueError, match="is not None"):
        process_continuous_grid_functions(
            continuous_grid_functions={
                "experience": lambda group: np.linspace(0, 1, 4)
            },
            model_config=processed,
            model_specs={},
        )


def test_none_grid_paired_with_grid_function_is_accepted():
    config = _base_model_config()
    config["continuous_states"]["experience"] = None
    processed = check_model_config_and_process(config)

    # No default array to read a length from -- pending until a representative
    # state-choice can be evaluated against.
    assert (
        processed["continuous_states_info"]["additional_continuous_state_grids"][
            "experience"
        ]
        is None
    )
    assert processed["continuous_states_info"]["state_specific_size_names"] == [
        "experience"
    ]
    assert (
        processed["continuous_states_info"]["n_continuous_state_combinations"] is None
    )

    def grid_func(group):
        return np.linspace(0, 1, 4) * (group + 1)

    continuous_grid_functions, state_specific_names = process_continuous_grid_functions(
        continuous_grid_functions={"experience": grid_func},
        model_config=processed,
        model_specs={},
    )
    assert state_specific_names == ["experience"]
    np.testing.assert_allclose(
        continuous_grid_functions["experience"](
            period=0, lagged_choice=0, group=1, choice=0
        ),
        np.linspace(0, 1, 4) * 2,
    )


def _build_state_choice_space_pinning_grids(config, grid_functions):
    """Process ``config`` and build the state-choice space, pinning deferred lengths.

    Returns the processed config, whose deferred sizes are filled in as a side effect of
    building the state-choice space -- the only point at which a real state-choice
    exists to evaluate a grid function against.

    """
    processed_config = check_model_config_and_process(config)
    continuous_grid_functions, state_specific_names = process_continuous_grid_functions(
        continuous_grid_functions=grid_functions,
        model_config=processed_config,
        model_specs={},
    )
    state_space_objects = create_state_space(
        model_config=processed_config,
        sparsity_condition=process_sparsity_condition(
            state_space_functions={}, model_specs={}
        ),
        debugging=False,
    )

    def next_period_deterministic_state(**kwargs):
        return {
            "period": kwargs["period"] + 1,
            "lagged_choice": kwargs["choice"],
            "group": kwargs["group"],
        }

    create_state_choice_space_and_child_state_mapping(
        model_config=processed_config,
        state_specific_choice_set=lambda **kwargs: np.array([0, 1]),
        next_period_deterministic_state=next_period_deterministic_state,
        state_space_arrays=state_space_objects,
        continuous_grid_functions=continuous_grid_functions,
        state_specific_continuous_grid_names=state_specific_names,
    )
    return processed_config


def test_assets_end_of_period_follows_the_same_none_convention():
    """``assets_end_of_period`` is not exempt from the pairing rule.

    It used to be: ``check_model_config.py`` reads its length eagerly, for every
    upper_envelope method, to size the fues tuning params, and that happens before
    ``continuous_grid_functions`` is known. Those tuning params are now deferred
    instead (see ``resolve_tuning_params_from_assets_end_of_period``), so the name
    obeys the same convention as every other.

    """
    config = _base_model_config()
    config["continuous_states"]["assets_end_of_period"] = None
    processed = check_model_config_and_process(config)

    # Nothing to read a length from yet, so neither the grid nor anything derived
    # from its length is resolved at this point.
    assert processed["continuous_states_info"]["assets_grid_end_of_period"] is None
    assert processed["continuous_states_info"]["n_assets_end_of_period"] is None
    assert processed["n_total_wealth_grid"] is None
    assert "n_total_wealth_grid" not in processed["upper_envelope"]["tuning_params"]

    with pytest.raises(ValueError, match="no matching continuous_grid_functions"):
        process_continuous_grid_functions(
            continuous_grid_functions=None, model_config=processed, model_specs={}
        )


def test_array_declared_assets_end_of_period_with_grid_function_raises():
    processed = check_model_config_and_process(_base_model_config())
    with pytest.raises(ValueError, match="is not None"):
        process_continuous_grid_functions(
            continuous_grid_functions={
                "assets_end_of_period": lambda group: np.linspace(0, 1, 10)
            },
            model_config=processed,
            model_specs={},
        )


def test_state_specific_assets_end_of_period_resolves_fues_tuning_params():
    """The deferred fues sizes must come out exactly as the declared array's would.

    ``n_constrained_points_to_add`` and ``n_total_wealth_grid`` scale with the end-of-
    period grid's length, so declaring the name ``None`` only works if they are filled
    in once that length is pinned -- and the upper envelope closes over the tuning-
    params dict before then, which is why they are mutated in place rather than
    recomputed into a fresh dict.

    """
    declared = check_model_config_and_process(_base_model_config())

    config = _base_model_config()
    config["continuous_states"]["assets_end_of_period"] = None
    resolved = _build_state_choice_space_pinning_grids(
        config,
        {"assets_end_of_period": lambda group: np.linspace(0, 1, 10)},
    )

    assert resolved["continuous_states_info"]["n_assets_end_of_period"] == 10
    assert resolved["n_total_wealth_grid"] == declared["n_total_wealth_grid"]
    for name in ("n_constrained_points_to_add", "n_total_wealth_grid"):
        assert (
            resolved["upper_envelope"]["tuning_params"][name]
            == declared["upper_envelope"]["tuning_params"][name]
        )


def test_none_grid_size_pinned_via_representative_state_choice():
    # No default array for "experience" at all -- n_continuous_state_combinations
    # can't be known until create_state_choice_space_and_child_state_mapping
    # evaluates the grid function against a real state-choice.
    config = _base_model_config()
    config["continuous_states"]["experience"] = None
    processed_config = check_model_config_and_process(config)
    assert (
        processed_config["continuous_states_info"]["n_continuous_state_combinations"]
        is None
    )

    def grid_func(group):
        return np.linspace(0, 1, 4) * (group + 1)

    continuous_grid_functions, state_specific_names = process_continuous_grid_functions(
        continuous_grid_functions={"experience": grid_func},
        model_config=processed_config,
        model_specs={},
    )

    sparsity_condition = process_sparsity_condition(
        state_space_functions={}, model_specs={}
    )
    state_space_objects = create_state_space(
        model_config=processed_config,
        sparsity_condition=sparsity_condition,
        debugging=False,
    )

    def next_period_deterministic_state(**kwargs):
        return {
            "period": kwargs["period"] + 1,
            "lagged_choice": kwargs["choice"],
            "group": kwargs["group"],
        }

    def state_specific_choice_set(**kwargs):
        return np.array([0, 1])

    create_state_choice_space_and_child_state_mapping(
        model_config=processed_config,
        state_specific_choice_set=state_specific_choice_set,
        next_period_deterministic_state=next_period_deterministic_state,
        state_space_arrays=state_space_objects,
        continuous_grid_functions=continuous_grid_functions,
        state_specific_continuous_grid_names=state_specific_names,
    )

    # Pinned to 4 -- the length grid_func("experience") always returns, regardless
    # of which state-choice it was evaluated against.
    assert (
        processed_config["continuous_states_info"]["n_continuous_state_combinations"]
        == 4
    )


def test_none_assets_begin_of_period_size_pinned_via_representative_state_choice():
    # Same pinning mechanism, applied to assets_begin_of_period (Druedahl-Jorgensen's
    # fixed common wealth grid) instead of an additional continuous state --
    # n_total_wealth_grid can't be known until a real state-choice is evaluated.
    # _base_model_config() has two choices, so skip_endog_grid_storage is True and
    # assets_begin_of_period state-specificity coexists fine with "experience"
    # (an additional continuous state, left at its real default array here) -- see
    # process_continuous_grid_functions and
    # test_assets_begin_of_period_state_specific.py for the end-to-end version and
    # the remaining (single-choice) restriction.
    config = _base_model_config()
    config["continuous_states"]["assets_begin_of_period"] = None
    config["upper_envelope"] = {"method": "druedahl_jorgensen"}
    processed_config = check_model_config_and_process(config)
    assert processed_config["n_total_wealth_grid"] is None

    def assets_begin_of_period_grid_func(group):
        return np.linspace(0, 10, 6) * (group + 1)

    continuous_grid_functions, state_specific_names = process_continuous_grid_functions(
        continuous_grid_functions={
            "assets_begin_of_period": assets_begin_of_period_grid_func
        },
        model_config=processed_config,
        model_specs={},
    )

    sparsity_condition = process_sparsity_condition(
        state_space_functions={}, model_specs={}
    )
    state_space_objects = create_state_space(
        model_config=processed_config,
        sparsity_condition=sparsity_condition,
        debugging=False,
    )

    def next_period_deterministic_state(**kwargs):
        return {
            "period": kwargs["period"] + 1,
            "lagged_choice": kwargs["choice"],
            "group": kwargs["group"],
        }

    def state_specific_choice_set(**kwargs):
        return np.array([0, 1])

    create_state_choice_space_and_child_state_mapping(
        model_config=processed_config,
        state_specific_choice_set=state_specific_choice_set,
        next_period_deterministic_state=next_period_deterministic_state,
        state_space_arrays=state_space_objects,
        continuous_grid_functions=continuous_grid_functions,
        state_specific_continuous_grid_names=state_specific_names,
    )

    # Pinned to len(grid) + 1 (expected value at zero wealth prepended), the same
    # formula check_model_config.py uses for a directly-declared grid. No shared
    # grid array is stored either way -- each reader recomputes its own via
    # compute_own_dj_wealth_grid -- so only this length is resolved here.
    assert processed_config["n_total_wealth_grid"] == 7


def test_assets_begin_of_period_state_specific_with_single_choice_raises():
    # With a single discrete choice, skip_endog_grid_storage is False (see
    # check_model_config.py): the Druedahl-Jorgensen upper envelope is skipped
    # entirely, so the stored endogenous grid is not the fixed
    # assets_begin_of_period grid there, and a state-specific
    # assets_begin_of_period has nothing to plug into (unlike the >= 2-choices
    # case exercised above and in test_assets_begin_of_period_state_specific.py).
    config = _base_model_config()
    config["choices"] = [0]
    config["continuous_states"]["assets_begin_of_period"] = None
    config["upper_envelope"] = {"method": "druedahl_jorgensen"}
    processed_config = check_model_config_and_process(config)
    assert not processed_config["upper_envelope"]["skip_endog_grid_storage"]

    def assets_begin_of_period_grid_func(group):
        return np.linspace(0, 10, 6) * (group + 1)

    with pytest.raises(ValueError, match="skip_endog_grid_storage"):
        process_continuous_grid_functions(
            continuous_grid_functions={
                "assets_begin_of_period": assets_begin_of_period_grid_func
            },
            model_config=processed_config,
            model_specs={},
        )


def test_process_continuous_grid_functions_wraps_state_specific_and_default_names():
    def grid_func(group):
        return np.linspace(0, 1, 4) * (group + 1)

    config = _base_model_config()
    config["continuous_states"]["experience"] = None
    processed = check_model_config_and_process(config)
    continuous_grid_functions, state_specific_names = process_continuous_grid_functions(
        continuous_grid_functions={"experience": grid_func},
        model_config=processed,
        model_specs={},
    )
    assert state_specific_names == ["experience"]

    # State-specific name: varies with the discrete state.
    np.testing.assert_allclose(
        continuous_grid_functions["experience"](
            period=0, lagged_choice=0, group=1, choice=0
        ),
        np.linspace(0, 1, 4) * 2,
    )
    np.testing.assert_allclose(
        continuous_grid_functions["experience"](
            period=0, lagged_choice=0, group=2, choice=0
        ),
        np.linspace(0, 1, 4) * 3,
    )

    # Default name: constant regardless of the discrete state passed in.
    np.testing.assert_allclose(
        continuous_grid_functions["assets_end_of_period"](
            period=0, lagged_choice=0, group=0, choice=0
        ),
        np.linspace(0, 1, 10),
    )
    np.testing.assert_allclose(
        continuous_grid_functions["assets_end_of_period"](
            period=2, lagged_choice=1, group=2, choice=1
        ),
        np.linspace(0, 1, 10),
    )


def test_process_continuous_grid_functions_allows_choice_dependence():
    # Grids live on the state-choice space, so "choice" is a legitimate parameter,
    # unlike model_specs/state-only functions elsewhere in the codebase.
    def grid_func(choice):
        return np.linspace(0, 1, 4) * (choice + 1)

    config = _base_model_config()
    config["continuous_states"]["experience"] = None
    processed = check_model_config_and_process(config)
    continuous_grid_functions, state_specific_names = process_continuous_grid_functions(
        continuous_grid_functions={"experience": grid_func},
        model_config=processed,
        model_specs={},
    )
    assert state_specific_names == ["experience"]
    np.testing.assert_allclose(
        continuous_grid_functions["experience"](
            period=0, lagged_choice=0, group=1, choice=1
        ),
        np.linspace(0, 1, 4) * 2,
    )


def test_evaluate_state_specific_grids_rejects_wrong_length():
    state_choice_space = np.array([[0, 0, 0, 0], [0, 0, 1, 1]])
    discrete_state_choice_names = ["period", "lagged_choice", "group", "choice"]
    continuous_states_info = {
        "additional_continuous_state_grids": {"experience": np.linspace(0, 1, 4)},
        "assets_grid_end_of_period": np.linspace(0, 1, 10),
    }

    def bad_grid_func(**kwargs):
        return np.linspace(0, 1, 3) if kwargs["group"] == 0 else np.linspace(0, 1, 4)

    with pytest.raises(ValueError, match="must be a 1d array"):
        evaluate_state_specific_continuous_grids(
            state_choice_space=state_choice_space,
            discrete_state_choice_names=discrete_state_choice_names,
            continuous_grid_functions={"experience": bad_grid_func},
            state_specific_names=["experience"],
            continuous_states_info=continuous_states_info,
        )


def test_evaluate_state_specific_grids_skips_names_without_user_callable():
    state_choice_space = np.array([[0, 0, 0, 0], [0, 0, 1, 1]])
    discrete_state_choice_names = ["period", "lagged_choice", "group", "choice"]
    continuous_states_info = {
        "additional_continuous_state_grids": {"experience": np.linspace(0, 1, 4)},
        "assets_grid_end_of_period": np.linspace(0, 1, 10),
    }

    grids_per_state_choice, resolved_lengths = evaluate_state_specific_continuous_grids(
        state_choice_space=state_choice_space,
        discrete_state_choice_names=discrete_state_choice_names,
        continuous_grid_functions={},
        state_specific_names=[],
        continuous_states_info=continuous_states_info,
    )
    assert grids_per_state_choice == {}
    assert resolved_lengths == {}


# =====================================================================================
# Consistency check across state-choices sharing a child state
# =====================================================================================


def _build_state_choice_objects(grid_func_dict, group_resets_on_choice=False):
    config = _base_model_config()
    for name in grid_func_dict:
        config["continuous_states"][name] = None
    processed_config = check_model_config_and_process(config)

    continuous_grid_functions, state_specific_names = process_continuous_grid_functions(
        continuous_grid_functions=grid_func_dict,
        model_config=processed_config,
        model_specs={},
    )

    sparsity_condition = process_sparsity_condition(
        state_space_functions={}, model_specs={}
    )
    state_space_objects = create_state_space(
        model_config=processed_config,
        sparsity_condition=sparsity_condition,
        debugging=False,
    )

    def next_period_deterministic_state(**kwargs):
        # By default "group" is time invariant (passes through unchanged from
        # parent to child), like sex/education would be. When
        # group_resets_on_choice is True, it instead becomes a function of the
        # choice -- i.e. it no longer passes through 1:1, so two different parents
        # can share a child while disagreeing on their own "group". "choice"
        # itself always passes through 1:1 into the child's own "lagged_choice"
        # (enforced by check_endog_update_function in state_choice_space.py), so a
        # grid depending only on "choice" can never violate the consistency check,
        # regardless of what else is going on.
        next_group = kwargs["choice"] % 3 if group_resets_on_choice else kwargs["group"]
        return {
            "period": kwargs["period"] + 1,
            "lagged_choice": kwargs["choice"],
            "group": next_group,
        }

    def state_specific_choice_set(**kwargs):
        return np.array([0, 1])

    return (
        processed_config,
        state_space_objects,
        next_period_deterministic_state,
        state_specific_choice_set,
        continuous_grid_functions,
        state_specific_names,
    )


def _build_and_check_grids(**kwargs):
    """State-choice space and child map, then the grid-consistency check (run by
    setup_model once the stochastic support is known) on the full actual child map:

    without stochastic sparsity every child is kept.

    """
    objects = create_state_choice_space_and_child_state_mapping(**kwargs)
    check_continuous_grid_consistency_across_shared_children(
        state_choice_space=objects["state_choice_space"],
        discrete_states_names=kwargs["state_space_arrays"]["discrete_states_names"],
        map_state_choice_to_child_states=objects[
            "map_state_choice_to_child_states_actual"
        ],
        grids_per_state_choice=objects["grids_per_state_choice"],
    )
    return objects


def test_grid_depending_on_time_invariant_state_passes():
    def grid_func(group):
        return np.linspace(0, 1, 4) * (group + 1)

    (
        processed_config,
        state_space_objects,
        next_period_deterministic_state,
        state_specific_choice_set,
        continuous_grid_functions,
        state_specific_names,
    ) = _build_state_choice_objects({"experience": grid_func})

    # "group" is time invariant and shared by parent and child by construction, so
    # any two parents sharing a child necessarily agree on it -- this must not raise.
    _build_and_check_grids(
        model_config=processed_config,
        state_specific_choice_set=state_specific_choice_set,
        next_period_deterministic_state=next_period_deterministic_state,
        state_space_arrays=state_space_objects,
        continuous_grid_functions=continuous_grid_functions,
        state_specific_continuous_grid_names=state_specific_names,
    )


# group_resets_on_choice pins the child's "group" to the choice made, so every state
# whose "group" disagrees with its "lagged_choice" is unreachable here by construction.
@pytest.mark.filterwarnings("ignore:(?s).*are not child states")
def test_grid_depending_on_choice_always_passes():
    # "choice" always passes through 1:1 into the child (it becomes the child's
    # own "lagged_choice") -- so two parents sharing a child are guaranteed to
    # have made the same choice, and a grid depending only on "choice" can never
    # violate the consistency check. Combined with group_resets_on_choice=True,
    # which *would* break a group-dependent grid (see the test below), to show
    # this holds regardless of what else varies.
    def grid_func(choice):
        return np.linspace(0, 1, 4) * (choice + 1)

    (
        processed_config,
        state_space_objects,
        next_period_deterministic_state,
        state_specific_choice_set,
        continuous_grid_functions,
        state_specific_names,
    ) = _build_state_choice_objects(
        {"experience": grid_func}, group_resets_on_choice=True
    )

    _build_and_check_grids(
        model_config=processed_config,
        state_specific_choice_set=state_specific_choice_set,
        next_period_deterministic_state=next_period_deterministic_state,
        state_space_arrays=state_space_objects,
        continuous_grid_functions=continuous_grid_functions,
        state_specific_continuous_grid_names=state_specific_names,
    )


def test_grid_depending_on_lagged_choice_fails():
    def grid_func(lagged_choice):
        return np.linspace(0, 1, 4) * (lagged_choice + 1)

    (
        processed_config,
        state_space_objects,
        next_period_deterministic_state,
        state_specific_choice_set,
        continuous_grid_functions,
        state_specific_names,
    ) = _build_state_choice_objects({"experience": grid_func})

    # A parent with lagged_choice=0 and one with lagged_choice=1 both choosing
    # choice=1 land on the same child (period+1, lagged_choice=1, same group), but
    # disagree on their own grid (indexed by their own lagged_choice -- note this
    # is the *parent's* pre-existing state, not "choice" itself, which always
    # passes through consistently) -- must raise.
    with pytest.raises(ValueError, match="different grids"):
        _build_and_check_grids(
            model_config=processed_config,
            state_specific_choice_set=state_specific_choice_set,
            next_period_deterministic_state=next_period_deterministic_state,
            state_space_arrays=state_space_objects,
            continuous_grid_functions=continuous_grid_functions,
            state_specific_continuous_grid_names=state_specific_names,
        )


def test_grid_on_state_that_does_not_pass_through_1to1_fails():
    def grid_func(group):
        return np.linspace(0, 1, 4) * (group + 1)

    (
        processed_config,
        state_space_objects,
        next_period_deterministic_state,
        state_specific_choice_set,
        continuous_grid_functions,
        state_specific_names,
    ) = _build_state_choice_objects(
        {"experience": grid_func}, group_resets_on_choice=True
    )

    # Now "group" is overwritten by (choice % 3) in the child, so two parents with
    # different own "group" but the same choice share a child while disagreeing on
    # their grid (indexed by their own "group") -- must raise.
    with pytest.raises(ValueError, match="different grids"):
        _build_and_check_grids(
            model_config=processed_config,
            state_specific_choice_set=state_specific_choice_set,
            next_period_deterministic_state=next_period_deterministic_state,
            state_space_arrays=state_space_objects,
            continuous_grid_functions=continuous_grid_functions,
            state_specific_continuous_grid_names=state_specific_names,
        )


def test_no_state_specific_grids_is_a_no_op():
    (
        processed_config,
        state_space_objects,
        next_period_deterministic_state,
        state_specific_choice_set,
        _,
        _,
    ) = _build_state_choice_objects({})

    _build_and_check_grids(
        model_config=processed_config,
        state_specific_choice_set=state_specific_choice_set,
        next_period_deterministic_state=next_period_deterministic_state,
        state_space_arrays=state_space_objects,
        continuous_grid_functions=None,
        state_specific_continuous_grid_names=None,
    )


def test_check_function_directly_with_hand_built_mapping():
    # Two state-choice rows (0 and 1) share child state index 5, and disagree on
    # their own grid for "experience" -- the check should name both rows.
    state_choice_space = np.array(
        [
            [0, 0, 0, 0],  # period, lagged_choice, group, choice
            [0, 1, 0, 0],
        ]
    )
    discrete_states_names = ["period", "lagged_choice", "group"]
    map_state_choice_to_child_states = np.array([[5], [5]])
    grids_per_state_choice = {
        "experience": np.array(
            [
                [0.0, 1.0],  # row 0's own grid
                [0.0, 2.0],  # row 1's own grid -- disagrees
            ]
        )
    }

    with pytest.raises(ValueError, match="child state index 5"):
        check_continuous_grid_consistency_across_shared_children(
            state_choice_space=state_choice_space,
            discrete_states_names=discrete_states_names,
            map_state_choice_to_child_states=map_state_choice_to_child_states,
            grids_per_state_choice=grids_per_state_choice,
        )


def test_check_function_directly_passes_when_grids_agree():
    state_choice_space = np.array(
        [
            [0, 0, 0, 0],
            [0, 1, 0, 0],
        ]
    )
    discrete_states_names = ["period", "lagged_choice", "group"]
    map_state_choice_to_child_states = np.array([[5], [5]])
    grids_per_state_choice = {
        "experience": np.array(
            [
                [0.0, 1.0],
                [0.0, 1.0],
            ]
        )
    }

    check_continuous_grid_consistency_across_shared_children(
        state_choice_space=state_choice_space,
        discrete_states_names=discrete_states_names,
        map_state_choice_to_child_states=map_state_choice_to_child_states,
        grids_per_state_choice=grids_per_state_choice,
    )


def test_mask_child_map_to_kept_drops_children_of_dropped_values():
    # Two stochastic states with 2 and 3 values: 6 children per state-choice, the
    # last state varying fastest. Row 0 drops value 0 of the first state, row 1
    # value 2 of the second; dropped children become the invalid index, so a parent
    # reaching a child only through a dropped value does not share it.
    map_child = np.arange(12, dtype=np.uint16).reshape(2, 6)
    support = {
        "a": {"keep": np.array([[False, True], [True, True]])},
        "b": {"keep": np.array([[True, True, True], [True, True, False]])},
    }
    masked = mask_child_map_to_kept(map_child, support)
    invalid = np.iinfo(np.uint16).max
    expected = np.array(
        [
            [invalid, invalid, invalid, 3, 4, 5],
            [6, 7, invalid, 9, 10, invalid],
        ]
    )
    np.testing.assert_array_equal(masked, expected)
    # The input is not changed
    np.testing.assert_array_equal(map_child, np.arange(12).reshape(2, 6))


def test_grid_check_on_kept_children_passes_when_conflict_is_dropped():
    # Two parents with different grids share child 7; the second parent reaches it
    # only through a dropped stochastic value, so on the kept map they share nothing.
    state_choice_space = np.array([[0, 0], [0, 1]], dtype=np.uint8)
    grids = {"experience": np.array([[0.0, 1.0], [0.0, 2.0]])}
    map_child = np.array([[7, 8], [7, 9]], dtype=np.uint16)
    with pytest.raises(ValueError, match="different grids"):
        check_continuous_grid_consistency_across_shared_children(
            state_choice_space=state_choice_space,
            discrete_states_names=["period"],
            map_state_choice_to_child_states=map_child,
            grids_per_state_choice=grids,
        )
    support = {"s": {"keep": np.array([[True, True], [False, True]])}}
    check_continuous_grid_consistency_across_shared_children(
        state_choice_space=state_choice_space,
        discrete_states_names=["period"],
        map_state_choice_to_child_states=mask_child_map_to_kept(map_child, support),
        grids_per_state_choice=grids,
    )
