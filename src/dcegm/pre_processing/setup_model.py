import pickle
from typing import Callable, Dict

import jax
import jax.numpy as jnp
import numpy as np

from dcegm.interfaces.interface import validate_stochastic_transition
from dcegm.pre_processing.batches.batch_creation import (
    bundle_law_of_motion_arrays,
    create_batches_and_information,
)
from dcegm.pre_processing.check_model_config import check_model_config_and_process
from dcegm.pre_processing.check_model_specs import extract_model_specs_info
from dcegm.pre_processing.check_params import process_params
from dcegm.pre_processing.model_functions.process_model_functions import (
    process_model_functions_and_extract_info,
    process_sparsity_condition,
)
from dcegm.pre_processing.model_functions.upper_evelope_wrapper import (
    create_upper_envelope_function,
)
from dcegm.pre_processing.model_structure.continuous_state_grids import (
    check_continuous_grid_consistency_across_shared_children,
    merge_resolved_state_specific_lengths,
    pin_state_specific_lengths_from_first_state_choice,
)
from dcegm.pre_processing.model_structure.model_structure import create_model_structure
from dcegm.pre_processing.model_structure.state_space import create_state_space
from dcegm.pre_processing.model_structure.stochastic_states import (
    check_reachable_children_valid,
    compute_stochastic_support,
    create_comp_stoch_trans_vecs_for_batches,
    create_stochastic_state_mapping,
    mask_child_map_to_kept,
)
from dcegm.pre_processing.shared import (
    create_array_with_smallest_int_dtype,
    try_jax_array,
)


def create_model_dict(
    model_config: Dict,
    model_specs: Dict,
    utility_functions: Dict[str, Callable],
    utility_functions_final_period: Dict[str, Callable],
    budget_constraint: Callable,
    state_space_functions: Dict[str, Callable] = None,
    stochastic_states_transitions: Dict[str, Callable] = None,
    shock_functions: Dict[str, Callable] = None,
    continuous_grid_functions: Dict[str, Callable] = None,
    debug_info: str = None,
    non_params_stoch_sparse: bool = False,
    params_stoch_sparse: Dict = None,
):
    """Set up the model for dcegm.

    It consists of two steps. First it processes the user supplied functions to make
    them compatible with the interface the dcegm software expects. Second it creates
    the states and choice objects used by the dcegm software.

    Args:
        options (Dict[str, int]): Options dictionary.
        state_space_functions (Dict[str, Callable]): Dictionary of user supplied
        functions for computation of:
            (i) next period endogenous states
            (ii) next period exogenous states
            (iii) next period discrete choices
        utility_functions (Dict[str, Callable]): Dictionary of three user-supplied
            functions for computation of:
            (i) utility
            (ii) inverse marginal utility
            (iii) next period marginal utility
        utility_functions_final_period (Dict[str, Callable]): Dictionary of two
            user-supplied functions for computation of:
            (i) utility
            (ii) next period marginal utility
        budget_constraint (Callable): User supplied budget constraint.

    """
    if debug_info is not None:
        debug_dict = process_debug_string(
            debug_output=debug_info,
            state_space_functions=state_space_functions,
            model_specs=model_specs,
            model_config=model_config,
        )
        if debug_dict["return_output"]:
            return debug_dict["debug_output"]

    model_config_processed = check_model_config_and_process(model_config)

    model_funcs, model_config_processed = process_model_functions_and_extract_info(
        model_config=model_config_processed,
        model_specs=model_specs,
        state_space_functions=state_space_functions,
        utility_functions=utility_functions,
        utility_functions_final_period=utility_functions_final_period,
        budget_constraint=budget_constraint,
        stochastic_states_transitions=stochastic_states_transitions,
        shock_functions=shock_functions,
        continuous_grid_functions=continuous_grid_functions,
    )

    specs_read_funcs, specs_params_info = extract_model_specs_info(model_specs)
    model_funcs["read_funcs"] = specs_read_funcs

    model_config_processed["params_check_info"] = {
        **model_config_processed["params_check_info"],
        **specs_params_info,
    }

    print("Setting up model:")
    model_structure = create_model_structure(
        model_config=model_config_processed,
        model_funcs=model_funcs,
    )

    # Only now are the continuous grids' sizes known: a grid declared as `None` is
    # pinned by evaluating its grid function against a real state-choice, which
    # create_model_structure above is the first thing to have. The upper envelope
    # reads those sizes, so it is built here rather than alongside the other model
    # functions.
    model_funcs["compute_upper_envelope"] = create_upper_envelope_function(
        model_config=model_config_processed,
        continuous_grid_functions=model_funcs["continuous_grid_functions"],
    )

    # Support of the stochastic transitions. Without sparsity every child is kept
    # and none is zero, so every child must be a valid or proxied state.
    params_stoch_sparse_processed = process_params_stoch_sparse(
        params_stoch_sparse=params_stoch_sparse,
        params_check_info=model_config_processed["params_check_info"],
    )
    stochastic_support = compute_stochastic_support(
        model_structure=model_structure,
        model_funcs=model_funcs,
        model_config_processed=model_config_processed,
        non_params_stoch_sparse=non_params_stoch_sparse,
        params_stoch_sparse=params_stoch_sparse_processed,
    )
    check_reachable_children_valid(
        model_structure=model_structure,
        support=stochastic_support,
        n_periods=model_config_processed["n_periods"],
    )

    # Parents sharing a child must agree on their own grids: the batches compute the
    # child's continuation once with one representative parent's grid. Shared are
    # the kept children of the *actual* map (each child its own, proxies not
    # collapsed): the proxy is a solution-reuse pointer, so parents of genuinely
    # different children (e.g. death at different ages, proxied to one last-period
    # slot) need not share a grid, and a child reached only through a dropped
    # stochastic value (probability zero) is not computed for that parent.
    check_continuous_grid_consistency_across_shared_children(
        state_choice_space=model_structure["state_choice_space"],
        discrete_states_names=model_structure["discrete_states_names"],
        map_state_choice_to_child_states=mask_child_map_to_kept(
            model_structure["map_state_choice_to_child_states_actual"],
            stochastic_support,
        ),
        grids_per_state_choice=model_structure.pop("grids_per_state_choice"),
    )

    # The kept values are used per batch segment (create_batches_and_information):
    # each segment gets its own sparse child map and width, carried in its batch
    # arrays. A saved model stores the batch arrays, so loading needs no
    # evaluation and no params.
    use_stochastic_sparsity = non_params_stoch_sparse or params_stoch_sparse is not None
    model_structure["stochastic_sparsity"] = use_stochastic_sparsity
    if use_stochastic_sparsity:
        model_structure["stochastic_sparse_keep"] = {
            name: support["keep"] for name, support in stochastic_support.items()
        }
        # The transition function of a segment finds a row's kept values by its
        # state-choice index, which every state-choice dict (and so every batch)
        # carries as "index".
        n_state_choices = model_structure["state_choice_space"].shape[0]
        model_structure["state_choice_space_dict"] = {
            **model_structure["state_choice_space_dict"],
            "index": np.arange(n_state_choices),
        }

    # The support was computed at params_stoch_sparse, so check the transitions
    # are valid probability vectors there. At other params this runs on demand
    # (validate_exogenous).
    if params_stoch_sparse_processed is not None:
        validate_stochastic_transition(
            params=params_stoch_sparse_processed,
            model_config=model_config_processed,
            model_funcs=model_funcs,
            model_structure=model_structure,
        )

    model_funcs["stochastic_state_mapping"] = create_stochastic_state_mapping(
        model_structure["stochastic_state_space"],
        model_structure["stochastic_states_names"],
    )

    batch_info = create_batches_and_information(
        model_structure=model_structure,
        n_periods=model_config_processed["n_periods"],
        min_period_batch_segments=model_config_processed["min_period_batch_segments"],
        batch_mode=model_config_processed["batch_mode"],
    )
    # Fold each batch's per-branch law-of-motion index arrays into the single
    # dict calc_law_of_motion reads, keeping only the branch this model takes.
    # Model-static, so it is decided here at setup rather than per batch/period.
    batch_info = bundle_law_of_motion_arrays(
        batch_info,
        transition_depends_on_choice=model_funcs["budget_depends_on_choice"],
        state_space_dict=model_structure["state_space_dict"],
    )
    if not debug_info == "all":
        # Delete large arrays which is not needed. Not if all is requested
        # by the debug string.
        model_structure.pop("map_state_choice_to_child_states")
        model_structure.pop("map_state_choice_to_index")
        model_structure.pop("map_state_choice_to_child_states_actual")
        model_structure.pop("state_space_incl_proxies")

    batch_info = jax.tree.map(create_array_with_smallest_int_dtype, batch_info)
    batch_info = jax.tree.map(jnp.asarray, batch_info)
    add_comp_stoch_trans_vecs_for_batches(
        model_funcs=model_funcs,
        model_config=model_config_processed,
        batch_info=batch_info,
    )
    print("Model setup complete.")
    return {
        "model_config": model_config_processed,
        "model_funcs": model_funcs,
        # Model structure are also lists, therefore we use try function
        "model_structure": jax.tree.map(try_jax_array, model_structure),
        "batch_info": batch_info,
    }


def create_model_dict_and_save(
    model_config: Dict,
    model_specs: Dict,
    utility_functions: Dict[str, Callable],
    utility_functions_final_period: Dict[str, Callable],
    budget_constraint: Callable,
    state_space_functions: Dict[str, Callable] = None,
    stochastic_states_transitions: Dict[str, Callable] = None,
    shock_functions: Dict[str, Callable] = None,
    continuous_grid_functions: Dict[str, Callable] = None,
    path: str = "model.pkl",
    debug_info=None,
    non_params_stoch_sparse: bool = False,
    params_stoch_sparse: Dict = None,
):
    """Set up the model and save.

    Model creation is time-consuming. This function creates the model and saves it to
    file. This way the model can be loaded from file in the future, which is much faster
    than recreating the model from scratch.

    """
    model_dict = create_model_dict(
        model_config=model_config,
        model_specs=model_specs,
        utility_functions=utility_functions,
        utility_functions_final_period=utility_functions_final_period,
        budget_constraint=budget_constraint,
        state_space_functions=state_space_functions,
        stochastic_states_transitions=stochastic_states_transitions,
        shock_functions=shock_functions,
        continuous_grid_functions=continuous_grid_functions,
        debug_info=debug_info,
        non_params_stoch_sparse=non_params_stoch_sparse,
        params_stoch_sparse=params_stoch_sparse,
    )

    dict_to_save = {
        "model_structure": model_dict["model_structure"],
        "batch_info": model_dict["batch_info"],
    }
    pickle.dump(dict_to_save, open(path, "wb"))

    return model_dict


def load_model_dict(
    model_config: Dict,
    model_specs: Dict,
    utility_functions: Dict[str, Callable],
    utility_functions_final_period: Dict[str, Callable],
    budget_constraint: Callable,
    state_space_functions: Dict[str, Callable] = None,
    stochastic_states_transitions: Dict[str, Callable] = None,
    shock_functions: Dict[str, Callable] = None,
    continuous_grid_functions: Dict[str, Callable] = None,
    path: str = "model.pkl",
):
    """Load the model from file.

    The stochastic sparsity is read from the saved model structure.

    """
    model = pickle.load(open(path, "rb"))

    model["model_config"] = check_model_config_and_process(model_config)

    model["model_funcs"], model["model_config"] = (
        process_model_functions_and_extract_info(
            model_config=model["model_config"],
            model_specs=model_specs,
            state_space_functions=state_space_functions,
            utility_functions=utility_functions,
            utility_functions_final_period=utility_functions_final_period,
            budget_constraint=budget_constraint,
            stochastic_states_transitions=stochastic_states_transitions,
            shock_functions=shock_functions,
            continuous_grid_functions=continuous_grid_functions,
        )
    )

    # model_config is rebuilt from the raw user config above, so the sizes of
    # continuous states declared as None are unresolved again -- and the state-choice
    # space that pins them comes from the pickle instead of being rebuilt, so nothing
    # on this path would otherwise fill them in.
    merge_resolved_state_specific_lengths(
        model_config=model["model_config"],
        resolved_state_specific_lengths=(
            pin_state_specific_lengths_from_first_state_choice(
                state_choice_space=model["model_structure"]["state_choice_space"],
                discrete_state_choice_names=(
                    list(model["model_structure"]["discrete_states_names"]) + ["choice"]
                ),
                continuous_grid_functions=model["model_funcs"][
                    "continuous_grid_functions"
                ],
                state_specific_names=model["model_funcs"][
                    "state_specific_continuous_grid_names"
                ],
                continuous_states_info=model["model_config"]["continuous_states_info"],
            )
        ),
    )

    model["model_funcs"]["compute_upper_envelope"] = create_upper_envelope_function(
        model_config=model["model_config"],
        continuous_grid_functions=model["model_funcs"]["continuous_grid_functions"],
    )

    specs_read_funcs, specs_params_info = extract_model_specs_info(model_specs)
    model["model_funcs"]["read_funcs"] = specs_read_funcs

    model["model_config"]["params_check_info"] = {
        **model["model_config"]["params_check_info"],
        **specs_params_info,
    }

    # Functions are not saved; the kept values of every segment are in batch_info.
    add_comp_stoch_trans_vecs_for_batches(
        model_funcs=model["model_funcs"],
        model_config=model["model_config"],
        batch_info=model["batch_info"],
    )

    model["model_funcs"]["stochastic_state_mapping"] = create_stochastic_state_mapping(
        stochastic_state_space=model["model_structure"]["stochastic_state_space"],
        stochastic_state_names=model["model_structure"]["stochastic_states_names"],
    )

    return model


def process_debug_string(
    debug_output, state_space_functions, model_specs, model_config
):
    if debug_output == "state_space_df":
        sparsity_condition = process_sparsity_condition(
            state_space_functions=state_space_functions, model_specs=model_specs
        )
        out = create_state_space(model_config, sparsity_condition, debugging=True)
        debug_info = {"debug_output": out, "return_output": True}
        return debug_info
    elif debug_output == "all":
        debug_info = {"return_output": False}
        return debug_info

    else:
        raise ValueError("The requested debug output is not implemented.")


def process_params_stoch_sparse(params_stoch_sparse, params_check_info):
    """Check the params for the stochastic sparsity like the params of a solve.

    ``None`` means transitions with params stay dense.

    """
    if params_stoch_sparse is None:
        return None
    return process_params(params_stoch_sparse, params_check_info=params_check_info)


def add_comp_stoch_trans_vecs_for_batches(model_funcs, model_config, batch_info):
    """Add the transition functions of the second last period and every segment."""
    second_last, by_segment = create_comp_stoch_trans_vecs_for_batches(
        model_funcs=model_funcs,
        model_config=model_config,
        batch_info=batch_info,
    )
    model_funcs["comp_stoch_trans_vec_second_last"] = second_last
    model_funcs["comp_stoch_trans_vec_by_segment"] = by_segment
