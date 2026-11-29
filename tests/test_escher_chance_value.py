"""Chance-value correction and complete-pass node-budget regression tests."""

import random

import numpy as np
import pyspiel
import pytest
import tensorflow as tf

from escher_poker.experiment_utils import make_escher_solver
from escher_poker.seeding import set_seed_tf
from escher_poker.solver import ESCHERSolver
from experiments.leduc_poker.escher_paper_36h_trajectory.run import build_config


class _State:
    def __init__(self, value, *, children=(), terminal=False):
        self.value = float(value)
        self.children = tuple(children)
        self.terminal = terminal

    def clone(self):
        return self

    def is_terminal(self):
        return self.terminal

    def is_chance_node(self):
        return bool(self.children)

    def chance_outcomes(self):
        return [(index, probability) for index, (probability, _) in enumerate(self.children)]

    def child(self, action):
        return self.children[action][1]

    def player_return(self, player):
        return self.value if player == 0 else -self.value

    def information_state_tensor(self, player):
        return [self.value]

    def legal_actions_mask(self, player):
        return [0.0, 0.0] if self.is_chance_node() else [1.0, 1.0]


def _estimator(mode="expectation", predictor=None):
    solver = ESCHERSolver.__new__(ESCHERSolver)
    solver._chance_value_mode = mode
    solver._chance_value_expansions = 0
    solver._value_network_evaluations = 0
    solver._nodes_visited = 19
    solver._get_estimated_value = predictor or (lambda history, mask: history[0])
    return solver


@pytest.mark.parametrize("player,sign", [(0, 1.0), (1, -1.0)])
def test_expectation_weights_unequal_chance_outcomes_and_preserves_player_sign(player, sign):
    state = _State(99.0, children=((0.2, _State(3.0)), (0.8, _State(-2.0))))
    solver = _estimator()
    assert solver._estimate_value_from_hist(state, player) == pytest.approx(sign * -1.0)
    assert solver.get_value_evaluation_diagnostics() == {
        "chance_value_expansions": 1,
        "value_network_evaluations": 2,
    }
    assert solver.get_num_nodes() == 19


def test_network_mode_retains_legacy_direct_chance_prediction():
    solver = _estimator("network")
    state = _State(99.0, children=((0.2, _State(3.0)), (0.8, _State(-2.0))))
    assert solver._estimate_value_from_hist(state, 0) == pytest.approx(99.0)
    assert solver.get_value_evaluation_diagnostics() == {
        "chance_value_expansions": 0,
        "value_network_evaluations": 1,
    }


@pytest.mark.parametrize("mode", ["network", "expectation"])
def test_terminal_payoffs_bypass_critic_in_both_modes(mode):
    def fail_if_called(*args):
        raise AssertionError("A terminal state must not query the critic")

    solver = _estimator(mode, fail_if_called)
    state = _State(7.0, terminal=True)
    assert solver._estimate_value_from_hist(state, 0) == 7.0
    assert solver._estimate_value_from_hist(state, 1) == -7.0
    assert solver.get_value_evaluation_diagnostics() == {
        "chance_value_expansions": 0,
        "value_network_evaluations": 0,
    }


def test_nested_chance_resolves_to_decision_predictions_and_exact_terminal_returns():
    inner = _State(999.0, children=((0.25, _State(6.0)), (0.75, _State(-2.0))))
    state = _State(999.0, children=((0.4, inner), (0.6, _State(5.0, terminal=True))))
    solver = _estimator()
    assert solver._estimate_value_from_hist(state, 0) == pytest.approx(3.0)
    assert solver.get_value_evaluation_diagnostics() == {
        "chance_value_expansions": 2,
        "value_network_evaluations": 2,
    }


def test_chance_expectation_does_not_consume_random_numbers():
    set_seed_tf(1234)
    expected_tensorflow_draw = tf.random.uniform((4,)).numpy()
    set_seed_tf(1234)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    state = _State(99.0, children=((0.2, _State(3.0)), (0.8, _State(-2.0))))
    _estimator()._estimate_value_from_hist(state, 0)
    assert random.getstate() == python_state
    actual = np.random.get_state()
    assert actual[0] == numpy_state[0]
    np.testing.assert_array_equal(actual[1], numpy_state[1])
    assert actual[2:] == numpy_state[2:]
    np.testing.assert_array_equal(tf.random.uniform((4,)).numpy(), expected_tensorflow_draw)


def test_all_leduc_round_boundary_actions_query_only_postdeal_critic_inputs():
    game = pyspiel.load_game("leduc_poker")
    chance_successors = []

    def walk(state):
        if state.is_terminal():
            return
        actions = (
            [action for action, _ in state.chance_outcomes()]
            if state.is_chance_node() else state.legal_actions()
        )
        for action in actions:
            child = state.child(action)
            if not state.is_chance_node() and child.is_chance_node():
                chance_successors.append(child)
            walk(child)

    walk(game.new_initial_state())
    assert len(chance_successors) == 150
    seen = []

    def critic(history, mask):
        array = history.numpy()
        seen.append(array.copy())
        return tf.reduce_sum(history * tf.range(1, len(array) + 1, dtype=tf.float32))

    solver = _estimator(predictor=critic)
    for state in chance_successors:
        seen.clear()
        expected = 0.0
        expected_inputs = []
        for action, probability in state.chance_outcomes():
            child = state.child(action)
            assert not child.is_terminal() and not child.is_chance_node()
            features = np.append(child.information_state_tensor(0), child.information_state_tensor(1))
            expected_inputs.append(features)
            expected += probability * float(features @ np.arange(1, len(features) + 1))
        assert solver._estimate_value_from_hist(state, 0) == pytest.approx(expected)
        np.testing.assert_array_equal(np.asarray(seen), np.asarray(expected_inputs))
    assert solver.get_num_nodes() == 19
    assert solver.get_value_evaluation_diagnostics()["chance_value_expansions"] == 150


@pytest.mark.parametrize("budget", [0, -1, 1.5, float("inf"), True])
def test_node_budget_rejects_nonpositive_or_noninteger_values(budget):
    with pytest.raises(ValueError, match="positive integer"):
        ESCHERSolver.__new__(ESCHERSolver).solve(max_nodes_touched=budget)


def test_factory_rejects_unpropagated_parallel_chance_correction():
    config = build_config(smoke=True)
    config.update(execution_backend="ray_parallel", chance_value_mode="expectation")
    with pytest.raises(ValueError, match="sequential"):
        make_escher_solver(pyspiel.load_game("leduc_poker"), config, run_seed=1234)


def test_invalid_chance_value_mode_is_rejected():
    with pytest.raises(ValueError, match="chance_value_mode"):
        ESCHERSolver(pyspiel.load_game("leduc_poker"), chance_value_mode="bad")


def test_node_budget_finishes_both_player_updates_and_emits_final_callback():
    set_seed_tf(1234)
    config = build_config(smoke=True)
    config["chance_value_mode"] = "expectation"
    solver = make_escher_solver(pyspiel.load_game("leduc_poker"), config, run_seed=1234)
    progress = []
    regret_losses, policy_loss, convs, nodes, values, _ = solver.solve(
        max_nodes_touched=1,
        post_iteration_callback=lambda _, row: progress.append(row),
        fit_final_policy=False,
    )
    summary = solver.get_last_solve_summary()
    assert len(progress) == summary["completed_solve_passes"] == 1
    assert len(regret_losses[0]) == len(regret_losses[1]) == 1
    assert summary["termination_reason"] == "node_limit"
    assert summary["hit_node_limit"] is True
    assert summary["hit_wall_clock_limit"] is False
    assert summary["node_budget"] == 1
    assert summary["node_budget_overshoot"] == summary["nodes_touched"] - 1
    assert progress[-1]["nodes_touched"] == summary["nodes_touched"]
    assert np.isnan(policy_loss)
    assert not convs and not nodes and not values
    assert solver.get_value_evaluation_diagnostics()["chance_value_expansions"] > 0


def test_default_mode_and_iteration_stopping_remain_unchanged():
    set_seed_tf(1234)
    config = build_config(smoke=True)
    config["num_iterations"] = 0
    solver = make_escher_solver(pyspiel.load_game("leduc_poker"), config, run_seed=1234)
    assert solver._chance_value_mode == "network"
    solver.solve(fit_final_policy=False)
    summary = solver.get_last_solve_summary()
    assert summary["termination_reason"] == "iteration_limit"
    assert summary["hit_node_limit"] is False
    assert summary["node_budget"] is None
    assert summary["node_budget_overshoot"] is None
    assert summary["completed_solve_passes"] == 1
    assert solver.get_value_evaluation_diagnostics()["chance_value_expansions"] == 0
    snapshot = solver.extract_full_model()
    expected_diagnostics = solver.get_value_evaluation_diagnostics()
    solver._value_network_evaluations = 0
    solver.load_full_model(snapshot)
    assert solver.get_value_evaluation_diagnostics() == expected_diagnostics
    snapshot.pop("value_evaluation_diagnostics")
    solver.load_full_model(snapshot)
    assert solver.get_value_evaluation_diagnostics() == {
        "chance_value_expansions": 0,
        "value_network_evaluations": 0,
    }
