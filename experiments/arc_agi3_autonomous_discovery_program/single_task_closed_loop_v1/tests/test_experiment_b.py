from __future__ import annotations

from pathlib import Path

import pytest
import torch
from switchdoor_three_level.config import load_config as load_environment_config
from switchdoor_three_level.layouts import materialize_levels
from switchdoor_three_level.model import initial_state
from switchdoor_three_level.render import render_rgb

from switchdoor_ab.experiment_b import (
    Action,
    Consequence,
    ExactNextControl,
    ModelConfig,
    PredictorInput,
    RuleBlindMLP,
    RuleConditionedMLP,
    SwitchColor,
    TrainingConfig,
    TypedRule,
    encode_input,
    enumerate_semantic_space,
    exact_consequence,
    finite_table_prediction_rows,
    load_checkpoint,
    paired_rule_flip_assay,
    predictor_input_from_parsed_frame,
    rule_insensitive_pair_assay,
    save_checkpoint,
    semantic_space_sha256,
    train_mlp,
)
from switchdoor_ab.parser import PublicRGBParser


def _inputs(
    switch: SwitchColor,
    rule: TypedRule,
    *,
    red_open: bool = False,
    blue_open: bool = False,
    action: Action = Action.INTERACT,
) -> PredictorInput:
    return PredictorInput(
        switch_color=switch,
        red_door_open=red_open,
        blue_door_open=blue_open,
        action=action,
        typed_rule=rule,
    )


def test_complete_finite_semantic_space_and_exact_open_only_targets() -> None:
    rows = enumerate_semantic_space()
    assert len(rows) == 3 * 2 * 2 * 5 * 2 == 120
    assert len({row.inputs for row in rows}) == len(rows)
    assert {row.target for row in rows} == set(Consequence)
    assert len(semantic_space_sha256()) == 64
    assert semantic_space_sha256() == semantic_space_sha256()

    assert exact_consequence(_inputs(SwitchColor.RED, TypedRule.SAME_COLOR)) is Consequence.OPEN_RED
    assert (
        exact_consequence(_inputs(SwitchColor.RED, TypedRule.CROSS_COLOR)) is Consequence.OPEN_BLUE
    )
    assert (
        exact_consequence(_inputs(SwitchColor.BLUE, TypedRule.CROSS_COLOR)) is Consequence.OPEN_RED
    )
    assert (
        exact_consequence(_inputs(SwitchColor.RED, TypedRule.SAME_COLOR, red_open=True))
        is Consequence.NO_CHANGE
    )
    assert (
        exact_consequence(
            _inputs(
                SwitchColor.RED,
                TypedRule.CROSS_COLOR,
                action=Action.MOVE_UP,
            )
        )
        is Consequence.NO_CHANGE
    )
    assert (
        exact_consequence(_inputs(SwitchColor.NONE, TypedRule.SAME_COLOR)) is Consequence.NO_CHANGE
    )


def test_invalid_external_or_tensor_inputs_fail_closed() -> None:
    with pytest.raises(TypeError, match="red_door_open"):
        _inputs(SwitchColor.RED, TypedRule.SAME_COLOR, red_open=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="SwitchColor"):
        PredictorInput(
            switch_color="red",  # type: ignore[arg-type]
            red_door_open=False,
            blue_door_open=False,
            action=Action.INTERACT,
            typed_rule=TypedRule.SAME_COLOR,
        )
    with pytest.raises(ValueError, match="invalid typed_rule"):
        PredictorInput.from_values(
            switch_color="red",
            red_door_open=False,
            blue_door_open=False,
            action="INTERACT",
            typed_rule="UNKNOWN",
        )

    model = RuleConditionedMLP(hidden_dim=8)
    with pytest.raises(ValueError, match="shape"):
        model(torch.zeros(7))
    invalid = torch.zeros(model.input_dim)
    invalid[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        model(invalid)
    with pytest.raises(ValueError, match="epochs"):
        TrainingConfig(epochs=0)


def test_rule_conditioning_is_the_only_feature_difference_in_paired_inputs() -> None:
    same = _inputs(SwitchColor.RED, TypedRule.SAME_COLOR)
    cross = _inputs(SwitchColor.RED, TypedRule.CROSS_COLOR)
    conditioned_same = encode_input(same, rule_conditioned=True)
    conditioned_cross = encode_input(cross, rule_conditioned=True)
    blind_same = encode_input(same, rule_conditioned=False)
    blind_cross = encode_input(cross, rule_conditioned=False)

    assert not torch.equal(conditioned_same, conditioned_cross)
    assert torch.equal(blind_same, blind_cross)
    conditioned_model = RuleConditionedMLP(hidden_dim=32)
    blind_model = RuleBlindMLP(hidden_dim=32)
    assert conditioned_model.input_dim == blind_model.input_dim
    assert sum(parameter.numel() for parameter in conditioned_model.parameters()) == sum(
        parameter.numel() for parameter in blind_model.parameters()
    )

    exact_assay = paired_rule_flip_assay(ExactNextControl())
    assert exact_assay.informative_pairs == 6
    assert exact_assay.predicted_flips == 6
    assert exact_assay.exact_directional_pairs == 6
    assert exact_assay.passed is True
    insensitive = rule_insensitive_pair_assay(ExactNextControl())
    assert insensitive.paired_cells == 54
    assert insensitive.prediction_consistent_pairs == 54
    assert insensitive.exact_pairs == 54
    assert insensitive.passed is True
    table_rows = finite_table_prediction_rows(ExactNextControl())
    assert len(table_rows) == 120
    assert len({row["cell_id"] for row in table_rows}) == 120
    assert all(row["correct"] for row in table_rows)


def test_predictor_input_is_projected_from_current_public_rgb_parse() -> None:
    environment_config = load_environment_config()
    level = materialize_levels(environment_config, 91)[0]
    rgb = render_rgb(level.spec, initial_state(level.spec), environment_config["render"])
    parsed = PublicRGBParser.registered().parse_initial(rgb)
    inputs = predictor_input_from_parsed_frame(
        parsed,
        action=Action.INTERACT,
        typed_rule=TypedRule.SAME_COLOR,
    )
    assert inputs.switch_color is SwitchColor.NONE
    assert inputs.red_door_open is False
    assert inputs.blue_door_open is False
    assert inputs.action is Action.INTERACT


@pytest.fixture(scope="module")
def trained_models() -> tuple:
    config = TrainingConfig(seed=771, epochs=600, learning_rate=0.03)
    conditioned = train_mlp(
        ModelConfig(rule_conditioned=True, hidden_dim=32),
        config,
    )
    blind = train_mlp(
        ModelConfig(rule_conditioned=False, hidden_dim=32),
        config,
    )
    return conditioned, blind


def test_fixed_seed_rule_conditioned_training_and_rule_blind_control(
    trained_models: tuple,
) -> None:
    conditioned, blind = trained_models
    assert conditioned.train_accuracy == 1.0
    conditioned_assay = paired_rule_flip_assay(conditioned.model)
    assert conditioned_assay.passed is True
    assert rule_insensitive_pair_assay(conditioned.model).passed is True

    blind_assay = paired_rule_flip_assay(blind.model)
    assert blind_assay.predicted_flips == 0
    assert blind_assay.passed is False
    assert rule_insensitive_pair_assay(blind.model).passed is True

    repeated = train_mlp(conditioned.model_config, conditioned.training_config)
    for name, tensor in conditioned.model.state_dict().items():
        assert torch.equal(tensor, repeated.model.state_dict()[name])
    assert conditioned.final_loss == repeated.final_loss
    assert conditioned.train_accuracy == repeated.train_accuracy


def test_checkpoint_round_trip_binds_config_semantics_hash_and_metadata(
    tmp_path: Path,
    trained_models: tuple,
) -> None:
    conditioned, _ = trained_models
    checkpoint = tmp_path / "experiment_b.pt"
    info = save_checkpoint(
        checkpoint,
        conditioned,
        metadata={"experiment": "B", "source": "enumerated_public_semantics"},
    )
    assert checkpoint.is_file()
    assert len(info.checkpoint_sha256) == 64
    assert info.semantic_space_sha256 == semantic_space_sha256()

    loaded = load_checkpoint(checkpoint, expected_sha256=info.checkpoint_sha256)
    assert loaded.info.model_config == conditioned.model_config
    assert loaded.info.training_config == conditioned.training_config
    assert loaded.info.metadata == {
        "experiment": "B",
        "source": "enumerated_public_semantics",
    }
    for row in enumerate_semantic_space():
        assert loaded.model.predict(row.inputs) is conditioned.model.predict(row.inputs)

    with checkpoint.open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_checkpoint(checkpoint, expected_sha256=info.checkpoint_sha256)


def test_checkpoint_metadata_rejects_non_json_values(trained_models: tuple, tmp_path: Path) -> None:
    conditioned, _ = trained_models
    with pytest.raises(ValueError, match="finite JSON"):
        save_checkpoint(
            tmp_path / "bad.pt",
            conditioned,
            metadata={"not_json": object()},
        )
