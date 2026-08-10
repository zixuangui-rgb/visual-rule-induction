from __future__ import annotations

from j63_broad_alignment.cli import build_parser, run
from j63_broad_alignment.config import PROTOCOL_ID, load_config


def test_config_and_all_cli_commands_are_registered() -> None:
    config = load_config()
    assert config["protocol_id"] == PROTOCOL_ID
    parser = build_parser()
    action = next(item for item in parser._actions if item.dest == "command")
    assert set(action.choices) == {
        "validate-config",
        "prepare-data",
        "audit-data",
        "audit-latents",
        "train-alignment",
        "train-rule-sft",
        "evaluate-alignment",
        "evaluate-rules",
        "summarize",
        "probe-recoverability",
    }
    args = parser.parse_args(["validate-config", "--config", str(config_path())])
    assert run(args)["valid"] is True


def config_path():
    from j63_broad_alignment.config import default_config_path

    return default_config_path()
