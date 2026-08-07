from __future__ import annotations

from j6_direct_latent.cli import main
from j6_direct_latent.common import package_root


def test_summary_cli_is_available_without_model_dependencies(capsys) -> None:
    assert main(["summary"]) == 0
    output = capsys.readouterr().out
    assert "switchdoor-j6-direct-observed-jepa-latent-sft-v1" in output
    assert '"performance_gate": null' in output


def test_documents_keep_input_and_claim_boundary_explicit() -> None:
    protocol = (package_root() / "EXPERIMENT_PROTOCOL.zh.md").read_text(
        encoding="utf-8"
    )
    handoff = (package_root() / "CLAUDE.md").read_text(encoding="utf-8")
    assert "禁止向 LLM 提供：RGB" in protocol
    assert "本轮没有 predictor" in protocol
    assert "不能证明 predictor" in protocol
    assert "没有性能硬门" in handoff
    assert "单卡、多卡" in handoff
