from __future__ import annotations

from typer.testing import CliRunner

from multilora_sim.cli import app


def test_cli_has_expected_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in ("run", "benchmark", "ablate", "validate-config", "report"):
        assert command in result.stdout


def test_cli_report_error_is_returned_as_nonzero(tmp_path) -> None:
    missing = tmp_path / "missing.json"
    result = CliRunner().invoke(app, ["report", "--input", str(missing)])
    assert result.exit_code == 2
    assert "Could not read report" in result.stdout
