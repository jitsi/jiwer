import pytest

from click.testing import CliRunner

from jiwer.cli import cli


@pytest.mark.parametrize("flags", [[], ["--cer"]])
def test_cli_preserves_silent_utterance_positions(tmp_path, flags):
    reference = tmp_path / "reference.txt"
    hypothesis = tmp_path / "hypothesis.txt"
    reference.write_text("hello\n\n")
    hypothesis.write_text("\nhello\n")
    args = ["-r", str(reference), "-h", str(hypothesis), *flags]

    # One deletion and one insertion for every reference word or character.
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0
    assert float(result.output) == 2.0

    # Only global alignment should allow matching across utterance boundaries.
    result = CliRunner().invoke(cli, [*args, "--global"])
    assert result.exit_code == 0
    assert float(result.output) == 0.0


def test_cli_counts_speech_during_silence_as_an_insertion(tmp_path):
    reference = tmp_path / "reference.txt"
    hypothesis = tmp_path / "hypothesis.txt"
    reference.write_text("hello\n  \nworld\n")
    hypothesis.write_text("hello\nnoise\nworld\n")

    result = CliRunner().invoke(cli, ["-r", str(reference), "-h", str(hypothesis)])
    assert result.exit_code == 0
    assert float(result.output) == 0.5
