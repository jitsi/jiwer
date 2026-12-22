import os
import subprocess
import sys


def test_input_is_read_as_utf8(tmp_path):
    ref = tmp_path / "ref.txt"
    hyp = tmp_path / "hyp.txt"
    ref.write_text("今天天氣很好\n我們去台北\n", encoding="utf-8")
    hyp.write_text("今天天氣好\n我們去臺北\n", encoding="utf-8")

    # run with a locale which is not UTF-8
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}
    result = subprocess.run(
        [sys.executable, "-c", "from jiwer.cli import cli; cli()"]
        + ["-c", "-r", str(ref), "-h", str(hyp)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    assert result.returncode == 0, result.stderr
    assert abs(float(result.stdout) - 2 / 11) < 1e-9
