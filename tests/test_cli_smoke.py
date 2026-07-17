import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "script", ["src/train.py", "src/eval.py", "src/inference.py", "src/visualize.py"]
)
def test_script_help_runs_without_loading_model_frameworks(script):
    result = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
    assert "--config" in result.stdout
