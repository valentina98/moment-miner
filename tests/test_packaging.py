import fnmatch
import os
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_every_shipped_file_is_in_the_package_data():
    """An editable install reads the source tree, so a file missing from
    package-data works in the image and is absent from a built wheel."""
    globs = tomllib.loads((ROOT / "pyproject.toml").read_text())[
        "tool"]["setuptools"]["package-data"]["moment_miner"]
    package = ROOT / "moment_miner"
    shipped = [p.relative_to(package).as_posix() for p in (package / "templates").iterdir()]
    assert shipped
    assert [f for f in shipped if not any(fnmatch.fnmatch(f, g) for g in globs)] == []


def test_the_speech_librarys_usage_reports_are_off_before_it_loads():
    import subprocess
    import sys

    # onnxruntime takes an empty value for "not disabled".
    env = {**os.environ, "ORT_DISABLE_TELEMETRY": ""}
    code = "import moment_miner.asr, os; print(os.environ['ORT_DISABLE_TELEMETRY'])"
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert done.stdout.strip() == "1", done.stderr


def test_the_cuts_ask_for_the_version_of_pyav_that_is_installed_with_them():
    from moment_miner.smartcut import PYAV

    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert extras["smartcut"] == [f"av=={PYAV}"]
    assert f"av=={PYAV}" in (ROOT / "constraints.txt").read_text().split()
