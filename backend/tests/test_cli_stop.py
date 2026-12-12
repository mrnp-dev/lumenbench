"""`lumenbench stop` must only stop Lumen Bench's own Colab VMs, never other sessions on the account."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("uv") is None, reason="needs bash and uv")


def test_stop_only_targets_lumenbench_sessions(tmp_path: Path) -> None:
    log = tmp_path / "colab_calls.log"
    fake = tmp_path / "fake_colab.sh"
    fake.write_text(
        'colab() {\n'
        '  if [[ "$1" == "sessions" ]]; then\n'
        '    echo "[colab-inf-abcd1234-l4] m-s-1 | Hardware: L4 | Status: IDLE"\n'
        '    echo "[lumenbench-default-l4] m-s-2 | Hardware: L4 | Status: IDLE"\n'
        '    echo "[my-notebook] m-s-3 | Hardware: T4 | Status: IDLE"\n'
        '    echo "[lumenbench-ab12cd34-t4] m-s-4 | Hardware: T4 | Status: IDLE"\n'
        '  else\n'
        '    echo "colab $*" >> "$FAKE_COLAB_LOG"\n'
        '  fi\n'
        '}\n'
        'export -f colab\n'
    )
    env = {**os.environ, "FAKE_COLAB_LOG": str(log), "UV_LINK_MODE": "copy"}
    result = subprocess.run(
        ["bash", "-c", f'source "{fake}"; bash "{REPO_ROOT / "scripts" / "lumenbench"}" stop'],
        env=env, capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert log.read_text().splitlines() == ["colab stop -s lumenbench-default-l4", "colab stop -s lumenbench-ab12cd34-t4"]
    assert "--all" not in log.read_text()
