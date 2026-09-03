import sys

import pytest

from src.bdbu_agent.office_worker import OfficeWorkerTimeout, run_office_process


def test_office_process_returns_captured_output():
    result = run_office_process(
        [sys.executable, "-c", "print('office-worker-ok')"], timeout=10
    )
    assert result.returncode == 0
    assert result.stdout.strip() == "office-worker-ok"


def test_office_process_timeout_reclaims_child():
    with pytest.raises(OfficeWorkerTimeout):
        run_office_process(
            [sys.executable, "-c", "import time; time.sleep(30)"], timeout=0.2
        )
