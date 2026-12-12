import os

import pytest
from addgraph_reproduction.environment import IN_COLAB, environment_info


def test_environment_info_reports_versions_runtime_and_device():
    assert set(environment_info()) == {
        "python",
        "torch",
        "torch_geometric",
        "numpy",
        "scikit-learn",
        "scipy",
        "runtime",
        "device",
        "cublas_workspace",
    }


@pytest.mark.skipif(IN_COLAB, reason="runs inside Colab")
def test_runtime_is_local_outside_colab():
    assert environment_info()["runtime"] == "local"


def test_importing_the_module_configures_deterministic_cublas():
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert environment_info()["cublas_workspace"] == ":4096:8"
