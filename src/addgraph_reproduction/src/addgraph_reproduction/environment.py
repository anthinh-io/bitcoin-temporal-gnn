"""Session facts: where the notebook runs and which library versions it runs with.

Importing this module sets CUBLAS_WORKSPACE_CONFIG (unless already set), so import it before
anything touches CUDA: deterministic cuBLAS (run_experiment, section 7) needs it from the first
CUDA call on.

IN_COLAB is true when the google.colab module is loaded, as in a Colab notebook kernel. It sets
the runtime label and decides whether results go to Google Drive.
"""

import os
import platform
import sys

import numpy as np
import scipy
import sklearn
import torch
import torch_geometric

IN_COLAB = "google.colab" in sys.modules
CUBLAS_WORKSPACE_ENV = "CUBLAS_WORKSPACE_CONFIG"
CUBLAS_WORKSPACE = ":4096:8"
os.environ.setdefault(CUBLAS_WORKSPACE_ENV, CUBLAS_WORKSPACE)


def environment_info():
    """Library versions, runtime and device of the current session.

    `cublas_workspace` is CUBLAS_WORKSPACE_CONFIG, set when this module is imported.
    """
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
        "runtime": "Colab" if IN_COLAB else "local",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cublas_workspace": os.environ.get(CUBLAS_WORKSPACE_ENV),
    }
