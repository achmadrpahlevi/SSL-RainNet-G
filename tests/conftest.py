"""Shared test setup.

model_g imports ssl_rainnet_lib, which is in scripts/. A training-code folder given by
SSL_RAINNET_CODE (default: the Google Drive Code folder), if it exists, is appended to
sys.path; appending (not prepending) keeps this repository's scripts/ ahead of it.
"""
import os
import sys
from pathlib import Path

_DRIVE_CODE = Path(os.environ.get("SSL_RAINNET_CODE", "G:/My Drive/SSL-RainNet-G/Code"))
if _DRIVE_CODE.is_dir() and str(_DRIVE_CODE) not in sys.path:
    sys.path.append(str(_DRIVE_CODE))
