import shutil
from pathlib import Path

import pytest

DATA_DIR = Path(__file__).resolve().parent / 'data'


@pytest.fixture(autouse=True)
def _doctest_in_tmp_dir(request, tmp_path, monkeypatch):
    """Doctests run in a temporary directory, so the files they write are not left in the repository."""
    if isinstance(request.node, pytest.DoctestItem):
        try:
            (tmp_path / 'data').symlink_to(DATA_DIR, target_is_directory=True)
        except OSError:  # Windows without symlink rights
            (tmp_path / 'data').mkdir()
            shutil.copy(DATA_DIR / 'beam.uff', tmp_path / 'data')
        monkeypatch.chdir(tmp_path)
