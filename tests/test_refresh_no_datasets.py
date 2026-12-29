"""The index of the file is cleared when the file has no data-sets any more."""
import shutil

import pytest

import pyuff


@pytest.fixture
def uff_file(tmp_path):
    path = tmp_path / 'beam.uff'
    shutil.copy('./data/beam.uff', path)
    uff_file = pyuff.UFF(str(path))
    assert uff_file.get_n_datasets() == 7
    return uff_file


def _assert_no_datasets(uff_file):
    assert uff_file.get_n_datasets() == 0
    assert len(uff_file.get_dataset_types()) == 0
    assert len(uff_file.get_dataset_formats()) == 0


def test_refresh_emptied_file(uff_file):
    open(uff_file.get_file_name(), 'w').close()
    assert uff_file.refresh() is True
    _assert_no_datasets(uff_file)
    assert uff_file.read_datasets() == []


def test_refresh_deleted_file(uff_file, tmp_path):
    (tmp_path / 'beam.uff').unlink()
    assert uff_file.refresh() is False
    _assert_no_datasets(uff_file)


def test_overwrite_with_unsupported_dataset(uff_file):
    # nothing is written for a type that is not supported, so the file is empty
    uff_file.write_datasets({'type': 1}, mode='overwrite')
    _assert_no_datasets(uff_file)
