"""The file name can be path-like, also when it is a part of an error message."""
import pytest

import pyuff


def test_read_non_existing_file(tmp_path):
    uff_file = pyuff.UFF(tmp_path / 'missing.uff')
    with pytest.raises(Exception, match='Cannot read from a non-existing file: .*missing.uff'):
        uff_file.read_datasets()


def test_write_to_non_existing_folder(tmp_path):
    uff_file = pyuff.UFF(tmp_path / 'missing' / 'file.uff')
    with pytest.raises(Exception, match='Cannot access the file: .*file.uff to write to.'):
        uff_file.write_datasets({'type': 151}, mode='overwrite')
