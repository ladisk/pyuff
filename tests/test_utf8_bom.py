"""A UTF-8 byte order mark at the start of a file must not hide the first data-set."""
from pathlib import Path

import pyuff

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
BOM = b'\xef\xbb\xbf'


def test_first_dataset_is_read_when_file_starts_with_bom(tmp_path):
    plain = (DATA_DIR / 'all_datasets_sample.uff').read_bytes()
    bom_file = tmp_path / 'bom.uff'
    bom_file.write_bytes(BOM + plain)

    expected = pyuff.UFF(DATA_DIR / 'all_datasets_sample.uff')
    uff = pyuff.UFF(bom_file)
    assert uff.get_n_datasets() == expected.get_n_datasets()
    assert list(uff.get_dataset_types()) == list(expected.get_dataset_types())
    assert uff.read_datasets()[0]['type'] == expected.read_datasets()[0]['type']
