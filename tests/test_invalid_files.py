"""Invalid files give an error, not wrong data; arrays are written as the equal lists."""
import copy
import re
from pathlib import Path

import numpy as np
import pytest

import pyuff

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'


def _first_ascii_dataset_of_each_type():
    """The first ASCII data-set of each type in the files of data/: {type: (file, start, end)}."""
    found = {}
    for path in sorted(DATA_DIR.glob('*.uff')):
        uff = pyuff.UFF(path)
        for set_type, (start, end), fmt in zip(uff.get_dataset_types(), uff._dataset_ind,
                                               uff.get_dataset_formats()):
            set_type = int(set_type)
            if not fmt and set_type not in found:
                found[set_type] = (path, int(start), int(end))
    return found


_DATASETS = _first_ascii_dataset_of_each_type()


# 151 holds only text; the records of 1858 are read as header fields, where an optional
# field that is not a number is read as 0
@pytest.mark.parametrize('set_type', sorted(t for t in _DATASETS if t not in (151, 1858)))
def test_a_typo_in_the_data_gives_an_error(set_type, tmp_path):
    """A digit replaced by a letter in the last line with digits: the data-set is not read."""
    path, start, end = _DATASETS[set_type]
    lines = path.read_bytes()[start:end + 1].rstrip().split(b'\n')
    k = max(i for i, line in enumerate(lines) if i > 1 and re.search(rb'\d', line))
    digit = re.search(rb'\d', lines[k])
    lines[k] = lines[k][:digit.start()] + b'x' + lines[k][digit.end():]
    corrupted = tmp_path / 'corrupted.uff'
    corrupted.write_bytes(b'\n'.join(lines) + b'\n    -1\n')

    uff = pyuff.UFF(corrupted)
    assert list(uff.get_dataset_types()) == [set_type]
    with pytest.raises(Exception):
        uff.read_datasets(0)


def test_2412_without_the_beam_record_gives_an_error(tmp_path):
    """pyuff 2.6 and older wrote beam elements without record 2; such a file is not read."""
    uff = pyuff.UFF(DATA_DIR / 'simcenter_exported_result.uff')
    elements = [d for d in uff.read_datasets() if d['type'] == 2412][0]
    assert any(fe in elements for fe in (21, 22, 23, 24))
    good = tmp_path / 'good.uff'
    pyuff.UFF(good).write_datasets(elements, mode='overwrite')

    lines = good.read_text().splitlines(keepends=True)
    out, i = [], 0
    while i < len(lines):
        out.append(lines[i])
        fields = lines[i].split()
        if i > 1 and len(fields) == 6 and int(fields[1]) in (21, 22, 23, 24):
            i += 1  # drop the beam record after record 1 of a beam element
        i += 1
    assert len(out) < len(lines)
    broken = tmp_path / 'broken.uff'
    broken.write_text(''.join(out))

    with pytest.raises(Exception):
        pyuff.UFF(broken).read_datasets()


def _write(path, dset):
    pyuff.UFF(path).write_datasets(copy.deepcopy(dset), mode='overwrite')
    return path.read_bytes()


@pytest.mark.parametrize('file_name, key', [
    ('2411 and 2414.uff', 'data_at_node'),
    ('Simcenter_nxopen_thickness.uff', 'data_at_element'),
])
def test_2414_values_given_as_an_array(file_name, key, tmp_path):
    """Data-set 2414 with a 2D array is written as with the list of rows read from the file."""
    dsets = pyuff.UFF(DATA_DIR / file_name).read_datasets()
    dset = [d for d in dsets if d['type'] == 2414 and key in d][0]
    rows = dset[key]
    assert len({len(row) for row in rows}) == 1, 'the rows must be of equal length'

    as_list = _write(tmp_path / 'list.uff', dset)
    with_array = dict(dset)
    with_array[key] = np.array(rows)
    assert _write(tmp_path / 'array.uff', with_array) == as_list


def _corrupt_body_line(set_type, tmp_path, pattern, replace):
    """The first data-set of the type with `replace` applied to its last data line that matches `pattern`."""
    path, start, end = _DATASETS[set_type]
    lines = path.read_bytes()[start:end + 1].rstrip().split(b'\n')
    k = max(i for i, line in enumerate(lines) if i > 1 and re.search(pattern, line))
    lines[k] = replace(lines[k])
    corrupted = tmp_path / 'corrupted.uff'
    corrupted.write_bytes(b'\n'.join(lines) + b'\n    -1\n')
    return pyuff.UFF(corrupted)


@pytest.mark.parametrize('set_type', [2429, 2467])
@pytest.mark.parametrize('sign', [b'-', b'+'])
def test_a_lone_sign_in_the_data_gives_an_error(set_type, sign, tmp_path):
    """A one-digit field replaced by a lone sign is not joined to the next value."""
    # the last field of the line has one digit
    uff = _corrupt_body_line(set_type, tmp_path, rb'(?<=\s)\d$', lambda line: line[:-1] + sign)
    with pytest.raises(Exception):
        uff.read_datasets(0)


@pytest.mark.parametrize('set_type', [15, 2411, 2429, 2467])
def test_a_missing_value_gives_an_error(set_type, tmp_path):
    """A data line without its last value: the values are not shifted to the next fields."""
    uff = _corrupt_body_line(set_type, tmp_path, rb'\d', lambda line: line.rsplit(None, 1)[0])
    with pytest.raises(Exception):
        uff.read_datasets(0)
