"""Comprehensive checks across every .uff file in data/ and every dataset inside it."""
import copy
from pathlib import Path

import numpy as np
import pytest

import pyuff

DATA_DIR = Path(__file__).resolve().parent.parent / 'data'

# Temporary files created by legacy tests that write into data/
_TEMP_PREFIXES = ('tmp', 'temp', 'test')
_TEMP_FILES = {
    'nodes.uff',
    'measurement.uff',
    'trace_lines.uff',
    'group_output.uff',
    'MPSTD#Set001_2024_10_08_10_27_07_fixed.uff',
}


def _discover_data_files():
    files = []
    for path in sorted(DATA_DIR.glob('*.uff')):
        name = path.name
        if name in _TEMP_FILES or name.startswith(_TEMP_PREFIXES):
            continue
        files.append(path)
    return files


DATA_UFF_FILES = _discover_data_files()

# Keys that are metadata/defaults rewritten on round-trip or depend on current clock / precision
_ROUNDTRIP_SKIP_KEYS = {
    'units_description',
    'version_num',
    'spec_data_type',
    'n_bytes',
    'n_ascii_lines',
    'byte_ordering',
    'fp_format',
    'ord_data_type',
    'abscissa_min',
    'abscissa_inc',
    'date_file_written',
    'time_file_written',
    'date_db_written',
    'time_db_written',
    'date_db_created',
    'time_db_created',
    'date_db_saved',
    'time_db_saved',
}


def _as_list(dsets):
    return [dsets] if isinstance(dsets, dict) else dsets


def _assert_exact(a, b, ctx=''):
    assert type(a) is type(b), f'Type mismatch at {ctx}: {type(a)} vs {type(b)}'
    if isinstance(a, dict):
        assert set(a) == set(b), f'Keys mismatch at {ctx}: {set(a) ^ set(b)}'
        for k in a:
            _assert_exact(a[k], b[k], f'{ctx}[{k!r}]')
    elif isinstance(a, list):
        assert len(a) == len(b), f'Length mismatch at {ctx}: {len(a)} vs {len(b)}'
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_exact(x, y, f'{ctx}[{i}]')
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype, f'Dtype mismatch at {ctx}: {a.dtype} vs {b.dtype}'
        assert a.shape == b.shape, f'Shape mismatch at {ctx}: {a.shape} vs {b.shape}'
        assert a.flags.writeable and b.flags.writeable, f'Non-writeable array at {ctx}'
        np.testing.assert_array_equal(a, b, err_msg=f'Array mismatch at {ctx}')
    else:
        assert a == b, f'Value mismatch at {ctx}: {a!r} vs {b!r}'


def _assert_roundtrip_close(orig, back, ctx='', skip_keys=frozenset()):
    for k, va in orig.items():
        if k in _ROUNDTRIP_SKIP_KEYS or k in skip_keys:
            continue
        assert k in back, f'Missing key {k!r} at {ctx}'
        vb = back[k]
        if isinstance(va, str):
            assert va == vb, f'String mismatch at {ctx}[{k!r}]: {va!r} vs {vb!r}'
        elif isinstance(va, dict):
            _assert_roundtrip_close(va, vb, f'{ctx}[{k!r}]', skip_keys)
        elif isinstance(va, list):
            assert len(va) == len(vb), f'List len mismatch at {ctx}[{k!r}]: {len(va)} vs {len(vb)}'
            if va and isinstance(va[0], dict):
                for i, (da, db) in enumerate(zip(va, vb)):
                    _assert_roundtrip_close(da, db, f'{ctx}[{k!r}][{i}]', skip_keys)
            elif va and isinstance(va[0], str):
                assert va == vb, f'String list mismatch at {ctx}[{k!r}]'
            else:
                for i, (xa, xb) in enumerate(zip(va, vb)):
                    np.testing.assert_allclose(xa, xb, rtol=1e-4, atol=1e-6, equal_nan=True,
                                               err_msg=f'Mismatch at {ctx}[{k!r}][{i}]')
        elif isinstance(va, np.ndarray):
            assert vb.flags.writeable, f'Non-writeable array at {ctx}[{k!r}]'
            assert va.shape == vb.shape, f'Shape mismatch at {ctx}[{k!r}]: {va.shape} vs {vb.shape}'
            np.testing.assert_allclose(va, vb, rtol=1e-4, atol=1e-6, equal_nan=True,
                                       err_msg=f'Array mismatch at {ctx}[{k!r}]')
        elif isinstance(va, (float, complex, np.floating, np.complexfloating)):
            np.testing.assert_allclose(va, vb, rtol=1e-4, atol=1e-6, equal_nan=True,
                                       err_msg=f'Scalar mismatch at {ctx}[{k!r}]')
        else:
            assert va == vb, f'Value mismatch at {ctx}[{k!r}]: {va!r} vs {vb!r}'


def _assert_writeable_arrays(obj, ctx=''):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_writeable_arrays(v, f'{ctx}[{k!r}]')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_writeable_arrays(v, f'{ctx}[{i}]')
    elif isinstance(obj, np.ndarray):
        assert obj.flags.writeable, f'Non-writeable array at {ctx}'


def test_all_supported_datasets_covered_in_data():
    """Every supported dataset type and every data-set 58/58b format case exists in data/."""
    found_labels = set()
    found_58_cases = set()
    for path in DATA_UFF_FILES:
        uff = pyuff.UFF(path)
        for dtype, fmt in zip(uff.get_dataset_types(), uff.get_dataset_formats()):
            label = '58b' if (int(dtype) == 58 and int(fmt) == 1) else str(int(dtype))
            found_labels.add(label)
        if 58 in uff.get_dataset_types():
            for dset in _as_list(uff.read_datasets(header_only=True)):
                if dset['type'] == 58:
                    found_58_cases.add((dset['binary'], dset['ord_data_type'], dset['abscissa_spacing']))

    supported = set(pyuff.UFF('').get_supported_datasets())
    assert supported <= found_labels, f'Missing dataset types in data/: {sorted(supported - found_labels)}'

    expected_58_cases = {
        (binary, ord_type, spacing)
        for binary in (0, 1)
        for ord_type in (2, 4, 5, 6)
        for spacing in (0, 1)
    }
    assert expected_58_cases <= found_58_cases, (
        f'Missing dataset 58/58b cases in data/: {sorted(expected_58_cases - found_58_cases)}'
    )


@pytest.mark.parametrize('uff_path', DATA_UFF_FILES, ids=lambda p: p.name)
def test_read_all_datasets_and_header_only(uff_path):
    """Every dataset in every data/*.uff file reads consistently in full, header_only, and indexed modes."""
    uff = pyuff.UFF(uff_path)
    n = uff.get_n_datasets()
    types = uff.get_dataset_types()
    formats = uff.get_dataset_formats()

    assert n > 0
    assert len(types) == n
    assert len(formats) == n

    all_dsets = _as_list(uff.read_datasets())
    header_dsets = _as_list(uff.read_datasets(header_only=True))
    assert len(all_dsets) == n
    assert len(header_dsets) == n

    for i, (full, hdr) in enumerate(zip(all_dsets, header_dsets)):
        ctx = f'{uff_path.name}[{i}] (type {types[i]})'
        assert full['type'] == int(types[i]), ctx
        assert hdr['type'] == int(types[i]), ctx
        _assert_writeable_arrays(full, ctx)
        if full['type'] == 58:
            assert full['binary'] == int(formats[i]), ctx
            assert hdr['x'] is None and hdr['data'] is None, ctx
            assert set(hdr) == set(full), ctx
            for key in hdr:
                if key not in ('x', 'data'):
                    _assert_exact(hdr[key], full[key], f'{ctx}[{key!r}]')
        else:
            _assert_exact(hdr, full, ctx)

    # Indexed reads match the bulk read bit-for-bit
    _assert_exact(uff.read_datasets(0), all_dsets[0], f'{uff_path.name}[0]')
    if n > 1:
        _assert_exact(uff.read_datasets(n - 1), all_dsets[-1], f'{uff_path.name}[{n - 1}]')


@pytest.mark.parametrize('uff_path', DATA_UFF_FILES, ids=lambda p: p.name)
def test_roundtrip_all_datasets(uff_path, tmp_path):
    """Every dataset in every data/*.uff file survives write_datasets -> read_datasets."""
    uff = pyuff.UFF(uff_path)
    orig = _as_list(uff.read_datasets())

    # dataset_milestone_in_header.uff is a truncated snippet whose header declares 2,508,876 points
    skip_keys = {'num_pts'} if uff_path.name == 'dataset_milestone_in_header.uff' else frozenset()

    has_single_58 = any(d['type'] == 58 and d['ord_data_type'] in (2, 5) for d in orig)
    modes = (True, False) if has_single_58 else (True,)

    for force_double in modes:
        out = tmp_path / f'rt_fd{int(force_double)}.uff'
        writer = pyuff.UFF(out)
        writer.write_datasets(copy.deepcopy(orig), mode='overwrite', force_double=force_double)
        back = _as_list(pyuff.UFF(out).read_datasets())

        assert len(back) == len(orig), f'{uff_path.name} (force_double={force_double})'
        for i, (a, b) in enumerate(zip(orig, back)):
            ctx = f'{uff_path.name}[{i}] (type {a["type"]}, force_double={force_double})'
            _assert_roundtrip_close(a, b, ctx, skip_keys=skip_keys)


@pytest.mark.parametrize(
    'uff_path',
    [p for p in DATA_UFF_FILES if not any(pyuff.UFF(p).get_dataset_formats())],
    ids=lambda p: p.name,
)
def test_crlf_line_endings_all_ascii_files(uff_path, tmp_path):
    """Every ASCII data/*.uff file reads bit-for-bit identically with CRLF line endings."""
    orig = _as_list(pyuff.UFF(uff_path).read_datasets())
    raw = uff_path.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
    crlf_path = tmp_path / uff_path.name
    crlf_path.write_bytes(raw)

    crlf_dsets = _as_list(pyuff.UFF(crlf_path).read_datasets())
    _assert_exact(crlf_dsets, orig, f'CRLF {uff_path.name}')
