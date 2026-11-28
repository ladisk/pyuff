"""Comprehensive checks across every .uff file in data/ and every dataset (headers and data) inside it."""
import copy
from pathlib import Path

import numpy as np
import pytest

import pyuff
from pyuff.datasets.dataset_2412 import BEAM_DESCRIPTORS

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

# Reference numeric fingerprints of every data/*.uff file computed with pyuff v2.8.0 (main):
# (n_datasets, total_numeric_values, real_sum, imag_sum, weighted_real_sum, weighted_imag_sum)
# Periodic weights catch value changes, sign/scale shifts, missing values, and element reordering.
EXPECTED_FILE_DATA = {
    '1858.uff': (2, 12, 5.052706007, 0.0, 13.416236042, 0.0),
    '2411 and 2414.uff': (13, 36757, 1551055.7192498695, 0.0, 11265085.576791093, 0.0),
    '58b_pyuff_2.5.8_byte_count.uff': (4, 40, 94.0, 6.0, 416.3, 7.2),
    'Artemis export - Geometry RPBC_setup_05_14102016_105117.uff': (4, 1490, 72380.019, 0.0, 336090.10199999996, 0.0),
    'Artemis export - data and dof 05_14102016_105117.uff': (4, 20643840, 5202930502.173662, 0.0, 47606875946.90928, 0.0),
    'BK_4_channels.uff': (4, 2310144, 2544705.9634463964, 0.0, 23283901.061478537, 0.0),
    'DS2414_disp_file.uff': (24, 443016, 5312425631.999999, 7.597025596907292e-10, 41604952478.30501, -5.4464055137144994e-06),
    'MPSTD#Set001_2024_10_08_10_27_07.uff': (4, 1779200, 30870974.780263133, 0.0, 282471506.985844, 0.0),
    'MPSTD#Set001_2024_10_08_10_27_07_fixed_test.uff': (4, 1779200, 30870974.780263133, 0.0, 282471506.985844, 0.0),
    'NX simulation output.uff': (182, 22657, 30141890.390808493, 0.0, 272902793.07556003, 0.0),
    'Sample_UFF58_ascii.uff': (1, 158584, 47972.83600090484, 0.0, 431788.99557766685, 0.0),
    'Sample_UFF58b_bin.uff': (1, 158584, 47972.83600123554, 0.0, 431788.99560793163, 0.0),
    'Simcenter_nxopen_thickness.uff': (2, 71622, 144050877.0, 0.0, 1301427438.6997306, 0.0),
    'TestLab 161 164 18 15 82.uff': (7, 812, 3489.9299989509263, 0.0, 33180.05299148502, 0.0),
    'all_datasets_sample.uff': (16, 320, 1021.7499999999999, 5.75, 4091.7016666666664, 2.975000000000003),
    'beam.uff': (7, 384204, 614392764.3921871, -547.6037666136879, 5836614293.765898, -4913.477219933799),
    'binary8byte.uff': (1, 500, 317.56374842527634, 0.0, 2809.2070636499975, 0.0),
    'dataset55_variants.uff': (4, 68, 40.583456788999996, -8.55, 117.5638024679, -36.04),
    'dataset58_all_cases.uff': (16, 160, 428.0, 12.0, 1937.5625000000002, 58.849999999999994),
    'dataset58b_with_wrong_CRLF_before-1.uff': (21, 12972296, 96355740.06329031, 0.0, 892798253.000709, 0.0),
    'dataset_milestone_in_header.uff': (1, 84, -0.03092971166, 0.0, -0.5776761802999998, 0.0),
    'groups_test.uff': (5, 3258, 160353.5542091591, 0.0, 540808.2023324328, 0.0),
    'heat_engine_housing.uff': (5, 146, 4634.658217810058, 0.0, 13771.340871083992, 0.0),
    'mesh_Oros-modal_uff15_uff2412.uff': (3, 1190, 24905.0, 0.0, 93926.21000000002, 0.0),
    'mesh_set2412_to_convert.uff': (3, 1190, 24905.0, 0.0, 93926.21000000002, 0.0),
    'mesh_test_uff2412_mixed.uff': (3, 80, 388.0, 0.0, 955.0000000000001, 0.0),
    'no_spacing2_UFF58_ascii.uff': (2, 1024000, 33821621.32952668, 0.0, 306139365.42524374, 0.0),
    'non_ascii_header.uff': (1, 12, 4.9524386, 4.748306915000001, 26.3312522, 26.524389745),
    'sample_dataset58_psd.uff': (1, 6402, 5121600.313069255, 0.0, 46075176.81778217, 0.0),
    'simcenter_exported_result.uff': (4, 234013, 694072473.0553129, 0.0, 3014674706.2348485, 0.0),
    'time-history-not-all-columns-filled.uff': (1, 26, -47.70432999999999, 0.0, -352.75526, 0.0),
    'uff55 sample_test record10.uff': (1, 8, 171212.077111101, 0.08411111099999999, 231313.035999991, 0.073000001),
    'uff55_translation.uff': (3, 48, 35.1017442, 0.0, 117.94284372000001, 0.0),
    'uff55_translation_rotation.uff': (1, 301, 940.05064686, 0.0, 7909.464150909999, 0.0),
}

# Known files whose record 7 num_pts differs from actual samples (truncated or malformed CRLF)
_ALLOW_NUM_PTS_MISMATCH = {
    'dataset_milestone_in_header.uff',
    'dataset58b_with_wrong_CRLF_before-1.uff',
}


def _as_list(dsets):
    return [dsets] if isinstance(dsets, dict) else dsets


def _collect_numeric_arrays(ds):
    """Returns every numerical data array contained in a dataset dictionary."""
    t = int(ds['type'])
    arrs = []
    if t == 58:
        arrs.extend([ds['x'], ds['data']])
    elif t in (15, 2411):
        for k in ('node_nums', 'def_cs', 'disp_cs', 'color', 'x', 'y', 'z'):
            arrs.append(np.asarray(ds[k], dtype=float))
    elif t == 18:
        for k in ('cs_num', 'cs_type', 'ref_cs_num', 'color', 'method', 'ref_o', 'x_point', 'xz_point'):
            arrs.append(np.asarray(ds[k], dtype=float))
    elif t == 55:
        arrs.append(np.asarray(ds['node_nums'], dtype=float))
        for i in range(1, int(ds['n_data_per_node']) + 1):
            arrs.append(np.asarray(ds[f'r{i}']))
    elif t == 82:
        arrs.append(np.asarray(ds['nodes'], dtype=float))
    elif t == 164:
        arrs.append(np.array([ds['length'], ds['force'], ds['temp'], ds['temp_offset']], dtype=float))
    elif t == 1858:
        arrs.append(np.array([
            ds['record_num'], ds['weighting_type'], ds['window_type'],
            ds['z_rpm_value'], ds['num_of_samples'], ds['exponential_window_damping_factor'],
        ], dtype=float))
    elif t == 2400:
        arrs.append(np.asarray(ds['status_mask'], dtype=float))
    elif t == 2412:
        for k in sorted(k for k in ds if isinstance(k, int)):
            for el in ds[k]:
                arrs.append(np.array([el['element_nums'], el['fe_descriptor'], el['num_nodes']], dtype=float))
                arrs.append(np.asarray(el['nodes_nums'], dtype=float))
    elif t == 2414:
        at = int(ds['analysis_type'])
        loc = int(ds['dataset_location'])
        if at == 5 and ds['data_type'] == 5:
            arrs.append(np.asarray(ds['node_nums'], dtype=float))
            for k in ('x', 'y', 'z'):
                if k in ds:
                    arrs.append(np.asarray(ds[k]))
        elif loc == 1:
            arrs.append(np.asarray(ds['node_nums'], dtype=float))
            arrs.extend(ds['data_at_node'])
        elif loc == 2:
            arrs.append(np.asarray(ds['element_nums'], dtype=float))
            arrs.append(np.asarray(ds['NDVAL'], dtype=float))
            arrs.extend(ds['data_at_element'])
        elif loc == 3:
            arrs.append(np.asarray(ds['element_nums'], dtype=float))
            arrs.append(np.asarray(ds['IEXP'], dtype=float))
            for el in ds['data_at_nodes_on_element']:
                arrs.extend(el)
    elif t == 2420:
        arrs.append(np.asarray(ds['CS_sys_labels'], dtype=float))
        arrs.extend(ds['CS_matrices'])
    elif t == 2429:
        for g in ds['groups']:
            arrs.append(np.asarray(g['entity_type_code'], dtype=float))
            arrs.append(np.asarray(g['entity_tag'], dtype=float))
    elif t == 2467:
        for g in ds['groups']:
            for k in ('entity_type_code', 'entity_tag', 'entity_node_leaf_id', 'entity_component_id'):
                arrs.append(np.asarray(g[k], dtype=float))
    return arrs


def _compute_data_fingerprint(dsets):
    total_count = 0
    re_sum = 0.0
    im_sum = 0.0
    w_re = 0.0
    w_im = 0.0
    for ds_idx, ds in enumerate(dsets):
        for a in _collect_numeric_arrays(ds):
            flat = np.asarray(a).ravel()
            n = flat.size
            if n == 0:
                continue
            total_count += n
            w = (np.arange(n, dtype=float) % 17.0) + 1.0 + (ds_idx % 7) * 0.1
            re = flat.real.astype(float)
            re_sum += float(np.sum(re))
            w_re += float(np.dot(re, w))
            if np.iscomplexobj(flat):
                im = flat.imag.astype(float)
                im_sum += float(np.sum(im))
                w_im += float(np.dot(im, w))
    return len(dsets), total_count, re_sum, im_sum, w_re, w_im


def _assert_dataset_data_valid(ds, filename, idx):
    """Validates data-body invariants (shapes, lengths, dtypes, finiteness) for a dataset."""
    t = int(ds['type'])
    ctx = f'{filename}[{idx}] (type {t})'
    if t == 58:
        x, data = ds['x'], ds['data']
        assert x.ndim == 1 and data.ndim == 1, ctx
        assert len(x) == len(data) > 0, ctx
        assert np.all(np.isfinite(x)) and np.all(np.isfinite(data)), ctx
        assert x.dtype.kind == 'f', ctx
        assert np.iscomplexobj(data) == (ds['ord_data_type'] in (5, 6)), ctx
        if filename not in _ALLOW_NUM_PTS_MISMATCH:
            assert len(data) == ds['num_pts'], ctx
        if ds['abscissa_spacing'] == 1:
            assert x[0] == ds['abscissa_min'], ctx
            if len(x) > 1:
                np.testing.assert_allclose(
                    x[-1], ds['abscissa_min'] + (len(x) - 1) * ds['abscissa_inc'], rtol=1e-12, atol=1e-12,
                )
    elif t in (15, 2411):
        n = len(ds['node_nums'])
        assert n > 0, ctx
        for k in ('def_cs', 'disp_cs', 'color', 'x', 'y', 'z'):
            arr = np.asarray(ds[k])
            assert len(arr) == n and np.all(np.isfinite(arr)), f'{ctx}[{k!r}]'
    elif t == 18:
        n = len(ds['cs_num'])
        assert n > 0, ctx
        for k in ('ref_o', 'x_point', 'xz_point'):
            assert ds[k].shape == (n, 3) and np.all(np.isfinite(ds[k])), f'{ctx}[{k!r}]'
    elif t == 55:
        n = len(ds['node_nums'])
        assert n > 0, ctx
        ndv = ds['n_data_per_node']
        is_cplx = ds['data_type'] in (5, 6)
        for i in range(1, ndv + 1):
            r = ds[f'r{i}']
            assert len(r) == n and np.iscomplexobj(r) == is_cplx and np.all(np.isfinite(r)), f'{ctx}[r{i}]'
    elif t == 82:
        assert len(ds['nodes']) > 0 and np.all(np.isfinite(ds['nodes'])), ctx
    elif t == 2412:
        int_keys = [k for k in ds if isinstance(k, int)]
        assert int_keys, ctx
        for k in int_keys:
            for el in ds[k]:
                assert len(el['nodes_nums']) == el['num_nodes'] > 0, ctx
                if k in BEAM_DESCRIPTORS:
                    for bk in ('beam_orientation', 'beam_foreend_cross', 'beam_aftend_cross'):
                        assert bk in el, f'{ctx}[{bk!r}]'
    elif t == 2414:
        at = int(ds['analysis_type'])
        loc = int(ds['dataset_location'])
        if at == 5 and ds['data_type'] == 5:
            n = len(ds['node_nums'])
            assert n > 0 and len(ds['x']) == n and np.iscomplexobj(ds['x']), ctx
            assert np.all(np.isfinite(ds['x'])), ctx
            if ds['number_of_data_values_for_the_data_component'] >= 2:
                assert len(ds['y']) == n and np.all(np.isfinite(ds['y'])), ctx
            if ds['number_of_data_values_for_the_data_component'] >= 3:
                assert len(ds['z']) == n and np.all(np.isfinite(ds['z'])), ctx
        elif loc == 1:
            assert len(ds['data_at_node']) == len(ds['node_nums']) > 0, ctx
            for row in ds['data_at_node']:
                assert np.all(np.isfinite(row)), ctx
        elif loc == 2:
            assert len(ds['data_at_element']) == len(ds['element_nums']) == len(ds['NDVAL']) > 0, ctx
            for row, ndval in zip(ds['data_at_element'], ds['NDVAL']):
                assert len(row) == ndval and np.all(np.isfinite(row)), ctx
        elif loc == 3:
            assert len(ds['data_at_nodes_on_element']) == len(ds['element_nums']) > 0, ctx
            for el in ds['data_at_nodes_on_element']:
                for line in el:
                    assert np.all(np.isfinite(line)), ctx
    elif t == 2420:
        assert len(ds['CS_matrices']) == len(ds['CS_sys_labels']) > 0, ctx
        for mat in ds['CS_matrices']:
            assert mat.shape == (4, 3) and np.all(np.isfinite(mat)), ctx
    elif t in (2429, 2467):
        keys = ('entity_type_code', 'entity_tag') if t == 2429 else (
            'entity_type_code', 'entity_tag', 'entity_node_leaf_id', 'entity_component_id',
        )
        for g in ds['groups']:
            n_ent = g['number_of_entities_in_group']
            for k in keys:
                assert len(g[k]) == n_ent, f'{ctx}[{k!r}]'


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


def _roundtrip_tol(dset, key, force_double):
    """Returns (exact, rtol, atol) matching the precision of the dataset format."""
    t = dset.get('type')
    if t == 58 and key == 'data':
        if dset.get('binary'):
            # Binary 58b preserves float64/float32 bits exactly when precision is kept or promoted
            return (True, 0.0, 0.0)
        if force_double or dset.get('ord_data_type') in (4, 6):
            return (False, 1e-10, 1e-12)
        return (False, 1e-4, 1e-6)
    if t == 55 and key.startswith('r') and dset.get('data_type') in (4, 6):
        return (False, 1e-10, 1e-12)
    if t in (164, 2411, 2420):
        return (False, 1e-10, 1e-12)
    return (False, 1e-4, 1e-6)


def _assert_roundtrip_close(orig, back, ctx='', skip_keys=frozenset(), force_double=True):
    for k, va in orig.items():
        if k in _ROUNDTRIP_SKIP_KEYS or k in skip_keys:
            continue
        assert k in back, f'Missing key {k!r} at {ctx}'
        vb = back[k]
        exact, rtol, atol = _roundtrip_tol(orig, k, force_double)
        if isinstance(va, str):
            assert va == vb, f'String mismatch at {ctx}[{k!r}]: {va!r} vs {vb!r}'
        elif isinstance(va, dict):
            _assert_roundtrip_close(va, vb, f'{ctx}[{k!r}]', skip_keys, force_double)
        elif isinstance(va, list):
            assert len(va) == len(vb), f'List len mismatch at {ctx}[{k!r}]: {len(va)} vs {len(vb)}'
            if va and isinstance(va[0], dict):
                for i, (da, db) in enumerate(zip(va, vb)):
                    _assert_roundtrip_close(da, db, f'{ctx}[{k!r}][{i}]', skip_keys, force_double)
            elif va and isinstance(va[0], str):
                assert va == vb, f'String list mismatch at {ctx}[{k!r}]'
            else:
                for i, (xa, xb) in enumerate(zip(va, vb)):
                    np.testing.assert_allclose(xa, xb, rtol=rtol, atol=atol, equal_nan=True,
                                               err_msg=f'Mismatch at {ctx}[{k!r}][{i}]')
        elif isinstance(va, np.ndarray):
            assert vb.flags.writeable, f'Non-writeable array at {ctx}[{k!r}]'
            assert va.shape == vb.shape, f'Shape mismatch at {ctx}[{k!r}]: {va.shape} vs {vb.shape}'
            if exact or va.dtype.kind in 'iu':
                np.testing.assert_array_equal(va, vb, err_msg=f'Exact array mismatch at {ctx}[{k!r}]')
            else:
                np.testing.assert_allclose(va, vb, rtol=rtol, atol=atol, equal_nan=True,
                                           err_msg=f'Array mismatch at {ctx}[{k!r}]')
        elif isinstance(va, (float, complex, np.floating, np.complexfloating)):
            np.testing.assert_allclose(va, vb, rtol=rtol, atol=atol, equal_nan=True,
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
def test_read_all_datasets_data_and_header_only(uff_path):
    """Every dataset in every data/*.uff file matches reference data, invariants, header_only, and indexed reads."""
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
        _assert_dataset_data_valid(full, uff_path.name, i)
        if full['type'] == 58:
            assert full['binary'] == int(formats[i]), ctx
            assert hdr['x'] is None and hdr['data'] is None, ctx
            assert set(hdr) == set(full), ctx
            for key in hdr:
                if key not in ('x', 'data'):
                    _assert_exact(hdr[key], full[key], f'{ctx}[{key!r}]')
        else:
            _assert_exact(hdr, full, ctx)

    # Verify full numeric data fingerprint against pyuff v2.8.0 reference values
    if uff_path.name in EXPECTED_FILE_DATA:
        exp_n, exp_cnt, exp_re, exp_im, exp_wre, exp_wim = EXPECTED_FILE_DATA[uff_path.name]
        got_n, got_cnt, got_re, got_im, got_wre, got_wim = _compute_data_fingerprint(all_dsets)
        assert got_n == exp_n, f'{uff_path.name}: dataset count mismatch'
        assert got_cnt == exp_cnt, f'{uff_path.name}: total numeric value count mismatch'
        np.testing.assert_allclose(got_re, exp_re, rtol=1e-11, atol=1e-12, err_msg=f'{uff_path.name} real sum')
        np.testing.assert_allclose(got_im, exp_im, rtol=1e-11, atol=1e-12, err_msg=f'{uff_path.name} imag sum')
        np.testing.assert_allclose(got_wre, exp_wre, rtol=1e-11, atol=1e-12, err_msg=f'{uff_path.name} weighted real')
        np.testing.assert_allclose(got_wim, exp_wim, rtol=1e-11, atol=1e-12, err_msg=f'{uff_path.name} weighted imag')

    # Indexed reads match the bulk read bit-for-bit (including all data arrays)
    _assert_exact(uff.read_datasets(0), all_dsets[0], f'{uff_path.name}[0]')
    if n > 1:
        _assert_exact(uff.read_datasets(n - 1), all_dsets[-1], f'{uff_path.name}[{n - 1}]')


@pytest.mark.parametrize('uff_path', DATA_UFF_FILES, ids=lambda p: p.name)
def test_roundtrip_all_datasets(uff_path, tmp_path):
    """Every dataset in every data/*.uff file survives write_datasets -> read_datasets at format precision."""
    uff = pyuff.UFF(uff_path)
    orig = _as_list(uff.read_datasets())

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
            _assert_roundtrip_close(a, b, ctx, skip_keys=skip_keys, force_double=force_double)


@pytest.mark.parametrize('line_end', [b'\r\n', b'\r'], ids=['CRLF', 'CR'])
@pytest.mark.parametrize(
    'uff_path',
    [p for p in DATA_UFF_FILES if not any(pyuff.UFF(p).get_dataset_formats())],
    ids=lambda p: p.name,
)
def test_crlf_line_endings_all_ascii_files(uff_path, line_end, tmp_path):
    """Every ASCII data/*.uff file reads bit-for-bit identically with CRLF and CR line endings."""
    orig = _as_list(pyuff.UFF(uff_path).read_datasets())
    raw = uff_path.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', line_end)
    crlf_path = tmp_path / uff_path.name
    crlf_path.write_bytes(raw)

    crlf_dsets = _as_list(pyuff.UFF(crlf_path).read_datasets())
    _assert_exact(crlf_dsets, orig, f'{line_end!r} {uff_path.name}')


def test_all_datasets_sample_exact_data():
    """Exact ground-truth data check for all 16 supported datasets in all_datasets_sample.uff."""
    dsets = pyuff.UFF(DATA_DIR / 'all_datasets_sample.uff').read_datasets()
    assert [d['type'] for d in dsets] == [
        151, 164, 2400, 15, 18, 82, 2411, 2420, 2412, 2429, 2467, 55, 1858, 58, 58, 2414,
    ]

    # 151, 164, 2400
    assert dsets[0]['model_name'] == 'AllDatasetsModel'
    np.testing.assert_allclose(
        [dsets[1]['length'], dsets[1]['force'], dsets[1]['temp'], dsets[1]['temp_offset']],
        [1.0, 1.0, 1.0, 273.15], rtol=1e-12,
    )
    assert dsets[2]['status_mask'] == [0] * 32

    # 15 (nodes single precision)
    np.testing.assert_array_equal(dsets[3]['node_nums'], [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(dsets[3]['x'], [0.0, 1.0, 1.0, 0.0])
    np.testing.assert_allclose(dsets[3]['y'], [0.0, 0.0, 1.0, 1.0])
    np.testing.assert_allclose(dsets[3]['z'], [0.0, 0.0, 0.0, 0.0])

    # 18 (coordinate systems)
    assert dsets[4]['cs_name'] == ['Global', 'SensorCS']
    np.testing.assert_allclose(dsets[4]['ref_o'], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    np.testing.assert_allclose(dsets[4]['x_point'], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    np.testing.assert_allclose(dsets[4]['xz_point'], [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]])

    # 82 (trace lines)
    np.testing.assert_array_equal(dsets[5]['nodes'], [1, 2, 3, 4, 1, 0, 1, 3, 0, 2, 4])

    # 2411 (nodes double precision)
    np.testing.assert_array_equal(dsets[6]['node_nums'], np.arange(1, 11, dtype=float))
    np.testing.assert_allclose(dsets[6]['x'], np.linspace(0.0, 1.0, 10), rtol=1e-12)
    np.testing.assert_allclose(dsets[6]['y'], np.linspace(0.0, 0.5, 10), rtol=1e-12)
    np.testing.assert_allclose(dsets[6]['z'], np.linspace(0.0, 0.25, 10), rtol=1e-12)

    # 2420 (transformation matrices)
    np.testing.assert_allclose(dsets[7]['CS_matrices'][0], np.vstack([np.eye(3), [0.0, 0.0, 0.0]]), rtol=1e-12)
    np.testing.assert_allclose(dsets[7]['CS_matrices'][1], np.vstack([np.eye(3), [0.5, 0.0, 0.0]]), rtol=1e-12)

    # 2412 (beam, quad, 10-node tet)
    assert dsets[8][21][0]['nodes_nums'] == [1, 2]
    assert dsets[8][21][0]['beam_foreend_cross'] == 1
    assert dsets[8][44][0]['nodes_nums'] == [1, 2, 3, 4]
    assert dsets[8][118][0]['nodes_nums'] == list(range(1, 11))

    # 2429 (permanent groups including partial line and empty group)
    assert [g['group_name'] for g in dsets[9]['groups']] == ['Nodes5', 'Elements', 'EmptyGroup']
    np.testing.assert_array_equal(dsets[9]['groups'][0]['entity_tag'], [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(dsets[9]['groups'][1]['entity_tag'], [1, 2])
    assert len(dsets[9]['groups'][2]['entity_tag']) == 0

    # 2467 (permanent groups odd & even)
    np.testing.assert_array_equal(dsets[10]['groups'][0]['entity_tag'], [1, 2, 3])
    np.testing.assert_array_equal(dsets[10]['groups'][1]['entity_tag'], [1, 2, 3, 4])

    # 55 (mode shape)
    np.testing.assert_array_equal(dsets[11]['node_nums'], [1, 2, 3, 4])
    np.testing.assert_allclose(dsets[11]['r1'], [0.1, -0.2, 0.3, -0.4], rtol=1e-5)
    np.testing.assert_allclose(dsets[11]['r2'], [0.0, 0.5, -0.5, 0.2], rtol=1e-5)
    np.testing.assert_allclose(dsets[11]['r3'], [1.0, 0.8, 0.6, 0.4], rtol=1e-5)

    # 1858 (qualifiers)
    assert dsets[12]['window_type'] == 6
    np.testing.assert_allclose(dsets[12]['exponential_window_damping_factor'], 0.05)

    # 58 ASCII and 58b binary
    freq = np.arange(5, dtype=float) * 2.5
    frf = np.array([1.0 - 0.5j, -2.25 + 1.5j, 0.0 + 3.0j, 4.5 - 2.0j, -1.0 - 1.0j])
    assert dsets[13]['binary'] == 0
    np.testing.assert_array_equal(dsets[13]['x'], freq)
    np.testing.assert_allclose(dsets[13]['data'], frf, rtol=1e-11)
    assert dsets[14]['binary'] == 1
    np.testing.assert_array_equal(dsets[14]['x'], freq)
    np.testing.assert_array_equal(dsets[14]['data'], frf * 2.0)

    # 2414 (analysis_type=5 complex 3-DOF)
    np.testing.assert_array_equal(dsets[15]['node_nums'], [1, 2, 3])
    np.testing.assert_allclose(dsets[15]['x'], [1.0 + 0.1j, -2.0 + 0.2j, 3.0 - 0.3j], rtol=1e-5)
    np.testing.assert_allclose(dsets[15]['y'], [0.5 - 0.5j, 0.25 + 0.75j, -1.5 + 0.0j], rtol=1e-5)
    np.testing.assert_allclose(dsets[15]['z'], [0.0 + 1.0j, -0.5 - 0.5j, 2.0 + 2.0j], rtol=1e-5)


def test_dataset58_all_cases_exact_data():
    """Exact ground-truth data check for all 16 ASCII/binary cases in dataset58_all_cases.uff."""
    dsets = pyuff.UFF(DATA_DIR / 'dataset58_all_cases.uff').read_datasets()
    assert len(dsets) == 16

    x_even = np.array([1.0, 2.5, 4.0, 5.5, 7.0])
    x_uneven = np.array([0.5, 1.25, 3.0, 8.5, 15.0])
    y_real = np.array([0.0, -1.25, 2.5, -3.75, 5.125])
    y_cplx = y_real + 1j * np.array([1.0, -0.5, 0.25, -2.5, 3.25])

    idx = 0
    for binary in (0, 1):
        for spacing in (1, 0):
            for is_cplx in (False, True):
                for ord_t in ((5, 6) if is_cplx else (2, 4)):
                    ds = dsets[idx]
                    idx += 1
                    assert (ds['binary'], ds['ord_data_type'], ds['abscissa_spacing']) == (binary, ord_t, spacing)
                    exp_x = x_even if spacing else x_uneven
                    exp_y = y_cplx if is_cplx else y_real
                    np.testing.assert_array_equal(ds['x'], exp_x)
                    if binary:
                        np.testing.assert_array_equal(ds['data'], exp_y)
                    else:
                        rtol = 1e-11 if ord_t in (4, 6) else 1e-5
                        np.testing.assert_allclose(ds['data'], exp_y, rtol=rtol)


def test_dataset55_variants_exact_data():
    """Exact ground-truth data check for all 4 dataset 55 variants in dataset55_variants.uff."""
    dsets = pyuff.UFF(DATA_DIR / 'dataset55_variants.uff').read_datasets()
    assert len(dsets) == 4
    nn = np.array([1, 2, 3, 4])

    # 0: analysis_type=2, scalar real single
    assert (dsets[0]['analysis_type'], dsets[0]['data_type'], dsets[0]['n_data_per_node']) == (2, 2, 1)
    np.testing.assert_array_equal(dsets[0]['node_nums'], nn)
    np.testing.assert_allclose(dsets[0]['r1'], [1.5, -2.5, 3.5, -4.5], rtol=1e-5)

    # 1: analysis_type=2, 3-DOF real double
    assert (dsets[1]['analysis_type'], dsets[1]['data_type'], dsets[1]['n_data_per_node']) == (2, 4, 3)
    np.testing.assert_allclose(dsets[1]['r1'], [0.123456789, -0.2, 0.3, -0.4], rtol=1e-11)
    np.testing.assert_allclose(dsets[1]['r2'], [0.5, -0.6, 0.7, -0.8], rtol=1e-11)
    np.testing.assert_allclose(dsets[1]['r3'], [0.9, -1.0, 1.1, -1.2], rtol=1e-11)

    # 2: analysis_type=5, 3-DOF complex single
    assert (dsets[2]['analysis_type'], dsets[2]['data_type'], dsets[2]['n_data_per_node']) == (5, 5, 3)
    np.testing.assert_allclose(dsets[2]['freq'], 100.0)
    np.testing.assert_allclose(dsets[2]['r1'], [1 + 1j, 2 - 1j, -3 + 2j, 4 + 0j], rtol=1e-5)
    np.testing.assert_allclose(dsets[2]['r2'], [0.5j, -0.5 + 0.25j, 1.5, -2.0j], rtol=1e-5)
    np.testing.assert_allclose(dsets[2]['r3'], [-1 - 1j, 0.0 + 0j, 2 + 3j, -4 - 5j], rtol=1e-5)

    # 3: analysis_type=7, 6-DOF complex double
    assert (dsets[3]['analysis_type'], dsets[3]['data_type'], dsets[3]['n_data_per_node']) == (7, 6, 6)
    np.testing.assert_allclose(dsets[3]['eig'], -1.5 + 62.8j, rtol=1e-5)
    np.testing.assert_allclose(dsets[3]['r1'], [1 + 0.1j, 2 + 0.2j, 3 + 0.3j, 4 + 0.4j], rtol=1e-11)
    np.testing.assert_allclose(dsets[3]['r4'], [0.01 + 0.02j, 0.03 + 0.04j, 0.05 + 0.06j, 0.07 + 0.08j], rtol=1e-11)
    np.testing.assert_allclose(dsets[3]['r6'], [0.5, -0.5, 0.25, -0.25], rtol=1e-11)
