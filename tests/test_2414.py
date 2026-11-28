import numpy as np
import pytest
import sys, os
my_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, my_path + '/../')

import pyuff

def test_read_2414():
    uff_ascii = pyuff.UFF('./data/DS2414_disp_file.uff')
    a = uff_ascii.read_datasets(3)
    np.testing.assert_array_equal(a['frequency'], np.array([100]))
    np.testing.assert_array_equal(a['x'][3], np.array([3.33652e-09-1j*9.17913e-13]))

    uff_ascii = pyuff.UFF('./data/NX simulation output.uff')
    a = uff_ascii.read_datasets(7)
    np.testing.assert_array_equal(a['data_at_node'][-1], np.array([5.34055E-02, -0.00000E+00, -1.58675E+00,  0.00000E+00, -8.87909E-18,  0.00000E+00]))

def test_read_2414_general():
    # Reading a universal file as exported by Siemens Simcenter3D (tested in release 2023)
    # set 3 is a nodal displacement result.
    uff_ascii = pyuff.UFF('./data/simcenter_exported_result.uff')
    a = uff_ascii.read_datasets(3)
    # verify first 10 node numbers
    np.testing.assert_array_equal(a['node_nums'][0:10], np.array(range(1,11)))
    # verify last 10 node numbers
    np.testing.assert_array_equal(a['node_nums'][-10:], np.array(range(11610,11620)))
    # verify displacement for node with number 3
    np.testing.assert_array_equal(a['data_at_node'][2], np.array([-4.29674E-05, -9.05452E-06, -9.67413E-04]))

    # Reading a universal file generated to imported by Simcenter3D (tested in release 2023)
    # set 0 is an elemental result (element thickness).
    uff_ascii = pyuff.UFF('./data/Simcenter_nxopen_thickness.uff')
    a = uff_ascii.read_datasets(0)
    # verify first 10 element numbers
    np.testing.assert_array_equal(a['element_nums'][0:10], np.array(range(1,11)))
    # verify last 10 element numbers
    np.testing.assert_array_equal(a['element_nums'][-10:], np.array(range(12072,12082)))
    # verify thickness for element with number 3
    np.testing.assert_array_equal(a['NDVAL'][2], np.array([1]))
    np.testing.assert_array_equal(a['data_at_element'][2], np.array([18]))

    # set 1 is a data at nodes on elements result (element thickness at nodes on elements).
    a = uff_ascii.read_datasets(1)
    # verify first 10 element numbers
    np.testing.assert_array_equal(a['element_nums'][0:10], np.array(range(1,11)))
    # verify last 10 element numbers
    np.testing.assert_array_equal(a['element_nums'][-10:], np.array(range(12072,12082)))
    # verify thickness for element with number 3
    np.testing.assert_array_equal(a['IEXP'][2], np.array([2]))
    np.testing.assert_array_equal(a['number_of_nodes'][2], np.array([4]))
    np.testing.assert_array_equal(a['number_of_values_per_node'][2], np.array([1]))
    # note that here a list of array is returned, because of how record 15 is created
    np.testing.assert_array_equal(a['data_at_nodes_on_element'][2], np.array([[18]]))


def test_write_2414():
    # Read dataset 2414 in test file
    uff_ascii = pyuff.UFF('./data/DS2414_disp_file.uff')
    a = uff_ascii.read_datasets(3)
    # Test
    np.testing.assert_array_equal(a['frequency'], np.array([100]))
    np.testing.assert_array_equal(a['x'][3], np.array([3.33652e-09-1j*9.17913e-13]))
    
    # Write dataset 2414
    uff_write = pyuff.UFF('./data/tmp.uff')
    uff_write._write_dataset(a,'overwrite')

    # Read dataset 2414 in written file
    uff_ascii = pyuff.UFF('./data/tmp.uff')
    b = uff_ascii.read_datasets(0)
    if os.path.exists(uff_ascii._filename):
        os.remove(uff_ascii._filename)
    # Test
    np.testing.assert_array_equal(a['frequency'], b['frequency'])
    np.testing.assert_array_equal(a['z'], b['z'])


def test_write_2414_general():
    # Reading a universal file generated to imported by Simcenter3D (tested in release 2023)
    # set 1 is a data at nodes on elements result (element thickness at nodes on elements).
    uff_ascii = pyuff.UFF('./data/Simcenter_nxopen_thickness.uff')
    a = uff_ascii.read_datasets(1)

    # Write dataset 2414
    uff_write = pyuff.UFF('./data/tmp.uff')
    uff_write._write_dataset(a,'overwrite')

    # Read dataset 2414 in written file
    uff_ascii = pyuff.UFF('./data/tmp.uff')
    b = uff_ascii.read_datasets(0) # only wrote the 1 dataset, so now index 0
    if os.path.exists(uff_ascii._filename):
       os.remove(uff_ascii._filename)

    # Test
    np.testing.assert_array_equal(a['element_nums'], b['element_nums'])
    np.testing.assert_array_equal(a['IEXP'], b['IEXP'])
    np.testing.assert_array_equal(a['number_of_nodes'], b['number_of_nodes'])
    np.testing.assert_array_equal(a['number_of_values_per_node'], b['number_of_values_per_node'])
    np.testing.assert_array_equal(a['data_at_nodes_on_element'], b['data_at_nodes_on_element'])


def test_write_2414_data_at_node():
    # Reading a universal file generated from unknown FEM-software
    uff_ascii = pyuff.UFF('./data/heat_engine_housing.uff')
    original_data_sets = uff_ascii.read_datasets()
    # model_info, unit_info, node_info, element_info, temperature_of_nodes

    # Write dataset 2414
    uff_write = pyuff.UFF('./data/tmp.uff')
    uff_write.write_datasets(original_data_sets, 'overwrite')

    # Read dataset 2414 in written file
    uff_ascii = pyuff.UFF('./data/tmp.uff')
    data_sets_after_write = uff_ascii.read_datasets() # only wrote the 1 dataset, so now index 0
    if os.path.exists(uff_ascii._filename):
       os.remove(uff_ascii._filename)

    temp_orig = original_data_sets[4]
    temp_write = data_sets_after_write[4]
    # Test
    np.testing.assert_array_equal(temp_orig['node_nums'], temp_write['node_nums'])
    np.testing.assert_array_equal(temp_orig['data_at_node'], temp_write['data_at_node'])


def test_prepare_2414():
    dict_2414 = pyuff.prepare_2414(return_full_dict=True)

    x = sorted(list(dict_2414.keys()))
    y = sorted(['type',
                'analysis_dataset_label',
                'analysis_dataset_name',
                'dataset_location',
                'id1',
                'id2',
                'id3',
                'id4',
                'id5',
                'model_type',
                'analysis_type',
                'data_characteristic',
                'result_type',
                'data_type',
                'number_of_data_values_for_the_data_component',
                'design_set_id',
                'iteration_number',
                'solution_set_id',
                'boundary_condition',
                'load_set',
                'mode_number',
                'time_step_number',
                'frequency_number',
                'creation_option',
                'number_retained',
                'time',
                'frequency',
                'eigenvalue',
                'modal_mass',
                'viscous_damping',
                'hysteretic_damping',
                'real_part_eigenvalue',
                'imaginary_part_eigenvalue',
                'real_part_of_modal_A_or_modal_mass',
                'imaginary_part_of_modal_A_or_modal_mass',
                'real_part_of_modal_B_or_modal_mass',
                'imaginary_part_of_modal_B_or_modal_mass',
                'd',
                'node_nums',
                'x',
                'y',
                'z'])

    np.testing.assert_array_equal(x,y)

    #empty dictionary test
    x2=pyuff.prepare_2414()
    if 'type' not in x2.keys():
        raise Exception('Not correct keys')
    if x2['type'] != 2414:
        raise Exception('Not correct type')


if __name__ == '__main__':
    test_read_2414()
    test_write_2414()
    test_read_2414_general()
    test_write_2414_general()
    test_write_2414_data_at_node()


def test_write_read_2414_negative_values(tmp_path):
    # negative values in records 12 and 13 keep the 13-character fields
    dset = pyuff.UFF('./data/DS2414_disp_file.uff').read_datasets(3)
    assert dset['analysis_type'] == 5
    values = {'eigenvalue': -5.0, 'modal_mass': -1.5, 'viscous_damping': -0.25,
              'real_part_eigenvalue': -12.5, 'imaginary_part_of_modal_A_or_modal_mass': -3.0}
    dset.update(values)
    fn = tmp_path / 'negative.uff'
    pyuff.UFF(fn).write_datasets(dset, mode='overwrite')

    read = pyuff.UFF(fn).read_datasets(0)
    for key, value in values.items():
        assert read[key] == value
    np.testing.assert_array_equal(read['x'], dset['x'])


def test_read_write_2414_loc1_ragged(tmp_path):
    # Nodes with differing numbers of values whose mean equals the first node's count (2, 3, 1)
    dset = {
        'type': 2414, 'analysis_dataset_label': 1, 'analysis_dataset_name': 'ragged',
        'dataset_location': 1, 'id1': 'a', 'id2': 'b', 'id3': 'c', 'id4': 'd', 'id5': 'e',
        'model_type': 1, 'analysis_type': 2, 'data_characteristic': 3, 'result_type': 8,
        'data_type': 2, 'number_of_data_values_for_the_data_component': 3,
        'node_nums': np.array([10, 20, 30]),
        'data_at_node': [np.array([1.0, 2.0]), np.array([3.0, 4.0, 5.0]), np.array([6.0])],
    }
    fn = tmp_path / 'ragged.uff'
    pyuff.UFF(fn).write_datasets(dset, mode='overwrite')
    read = pyuff.UFF(fn).read_datasets(0)
    np.testing.assert_array_equal(read['node_nums'], [10, 20, 30])
    assert [len(row) for row in read['data_at_node']] == [2, 3, 1]
    for orig, got in zip(dset['data_at_node'], read['data_at_node']):
        np.testing.assert_array_equal(got, orig)


@pytest.mark.parametrize('n_comp', [1, 2, 3])
def test_write_read_2414_type5_components(tmp_path, n_comp):
    base = pyuff.UFF('./data/DS2414_disp_file.uff').read_datasets(3)
    dset = dict(base)
    dset['number_of_data_values_for_the_data_component'] = n_comp
    dset['node_nums'] = dset['node_nums'][:5]
    dset['x'] = dset['x'][:5]
    dset['y'] = dset['y'][:5]
    dset['z'] = dset['z'][:5]
    fn = tmp_path / f'comp_{n_comp}.uff'
    pyuff.UFF(fn).write_datasets(dset, mode='overwrite')
    read = pyuff.UFF(fn).read_datasets(0)
    np.testing.assert_array_equal(read['node_nums'], dset['node_nums'])
    np.testing.assert_array_equal(read['x'], dset['x'])
    if n_comp >= 2:
        np.testing.assert_array_equal(read['y'], dset['y'])
    if n_comp >= 3:
        np.testing.assert_array_equal(read['z'], dset['z'])
