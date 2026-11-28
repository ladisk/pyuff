import numpy as np

from ..tools import _opt_fields, _parse_header_line, check_dict_for_none, _check_int

# FE descriptor ids of beam elements (rod, linear, tapered, curved and parabolic
# beam); their record 2 holds the orientation node and the cross sections
BEAM_DESCRIPTORS = {11, 21, 22, 23, 24}

def get_structure_2412(raw=False):
    """(source: https://www.ceas3.uc.edu/sdrluff/"""
    out = """
Universal Dataset Number: 2412

Name:   Elements
-----------------------------------------------------------------------
 
Record 1:        FORMAT(6I10)
                 Field 1       -- element label
                 Field 2       -- fe descriptor id
                 Field 3       -- physical property table number
                 Field 4       -- material property table number
                 Field 5       -- color
                 Field 6       -- number of nodes on element
 
Record 2:  *** FOR NON-BEAM ELEMENTS ***
                 FORMAT(8I10)
                 Fields 1-n    -- node labels defining element
 
Record 2:  *** FOR BEAM ELEMENTS ONLY ***
                 FORMAT(3I10)
                 Field 1       -- beam orientation node number
                 Field 2       -- beam fore-end cross section number
                 Field 3       -- beam  aft-end cross section number
 
Record 3:  *** FOR BEAM ELEMENTS ONLY ***
                 FORMAT(8I10)
                 Fields 1-n    -- node labels defining element
 
Records 1 and 2 are repeated for each non-beam element in the model.
Records 1 - 3 are repeated for each beam element in the model.
 
------------------------------------------------------------------------------
"""

    if raw:
        return out
    else:
        print(out)   

def _write2412(fh, dset):
    try:
        node_fmts = {k: '%10i' * k + '\n' for k in range(1, 9)}
        out = ['%6i\n%6i%74s\n' % (-1, 2412, ' ')]
        for el_type, elems in dset.items():
            if type(el_type) is not int:
                # Skip 'type', 'triangle' and 'quad' indices
                continue
            for elem in elems:
                out.append('%10i%10i%10i%10i%10i%10i\n' % (
                    elem['element_nums'],
                    elem['fe_descriptor'],
                    elem['phys_table'],
                    elem['mat_table'],
                    elem['color'],
                    elem['num_nodes'],
                ))
                if elem['fe_descriptor'] in BEAM_DESCRIPTORS:
                    # Beam elements have an additional line before the nodes
                    out.append('%10i%10i%10i\n' % (
                        elem['beam_orientation'],
                        elem['beam_foreend_cross'],
                        elem['beam_aftend_cross'],
                    ))
                # Node labels, at most 8 in a line (format 8I10)
                nodes = elem['nodes_nums']
                if isinstance(nodes, np.ndarray):
                    nodes = nodes.tolist()
                n_nodes = len(nodes)
                if n_nodes <= 8:
                    if n_nodes:
                        out.append(node_fmts[n_nodes] % tuple(nodes))
                else:
                    for j in range(0, n_nodes, 8):
                        chunk = nodes[j:j + 8]
                        out.append(node_fmts[len(chunk)] % tuple(chunk))
        out.append('%6i\n' % -1)
        fh.write(''.join(out))
    except:
        raise Exception('Error writing data-set #2412')


def _extract2412(dataset_data):
    """Extract element data - data-set 2412."""
    dset = {'type': 2412}
    # Define dictionary of possible elements types for legacy interface
    elt_type_dict = {41: 'triangle', 44: 'quad'}

    # Read data
    try:
        lines = dataset_data.splitlines()[2:]
        n_lines = len(lines)

        # Extract records (handles both 8I10 wrapped node lines and older single-line format)
        i = 0
        while i < n_lines:
            el_num, desc, phys, mat, color, num_nodes = map(int, lines[i].split())
            i += 1
            if desc in BEAM_DESCRIPTORS:
                # Beam element: record 2 holds orientation node and cross sections
                bo, bfc, bac = map(int, lines[i].split())
                i += 1
                nodes = list(map(int, lines[i].split()))
                i += 1
                while len(nodes) < num_nodes:
                    nodes.extend(map(int, lines[i].split()))
                    i += 1
                dict_tmp = {
                    'element_nums': el_num,
                    'fe_descriptor': desc,
                    'phys_table': phys,
                    'mat_table': mat,
                    'color': color,
                    'num_nodes': num_nodes,
                    'beam_orientation': bo,
                    'beam_foreend_cross': bfc,
                    'beam_aftend_cross': bac,
                    'nodes_nums': nodes,
                }
            else:
                # Non-beam element: record 1 is followed by the node labels
                nodes = list(map(int, lines[i].split()))
                i += 1
                while len(nodes) < num_nodes:
                    nodes.extend(map(int, lines[i].split()))
                    i += 1
                dict_tmp = {
                    'element_nums': el_num,
                    'fe_descriptor': desc,
                    'phys_table': phys,
                    'mat_table': mat,
                    'color': color,
                    'num_nodes': num_nodes,
                    'nodes_nums': nodes,
                }
            bucket = dset.get(desc)
            if bucket is None:
                dset[desc] = [dict_tmp]
            else:
                bucket.append(dict_tmp)
        for num, name in elt_type_dict.items():
            # if we have one of the keys that are enabled for the legacy interface, add everything for that here
            if num in dset:
                elems = dset[num]
                dset[name] = {
                    'element_nums': [e['element_nums'] for e in elems],
                    'fe_descriptor': [e['fe_descriptor'] for e in elems],
                    'phys_table': [e['phys_table'] for e in elems],
                    'mat_table': [e['mat_table'] for e in elems],
                    'color': [e['color'] for e in elems],
                    'num_nodes': [e['num_nodes'] for e in elems],
                    'nodes_nums': [e['nodes_nums'] for e in elems],
                }

        return dset

    except:
        raise Exception('Error reading data-set #2412')


def prepare_2412(
        element_nums=None,
        fe_descriptor=None,
        phys_table=None,
        mat_table=None,
        color=None,
        num_nodes=None,
        nodes_nums=None,
        beam_orientation=None,
        beam_foreend_cross=None,
        beam_aftend_cross=None,
        return_full_dict=False):
    """Prepare one element of data-set 2412 (elements) for writing.

    Data-set 2412 holds the finite elements of a model; in modal testing it is used to draw the
    mesh that connects the nodes of data-set 2411 (lines and surfaces between the measurement
    points). Each element has a label, an FE descriptor id (the element type), property and
    material table numbers, a color and the labels of its nodes.

    This function prepares a single element. The data-set to write is a dictionary with the key
    ``'type'`` set to 2412 and, for each FE descriptor id in the model, an integer key with the
    list of the elements of that type, e.g. ``{'type': 2412, 21: [beam], 44: [quad1, quad2]}``.
    :meth:`pyuff.UFF.read_datasets` returns data-set 2412 in the same form; it additionally gives the
    elements with descriptors 41 and 44 under the keys ``'triangle'`` and ``'quad'``, which are
    ignored when writing.

    Beam elements (FE descriptor ids 11, 21, 22, 23 and 24) have an additional record with the
    beam orientation node and the cross section numbers at the two ends of the beam
    (``beam_orientation``, ``beam_foreend_cross`` and ``beam_aftend_cross``); they are required
    for beam elements and ignored for the other elements. The node labels are written 8 per line.

    Parameters
    ----------
    element_nums : int
        Element label (record 1, field 1).
    fe_descriptor : int
        FE descriptor id, the element type (record 1, field 2). Common ids: 11 rod, 21 linear
        beam, 22 tapered beam, 23 curved beam, 24 parabolic beam, 41 plane stress linear
        triangle, 42 plane stress parabolic triangle, 44 plane stress linear quadrilateral,
        45 plane stress parabolic quadrilateral, 91 thin shell linear triangle, 92 thin shell
        parabolic triangle, 94 thin shell linear quadrilateral, 95 thin shell parabolic
        quadrilateral, 111 solid linear tetrahedron, 112 solid linear wedge, 115 solid linear
        brick, 116 solid parabolic brick, 118 solid parabolic tetrahedron, 122 rigid element,
        136 node-to-node translational spring, 161 lumped mass. The full list is in the
        specification at https://www.ceas3.uc.edu/sdrluff/.
    phys_table : int
        Physical property table number, e.g. of the cross section or thickness; 0 if not used
        (record 1, field 3).
    mat_table : int
        Material property table number; 0 if not used (record 1, field 4).
    color : int
        Color number, used by pre- and post-processors only (record 1, field 5).
    num_nodes : int
        Number of nodes of the element; must equal the length of ``nodes_nums``, it is not
        computed when writing (record 1, field 6).
    nodes_nums : array_like of int
        Labels of the nodes that define the element, in the order of the element type, length
        ``num_nodes`` (record 2 for non-beam elements, record 3 for beam elements; 8 labels per
        line).
    beam_orientation : int, optional
        Beam orientation node number, the node that defines the orientation of the cross
        section; 0 if not used (record 2, field 1). Required for beam elements.
    beam_foreend_cross : int, optional
        Cross section number at the fore end (end A, first node) of the beam (record 2,
        field 2). Required for beam elements.
    beam_aftend_cross : int, optional
        Cross section number at the aft end (end B, last node) of the beam (record 2, field 3).
        Required for beam elements.
    return_full_dict : bool, optional
        If True, the dictionary has all keys of the data-set, with ``None`` for
        the values not given; if False (default), only the given values.

    Returns
    -------
    dict
        One element. Put it in the list under its FE descriptor id in the data-set dictionary
        (see above), which is written with :meth:`pyuff.UFF.write_datasets`.

    Examples
    --------
    A beam and two quadrilateral shell elements:

    >>> import pyuff
    >>> beam = pyuff.prepare_2412(
    ...     element_nums=1, fe_descriptor=21, phys_table=1, mat_table=1, color=8,
    ...     num_nodes=2, nodes_nums=[1, 2],
    ...     beam_orientation=0, beam_foreend_cross=1, beam_aftend_cross=1)
    >>> quads = [
    ...     pyuff.prepare_2412(
    ...         element_nums=2, fe_descriptor=94, phys_table=2, mat_table=1, color=8,
    ...         num_nodes=4, nodes_nums=[1, 2, 5, 4]),
    ...     pyuff.prepare_2412(
    ...         element_nums=3, fe_descriptor=94, phys_table=2, mat_table=1, color=8,
    ...         num_nodes=4, nodes_nums=[2, 3, 6, 5])]
    >>> elements = {'type': 2412, 21: [beam], 94: quads}
    >>> pyuff.UFF('elements.uff').write_datasets(elements, mode='overwrite')
    """
    _check_int(element_nums, 'element_nums')
    _check_int(fe_descriptor, 'fe_descriptor')
    _check_int(phys_table, 'phys_table')
    _check_int(mat_table, 'mat_table')
    _check_int(color, 'color')
    _check_int(num_nodes, 'num_nodes')
    _check_int(nodes_nums, 'nodes_nums')
    _check_int(beam_orientation, 'beam_orientation')
    _check_int(beam_foreend_cross, 'beam_foreend_cross')
    _check_int(beam_aftend_cross, 'beam_aftend_cross')


    dataset={
        'type': 2412,
        'element_nums': element_nums,
        'fe_descriptor': fe_descriptor,
        'phys_table': phys_table,
        'mat_table': mat_table,
        'color': color,
        'num_nodes': num_nodes,
        'beam_orientation': beam_orientation,
        'beam_foreend_cross': beam_foreend_cross,
        'beam_aftend_cross': beam_aftend_cross,
        'nodes_nums': nodes_nums
        }
    
    if return_full_dict is False:
        dataset = check_dict_for_none(dataset)

    return dataset

