import itertools
import pyuff
import numpy as np
import warnings

def _opt_fields(dict, fields_dict):
    """Sets the optional fields of the dict dictionary.

    Optionally fields are given in fields_dict dictionary. A field that is
    missing or None (e.g. from a prepare function with return_full_dict=True)
    gets its default value.

    :param dict: dictionary to be updated
    :param fields_dict: dictionary with default values
    """

    for key, value in fields_dict.items():
        if dict.get(key) is None:
            dict[key] = value
    return dict

def _parse_header_line(line, min_values, widths, types, names):
    """Parses the given line (a record in terms of UFF file) and returns all
    the fields. 

    Fields are split according to their widths as given in widths.
    min_values specifies how many values (fields) are mandatory to read
    from the line. Also, number of values found must not exceed the
    number of fields requested by fieldsIn.
    On the output, a dictionary of field names and corresponding
    filed values is returned.
    
    :param line: a string representing the whole line.
    :param min_values: specifies how many values (fields) are mandatory to read
        from the line
    :param widths: fields widths to be read
    :param types: field types 1=string, 2=int, 3=float, -1=ignore the field
    :param names: a list of key (field) names
    """
    n_fields = len(widths)
    if len(names) < n_fields or min_values > n_fields:
        raise Exception('Error parsing header section; too many or to less' + \
                            'fields found')
    fields_out = {}
    si = 0
    for n, (w, t, key) in enumerate(zip(widths, types, names)):
        if t != -1:
            token = line[si:si + w].strip()
            if t == 1:
                fields_out[key] = token
            elif n < min_values:
                fields_out[key] = int(token) if t == 2 else float(token)
            else:
                try:
                    fields_out[key] = int(token) if t == 2 else float(token)
                except ValueError:
                    fields_out[key] = 0 if t == 2 else 0.0
        si += w
    return fields_out

def _write_record(fh, values, formats, multiline=False, fstring=True):
    """Write a record to the open file using the specified formats.

    :param fh: opened file
    :param values: str or list, values to be written to the fields of the record
    :param formats: str or list, formats for each record
    :param multiline: if True, newline character is inserted after every value
    :param fstring: if True, f-string formatting is used (currently, only fstring=True
        is supported)    
    """

    if type(values) not in [list, tuple]:
        values = [values]
    if type(formats) not in [list, tuple]:
        formats = [formats]
    
    
    to_write = ''

    for v, f in zip(values, formats):
        if fstring:
            if type(v) == str:
                align = '<'
            else:
                align = '>'
            to_write = to_write + f'{v:{align}{f}}'

            if multiline:
                to_write = to_write + '\n'
    
    if not multiline:
        to_write = to_write + '\n'

    fh.write(to_write)

def _fit_string(value, width, field, set_type):
    """Returns the value as a string of at most width characters.

    A longer string does not fit the fixed-width field of the record; it is
    truncated with a warning naming the data-set and the field.

    :param value: value to be written to a text field
    :param width: width of the field (characters)
    :param field: name of the field (key of the dataset dictionary)
    :param set_type: data-set number
    """
    value = str(value)
    if len(value) > width:
        warnings.warn('Data-set %s: %s is longer than %i characters and is truncated to %r.'
                      % (set_type, field, width, value[:width]), stacklevel=5)
        value = value[:width]
    return value

def check_dict_for_none(dataset):
    return {k: v for k, v in dataset.items() if v is not None}


def _check_int(value, name):
    """Raises TypeError if value is given and not an integer or integer array."""
    if value is None or type(value) is int or isinstance(value, np.integer):
        return
    if isinstance(value, (list, tuple)) and value and all(type(v) is int for v in value):
        return
    if np.asarray(value).dtype != int:
        raise TypeError('%s must be integer' % name)


def _check_float(value, name):
    """Raises TypeError if value is given and not a float or float array."""
    if value is None or type(value) is float or isinstance(value, np.floating):
        return
    if np.asarray(value).dtype != float:
        raise TypeError('%s must be float' % name)


# NumPy < 2.3 stops at non-numeric text in np.fromstring(..., sep=' ') with
# only a DeprecationWarning instead of raising ValueError. np.fromstring also
# reads hexadecimal numbers (0x10 is 16), so text with an x is not accepted,
# and it joins a lone sign to the next value ('- 5' is -5), so the readers
# check the number of values; a lone sign at the end is read as 0 for integers.
try:
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        np.fromstring('x', sep=' ')
except ValueError:
    _FROMSTRING_STRICT = True
else:
    _FROMSTRING_STRICT = False


def _fromstring(text, dtype=float):
    """Parses whitespace-separated numbers, raising ValueError on invalid text."""
    if not text or text.isspace():
        return np.empty(0, dtype=dtype)
    end = text[-100:].rstrip() or text.rstrip()
    if 'x' in text or 'X' in text or end[-1] in '+-':
        raise ValueError('invalid numeric text')
    if _FROMSTRING_STRICT:
        return np.fromstring(text, dtype=dtype, sep=' ')
    with warnings.catch_warnings():
        warnings.filterwarnings('error', category=DeprecationWarning)
        try:
            return np.fromstring(text, dtype=dtype, sep=' ')
        except DeprecationWarning as err:
            raise ValueError(str(err)) from None


def _format_rows(fmt, *columns):
    """Formats rows from parallel columns using a single % formatting call."""
    lists = [np.asarray(col).tolist() for col in columns]
    n = min(len(col) for col in lists) if lists else 0
    if not n:
        return ''
    return (fmt * n) % tuple(itertools.chain.from_iterable(zip(*lists)))


def convert_dataset_2412_to_82(datasets):
    """Converts the dataset 2412 to dataset 82"""

    datasets_82 = []
    for i in range(0, len(datasets)):
        if (datasets[i]["type"] == 2412) and ("quad" in datasets[i].keys()):
            # the four edges of each quad, each a move (two nodes) followed by 0 (pen up);
            # the nodes of each data-set 2412 make their own trace line
            quads = np.asarray([q[:4] for q in datasets[i]["quad"]["nodes_nums"]], dtype=int).reshape(-1, 4)
            edges = np.zeros((len(quads), 4, 3), dtype=int)
            edges[:, :, 0] = quads
            edges[:, :, 1] = np.roll(quads, -1, axis=1)
            nodes = edges.ravel()
            dataset_82 = pyuff.prepare_82(
                trace_num=i,
                n_nodes=len(nodes),
                nodes=nodes,
                color=0,
                id="NONE",  # the identification line must not be blank
                return_full_dict=True,
            )
            datasets_82.append(dataset_82)

    return datasets_82
