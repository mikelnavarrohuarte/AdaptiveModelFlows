from __future__ import print_function

import os
import re
import struct
import numpy as np


def read_foam_file(filepath):
    """Read an OpenFOAM file returning (text_lines, raw_bytes)."""
    with open(filepath, 'rb') as f:
        raw = f.read()
    lines = raw.decode('latin-1').splitlines(keepends=True)
    return lines, raw


def detect_binary_format(line_list, max_lines=20):
    for line in line_list[:max_lines]:
        if 'format' in line:
            return 'binary' in line
    return False


def check_scalar_field(line_list):
    for line in line_list:
        if line.startswith('internalField'):
            return 'scalar' in line
    return False


def parse_internal_field_block(line_list, binary_flag, raw_bytes=None):
    for idx, line in enumerate(line_list):
        if line.startswith('internalField'):
            if 'nonuniform' in line:
                return parse_nonuniform_values(line_list, idx, len(line_list), binary_flag, raw_bytes)
            elif 'uniform' in line:
                return parse_uniform_values(line_list[idx])
            break
    return None


def parse_uniform_values(line_text):
    if '(' in line_text:
        return np.array([float(x) for x in line_text.split('(')[1].split(')')[0].split()])
    return float(line_text.split('uniform')[1].split(';')[0])


def parse_nonuniform_values(line_list, start_index, end_index, binary_flag, raw_bytes=None):
    num_entries = int(line_list[start_index + 1].strip())

    if binary_flag:
        if raw_bytes is None:
            raise ValueError("raw_bytes required for binary parsing")
        header_line = line_list[start_index]
        if 'symmTensor' in header_line:   n_comp = 6
        elif 'tensor' in header_line:     n_comp = 9
        elif 'vector' in header_line:     n_comp = 3
        else:                             n_comp = 1
        count_b  = str(num_entries).encode('ascii')
        pos      = raw_bytes.find(count_b)
        pos      = raw_bytes.find(b'(', pos) + 1
        n_floats = num_entries * n_comp
        data     = np.frombuffer(raw_bytes[pos: pos + n_floats * 8], dtype=np.float64)
        return data.reshape(num_entries, n_comp) if n_comp > 1 else data

    else:
        if 'scalar' in line_list[start_index]:
            return np.array([float(x) for x in line_list[start_index + 3: start_index + 3 + num_entries]])
        else:
            return np.array(
                [ln[1:-2].split() for ln in line_list[start_index + 3: start_index + 3 + num_entries]],
                dtype=float
            )


# ---------------------------------------------------------------------------
#  Internal helper: write boundaryField as ASCII from raw binary bytes
# ---------------------------------------------------------------------------

def _write_boundary_ascii_from_binary(f, raw_bytes):
    """Parse binary boundaryField from raw_bytes and write it as ASCII text."""
    bf_idx = raw_bytes.find(b'boundaryField')
    if bf_idx == -1:
        f.write('boundaryField\n{\n}\n\n\n// ************************************************************************* //\n')
        return

    bf_chunk    = raw_bytes[bf_idx:]
    patch_names = re.findall(rb'    (\w+)\n    \{', bf_chunk)

    f.write('boundaryField\n{\n')
    pos = 0   # current scan position inside bf_chunk

    for pname_b in patch_names:
        pname   = pname_b.decode()
        pat     = b'    ' + pname_b + b'\n    {'
        hdr_pos = bf_chunk.find(pat, pos)
        if hdr_pos == -1:
            continue

        # Find opening brace of this patch
        open_brace = bf_chunk.find(b'{', hdr_pos)
        # Scan for 'nonuniform' between opening brace and the ASCII closing '}' marker.
        # We search only a limited window (before any binary blob) by looking ahead
        # for 'nonuniform' in the next 2 KB of header text.
        window_end = open_brace + 2048
        nu_pos = bf_chunk.find(b'nonuniform', open_brace, window_end)

        if nu_pos == -1:
            # Pure ASCII patch block — find its closing '    }' in ASCII text
            close = bf_chunk.find(b'\n    }', open_brace)
            if close == -1:
                pos = open_brace + 1
                continue
            block_text = bf_chunk[hdr_pos: close + 6].decode('latin-1')
            f.write(block_text + '\n')
            pos = close + 6
            continue

        # nonuniform binary data
        nl1       = bf_chunk.find(b'\n', nu_pos)
        type_line = bf_chunk[nu_pos:nl1].decode('latin-1')
        if 'symmTensor' in type_line:  n_comp = 6
        elif 'tensor'   in type_line:  n_comp = 9
        elif 'vector'   in type_line:  n_comp = 3
        else:                          n_comp = 1

        nl2     = bf_chunk.find(b'\n', nl1 + 1)
        count   = int(bf_chunk[nl1 + 1: nl2])
        if bf_chunk[nl2 + 1: nl2 + 2] != b'(':
            pos = nl2 + 1
            continue
        d_start = nl2 + 2
        vals    = np.frombuffer(bf_chunk[d_start: d_start + count * n_comp * 8], dtype=np.float64)
        if n_comp > 1:
            vals = vals.reshape(count, n_comp)

        ft = {1: 'List<scalar>', 3: 'List<vector>', 6: 'List<symmTensor>', 9: 'List<tensor>'}[n_comp]

        f.write(f'    {pname}\n    {{\n')
        f.write(f'        type            calculated;\n')
        f.write(f'        value           nonuniform {ft} \n{count}\n(\n')
        if n_comp > 1:
            for v in vals:
                f.write(f"({' '.join(f'{x:.6e}' for x in v)})\n")
        else:
            for v in vals:
                f.write(f'{v:.6e}\n')
        f.write(')\n;\n    }\n')
        pos = d_start + count * n_comp * 8

    f.write('}\n\n\n// ************************************************************************* //\n')


# ---------------------------------------------------------------------------
#  Main write function
# ---------------------------------------------------------------------------

def write_internal_field_data(file_name, field_values, original_lines, binary_flag, raw_bytes=None):
    """
    Write prediction data to OpenFOAM ASCII format.
    Always outputs format ascii; so ParaView can read the file correctly.
    If binary_flag is True and raw_bytes is provided, the boundary is parsed
    from the binary reference and written as ASCII. Otherwise, the boundary
    lines are copied from original_lines (works when the reference is ASCII).
    """
    # Find internalField line
    internal_field_line_idx = next(
        (i for i, l in enumerate(original_lines) if l.startswith('internalField')), None
    )
    if internal_field_line_idx is None:
        raise ValueError("internalField not found in original_lines")

    hdr = original_lines[internal_field_line_idx]
    if   'symmTensor' in hdr: num_components = 6
    elif 'tensor'     in hdr: num_components = 9
    elif 'vector'     in hdr: num_components = 3
    else:                     num_components = 1

    field_values = field_values.reshape(-1, num_components)
    n_entries    = field_values.shape[0]

    with open(file_name, "w") as f:
        # 1. Write header lines (force ascii format)
        for line in original_lines[:internal_field_line_idx + 1]:
            f.write(line.replace('format      binary;', 'format      ascii;'))

        # 2. Write internalField data block
        f.write(f'{n_entries}\n(\n')
        if num_components > 1:
            for value in field_values:
                f.write(f"({' '.join(f'{v:.6e}' for v in value)})\n")
        else:
            for value in field_values:
                f.write(f'{value[0]:.6e}\n')
        f.write(')\n;\n\n')

        # 3. Write boundaryField
        if binary_flag and raw_bytes is not None:
            import io as _io
            # Write binary boundary to a buffer first
            buf = _io.StringIO()
            _write_boundary_ascii_from_binary(buf, raw_bytes)
            bf_text = buf.getvalue()

            # If the binary reference is missing patches (e.g. it was already a
            # predicted file), fill them in from the original 0/<field> file.
            _field_obj = os.path.basename(file_name)
            _case_dir  = os.path.dirname(os.path.dirname(os.path.abspath(file_name)))
            _zero_path = os.path.join(_case_dir, '0', _field_obj)
            if os.path.isfile(_zero_path):
                _written  = set(re.findall(r'^\s{4}(\w+)\n\s*\{', bf_text, re.MULTILINE))
                with open(_zero_path) as _zf:
                    _zero = _zf.read()
                _bf0_idx  = _zero.find('boundaryField')
                _zero_bf  = _zero[_bf0_idx:] if _bf0_idx != -1 else ''
                _expected = set(re.findall(r'^\s{4}(\w+)\n\s*\{', _zero_bf, re.MULTILINE))
                _missing  = _expected - _written
                if _missing:
                    _extra = ''
                    for _p in _missing:
                        _m = re.search(
                            r'    ' + re.escape(_p) + r'\n    \{.*?\n    \}',
                            _zero_bf, re.DOTALL
                        )
                        if _m:
                            _extra += '\n' + _m.group() + '\n'
                    # Insert before the closing '}\n' of boundaryField
                    _ci = bf_text.rfind('\n}\n')
                    if _ci != -1:
                        bf_text = bf_text[:_ci] + _extra + bf_text[_ci:]

            f.write(bf_text)
        else:
            # ASCII reference: copy boundary lines directly
            in_boundary = False
            for line in original_lines:
                if line.startswith('boundaryField'):
                    in_boundary = True
                if in_boundary:
                    f.write(line)
