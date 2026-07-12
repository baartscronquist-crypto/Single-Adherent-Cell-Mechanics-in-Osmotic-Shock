from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np


_VALID_DTYPES = {1, 2, 3, 4, 5, 6, 7, 9, 12, 13, 14, 15, 16, 17, 18}
_NUMPY_DTYPES = {
    1: "i1",
    2: "u1",
    3: "<i2",
    4: "<u2",
    5: "<i4",
    6: "<u4",
    7: "<f4",
    9: "<f8",
    12: "<i8",
    13: "<u8",
}
_MAT_CLASSES = {
    1: "cell",
    2: "struct",
    4: "char",
    6: "double",
    7: "single",
    8: "int8",
    9: "uint8",
    10: "int16",
    11: "uint16",
    12: "int32",
    13: "uint32",
    14: "int64",
    15: "uint64",
}


def _read_tag(buf: bytes, pos: int) -> tuple[int, int, bytes, int] | None:
    if pos + 8 > len(buf):
        return None
    raw_type, raw_size = struct.unpack_from("<II", buf, pos)
    small_type = raw_type & 0xFFFF
    small_size = raw_type >> 16
    if small_size and small_type in _VALID_DTYPES and small_size <= 4:
        return small_type, small_size, buf[pos + 4 : pos + 4 + small_size], pos + 8
    data_start = pos + 8
    data_end = data_start + raw_size
    return raw_type, raw_size, buf[data_start:data_end], data_end + ((-raw_size) % 8)


def _parse_numeric(dtype: int, data: bytes, dims: list[int]) -> Any:
    arr = np.frombuffer(data, dtype=np.dtype(_NUMPY_DTYPES[dtype])).copy()
    if dims and arr.size == math.prod(dims):
        arr = arr.reshape(tuple(dims), order="F")
    return arr.item() if arr.size == 1 else arr


def _parse_matrix(data: bytes) -> tuple[str, Any]:
    pos = 0
    tag = _read_tag(data, pos)
    if tag is None or tag[0] != 6:
        raise ValueError("MAT matrix is missing array flags")
    _, _, array_flags, pos = tag
    mat_class = int(np.frombuffer(array_flags, dtype="<u4")[0] & 0xFF)

    tag = _read_tag(data, pos)
    if tag is None:
        raise ValueError("MAT matrix is missing dimensions")
    _, _, dim_data, pos = tag
    dims = [int(value) for value in np.frombuffer(dim_data, dtype="<i4")]

    tag = _read_tag(data, pos)
    if tag is None:
        raise ValueError("MAT matrix is missing name")
    _, _, name_data, pos = tag
    name = name_data.decode("utf-8", "ignore").rstrip("\x00")

    class_name = _MAT_CLASSES.get(mat_class, str(mat_class))
    if class_name == "struct":
        tag = _read_tag(data, pos)
        if tag is None:
            return name, {}
        _, _, field_len_data, pos = tag
        field_len = int(np.frombuffer(field_len_data[:4], dtype="<i4")[0])

        tag = _read_tag(data, pos)
        if tag is None:
            return name, {}
        _, _, field_names_data, pos = tag
        fields: list[str] = []
        for start in range(0, len(field_names_data), field_len):
            field = field_names_data[start : start + field_len].split(b"\x00", 1)[0].decode(
                "utf-8", "ignore"
            )
            if field:
                fields.append(field)

        element_count = max(1, math.prod(dims) if dims else 1)
        values: list[dict[str, Any]] = []
        for _ in range(element_count):
            item: dict[str, Any] = {}
            for field in fields:
                tag = _read_tag(data, pos)
                if tag is None:
                    raise ValueError(f"MAT struct field {field!r} is truncated")
                dtype, _, sub_data, pos = tag
                if dtype == 14:
                    _, value = _parse_matrix(sub_data)
                    item[field] = value
                else:
                    item[field] = sub_data
            values.append(item)
        return name, values[0] if element_count == 1 else values

    if class_name == "char":
        tag = _read_tag(data, pos)
        if tag is None:
            return name, ""
        dtype, _, char_data, _ = tag
        encoding = "utf-16le" if dtype in {4, 17} else "utf-8"
        return name, char_data.decode(encoding, "ignore").rstrip("\x00")

    tag = _read_tag(data, pos)
    if tag is None:
        return name, None
    dtype, _, numeric_data, _ = tag
    if dtype not in _NUMPY_DTYPES:
        return name, numeric_data
    return name, _parse_numeric(dtype, numeric_data, dims)


def loadmat(path: str | Path) -> dict[str, Any]:
    """Read the MATLAB v5 subset used by this manuscript's cached dynamics files."""

    raw = Path(path).read_bytes()
    pos = 128
    out: dict[str, Any] = {}
    while pos + 8 <= len(raw):
        dtype, size = struct.unpack_from("<II", raw, pos)
        data = raw[pos + 8 : pos + 8 + size]
        if dtype == 15:
            decompressed = zlib.decompress(data)
            inner_pos = 0
            while inner_pos + 8 <= len(decompressed):
                tag = _read_tag(decompressed, inner_pos)
                if tag is None:
                    break
                inner_dtype, _, inner_data, next_inner = tag
                if inner_dtype == 14:
                    name, value = _parse_matrix(inner_data)
                    out[name] = value
                inner_pos = next_inner
        elif dtype == 14:
            name, value = _parse_matrix(data)
            out[name] = value
        pos = pos + 8 + size
    return out
