"""Messages between the client on the host and the simulator in the container: msgpack, with arrays as raw bytes."""

from typing import Any

import msgpack
import numpy as np


def _encode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {"__array__": value.dtype.str, "shape": value.shape, "data": np.ascontiguousarray(value).tobytes()}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot send a {type(value).__name__} over the wire.")


def _decode(value: dict[str, Any]) -> Any:
    if "__array__" not in value:
        return value
    return np.frombuffer(value["data"], dtype=value["__array__"]).reshape(value["shape"]).copy()


def pack(message: Any) -> bytes:
    """Tuples arrive as lists."""
    packed = msgpack.packb(message, default=_encode)
    assert packed is not None
    return packed


def unpack(data: bytes) -> Any:
    """Undoes pack(). Arrays are writable copies."""
    return msgpack.unpackb(data, object_hook=_decode, strict_map_key=False)
