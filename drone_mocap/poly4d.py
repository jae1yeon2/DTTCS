"""Firmware 2024.10 Poly4D memory ABI: x/y/z/yaw (8 floats each), duration.

Pure codec shared by both route compilers and the memory upload guard. A
byte-for-byte readback alone cannot detect a host encoding the wrong layout.
"""
import math
import struct

PIECE_BYTES = 132


def decode_poly4d(payload, n_pieces):
    raw = bytes(payload)
    if not 1 <= n_pieces <= 30 or len(raw) != PIECE_BYTES * n_pieces:
        raise ValueError('invalid Poly4D trajectory payload size')
    pieces = []
    for values in struct.iter_unpack('<33f', raw):
        if not all(math.isfinite(v) for v in values) or values[32] <= 0:
            raise ValueError('invalid Poly4D coefficients/duration; firmware duration is float 32')
        pieces.append({'coefficients': [list(values[i:i+8]) for i in (0,8,16,24)],
                       'duration_s': values[32]})
    return pieces


def encode_poly4d(pieces):
    raw = bytearray()
    for piece in pieces:
        axes = piece['coefficients']
        if len(axes) != 4 or any(len(axis) != 8 for axis in axes):
            raise ValueError('Poly4D requires four axes of eight coefficients')
        raw.extend(struct.pack('<33f', *(v for axis in axes for v in axis), piece['duration_s']))
    decode_poly4d(raw, len(pieces))
    return bytes(raw)
