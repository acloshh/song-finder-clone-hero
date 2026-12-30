"""Binary .sng container reader/writer matching core/chb-core.js byte-for-byte."""
import os
import struct
import numpy as np

SNG_MAGIC = b"SNGPKG"


def xor_data(src: bytes, mask: bytes) -> bytes:
    """Apply Clone Hero .sng XOR mask across payload bytes."""
    if not src:
        return b""
    arr = np.frombuffer(src, dtype=np.uint8)
    idx = np.arange(len(arr), dtype=np.uint32)
    m = np.frombuffer(mask, dtype=np.uint8)
    key = (m[idx & 15] ^ (idx & 0xFF)).astype(np.uint8)
    return (arr ^ key).tobytes()


def read_sng(buf: bytes) -> dict:
    """Parse a .sng container into {'version': int, 'meta': list[[k, v]], 'files': list[{'name', 'data'}]}."""
    if len(buf) < 42 or buf[:6] != SNG_MAGIC:
        raise ValueError("No es un archivo .sng válido")
    p = 6
    (version,) = struct.unpack_from("<I", buf, p)
    p += 4
    mask = buf[p : p + 16]
    p += 16
    p += 8  # metaLen
    (mcount,) = struct.unpack_from("<Q", buf, p)
    p += 8
    meta = []
    for _ in range(mcount):
        (kl,) = struct.unpack_from("<i", buf, p)
        p += 4
        k = buf[p : p + kl].decode("utf-8", errors="replace")
        p += kl
        (vl,) = struct.unpack_from("<i", buf, p)
        p += 4
        v = buf[p : p + vl].decode("utf-8", errors="replace")
        p += vl
        meta.append([k, v])

    p += 8  # idxLen
    (fcount,) = struct.unpack_from("<Q", buf, p)
    p += 8
    files = []
    for _ in range(fcount):
        nl = buf[p]
        p += 1
        name = buf[p : p + nl].decode("utf-8", errors="replace")
        p += nl
        length, offset = struct.unpack_from("<QQ", buf, p)
        p += 16
        files.append({"name": name, "data": xor_data(buf[offset : offset + length], mask)})

    return {"version": version, "meta": meta, "files": files}


def write_sng(sng: dict) -> bytes:
    """Serialize {'version', 'meta', 'files'} into a Clone Hero .sng byte buffer."""
    mask = os.urandom(16)
    version = int(sng.get("version", 1))
    meta_parts = [
        (str(k).encode("utf-8"), str(v).encode("utf-8"))
        for k, v in sng.get("meta", [])
    ]
    meta_len = 8 + sum(8 + len(k) + len(v) for k, v in meta_parts)

    file_items = [
        (f["name"].encode("utf-8"), bytes(f["data"]))
        for f in sng.get("files", [])
    ]
    idx_len = 8 + sum(1 + len(n) + 16 for n, _ in file_items)
    data_len = sum(len(d) for _, d in file_items)

    chunks = [
        SNG_MAGIC,
        struct.pack("<I", version),
        mask,
        struct.pack("<QQ", meta_len, len(meta_parts)),
    ]
    for k, v in meta_parts:
        chunks.append(struct.pack("<i", len(k)) + k + struct.pack("<i", len(v)) + v)

    header_len = 6 + 4 + 16 + 8 + meta_len
    chunks.append(struct.pack("<QQ", idx_len, len(file_items)))

    off = header_len + 8 + idx_len + 8
    for name_b, data_b in file_items:
        if len(name_b) > 255:
            raise ValueError(f"Nombre de archivo demasiado largo en .sng: {len(name_b)}")
        chunks.append(struct.pack("<B", len(name_b)) + name_b + struct.pack("<QQ", len(data_b), off))
        off += len(data_b)

    chunks.append(struct.pack("<Q", data_len))
    for _, data_b in file_items:
        chunks.append(xor_data(data_b, mask))

    return b"".join(chunks)
