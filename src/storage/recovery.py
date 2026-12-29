"""Read-only compatibility with older archives containing a backup."""
from io import BytesIO
from zipfile import ZipFile, ZIP_STORED
from .decoder import bounded_bytes, read_member
from .format import MAX_FILE, MAX_INPUT

PREVIEW = "preview.vcomp"
BACKUP = "original.vcr"


def split(raw):
    raw = bounded_bytes(raw)
    with ZipFile(BytesIO(raw)) as z:
        if PREVIEW not in z.namelist():
            return raw, None
        if z.namelist() != [PREVIEW, BACKUP]:
            raise ValueError("Unexpected recovery contents.")
        for info in z.infolist():
            if (info.compress_type != ZIP_STORED or info.flag_bits or
                    info.filename != info.orig_filename or info.compress_size != info.file_size):
                raise ValueError("Invalid recovery entry.")
        if not 76 < z.getinfo(BACKUP).file_size <= MAX_INPUT + 1100:
            raise ValueError("Invalid recovery record size.")
        return read_member(z, PREVIEW), read_member(z, BACKUP)
