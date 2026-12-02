"""Share identical calibrated-image blocks on local APFS scratch storage."""

import ctypes
import os
from pathlib import Path
import sys


def share_cal_blocks(staged, original):
    """Rebuild a private, complete output as a byte-identical clone of its input.

    APFS copy-on-write keeps the input's unchanged ERR, DQ, AREA and variance
    blocks cheap for each derived detector image. The file presented to a FITS
    reader is identical to the file the JWST datamodel wrote. Unsupported
    filesystems retain the ordinary datamodel output.
    """
    if sys.platform != "darwin":
        return 0
    staged = Path(staged)
    original = Path(original).resolve()
    clone = staged.with_name(staged.name + ".clone")
    clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    clonefile.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    if clonefile(os.fsencode(original), os.fsencode(clone), 0):
        return 0
    block_size = 65536
    shared = 0
    try:
        clone.chmod(staged.stat().st_mode & 0o777)
        with staged.open("rb") as output, clone.open("r+b") as dest:
            while block := output.read(block_size):
                start = dest.tell()
                if dest.read(len(block)) == block:
                    shared += len(block)
                else:
                    dest.seek(start)
                    dest.write(block)
            dest.truncate(output.tell())
        os.replace(clone, staged)
    finally:
        clone.unlink(missing_ok=True)
    return shared
