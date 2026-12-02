"""Run the existing extraction and retain its final F212N native detector renders."""

import os
from pathlib import Path
from unittest.mock import patch

from retained_f212n import capture


def main():
    from jwst_gc_pipeline.photometry import cataloging
    from jwst_gc_pipeline.photometry import crowdsource_catalogs_long as pipeline

    dest = Path(os.environ["GC_F212N_CAPTURE"])
    base = Path(os.environ["GC_BASEPATH_OVERRIDE"])
    with_model = os.environ.get("GC_F212N_CAPTURE_MODEL", "0") == "1"
    previous = cataloging._gc_perframe_after_barrier

    def before_retire(options, this_i2d, prev_i2d, marker_dir, filt, phase):
        if (
            phase == "m7"
            and filt.upper() == "F212N"
            and "clear-f212n-merged_" in Path(this_i2d).name
        ):
            captured = capture(
                this_i2d, options, base, dest, pipeline, include_model=with_model
            )
            print(f"Retained final F212N detector renders at {captured}", flush=True)
        return previous(options, this_i2d, prev_i2d, marker_dir, filt, phase)

    with patch.object(cataloging, "_gc_perframe_after_barrier", before_retire):
        pipeline.main()


if __name__ == "__main__":
    main()
