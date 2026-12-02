"""Write separate F480M m7 residual and model images with external PSF references."""

import argparse
import json

from jwst_gc_pipeline.photometry.f480m_reference_library import apply_library

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "science", help="Native science mosaic with ERR and exposure metadata"
    )
    p.add_argument(
        "residual", help="Final residual, with ordinary or local terminal subtraction"
    )
    p.add_argument("model", help="The corresponding final rendered star model")
    p.add_argument(
        "output_dir", help="New directory for both outputs and their sparse correction"
    )
    p.add_argument(
        "--reference",
        nargs=2,
        action="append",
        required=True,
        metavar=("SCIENCE", "RESIDUAL"),
        help="Independent F480M observation with the same plate scale and roll; repeat for more pointings",
    )
    p.add_argument(
        "--omit-unchanged",
        action="store_true",
        help="Write only the audit when the native images have no incremental pixel change",
    )
    a = p.parse_args()
    print(
        json.dumps(
            apply_library(
                a.science,
                a.residual,
                a.model,
                a.reference,
                a.output_dir,
                omit_unchanged=a.omit_unchanged,
            ),
            indent=2,
        )
    )
