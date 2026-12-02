# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: MIT OR (Apache-2.0 WITH LLVM-exception)

"""Print a JSON array of quick GEMM benchmark cases.

Usage:
    python3 tools/suites/quick_bench/gemm.py | bench_public_api STDIN
"""

import itertools
import json
import sys


# m, n, k, calls per sample, leading-dimension padding, alpha.
SHAPES = (
    (8, 8, 8, 100, 0, 1),
    (32, 32, 32, 100, 0, 1),
    (128, 128, 128, 10, 0, 1),
    (512, 512, 512, 3, 0, 1),
    (2048, 2048, 2048, 1, 0, 1),
    (127, 129, 65, 10, 7, 0.5),  # Tails, padding, and nonunit alpha.
    (2048, 64, 256, 3, 0, 1),   # Tall.
    (64, 2048, 256, 3, 0, 1),   # Wide.
    (512, 512, 8, 10, 0, 1),    # Shallow k.
    (64, 64, 2048, 3, 0, 1),    # Deep k.
)


def cases():
    for shape, routine, transa, transb, beta in itertools.product(
        SHAPES, ("sgemm", "dgemm"), "NT", "NT", (0, 1, -0.5)
    ):
        m, n, k, niters, padding, alpha = shape
        yield {
            "routine": routine,
            "transa": transa, "transb": transb,
            "m": m, "n": n, "k": k,
            "lda": (m if transa == "N" else k) + padding,
            "ldb": (k if transb == "N" else n) + padding,
            "ldc": m + padding,
            "alpha": alpha, "beta": beta,
            "pre_runs": 1, "nruns": 5, "niters": niters,
        }


if __name__ == "__main__":
    json.dump(list(cases()), sys.stdout, indent=2)
    sys.stdout.write("\n")
