<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/intlass

## What matters

- Review RESMP-DEV/intlass as the source of truth for the Ampere-focused INT4/INT8 CUDA extension converted from Blackwell-focused QuTLASS.
- Treat existing FP4, FP8, MXFP4, MXFP8, and NVFP4 paths as migration sources, not the target contract.
- Preserve explicit INT4/INT8 packing, scale, zero-point, and accumulation behavior for Ampere `sm_80` and `sm_86`, with explicit dtype/device checks and C++17-compatible CUDA code.

## Blocking

- A change that leaves Blackwell-only scale dtypes or `sm_100`/`sm_120` assumptions on an Ampere INT4/INT8 path.
- A conversion that changes the Python wrapper without updating binding checks, kernel launcher, tests, and benchmark labels in the same pass.

## Accepted

- Existing MXFP/NVFP tests and benchmarks are baselines while INT4/INT8 equivalents replace them.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `python -m pytest tests -q` passes on the change, with its exit code in the PR body.
- The PR body lists affected API names, CUDA architecture tested, GPU model, build command, correctness tests, and benchmark command.
