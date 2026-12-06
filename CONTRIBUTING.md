# Contributing to openQCD on GPU

Report bugs and propose changes through the
[issues](https://github.com/openQCDonGPU/openQCD-gpu/issues) and
[pull requests](https://github.com/openQCDonGPU/openQCD-gpu/pulls) pages.
For a substantial change, open an issue first to discuss the scope and approach.

## Report a problem

Include the release tag or commit, relevant build and runtime settings, expected
and observed behavior, and a small reproducible example where possible. Attach
logs and input parameters that can be shared publicly. Omit credentials and
private datasets; contact the maintainers directly for sensitive reports.

## Propose a change

1. Fork the repository and create a branch for the change.
2. Keep the patch focused, update relevant documentation and add regression
   coverage when fixing a recurring bug.
3. Run the relevant checks and include their results in the pull request.
4. Describe the problem, resulting behavior and any compatibility implications.

Preserve copyright and licence notices. Identify the origin and licence of any
third-party material included in a contribution.

## Validation

For numerical changes, describe the operation, precision, geometry, boundary
conditions and MPI decomposition. Include a CPU-reference comparison where
available, the quantity or norm checked and a justified acceptance criterion.
Account for floating-point reordering when comparing results. Performance claims
need measurements with the build options and run setup recorded.

Follow the [build and check instructions](README.md#build) and
[formatting guide](.github/FORMAT_CHECKS.md). Clean before rebuilding with changed
compile-time options.

## Review and releases

Maintainers review contributions publicly, integrate accepted changes into
private development and validate them there. Accepted changes appear in a later
source snapshot, with contributor attribution and a reference to the original
pull request. The pull request is closed with a link to the release containing
it; acceptance does not imply immediate publication.

Published snapshots are fixed. Corrections are delivered in a new version, with
fixes targeting the current stable release. See [CHANGELOG.md](CHANGELOG.md) for
release changes and [CREDITS.md](CREDITS.md) for contributor recognition.
