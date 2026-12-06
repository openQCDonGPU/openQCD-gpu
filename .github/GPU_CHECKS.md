<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# GPU checks

GPU builds and check programs are validated during development. Public source
snapshots use the validation results associated with their source candidate.
Publishing a snapshot does not launch another GPU test matrix.

Consult the release notes for the tested profile and known limitations. A passing
result applies to the configurations exercised; it does not establish coverage
of every possible build option, input or resource layout.

## Run the checks locally

See [build and test instructions](../README.md#run-tests) to compile and run the
existing check programs. Supply compatible configuration data and select the
MPI launcher, process grid and build options for your installation. Private
reference configurations are not included in the source distribution.

## Contributions and source checks

Public pull requests use the hosted source checks. Maintainers review accepted
changes, integrate and validate them in development, then include them in a later
snapshot. GPU execution stays in development; the public repository requires no
GPU runner registration or access to private toolchains and data.

For a problem report, include the public version or commit, relevant build options,
input parameters and a small reproducible example. See
[contribution guidance](../CONTRIBUTING.md). Keep private data and credentials out
of public issues and attachments.
