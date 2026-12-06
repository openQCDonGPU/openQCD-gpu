# GPU formatting

Use the repository's `.clang-format` with an installed clang-format executable
that supports its style options. Set `CLANG_FORMAT` if the executable is not
named `clang-format`.

## Check source

Run from the repository root:

```sh
# List the files selected for checking.
perl gpu/devel/utils/git-hooks-pre-commit --all --list

# Check every maintained tracked GPU file.
perl gpu/devel/utils/git-hooks-pre-commit --all

# Check staged paths.
perl gpu/devel/utils/git-hooks-pre-commit --index

# Check paths changed in the most recent commit.
perl gpu/devel/utils/git-hooks-pre-commit --diff
```

For a particular executable:

```sh
CLANG_FORMAT=/path/to/clang-format perl gpu/devel/utils/git-hooks-pre-commit --all
```

The checker requires Git, Perl 5.14 or newer and clang-format. It checks files
without changing them. No GPU or gauge configuration is needed.

## File selection

Maintained files are tracked files under `gpu/` with extensions `.c`, `.cc`,
`.cpp`, `.cxx`, `.cu`, `.cuh`, `.h`, `.hh`, `.hpp`, `.hxx` or `.hu`, including
optional `.tmpl` suffixes. The upstream CPU tree and files outside `gpu/` are
excluded. `--all` includes newly staged files but does not select untracked files.

The default mode is `--index`. Staged paths with additional unstaged changes are
rejected so the checked contents match the staged version. `--diff` requires the
current commit and its parent. Explicit file paths are supported instead of a
selection mode; resolve them from the current directory.

## Review findings

Formatting differences, incomplete coverage, missing selected files and tool
errors fail the check. An empty `--all` selection also fails. With `--index` or
`--diff`, no selected maintained changes is a successful no-op.

Review any corrections before committing them. The style enables `InsertBraces`,
so a formatter can make changes beyond whitespace. Run the appropriate build and
functional checks after source changes. Formatting alone does not validate code.
