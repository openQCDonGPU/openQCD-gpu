#!/usr/bin/env python3
"""Prepare current Makefile commands and run advisory CUDA static analysis.

No object/link/GPU/MPI execution or source rewrite is performed. Configuration
is read from the configured build environment. Requested CUDA frontend modes
are checked independently; this is not numerical or full call-graph coverage.
def source_inventory(root):
    Inventory tracked GPU CUDA/C units and h/cuh/hu headers. Reject unavailable/symlink sources, unsupported languages and ambiguous Make basenames.

def phases_for(source):
    Request host/device frontend modes for CUDA or one explicit C-language phase for a GPU C support unit.

def analysis_config(headers, root=None):
    Retain the advisory checks and match maintained headers by canonical, Make-relative or checkout-absolute spelling using literal POSIX regular expressions; vendor/CPU-reference headers must still parse.

def check_budget(options):
    Raise when the monotonic inspection budget expires; pending phases remain explicit in the saved report.

def translate_c(arguments):
    Translate the recorded MPI backend C command for Clang syntax checking, preserving semantic flags and removing recorded output/link options and NVIDIA-only diagnostic suppression.

def observed_headers(text, root):
    Read Clang -H include traces and return checkout-relative GPU headers seen before successful or failed parsing, without claiming branch or template coverage.

def bounded_summary(lines, limit=900000):
    Keep the overview and whole diagnostic sections below the GitHub summary size limit; point to the complete artifact when sections cannot fit.

def production_environment(root):
    Read one distinct literal activation path from production ci-gpu; reject ambiguous/dynamic setup without executing it.

def execute(command, cwd, log, timeout=180):
    Run one inspection command with a timeout; write its combined log and return exit code/text. Missing tools and timeouts remain explicit failures.

def mpi_version_option(wrapper_text):
    Select NVIDIA/PGI -V or the default --version from the recorded MPI wrapper compiler command, without invoking a shell.

def mpi_backend_command(wrapper_text):
    Read one simple MPI wrapper compiler command and construct a direct backend version query without wrapper include/link flags or shell evaluation; reject launchers and unresolved shell syntax.

def driver_include_arguments(text):
    Parse NVCC dry-run INCLUDES/SYSTEM_INCLUDES assignments into ordered include arguments without shell evaluation; reject missing, ambiguous or unresolved context.

def translate(arguments, cuda_root):
    Translate the inspected NVCC driver options to Clang, retaining semantic flags and recording every removed/translated option; reject context-disabling overrides.

def capture_commands(root, output, make, math_include, sources=None):
    Read current Make object recipes through guarded dry-run targets. For full scope extend only CPGMS/PGMS target lists; retain flags, reject mismatched or duplicate source commands, and record the invocation.

def phase_arguments(flags, source, replacement, phase, overlay):
    Replace only the source operand and add the requested CUDA frontend mode and virtual geometry-header overlay.

def phase_probe(flags, record, phase, overlay, options, directory):
    Use deliberate conditional diagnostics to verify the requested frontend mode independently in Clang and clang-tidy; retain both logs without applying source fixes.

def analyze(record, phase, overlay, options, output):
    Save one CUDA-mode or host-C database, parse with an include trace, then run advisory checks after verified parsing. Retain source hashes, actual header observations and raw logs; no objects or GPU work.

def diagnostic_path(value, root):
    Render a diagnostic location relative to the source checkout or as an external header path without deployment prefixes; root may be absent for older receipts.

def diagnostic_messages(text, root):
    Extract compiler/analyzer errors, warnings and notes with normalized locations; remove terminal escapes without executing log content.

def diagnostic_details(title, entries):
    Render escaped diagnostic text in a bounded HTML pre block, with explicit truncation and full-log artifact guidance.

def report(state, output):
    Read existing per-phase logs and write JSON plus a detailed GitHub summary with separate parser/analyzer counts and expandable diagnostics. Preserve all analysis outcomes and raw logs.

def main():
    Resolve activation on request, or inventory full/trial scope and inspect native Make commands with configured context. Persist each result, continue independent failures, bound elapsed work and return nonzero on incomplete requested translation-unit coverage.
"""

import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

SOURCES = (
    "../modules/utils_gpu/init_gpu.cu",
    "../modules/linalg_gpu/linalg_gpu.cu",
    "../modules/little_gpu/Awhat_dble_gpu.cu",
)
CHECKS = (
    "-*,clang-analyzer-core.*,clang-analyzer-unix.Malloc,"
    "clang-analyzer-unix.MallocSizeof,clang-analyzer-unix.MismatchedDeallocator,"
    "bugprone-sizeof-expression,bugprone-suspicious-memset-usage,"
    "bugprone-suspicious-semicolon,bugprone-integer-division,"
    "bugprone-misplaced-widening-cast,bugprone-infinite-loop"
)
CONFIG = json.dumps({"Checks": CHECKS, "WarningsAsErrors": "",
                     "InheritParentConfig": False, "HeaderFilterRegex": ""})


def source_inventory(root):
    names = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z", "--", "gpu"], text=True).split("\0")
    sources, headers, excluded = [], [], []
    for name in sorted(filter(None, names)):
        path = root / name
        if path.suffix not in (".cu", ".c", ".cpp", ".cc", ".cxx", ".h", ".cuh", ".hu"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9_./-]+", name) or path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError("Unsupported or unavailable tracked GPU source: " + name)
        if path.suffix in (".h", ".cuh", ".hu"):
            headers.append(name)
        elif path.suffix in (".cu", ".c"):
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", path.stem):
                raise ValueError("Unsupported Make target basename: " + name)
            sources.append(os.path.relpath(path, root / "gpu/devel"))
        else:
            raise ValueError("GPU source language needs a Make recipe review: " + name)
    if not sources:
        raise ValueError("No tracked GPU translation units found")
    if len({Path(name).stem for name in sources}) != len(sources):
        raise ValueError("GPU source basenames collide in the current Make object rules")
    return {"sources": sources, "headers": headers, "excluded": excluded,
            "selection": "All tracked GPU .cu/.c files; current Make object recipes with explicit target lists"}


def phases_for(source):
    return ("c",) if source.endswith(".c") else ("host", "device")


def analysis_config(headers, root=None):
    config = json.loads(CONFIG)
    if headers:
        spellings = set()
        for name in headers:
            relative = os.path.relpath(name, "gpu/devel")
            spellings.update((name, relative))
            if root is not None:
                spellings.update((str(Path(root) / name), str(Path(root) / "gpu/devel" / relative)))
        patterns = ["".join("\\" + char if char in ".^$*+?{}[]\\|()" else char for char in name)
                    for name in sorted(spellings)]
        config["HeaderFilterRegex"] = "^(" + "|".join(patterns) + ")$"
    return json.dumps(config)


def check_budget(options):
    if getattr(options, "deadline", None) is not None and time.monotonic() >= options.deadline:
        raise ValueError("Analysis time budget exhausted; pending phases remain not_run")


def translate_c(arguments):
    flags, receipt = ["-x", "c"], []
    iterator = iter(arguments[1:])
    for value in iterator:
        if value == "-c":
            receipt.append([value, "syntax/analysis action replaces compilation"])
        elif value in ("-o", "-L", "-l"):
            receipt.append([value, next(iterator), "output/link option removed"])
        elif value.startswith(("-L", "-l", "-Wl,")):
            receipt.append([value, "link-only option removed"])
        elif value.startswith("--diag_suppress="):
            receipt.append([value, "NVIDIA host-compiler diagnostic suppression has no Clang equivalent"])
        else:
            flags.append(value)
    if any(value in flags for value in ("-fix", "--fix", "-nocudainc", "-nocudalib", "--cuda-host-only", "--cuda-device-only")):
        raise ValueError("C command overrides analysis mode or required context")
    return flags, receipt


def observed_headers(text, root):
    headers = set()
    for line in text.splitlines():
        match = re.match(r"^\.+ (.+)$", line)
        if match is None:
            continue
        path = Path(match[1])
        path = path if path.is_absolute() else root / "gpu/devel" / path
        try:
            name = path.resolve().relative_to(root).as_posix()
        except ValueError:
            continue
        if name.startswith("gpu/") and path.suffix in (".h", ".cuh", ".hu"):
            headers.add(name)
    return sorted(headers)


def bounded_summary(lines, limit=900000):
    full = "\n".join(lines) + "\n"
    if len(full.encode("utf-8")) <= limit:
        return full
    chunks, overview, index = [], [], 0
    while index < len(lines):
        if lines[index] == "<details>":
            end = lines.index("</details>", index) + 1
            chunks.append(lines[index:end])
            index = end
        else:
            chunks.append([lines[index]])
            overview.append(lines[index])
            index += 1
    remaining = limit - len(("\n".join(overview) + "\n").encode("utf-8")) - 512
    result, omitted = [], 0
    for chunk in chunks:
        if chunk[0] == "<details>":
            size = len(("\n".join(chunk) + "\n").encode("utf-8"))
            if size > remaining:
                omitted += 1
                continue
            remaining -= size
        result.extend(chunk)
    result.extend(["", str(omitted) + " diagnostic sections omitted to fit GitHub; see summary-full.md and raw logs in the artifact."])
    text = "\n".join(result) + "\n"
    if len(text.encode("utf-8")) > limit:
        return lines[0] + "\n\nSummary exceeds GitHub size limit; see complete coverage.json and summary-full.md in the artifact.\n"
    return text


def production_environment(root):
    candidates = set()
    for line in (root / ".github/workflows/ci-gpu.yml").read_text().splitlines():
        text = line.strip()
        if text.startswith("- "):
            text = text[2:].lstrip()
        if text.startswith("run:"):
            text = text[4:].strip()
        if not text.startswith(("source ", ". ")):
            continue
        tokens = shlex.split(text, comments=True)
        if len(tokens) != 2 or not Path(tokens[1]).is_absolute():
            continue
        if any(character in tokens[1] for character in "$`*?[];|&<>"):
            continue
        candidates.add(tokens[1])
    if len(candidates) != 1:
        raise ValueError("Cannot identify one literal production environment file; "
                         "use OQCD_ANALYSIS_ENV or a preconfigured runner environment")
    return candidates.pop()


def execute(command, cwd, log, timeout=180):
    try:
        process = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, timeout=timeout, check=False)
        code, output = process.returncode, process.stdout
    except OSError as error:
        code, output = 127, str(error)
    except subprocess.TimeoutExpired as error:
        output = error.stdout or b""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        code, output = 124, output + "\nAnalysis subprocess timed out.\n"
    log.write_text(output)
    return code, output


def mpi_version_option(wrapper_text):
    compiler = shlex.split(wrapper_text)
    name = Path(compiler[0]).name if compiler else ""
    return "-V" if name in ("nvc", "nvc++", "nvfortran", "pgcc", "pgc++", "pgf90") else "--version"


def mpi_backend_command(wrapper_text):
    lines = [line.strip() for line in wrapper_text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError("MPI wrapper did not report one compiler command")
    arguments = shlex.split(lines[0])
    if not arguments or arguments[0].startswith("-") or any(c in arguments[0] for c in "$`;&|<>\n"):
        raise ValueError("MPI wrapper compiler is not a literal executable")
    name = Path(arguments[0]).name
    known = name in ("cc", "c++", "nvc", "nvc++", "nvfortran", "pgcc", "pgc++", "pgf90", "icc", "icpc", "icx", "icpx")
    known = known or re.fullmatch(r"(?:.+-)?(?:gcc|g\+\+|clang|clang\+\+)(?:-\d+(?:\.\d+)*)?", name) is not None
    if not known:
        raise ValueError("MPI compiler executable or launcher requires explicit review")
    return [arguments[0], mpi_version_option(wrapper_text)]


def driver_include_arguments(text):
    flags, assignments = [], {}
    for line in text.splitlines():
        match = re.fullmatch(r"#\$\s+(INCLUDES|SYSTEM_INCLUDES)=(.*)", line.strip())
        if match is None:
            continue
        name, value = match.groups()
        arguments = shlex.split(value)
        if arguments == [""]:
            arguments = []
        if name in assignments:
            if arguments != assignments[name]:
                raise ValueError("Ambiguous NVCC " + name + " assignment")
            continue
        assignments[name] = arguments
        index = 0
        while index < len(arguments):
            argument = arguments[index]
            if argument in ("-I", "-isystem"):
                if index + 1 == len(arguments) or arguments[index + 1].startswith("-"):
                    raise ValueError("Missing directory in NVCC include context")
                directory = arguments[index + 1]
                flags.extend([argument, directory])
                index += 2
            elif argument.startswith("-I") and len(argument) > 2:
                directory = argument[2:]
                flags.append(argument)
                index += 1
            else:
                raise ValueError("Unreviewed option in NVCC include context: " + argument)
            if not directory or any(c in directory for c in "$`;&|<>\n"):
                raise ValueError("Unresolved directory in NVCC include context")
    if not assignments:
        raise ValueError("NVCC dry-run did not expose include assignments")
    return flags


def translate(arguments, cuda_root):
    flags, receipt = [], []
    iterator = iter(arguments[1:])
    for value in iterator:
        if value == "-c":
            receipt.append([value, "syntax/analysis action replaces compilation"])
        elif value == "-o":
            receipt.append([value, next(iterator), "output destination removed"])
        elif value == "-Xcompiler":
            forwarded = next(iterator).split(",")
            flags.extend(forwarded)
            receipt.append([value, forwarded, "host options forwarded"])
        elif value.startswith("-Xptxas=") or value == "-lineinfo":
            receipt.append([value, "assembler/code-generation metadata removed"])
        elif value.startswith("-arch="):
            mapped = "--cuda-gpu-arch=" + value.split("=", 1)[1]
            flags.append(mapped)
            receipt.append([value, mapped])
        elif value == "-rdc=true":
            flags.append("-fgpu-rdc")
            receipt.append([value, "-fgpu-rdc"])
        else:
            flags.append(value)
    if any(value.startswith("-Werror") for value in flags):
        raise ValueError("Unreviewed warning-as-error policy in CUDA command")
    if any(value in flags for value in ("-nocudainc", "-nocudalib", "--cuda-host-only",
                                        "--cuda-device-only", "-fix", "--fix")):
        raise ValueError("CUDA command disables required context or overrides analysis mode")
    flags.append("--cuda-path=" + str(cuda_root))
    return flags, receipt


def capture_commands(root, output, make, math_include, sources=None):
    selected = list(SOURCES if sources is None else sources)
    targets = [Path(source).stem + ".o" for source in selected]
    command = [make, "--no-print-directory", "-n", "-B", "-o", "git_header",
               "SKIP_BUILD_SETUP=1", "TAGGED=0"]
    if math_include:
        command.append("CUDA_MATH_LIBS_INCLUDE=" + math_include)
    if sources is not None:
        command.extend(["CPGMS=" + " ".join(Path(name).stem for name in selected if name.endswith(".cu")),
                        "PGMS=" + " ".join(Path(name).stem for name in selected if name.endswith(".c"))])
    command.extend(targets)
    code, text = execute(command, root / "gpu/devel", output / "make-dry-run.log", timeout=30)
    if code:
        raise ValueError("Make command capture failed; see make-dry-run.log")
    records = []
    for line in text.splitlines():
        if not re.search(r"(?<!\S)-c(?!\S)", line):
            continue
        arguments = shlex.split(line)
        if not arguments or "-c" not in arguments:
            continue
        sources = [value for value in arguments if value.endswith((".cu", ".c"))]
        if len(sources) != 1 or sources[0] not in selected:
            raise ValueError("Unexpected compilation command in selected Make targets")
        if sources[0].endswith(".cu") and Path(arguments[0]).name != "nvcc":
            raise ValueError("Unreviewed compiler wrapper; retain dry-run and review its expansion")
        records.append({"source": sources[0], "arguments": arguments,
                        "directory": str(root / "gpu/devel")})
    if len(records) != len(selected) or {r["source"] for r in records} != set(selected):
        raise ValueError("Make did not emit exactly one command for each requested GPU source")
    (output / "observed-commands.json").write_text(json.dumps(
        {"make_command": command, "records": records}, indent=2) + "\n")
    return records


def phase_arguments(flags, source, replacement, phase, overlay):
    return [str(replacement) if value == source else value for value in flags] + [
        "--cuda-" + phase + "-only", "-ivfsoverlay", str(overlay)]


def phase_probe(flags, record, phase, overlay, options, directory):
    probe = directory / "phase-probe.cu"
    probe.write_text("#ifdef __CUDA_ARCH__\n#error OQCD_DEVICE_PHASE\n"
                     "#else\n#error OQCD_HOST_PHASE\n#endif\n")
    arguments = phase_arguments(flags, record["source"], probe, phase, overlay)
    (directory / "compile_commands.json").write_text(json.dumps([{
        "directory": str(options.root / "gpu/devel"), "file": str(probe),
        "arguments": [options.clangxx, *arguments]}], indent=2) + "\n")
    compiler_exit, compiler_log = execute(
        [options.clangxx, *arguments, "-fsyntax-only"], options.root / "gpu/devel",
        directory / "compiler.log", timeout=30)
    tidy_exit, tidy_log = execute(
        [options.clang_tidy, str(probe), "-p", str(directory), "--config=" + getattr(options, "config", CONFIG)],
        options.root / "gpu/devel", directory / "tidy.log", timeout=30)
    expected = "OQCD_" + phase.upper() + "_PHASE"
    other = "OQCD_" + ("HOST" if phase == "device" else "DEVICE") + "_PHASE"
    return {"verified": all(code != 0 and expected in text and other not in text
                            for code, text in ((compiler_exit, compiler_log),
                                               (tidy_exit, tidy_log))),
            "compiler_exit": compiler_exit, "tidy_exit": tidy_exit,
            "expected_diagnostic": expected}


def analyze(record, phase, overlay, options, output):
    source = (options.root / "gpu/devel" / record["source"]).resolve(strict=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    directory = output / (source.stem + "-" + phase)
    directory.mkdir()
    if phase == "c":
        flags, translation = translate_c(record["backend_arguments"])
    else:
        flags, translation = translate(record["arguments"], Path(os.environ["NVHPC_CUDA_HOME"]).resolve())
    driver_includes = record.get("driver_include_arguments", [])
    flags.extend(driver_includes)
    translation.append(["NVCC driver includes", driver_includes])
    arguments = (flags + ["-ivfsoverlay", str(overlay)] if phase == "c" else
                 phase_arguments(flags, record["source"], source, phase, overlay))
    arguments = [str(source) if value == record["source"] else value for value in arguments]
    (directory / "compile_commands.json").write_text(json.dumps([{
        "directory": record["directory"], "file": str(source),
        "arguments": [options.clangxx, *arguments]}], indent=2) + "\n")
    probe_dir = directory / "mode-probe"
    probe_dir.mkdir()
    mode = ({"verified": True, "kind": "C mode explicitly selected by -x c; no CUDA mode probe"} if phase == "c" else
            phase_probe(flags, record, phase, overlay, options, probe_dir))
    parse_exit, parse_log = execute([options.clangxx, *arguments, "-fsyntax-only", "-H"],
                            options.root / "gpu/devel", directory / "parse.log", timeout=60)
    row = {"source": str(source.relative_to(options.root)), "phase": phase,
           "sha256": digest, "translation": translation, "mode_probe": mode,
           "parse_exit": parse_exit, "analysis_exit": None, "diagnostics": [],
           "status": "parse_failed" if parse_exit else "phase_unverified",
           "observed_headers": observed_headers(parse_log, options.root)}
    if parse_exit == 0 and mode["verified"]:
        code, log = execute([options.clang_tidy, str(source), "-p", str(directory),
                             "--config=" + getattr(options, "config", CONFIG)], options.root / "gpu/devel",
                            directory / "tidy.log")
        row["analysis_exit"] = code
        row["status"] = "analyzed" if code == 0 else "analysis_failed"
        row["diagnostics"] = re.findall(
            r"^.*?:\d+:\d+: (?:warning|error): .*\[[^\]]+\]$", log, re.M)
    row["source_preserved"] = hashlib.sha256(source.read_bytes()).hexdigest() == digest
    if not row["source_preserved"]:
        row["status"] = "source_changed"
    return row


def diagnostic_path(value, root):
    value = value.replace("\\", "/")
    if value.startswith("<"):
        return value
    if value.startswith(("gpu/", "openQCD-2.4.2/")):
        return value
    path = Path(value)
    if root is not None:
        root = Path(root).resolve()
        candidate = path if path.is_absolute() else root / "gpu/devel" / path
        try:
            return candidate.resolve().relative_to(root).as_posix()
        except ValueError:
            pass
    for prefix in ("gpu/", "openQCD-2.4.2/"):
        position = value.find("/" + prefix)
        if position >= 0:
            return value[position + 1:]
        if value.startswith(prefix):
            return value
    if "/include/" in value:
        return "external/include/" + value.split("/include/", 1)[1]
    return "external/" + path.name if path.is_absolute() else value


def diagnostic_messages(text, root):
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    messages = []
    for line in text.splitlines():
        match = re.match(r"^(.*?):(\d+):(?:(\d+):)?\s+(fatal error|error|warning|note): (.*)$", line)
        if match:
            path, number, column, severity, message = match.groups()
            entry = {"file": diagnostic_path(path, root), "line": int(number),
                     "column": int(column) if column else None, "severity": severity}
        else:
            match = re.match(r"^(?:[^:\n]+: )?(fatal error|error|warning|note): (.*)$", line)
            if match is None:
                continue
            severity, message = match.groups()
            entry = {"file": None, "line": None, "column": None, "severity": severity}
        if root is not None:
            message = message.replace(str(root).rstrip("/") + "/", "")
        message = re.sub(r"(['\"])(/[^'\"\n]+)\1",
                         lambda found: found[1] + diagnostic_path(found[2], root) + found[1], message)
        entry["message"] = message
        messages.append(entry)
    return messages


def diagnostic_details(title, entries):
    lines = ["", html.escape(title) + ":", "", "<pre>"]
    budget, used, shown = 12000, 0, 0
    for entry in entries:
        location = entry.get("file") or "compiler"
        if entry.get("line") is not None:
            location += ":" + str(entry["line"])
        if entry.get("column") is not None:
            location += ":" + str(entry["column"])
        text = location[:1024] + ": " + entry["severity"] + ": " + entry["message"][:2000]
        if len(location) > 1024 or len(entry["message"]) > 2000:
            text += " [message shortened; see artifact]"
        escaped = html.escape(text)
        length = len(escaped.encode("utf-8")) + 1
        if shown == 40 or used + length > budget:
            break
        lines.append(escaped)
        used += length
        shown += 1
    if shown < len(entries):
        lines.append("[Additional diagnostics omitted from summary; full logs are in the artifact.]")
    lines.append("</pre>")
    return lines


def report(state, output):
    root = state.get("source_root")
    for row in state["coverage"]:
        directory = output / (Path(row["source"]).stem + "-" + row["phase"])
        parser_log, analyzer_log = directory / "parse.log", directory / "tidy.log"
        parser_text = parser_log.read_text(errors="replace") if parser_log.is_file() else ""
        analyzer_text = (analyzer_log.read_text(errors="replace") if analyzer_log.is_file()
                         else "\n".join(row.get("diagnostics", [])))
        row["parser_diagnostics"] = diagnostic_messages(parser_text, root)
        row["analyzer_diagnostics"] = diagnostic_messages(analyzer_text, root)
        row["parser_log_available"] = parser_log.is_file()
    (output / "coverage.json").write_text(json.dumps(state, indent=2) + "\n")
    analyzed = sum(row["status"] == "analyzed" for row in state["coverage"])
    failed = sum(row["status"] == "parse_failed" for row in state["coverage"])
    findings = sum(len(row.get("diagnostics", [])) for row in state["coverage"])
    lines = ["# Advisory GPU static analysis", "",
             "Analyzed phases: " + str(analyzed) + "/" + str(len(state["coverage"])) +
             "; parsing failures: " + str(failed) + "; analyzer findings: " + str(findings) + ".", "",
             "Counts are per source/mode; findings can repeat across modes and including translation units.",
             "Complete means only the requested translation-unit phases in the selected configuration.",
             "It does not establish numerical correctness, race freedom or full body coverage.", "",
             "| Source | Mode | Result | Parse errors | Parse warnings | Analyzer findings |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    for row in state["coverage"]:
        errors = sum(item["severity"] in ("error", "fatal error") for item in row["parser_diagnostics"])
        warnings = sum(item["severity"] == "warning" for item in row["parser_diagnostics"])
        error_count = str(errors) if row["parser_log_available"] else "unavailable"
        if row.get("parse_exit") not in (None, 0) and not errors:
            error_count = "not reported"
        warning_count = str(warnings) if row["parser_log_available"] else "unavailable"
        finding_count = str(len(row.get("diagnostics", []))) if row.get("analysis_exit") is not None else "not run"
        lines.append("| " + html.escape(row["source"]).replace("|", "&#124;") + " | " +
                     html.escape(row["phase"]) + " | " + row["status"] + " | " + error_count + " | " +
                     warning_count + " | " + finding_count + " |")
    lines.extend(["", "Context receipts captured: " + str(state.get("context_captured", False)),
                  "Selected analysis complete: " + str(state.get("complete", False))])
    if "driver_include_contexts" in state:
        lines.extend(["", "NVCC include contexts captured: " + str(state["driver_include_contexts"])])
    if "configuration_source" in state:
        lines.extend(["", state["configuration_source"],
                      "CUDA targets: " + ", ".join(state["architectures"])])
    if "setup_error" in state:
        lines.extend(diagnostic_details("Setup error", diagnostic_messages("error: " + state["setup_error"], root)))
    for name, code in state.get("tool_exits", {}).items():
        if code:
            lines.extend(["", "Context check failed: " + html.escape(name) + " (exit " + str(code) + ")."])
    if "inventory" in state:
        observed = {name for row in state["coverage"] for name in row.get("observed_headers", [])}
        header_rows = [{"path": name, "status": "configuration_input" if name == state.get("geometry_header") else
                        "observed" if name in observed else "not_observed"} for name in state["inventory"]["headers"]]
        (output / "header-coverage.json").write_text(json.dumps(header_rows, indent=2) + "\n")
        lines.extend(["", "Scope: " + state.get("scope", "trial") + "; tracked translation units: " +
                      str(len(state["inventory"]["sources"])) + "; owned headers: " + str(len(header_rows)) + ".",
                      "Headers are checked in their including translation units; observed does not mean every branch/template was instantiated.",
                      "Vendor/CPU-reference headers are parsed when included but excluded from the owned-header finding filter."])
        if header_rows:
            lines.extend(["", "<details>", "<summary>Header inclusion inventory</summary>", "", "| Header | Evidence |", "| --- | --- |"] +
                         ["| " + html.escape(row["path"]) + " | " + row["status"] + " |" for row in header_rows] + ["", "</details>"])
    lines.extend(["", "## Diagnostics by source and mode", "",
                  "Expand a row for parser errors/warnings and analyzer messages. Deliberate frontend-mode probe errors are excluded."])
    for row in state["coverage"]:
        label = row["source"] + " (" + row["phase"] + "): " + row["status"]
        lines.extend(["", "<details>", "<summary>" + html.escape(label) + "</summary>"])
        if row.get("error"):
            lines.extend(diagnostic_details("Inspection error", diagnostic_messages("error: " + row["error"], root)))
        if row["parser_diagnostics"]:
            lines.extend(diagnostic_details("Parser diagnostics", row["parser_diagnostics"]))
        elif row.get("parse_exit") not in (None, 0):
            lines.extend(["", "Parser exited with code " + str(row["parse_exit"]) +
                          "; no structured compiler error was reported. Inspect parse.log in the artifact."])
        elif row["status"] == "not_run":
            lines.extend(["", "Parsing was not run; inspect setup/context failures above."])
        elif not row["parser_log_available"]:
            lines.extend(["", "Parser log is unavailable; inspect the artifact."])
        else:
            lines.extend(["", "No parser diagnostics."])
        if row["analyzer_diagnostics"]:
            lines.extend(diagnostic_details("Analyzer diagnostics", row["analyzer_diagnostics"]))
        elif row.get("analysis_exit") is None:
            lines.extend(["", "Analyzer was not run; source parsing and frontend-mode verification must pass first."])
        elif row["analysis_exit"]:
            lines.extend(["", "Analyzer exited with code " + str(row["analysis_exit"]) +
                          "; inspect tidy.log in the artifact."])
        else:
            lines.extend(["", "No analyzer findings."])
        if row["status"] == "phase_unverified":
            lines.extend(["", "Requested frontend mode was not verified; inspect the mode-probe logs in the artifact."])
        lines.extend(["", "</details>"])
    lines.extend(["", "Full unmodified parser/analyzer logs, source context and frontend-mode probes remain in the downloadable artifact."])
    (output / "summary-full.md").write_text("\n".join(lines) + "\n")
    (output / "summary.md").write_text(bounded_summary(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--print-build-env", action="store_true",
                        help="Print the production CI activation file without running it")
    parser.add_argument("--clangxx", default=os.environ.get("CLANGXX") or "clang++")
    parser.add_argument("--clang-tidy", default=os.environ.get("CLANG_TIDY") or "clang-tidy")
    parser.add_argument("--make", default="make")
    parser.add_argument("--scope", choices=("full", "trial"), default="full",
                        help="Analyze all tracked GPU sources, or retain the original three-file trial")
    parser.add_argument("--time-budget", type=int, default=6600,
                        help="Stop between inspections after this many seconds; pending phases stay not_run")
    parser.add_argument("--global-header", type=Path,
                        default=Path("gpu/devel/utils/global_standard_ci-gpu.h"))
    parser.add_argument("--math-include", default=os.environ.get("OQCD_MATH_INCLUDE", ""))
    options = parser.parse_args()
    options.root = options.root.resolve(strict=True)
    if options.print_build_env:
        try:
            print(production_environment(options.root))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return 0
    if options.output is None:
        parser.error("--output is required for analysis")
    output = options.output.resolve()
    if output.is_relative_to(options.root):
        parser.error("--output must be outside the source checkout")
    if options.time_budget <= 0:
        parser.error("--time-budget must be positive")
    output.mkdir(parents=True, exist_ok=False)
    options.deadline = time.monotonic() + options.time_budget
    state = {"source_root": str(options.root), "scope": options.scope, "complete": False, "context_captured": False, "coverage": []}
    report(state, output)
    try:
        inventory = source_inventory(options.root) if options.scope == "full" else {"sources": list(SOURCES), "headers": [], "excluded": []}
        state["inventory"] = inventory
        (output / "source-inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
        options.config = analysis_config(inventory["headers"], options.root)
        state["coverage"] = [{"source": (options.root / "gpu/devel" / name).resolve().relative_to(options.root).as_posix(),
                              "phase": phase, "status": "not_run"} for name in inventory["sources"] for phase in phases_for(name)]
        report(state, output)
        selected = ("MPI_HOME", "NVHPC_CUDA_HOME", "CUDA_MATH_LIBS",
                    "GPU_ARCH_OQCD", "CC_EXTRA_FLAGS", "OQCD_MATH_INCLUDE",
                    "NVCC_CCBIN", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")
        (output / "selected-environment.json").write_text(json.dumps(
            {key: os.environ.get(key) for key in selected}, indent=2) + "\n")
        missing = [key for key in ("MPI_HOME", "NVHPC_CUDA_HOME", "CUDA_MATH_LIBS")
                   if not os.environ.get(key)]
        if missing:
            raise ValueError("Build environment missing required values: " + ", ".join(missing))
        for key in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
            if os.environ.get(key):
                raise ValueError("Unreviewed implicit NVCC flags; move them into the explicit configuration: " + key)
        # GNU Make control options must not override the guarded inspection.
        for key in ("MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "GNUMAKEFLAGS"):
            if os.environ.get(key):
                raise ValueError("Unset inherited Make control variable for this trial: " + key)
        header = (options.root / options.global_header).resolve(strict=True)
        copied_header = output / "global.h"
        copied_header.write_bytes(header.read_bytes())
        overlay = output / "headers.json"
        overlay.write_text(json.dumps({"version": 0, "roots": [{"type": "file",
            "name": str(options.root / "openQCD-2.4.2/include/global.h"),
            "external-contents": str(copied_header)}]}, indent=2) + "\n")
        state["geometry_header"] = os.path.relpath(header, options.root)
        state["global_header_sha256"] = hashlib.sha256(copied_header.read_bytes()).hexdigest()
        code, revision = execute(["git", "rev-parse", "HEAD"], options.root, output / "revision.log")
        if code:
            raise ValueError("Cannot identify the analyzed source revision")
        state["source_revision"] = revision.strip()
        check_budget(options)
        records = capture_commands(options.root, output, options.make, options.math_include,
                                   inventory["sources"] if options.scope == "full" else None)
        cuda_records = [record for record in records if record["source"].endswith(".cu")]
        state["configuration_source"] = "Current Makefile with activated environment and optional overrides"
        state["architectures"] = sorted({value.split("=", 1)[1] for record in records
                                          for value in record["arguments"] if value.startswith("-arch=")})
        tools = {"clang": [options.clangxx, "--version"],
                 "clang-tidy": [options.clang_tidy, "--version"],
                 "nvcc": [cuda_records[0]["arguments"][0] if cuda_records else "nvcc", "--version"],
                 "mpi-wrapper": [str(Path(os.environ["MPI_HOME"]) / "bin/mpicc"), "-show"],
                 "config": [options.clang_tidy, "--config=" + getattr(options, "config", CONFIG), "--verify-config"],
                 "checks": [options.clang_tidy, "--config=" + getattr(options, "config", CONFIG), "--list-checks"]}
        exits = {}
        wrapper_text = ""
        for name, command in tools.items():
            check_budget(options)
            exits[name], receipt = execute(command, options.root / "gpu/devel",
                                           output / (name + ".log"), timeout=30)
            if name == "mpi-wrapper":
                wrapper_text = receipt
        if exits["mpi-wrapper"]:
            tools["mpi-wrapper-fallback"] = [tools["mpi-wrapper"][0], "--showme"]
            first_exit = exits["mpi-wrapper"]
            exits["mpi-wrapper"], wrapper_text = execute(
                tools["mpi-wrapper-fallback"], options.root / "gpu/devel",
                output / "mpi-wrapper-fallback.log", timeout=30)
            state["mpi_wrapper_attempt_exits"] = [first_exit, exits["mpi-wrapper"]]
        tools["mpi-backend"] = mpi_backend_command(wrapper_text)
        exits["mpi-backend"], _ = execute(tools["mpi-backend"], options.root / "gpu/devel",
                                         output / "mpi-backend.log", timeout=30)
        driver_receipts = []
        for record in records:
            if record["source"].endswith(".c"):
                if record["arguments"][0] != tools["mpi-wrapper"][0]:
                    raise ValueError("GPU C recipe does not use the inspected MPI wrapper")
                record["backend_arguments"] = [*shlex.split(wrapper_text), *record["arguments"][1:]]
        (output / "c-context.json").write_text(json.dumps(
            [record for record in records if record["source"].endswith(".c")], indent=2) + "\n")
        for index, record in enumerate(cuda_records):
            check_budget(options)
            name = "nvcc-phases" if index == 0 else "nvcc-phases-" + Path(record["source"]).stem
            tools[name] = [record["arguments"][0], "--dryrun", *record["arguments"][1:],
                           "-o", str(output / "unused.o")]
            exits[name], driver_text = execute(tools[name], options.root / "gpu/devel",
                                               output / (name + ".log"), timeout=30)
            (output / "tool-commands.json").write_text(json.dumps(tools, indent=2) + "\n")
            state["tool_exits"] = dict(exits)
            try:
                if exits[name]:
                    raise ValueError("NVCC driver context capture failed; see " + name + ".log")
                record["driver_include_arguments"] = driver_include_arguments(driver_text)
                driver_receipts.append({"source": record["source"], "log": name + ".log",
                                        "arguments": record["driver_include_arguments"]})
            except ValueError as error:
                if options.scope == "trial":
                    raise
                record["context_error"] = str(error)
                for row in state["coverage"]:
                    if Path(row["source"]).stem == Path(record["source"]).stem:
                        row.update(status="context_failed", error=str(error))
            state["driver_include_contexts"] = len(driver_receipts)
            (output / "driver-includes.json").write_text(json.dumps(driver_receipts, indent=2) + "\n")
            report(state, output)
        (output / "tool-commands.json").write_text(json.dumps(tools, indent=2) + "\n")
        state["tool_exits"] = exits
        state["context_captured"] = all(code == 0 for code in exits.values()) and len(driver_receipts) == len(cuda_records)
        for record in records:
            if record.get("context_error"):
                continue
            for phase in phases_for(record["source"]):
                check_budget(options)
                source_name = (options.root / "gpu/devel" / record["source"]).resolve().relative_to(options.root).as_posix()
                try:
                    row = analyze(record, phase, overlay, options, output)
                except (OSError, ValueError, StopIteration) as error:
                    row = {"source": source_name, "phase": phase, "status": "inspection_failed", "error": str(error)}
                index = next(i for i, old in enumerate(state["coverage"])
                             if old["source"] == row["source"] and old["phase"] == phase)
                state["coverage"][index] = row
                print(row["source"], phase + ":", row["status"], flush=True)
                report(state, output)
        state["complete"] = state["context_captured"] and all(
            row["status"] == "analyzed" for row in state["coverage"])
    except (OSError, ValueError, StopIteration, subprocess.CalledProcessError) as error:
        state["setup_error"] = str(error)
        (output / "setup-error.txt").write_text(str(error) + "\n")
        print("Analysis setup failed:", error)
    report(state, output)
    print("Selected analysis complete:", state["complete"])
    return 0 if state["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
