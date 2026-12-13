#!/usr/bin/env python3
"""TEMPORARY diagnostic reducer for the GCC15/resolute O(1) miscompile (wave-12/23k-n).

Lives only on branch diag/gcc15-mre.  Deletes with the branch; never merge to main.

Workflow (single CI job, no per-variant CI round):
  round 1/2: ddmin over tests/kb_force_test.cpp -> 999-line TU still holding adm/gtest headers
  round 3 (this file): the baseline source is tools/diag/gcc15_standalone_mre.cpp — a
    zero-adm/gtest-header single TU whose only adm dependency is the prebuilt library oracle.
    S1 ddmin over top-level chunks, S2 over #include lines, S3 over adm headers (all already
    inlined => none), S4 skipped (no gtest), then sanitizer + matrix + vect dump.

Interestingness (round-3 contract, task card 23k-n section 12):
  g++-15 -O3 with the *same codegen flags* as the baseline compiles the variant TU,
  links against the baseline prebuilt library, runs plain main, and gets rc != 0 with the
  u-reconstruction O(1) x/y signature on stdout.  A single failing component suffices
  (the old "both gtest cases must fail" requirement was the -O2 mislabel bug).
  Deletion-induced unused-* warnings are masked with -Wno-unused-* (warning flags only;
  no effect on codegen or the red criterion).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

# Diagnostic-only: the baseline source is the standalone plain-main MRE.  Kept for the
# CLI --filter argument (ignored by plain main) and for report compatibility.
TARGET_TESTS = [
    "KbForceProjectorConsistencyTest.ProjectorsMatchFactorizationAndBecp",
    "KbForceMutationTest.WrongTermsDeviateSignificantly",
]

# Failure messages printed by the standalone MRE on a genuine u-reconstruction gap.
# Requiring one of them keeps a variant red for an unrelated reason (missing golden,
# link error, kernel status error, ...) from ever being accepted as interesting.
SIGNATURES = [
    "u 与 i·Σ(G+k)conj(P)ψ 不一致",
    "U_RECONSTRUCTION_O1_XY",
]

# The round-3 interestingness contract: rc != 0 AND an O(1) x/y u gap.  The x/y counter
# in the MRE's summary separates the real SLP signature from any z-only noise.
XY_GAP_RE = re.compile(r"U_RECONSTRUCTION_O1_XY: xy=(\d+) z=(\d+) total=(\d+)")

DECL_RE = re.compile(
    r"^(TEST(_F|_P)?|INSTANTIATE_TEST_SUITE_P|struct|class|enum|using|constexpr|"
    r"static|inline|template|namespace|void|double|bool|int|std::|Complex|LocalKb|"
    r"ColumnLayout|KbScratch|KEntry|KbForceGolden|AlgebraVariant)\b"
)

MASK_WARNINGS = [
    "-Wno-unused-function",
    "-Wno-unused-variable",
    "-Wno-unused-const-variable",
    "-Wno-unused-but-set-variable",
]

SANITIZER_ERROR_RE = re.compile(r"ERROR: AddressSanitizer|runtime error:|SUMMARY: UndefinedBehaviorSanitizer")


class Budget:
    def __init__(self, max_variants: int, max_seconds: int):
        self.max_variants = max_variants
        self.max_seconds = max_seconds
        self.count = 0
        self.start = time.monotonic()

    def ok(self) -> bool:
        return self.count < self.max_variants and time.monotonic() - self.start < self.max_seconds

    def note(self) -> None:
        self.count += 1

    def status(self) -> str:
        return f"variants={self.count}/{self.max_variants} elapsed={time.monotonic() - self.start:.0f}s/{self.max_seconds}s"


@dataclass
class Chunk:
    lines: list[str]
    kind: str
    fixed: bool = False

    @property
    def text(self) -> str:
        return "".join(self.lines)


@dataclass
class Context:
    build_dir: Path
    work_dir: Path
    source: Path
    variant_dir: Path  # original source's directory: quoted includes are source-relative
    compile_args: list[str]
    compile_cwd: Path
    obj_path: Path
    obj_rel: str  # relative object token as emitted by ninja / CMake
    link_args: list[str]
    link_cwd: Path
    flags: list[str] = field(default_factory=list)


class Reducer:
    def __init__(self, ctx: Context, budget: Budget, log_path: Path, artifact_dir: Path):
        self.ctx = ctx
        self.budget = budget
        self.log_path = log_path
        self.artifact_dir = artifact_dir
        self.variant_no = 0

    def log(self, message: str) -> None:
        line = f"[reducer] {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8", errors="replace") as handle:
            handle.write(line + "\n")

    def run(self, cmd: list[str], cwd: Path, env: dict[str, str] | None = None,
            timeout: int = 300) -> subprocess.CompletedProcess[str]:
        return subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True,
                              timeout=timeout, check=False)

    @staticmethod
    def _replace_token(args: list[str], old: str, new: str) -> list[str]:
        return [new if token == old else token for token in args]

    @staticmethod
    def _replace_after(args: list[str], marker: str, new: str) -> list[str]:
        out = list(args)
        for index, token in enumerate(out[:-1]):
            if token == marker:
                out[index + 1] = new
        return out

    def evaluate(self, source_text: str, tag: str, extra_flags: list[str] | None = None,
                 compiler: str | None = None, run_env: dict[str, str] | None = None,
                 link_extra: list[str] | None = None, count: bool = True) -> dict:
        """Compile one variant, link against the prebuilt library, run the two cases."""
        if count:
            self.budget.note()
        self.variant_no += 1
        # Keep every variant next to the original TU: "allocation_probe.h" etc. are
        # quoted siblings found via GCC's source-relative search, not via CMake -I.
        safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "-", tag)
        src = self.ctx.variant_dir / f"diag-gcc15-variant-{safe_tag}.cpp"
        obj = self.ctx.work_dir / f"variant-{safe_tag}.o"
        binary = self.ctx.work_dir / f"variant-{safe_tag}.bin"
        src.write_text(source_text, encoding="utf-8")

        compile_args = list(self.ctx.compile_args)
        compile_args = self._replace_token(compile_args, str(self.ctx.source), str(src))
        compile_args = self._replace_after(compile_args, "-o", str(obj))
        compile_args = [str(arg) for arg in compile_args]
        if compiler is not None:
            compile_args[0] = compiler
        if extra_flags:
            # Insert before the -o ... tail so the output stays intact.
            try:
                out_index = compile_args.index("-o")
            except ValueError:
                out_index = len(compile_args)
            compile_args[out_index:out_index] = [str(flag) for flag in extra_flags]

        result = {"tag": tag, "compile_rc": None, "link_rc": None, "run_rc": None,
                  "interesting": False, "compile_ok": False, "link_ok": False, "output": "", "error": ""}
        try:
            try:
                compiled = self.run(compile_args, self.ctx.compile_cwd)
            except subprocess.TimeoutExpired:
                result["error"] = "compile timeout"
                return result
            result["compile_rc"] = compiled.returncode
            (self.artifact_dir / f"{tag}.compile.log").write_text(
                compiled.stdout + compiled.stderr, encoding="utf-8", errors="replace")
            if compiled.returncode != 0:
                result["error"] = (compiled.stderr or compiled.stdout)[-1500:]
                return result
            result["compile_ok"] = True

            link_args = list(self.ctx.link_args)
            # ninja emits the object as a build-dir-relative token; replace both forms.
            link_args = self._replace_token(link_args, self.ctx.obj_rel, str(obj))
            link_args = self._replace_token(link_args, str(self.ctx.obj_path), str(obj))
            link_args = self._replace_after(link_args, "-o", str(binary))
            if compiler is not None:
                link_args[0] = compiler
            if link_extra:
                try:
                    out_index = link_args.index("-o")
                except ValueError:
                    out_index = len(link_args)
                link_args[out_index:out_index] = [str(flag) for flag in link_extra]
            try:
                linked = self.run(link_args, self.ctx.link_cwd)
            except subprocess.TimeoutExpired:
                result["error"] = "link timeout"
                return result
            result["link_rc"] = linked.returncode
            (self.artifact_dir / f"{tag}.link.log").write_text(
                linked.stdout + linked.stderr, encoding="utf-8", errors="replace")
            if linked.returncode != 0:
                result["error"] = (linked.stderr or linked.stdout)[-1500:]
                return result
            result["link_ok"] = True

            # Plain main ignores argv; no gtest filter needed for the standalone MRE.
            run_cmd = [str(binary)]
            try:
                ran = self.run(run_cmd, self.ctx.link_cwd, env=run_env, timeout=180)
            except subprocess.TimeoutExpired:
                result["error"] = "run timeout"
                return result
            output = ran.stdout + ran.stderr
            result["run_rc"] = ran.returncode
            result["output"] = output
            (self.artifact_dir / f"{tag}.run.log").write_text(output, encoding="utf-8",
                                                             errors="replace")
            result["interesting"] = self.is_red(output, ran.returncode)
            return result
        finally:
            # 600 variants would otherwise leave ~GB of objects/binaries on the runner.
            for path in (src, obj, binary):
                path.unlink(missing_ok=True)

    @staticmethod
    def is_red(output: str, returncode: int) -> bool:
        # Round-3 fix: a single failing component + the O(1) x/y signature is enough;
        # requiring BOTH gtest cases to fail mislabelled -O2 (which is equally miscompiled)
        # as GREEN in round 2.
        if returncode == 0:
            return False
        match = XY_GAP_RE.search(output)
        if match and int(match.group(1)) > 0:
            return True
        return any(signature in output for signature in SIGNATURES)

    @staticmethod
    def assemble(chunks: list[Chunk]) -> str:
        return "".join(chunk.text for chunk in chunks)

    def ddmin(self, chunks: list[Chunk], eligible: Callable[[Chunk], bool],
              stage: str) -> list[Chunk]:
        """Classic ddmin; complement of each dropped subset must stay interesting."""
        current = list(chunks)
        granularity = 2
        while self.budget.ok():
            ids = [index for index, chunk in enumerate(current) if eligible(chunk)]
            if len(ids) < 2:
                break
            subsets = [ids[i:i + granularity] for i in range(0, len(ids), granularity)]
            reduced = False
            for subset in subsets:
                if not self.budget.ok():
                    break
                drop = set(subset)
                trial = [chunk for index, chunk in enumerate(current) if index not in drop]
                tag = f"{stage}-g{granularity}-drop{subset[0]:03d}"
                result = self.evaluate(self.assemble(trial), tag)
                verdict = "RED" if result["interesting"] else (
                    "BUILD-FAIL" if not result["compile_ok"] else "GREEN")
                self.log(f"{stage}: g={granularity} drop={subset} -> {verdict} ({self.budget.status()})")
                if result["interesting"]:
                    current = trial
                    granularity = max(2, granularity - 1)
                    reduced = True
                    break
            if not reduced:
                if granularity >= len(ids):
                    break
                granularity = min(len(ids), granularity * 2)
        return current

    @staticmethod
    def split_chunks(text: str) -> list[Chunk]:
        lines = text.splitlines(keepends=True)
        starts: list[int] = []
        ends: list[int] = []
        depth = 0
        in_block = False
        in_string = False
        in_char = False
        escaped = False
        for line in lines:
            starts.append(depth)
            index = 0
            while index < len(line):
                pair = line[index:index + 2]
                char = line[index]
                if in_block:
                    if pair == "*/":
                        in_block = False
                        index += 2
                        continue
                    index += 1
                    continue
                if in_string:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == '"':
                        in_string = False
                    index += 1
                    continue
                if in_char:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == "'":
                        in_char = False
                    index += 1
                    continue
                if pair == "//":
                    break
                if pair == "/*":
                    in_block = True
                    index += 2
                    continue
                if char == '"':
                    in_string = True
                elif char == "'":
                    in_char = True
                elif char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                index += 1
            ends.append(depth)

        namespace_index = next((i for i, line in enumerate(lines)
                                if re.match(r"^namespace\s*\{", line)), None)
        if namespace_index is None:
            return [Chunk([line], "plain") for line in lines]

        chunks: list[Chunk] = []
        for index in range(namespace_index):
            line = lines[index]
            kind = "include" if line.startswith("#include") else "plain"
            chunks.append(Chunk([line], kind))
        chunks.append(Chunk([lines[namespace_index]], "frame", fixed=True))

        body_end = len(lines) - 1
        while body_end > namespace_index and not lines[body_end].strip():
            body_end -= 1
        index = namespace_index + 1
        while index < body_end:
            line = lines[index]
            if starts[index] == 1 and DECL_RE.match(line):
                end = index + 1
                while end < body_end and not (starts[end] == 1 and DECL_RE.match(lines[end])):
                    end += 1
                chunks.append(Chunk(lines[index:end], "construct"))
                index = end
            else:
                chunks.append(Chunk([line], "plain"))
                index += 1
        for line in lines[body_end:]:
            chunks.append(Chunk([line], "frame", fixed=True))
        return chunks


def find_context(args: argparse.Namespace) -> Context:
    build_dir = Path(args.build_dir).resolve()
    work_dir = build_dir / "diag-work"
    artifact_dir = Path(args.artifact_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    source = Path(args.source).resolve()

    compile_db = json.loads((build_dir / "compile_commands.json").read_text(encoding="utf-8"))
    entry = next((item for item in compile_db if str(item.get("file", "")).endswith(source.name)), None)
    borrowed = False
    if entry is None:
        # The standalone MRE is a diagnostic-only .cpp with no CMake target: borrow the
        # exact kb_force_test.cpp compile command (all -I/-D/-std/-O3 flags) and only
        # swap out the source token.  Never hand-build a minimal flag set (round-1 defect).
        entry = next((item for item in compile_db
                      if str(item.get("file", "")).endswith("kb_force_test.cpp")), None)
        borrowed = True
    if entry is None:
        raise RuntimeError("compile_commands.json 找不到 kb_force_test.cpp 条目")
    compile_cwd = Path(entry["directory"]).resolve()
    compile_args = list(entry.get("arguments") or shlex.split(entry["command"]))
    db_source_name = Path(entry["file"]).name
    source_token = next((token for token in compile_args if token.endswith(db_source_name)),
                        str(source))
    compile_args = Reducer._replace_token(compile_args, source_token, str(source))
    # Dependency-generation / C++-module-scan flags are not codegen flags.  Strip them so a
    # variant source (which has no CMake modmap) compiles with the *same* -O3/-std flags.
    # The CI apt g++-15 command has none of these; the local conda g++-15 does.
    normalized: list[str] = []
    scan = 0
    while scan < len(compile_args):
        token = str(compile_args[scan])
        if token in ("-MT", "-MF"):
            scan += 2
            continue
        if token.startswith(("-fmodule", "-fdeps-format")) or token in ("-MD", "-MMD"):
            scan += 1
            continue
        normalized.append(token)
        scan += 1
    compile_args = normalized
    out_index = compile_args.index("-o")
    obj_rel = str(compile_args[out_index + 1])  # exact token ninja uses for this object
    obj_path = Path(obj_rel)
    if not obj_path.is_absolute():
        obj_path = compile_cwd / obj_path
    compile_args = [str(arg) for arg in compile_args]
    compile_args.extend(MASK_WARNINGS)  # warning-only: allow deletion-induced unused warnings

    commands = subprocess.run(["ninja", "-C", str(build_dir), "-t", "commands", "kb_force_test"],
                              cwd=build_dir, text=True, capture_output=True, check=True).stdout.splitlines()
    # gtest_discover_tests appends a POST_BUILD --gtest_list_tests command; the real
    # link command is the last one whose -o output is the kb_force_test binary.
    link_candidates = []
    for command in commands:
        tokens = shlex.split(command)
        # ninja renders link rules as ": && <compiler> ... && <post-build>"; strip the
        # shell-only prefix/suffix so subprocess can exec the tokens directly.
        while tokens and tokens[0] in (":", "&&"):
            tokens.pop(0)
        if "&&" in tokens:
            tokens = tokens[:tokens.index("&&")]
        for index, token in enumerate(tokens[:-1]):
            if token == "-o" and tokens[index + 1].endswith("kb_force_test"):
                link_candidates.append(tokens)
                break
    if not link_candidates:
        raise RuntimeError("ninja -t commands 找不到 kb_force_test 链接命令")
    link_args = link_candidates[-1]
    return Context(build_dir=build_dir, work_dir=work_dir, source=source,
                   variant_dir=source.parent,
                   compile_args=compile_args, compile_cwd=compile_cwd,
                   obj_path=obj_path.resolve(), obj_rel=obj_rel, link_args=link_args,
                   link_cwd=build_dir)


def main() -> int:
    global TARGET_TESTS  # noqa: PLW0603 - single-run CLI script
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--source", default="tools/diag/gcc15_standalone_mre.cpp")
    parser.add_argument("--filter", dest="gtest_filter", default=":".join(TARGET_TESTS))
    parser.add_argument("--artifact-dir", default=None)
    parser.add_argument("--max-variants", type=int, default=600)
    parser.add_argument("--max-seconds", type=int, default=2700)
    args = parser.parse_args()
    args.artifact_dir = args.artifact_dir or str(Path(args.build_dir) / "diag-artifacts")
    TARGET_TESTS = [name for name in args.gtest_filter.split(":") if name]

    ctx = find_context(args)
    artifact_dir = Path(args.artifact_dir).resolve()
    log_path = artifact_dir / "gcc15-reduce.log"
    log_path.write_text("", encoding="utf-8")
    budget = Budget(args.max_variants, args.max_seconds)
    reducer = Reducer(ctx, budget, log_path, artifact_dir)

    original_text = ctx.source.read_text(encoding="utf-8")
    chunks = Reducer.split_chunks(original_text)
    reducer.log(f"chunks={len(chunks)} (include={sum(c.kind == 'include' for c in chunks)}, "
                f"construct={sum(c.kind == 'construct' for c in chunks)})")

    # ---- Baseline re-confirmation inside the reducer (uses the exact same codegen flags)
    baseline = reducer.evaluate(original_text, "baseline", count=False)
    reducer.log(f"baseline: compile_rc={baseline['compile_rc']} link_rc={baseline['link_rc']} "
                f"run_rc={baseline['run_rc']} interesting={baseline['interesting']}")
    # A compile/link error is a script/command defect, NOT baseline-green: keep the
    # verdicts distinct and echo stderr so the caller can tell the two apart.
    if not baseline["compile_ok"]:
        detail = baseline["error"] or "(no stderr captured)"
        reducer.log("BASELINE-COMPILE-FAIL: compile error != baseline-green; mechanism C stop")
        reducer.log("stderr tail follows:\n" + detail)
        (artifact_dir / "report.txt").write_text(
            "BASELINE-COMPILE-FAIL\n" + detail + "\n", encoding="utf-8")
        return 4
    if not baseline["link_ok"]:
        detail = baseline["error"] or "(no stderr captured)"
        reducer.log("BASELINE-LINK-FAIL: link error != baseline-green; mechanism C stop")
        reducer.log("stderr tail follows:\n" + detail)
        (artifact_dir / "report.txt").write_text(
            "BASELINE-LINK-FAIL\n" + detail + "\n", encoding="utf-8")
        return 4
    if not baseline["interesting"]:
        reducer.log("BASELINE-NOT-RED inside reducer: mechanism C stop")
        (artifact_dir / "report.txt").write_text("BASELINE-NOT-RED\n", encoding="utf-8")
        return 2

    # ---- S1: delete unrelated code, keep the two target cases red
    after_s1 = reducer.ddmin(
        chunks, lambda chunk: not chunk.fixed and chunk.kind != "include", "S1")
    reducer.log(f"S1 done: {len(chunks)} -> {len(after_s1)} chunks ({budget.status()})")

    # ---- S2: include minimization
    includes_before = sum(chunk.kind == "include" for chunk in after_s1)
    after_s2 = reducer.ddmin(after_s1, lambda chunk: chunk.kind == "include", "S2")
    reducer.log(f"S2 done: includes {includes_before} -> {sum(c.kind == 'include' for c in after_s2)} ({budget.status()})")

    # ---- S3: classify remaining adm/local headers; attempt self-contained TU
    header_report: list[str] = []
    final_chunks = list(after_s2)
    for index, chunk in enumerate(final_chunks):
        if chunk.kind != "include":
            continue
        header = chunk.text.strip()
        if "adm/" not in header and '"' not in header:
            continue
        trial = [item for i, item in enumerate(final_chunks) if i != index]
        result = reducer.evaluate(Reducer.assemble(trial), f"S3-header-{index:03d}")
        verdict = ("REMOVABLE (still red)" if result["interesting"] else
                   "COMPILE-REQUIRED (decl/definition needed)" if not result["compile_ok"] else
                   "TRIGGER-REQUIRED (removal turns green)")
        header_report.append(f"{header}: {verdict}"); reducer.log(f"S3 {header}: {verdict}")
        if result["interesting"]:
            final_chunks = trial
    final_text = Reducer.assemble(final_chunks)
    remaining_adm = [c.text.strip() for c in final_chunks
                     if c.kind == "include" and ("adm/" in c.text or '"' in c.text)]
    self_contained = not remaining_adm
    reducer.log(f"S3 done: self_contained={self_contained} remaining_adm={remaining_adm}")

    # ---- (S4) plain-main attempt only when the TU is self-contained.
    s4_text = final_text
    s4_status = "SKIPPED (S3 not self-contained)"
    if self_contained and "#include <gtest/gtest.h>" in final_text:
        reducer.log("S4: gtest removal attempted")
        s4_status = "ATTEMPTED (see S4.compile/run log)"
        # A minimal harness: TEST(a,b) -> static function; EXPECT_* record failures and
        # print the pinned signature so the same red criterion remains observable.
        shim = r'''
#include <cstdio>
namespace diag_harness {
inline int failures = 0;
inline void fail(const char* expr, const char* file, int line) {
  ++failures;
  std::printf("%s:%d: Failure: %s\n", file, line, expr);
}
}
#define DIAG_CONCAT_IMPL(a,b) a##b
#define DIAG_CONCAT(a,b) DIAG_CONCAT_IMPL(a,b)
#define TEST(suite, name) static void DIAG_CONCAT(suite, _##name)()
#define EXPECT_LT(a,b) do { if (!((a) < (b))) diag_harness::fail("EXPECT_LT", __FILE__, __LINE__); } while (0)
#define EXPECT_GT(a,b) do { if (!((a) > (b))) diag_harness::fail("EXPECT_GT", __FILE__, __LINE__); } while (0)
#define EXPECT_EQ(a,b) do { if (!((a) == (b))) diag_harness::fail("EXPECT_EQ", __FILE__, __LINE__); } while (0)
#define ASSERT_TRUE(a) do { if (!(a)) diag_harness::fail("ASSERT_TRUE", __FILE__, __LINE__); } while (0)
#define ASSERT_EQ(a,b) EXPECT_EQ(a,b)
'''
        plain = final_text.replace("#include <gtest/gtest.h>", shim)
        target_names = []
        for name in TARGET_TESTS:
            suite, case = name.split(".")
            target_names.append(f"DIAG_CONCAT({suite}, _{case})")
        plain += "\nint main() {\n" + "".join(f"  {fn}();\n" for fn in target_names)
        plain += ("  std::printf(\"plain-main failures=%d\\n\", diag_harness::failures);\n"
                  "  return diag_harness::failures == 0 ? 0 : 1;\n}\n")
        s4_result = reducer.evaluate(plain, "S4-plain-main", count=False)
        s4_status = (f"compile_rc={s4_result['compile_rc']} run_rc={s4_result['run_rc']} "
                     f"red={s4_result['interesting']}")
        reducer.log(f"S4 result: {s4_status}")
        # Our plain-main red criterion is the failure count, not gtest's FAILED lines.
        plain_red = (s4_result["compile_ok"] and s4_result["run_rc"] not in (None, 0))
        if plain_red:
            s4_text = plain

    mre_text = s4_text
    mre_path = artifact_dir / "mre.cpp"
    mre_path.write_text(mre_text, encoding="utf-8")

    # ---- sanitizer gate on final MRE
    san_env = dict(os.environ)
    san_env["ASAN_OPTIONS"] = "alloc_dealloc_mismatch=0:detect_leaks=0"
    san_env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=0"
    san_result = reducer.evaluate(
        mre_text, "sanitizer",
        extra_flags=["-O1", "-g", "-fno-omit-frame-pointer",
                     "-fsanitize=address,undefined"],
        link_extra=["-fsanitize=address,undefined"],
        run_env=san_env, count=False)
    san_hits = SANITIZER_ERROR_RE.findall(san_result["output"])
    san_clean = san_result["compile_ok"] and not san_hits
    reducer.log(f"sanitizer gate: compile_ok={san_result['compile_ok']} "
                f"hits={len(san_hits)} clean={san_clean}")

    # ---- discrimination matrix
    matrix_lines: list[str] = []
    matrix_cases = [("baseline -O3", [], None)] + [
        (flag, [flag], None) for flag in
        ("-O0", "-O1", "-O2", "-fno-tree-slp-vectorize", "-fno-tree-vectorize",
         "-march=x86-64-v2", "-march=x86-64-v3")]
    matrix_cases += [(f"g++-{v} -O3", [], path) for v in ("12", "13", "14")
                     if (path := shutil.which(f"g++-{v}"))]
    for label, flags, compiler in matrix_cases:
        result = reducer.evaluate(mre_text, "matrix-" + re.sub(r"[^a-zA-Z0-9]+", "-", label).strip("-"),
                                  extra_flags=flags, compiler=compiler, count=False)
        verdict = ("RED" if result["interesting"] else
                   "BUILD-FAIL" if not result["compile_ok"] else "GREEN")
        matrix_lines.append(msg := f"{label}: {verdict} (rc={result['run_rc']})"); reducer.log("matrix: " + msg)

    # ---- vect dump key lines
    # Round-2 defect: reusing the full compile command kept -MT/-MF/-fmodule-mapper, so the
    # dump compile failed (rc=1) and the only file was a dependency .d.  Strip dependency
    # and module flags, keep the exact -O3/-std codegen flags, then scan every dump file.
    dump_dir = artifact_dir / "vect-dump"; dump_dir.mkdir(parents=True, exist_ok=True)
    for stale in list(dump_dir.iterdir()):
        if stale.is_file():
            stale.unlink()
    dump_source = ctx.variant_dir / "diag-gcc15-vect-dump.cpp"
    dump_source.write_text(mre_text, encoding="utf-8")
    dump_compile: list[str] = []
    tokens = list(ctx.compile_args)
    index = 0
    while index < len(tokens):
        token = str(tokens[index])
        if token in ("-MT", "-MF"):
            index += 2
            continue
        if token.startswith(("-fmodule", "-fdeps-format")) or token in ("-MD", "-MMD"):
            index += 1
            continue
        if token == "-o":
            dump_compile.extend(["-fdump-tree-vect-details", "-o", str(dump_dir / "mre.o")])
            index += 2
            continue
        dump_compile.append(str(dump_source) if token == str(ctx.source) else token)
        index += 1
    try:
        dump_run = reducer.run(dump_compile, dump_dir, timeout=300)
    finally:
        dump_source.unlink(missing_ok=True)
    (artifact_dir / "vect-dump.compile.log").write_text(
        dump_run.stdout + dump_run.stderr, encoding="utf-8", errors="replace")
    vect_lines: list[str] = []
    for dump_file in sorted(dump_dir.iterdir()):
        if not dump_file.is_file() or dump_file.name == "mre.o":
            continue
        for line in dump_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if re.search(r"vectoriz|SLP|vect_|not vectorized|complex", line, re.I):
                vect_lines.append(f"{dump_file.name}: {line.strip()}")
    vect_lines = vect_lines[:120]
    reducer.log(f"vect dump: rc={dump_run.returncode} key_lines={len(vect_lines)} "
                f"(files={[p.name for p in sorted(dump_dir.iterdir())]})")

    # ---- final report; MRE full text goes to the job log verbatim
    report = [
        "=== GCC15 CI MRE reduction report ===",
        f"budget: {budget.status()}",
        f"baseline: interesting={baseline['interesting']} run_rc={baseline['run_rc']}",
        f"S1 chunks: {len(chunks)} -> {len(after_s1)}",
        f"S2 includes: {includes_before} -> {sum(c.kind == 'include' for c in after_s2)}",
        "S3 header classification:",
        *[f"  {line}" for line in header_report],
        f"S3 self_contained={self_contained} remaining_adm={remaining_adm}",
        f"S4: {s4_status}",
        f"sanitizer: clean={san_clean} hits={len(san_hits)}",
        "discrimination matrix:",
        *[f"  {line}" for line in matrix_lines],
        "vect dump key lines (up to 120):",
        *[f"  {line}" for line in vect_lines],
        "=== MRE FULL TEXT BEGIN ===",
        mre_text.rstrip("\n"),
        "=== MRE FULL TEXT END ===",
    ]
    (artifact_dir / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    (artifact_dir / "matrix.txt").write_text("\n".join(matrix_lines) + "\n", encoding="utf-8")
    (artifact_dir / "sanitizer.txt").write_text(san_result["output"], encoding="utf-8",
                                                errors="replace")
    (artifact_dir / "vect-key-lines.txt").write_text("\n".join(vect_lines) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    return 0 if san_clean else 3


if __name__ == "__main__":
    sys.exit(main())
