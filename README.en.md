# agentic-dft-mcp (`adm`)

> Bringing intelligence into DFT engine.

[![version](https://img.shields.io/github/v/tag/kirk0830/agentic-dft-mcp?label=version&sort=semver)](https://github.com/kirk0830/agentic-dft-mcp/tags)
[![CI](https://github.com/kirk0830/agentic-dft-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/kirk0830/agentic-dft-mcp/actions/workflows/ci.yml)

[中文](README.md) | **English**

We have all been wondering: what does the arrival of the AI-coding era mean for tool development
in computational chemistry and condensed matter physics?

From three or four decades ago to today, the birth of a computational chemistry code has required
generation after generation of scholars and engineers who understood quantum chemistry, condensed
matter physics, applied mathematics, and software engineering all at once — falling over one another
to turn formulas, line by line, into running code. And now: has the precious knowledge once buried
in every one of those minds ceased to matter? While AI liberates human labor, does it also dissolve
all meaning attached to coding? Carrying this question, we have asked again and again: where, exactly,
is the future headed?

But the waves wash away the sand, and the gold remains. Nobody feels that mathematical libraries —
fftw, blas, scalapack — have lost their value in the AI era; they simply continue to exist in a
different form: as the ground beneath the feet of things one level higher. This is precisely the
inspiration we drew from the relationship between AI/agents and skills/harnesses: the two assist and
compete with each other as they evolve; ever stronger AI gives birth to skills and harnesses at ever
higher levels of abstraction, and those higher abstractions in turn feed back into stronger AI. This
shape of continuous co-evolution may well be one of the forms of existence that truly matter in the
future.

Guided by this thought, we did something small, but with a very clear direction: **we opened up the
internal flow scheduling of DFT software**. No longer does a hard-coded loop decide alone what each
step should do. Instead, through context injection — every computation's return value carries its own
physical semantics, units, provenance, and the affordances of "what can be done next" — we hand more
degrees of freedom to AI, letting it use its own coding ability at deeper places, giving the DFT machine a more intelligent orchestration. Thus the curtain rises on the
agentic-dft-mcp project.

> All of us will find our value anew in the AI era — that value lies not in the present,
> but in the ever-evolving future. This time, we bring intelligence to DFT,
> and let the DFT engine begin to evolve.

## 1. The name: adm, which is also Adam

`adm` is the three initials of **a**gentic-**d**ft-**m**cp; it also reads like **Adam — the first
human**.

The pun is not meaningless decoration. Agentic DFT is the first attempt to make the **running process of DFT
itself** truly intelligent: not wrapping an existing DFT code in an AI shell (with the same
hard-coded loop inside), but letting the agent become the DFT engine itself
(**agent-as-dft-engine**). "The first human" is a birth narrative — from "the program is the engine"
to "the agent is the engine", the running process of DFT has, for the first time, an orchestrator
that genuinely understands physics. To put it romantically: every SCF convergence can be a
performance improvised and woven by an intelligent agent.

- Repository / product name: `agentic-dft-mcp` (the console script shares the name; the repo name is unchanged)
- Python package: `adm` (`import adm`; on the C++ side: `adm._core`, `adm_kernel`, `adm_compute_server`)
- MCP server self-reported identity: `adm-scf` (version `0.1.0`)

## 2. The agent is the DFT engine

The v0.1.0 server exposes only **primitives** — there is no "run the whole SCF in one click" black
box. `run` in this repository is merely a frozen reference implementation (oracle), not a product
entry point. SCF is decomposed into one tool per step — diagonalization, density, potential,
occupation, mixing, convergence check — and the agent, drawing on its own computational chemistry
knowledge, strings them together round by round, personally.

What makes the primitives orchestrable by an agent is that every return value is **self-describing**:

| Element | Content |
|---|---|
| Physical semantics | `quantity` / `symbol` / `physical_description` (reference frame, spin channel, k-point, normalization conventions) |
| Format | `format.dtype/shape/layout/normalization` + `units` |
| Context & provenance | `context.session_id/backend/scf_step/kpoint` + `provenance.tool/inputs` |
| Affordances | `affordances[]`: the **legal physical operations** available next for this data (tool name + physical rationale) |
| Handles | `handles{}`: large arrays return only `buf://session/<id>/<field>`; the agent passes handles back as arguments |

Small arrays (≤ 4096 elements — eigenvalues, occupations, forces, small matrices) are inlined
directly; fields with tens of thousands of numbers never travel through JSON. Failure is not an
exception but **isomorphic** metadata (`error.code` + `affordances`), so the agent need not write a
separate branch just to diagnose errors.

Very large arrays additionally have a **zero-disk bulk channel**: `inspect_field(transport="shm")`
returns a `transport` descriptor, and the agent uses `adm.bulk_transport.attach_export` to map it
zero-copy in its own process (`/dev/shm`, owner-only); for write-back, `push_field` accepts
`{"shm": <segment name>}` or `{"socket": true}` (a unix socket fallback with a one-shot token).
When shm cannot fit or is unavailable, the channel automatically falls back to socket based on the
size budget; if neither is available it surfaces an explicit `error.code` — the 4096 threshold and
the tool surface both stay unchanged.

**The division of labor is clear**: physical guardrails (conservation, convergence criteria,
GPU/memory budgets, unit conventions) are enforced by the kernel — the agent cannot improvise
physics. But the **freedom of orchestration** belongs entirely to the agent: ordering, whether to
re-fetch a view, which path to take, when to insert a diagnostic — none of these are decided by the
program on its behalf anymore.

### A concrete example: mixing is no longer hard-coded

Traditional DFT codes hard-code the mixing scheme (Pulay is this, history depth is this, damping
coefficient is this). Here, `mix_rho` is a primitive, and the mixing strategy is the agent's
**choice**: reading the convergence diagnostics returned by `calc_drho` / `check_rho_e_conv`
(residual norm, oscillating or monotone), it can switch to linear mixing this generation for
stability, switch to Pulay the next for acceleration, tune the history depth, adjust damping, even
compose more elaborate strategies — or go back, re-fetch the density view, and then decide. Smearing,
k-point sampling, warm starts (the reuse criterion of `solve_warm`) work the same way: all the roads
are there; which one to walk is decided by the party that understands the physics.

This is what "infinite possibilities" looks like in concrete form.

## 3. Installation and configuration

### 3.1 Prerequisites: three micromamba environments and a C++ dependency pseudo-root

The existing local layout (environment names are historical legacy; the package name is now `adm`):

| Environment | Python | Purpose | Key packages |
|---|---|---|---|
| `abk-gpu` | 3.12 | MCP server / e2e / GPU track | `numpy`, `mcp`, `pydantic`, `msgpack`, `cupy` |
| `abk-py` | 3.15 | Pure-Python numerical tests | `numpy`, `msgpack` |
| `abk-mpi` | — | MPI track runtime | `openmpi`, `msgpack` |

C++ runtime dependencies (FFTW / OpenBLAS / LAPACK / OpenMPI / libxc / msgpack-cxx / GoogleTest) are
installed in the conda env `$HOME/data/micromamba/envs/adm-deps` (`ADM_DEPS_ROOT` defaults to it).
Build tools (cmake/ninja/clang-format/clang-tidy) come from the standalone build-tool prefix
`$HOME/soft/abk-deps/usr`, not from runtime dependencies. Python dependencies use domestic mirrors
only (TUNA `https://pypi.tuna.tsinghua.edu.cn/simple`).

### 3.2 Build the C++ bindings (build first, then install the package)

```bash
cd /home/huangyike/devel/agentic-dft-mcp
P=$HOME/data/micromamba/envs/adm-deps
export PATH=$HOME/soft/abk-deps/usr/bin:$PATH   # build-tool prefix (cmake/ninja), not runtime deps
export LD_LIBRARY_PATH=$P/lib:$LD_LIBRARY_PATH
export CMAKE_PREFIX_PATH=$P
# pybind11 and the Python interpreter come from the abk-py environment (or equivalent)
export CONDA_PREFIX=$HOME/data/micromamba/envs/abk-py

cmake -S . -B build-py -DADM_HAS_MPI=OFF -DADM_BUILD_PYTHON=ON -G Ninja
cmake --build build-py          # artifact: python/adm/_core.cpython-<abi>-<platform>.so
```

The extension is an **optional acceleration surface**: without it, the pure-Python submodules
(`adm.io` / `adm.mcp` / the numpy reference paths of `adm.scf`) import as usual; only access to
`adm.core/geometry/parallel/pw` raises `ImportError`.

### 3.3 Install the package (editable, TUNA)

```bash
~/data/micromamba/envs/abk-gpu/bin/python -m pip install \
  -i https://pypi.tuna.tsinghua.edu.cn/simple -e '.[mcp,rpc]'
# yields the console script: ~/data/micromamba/envs/abk-gpu/bin/agentic-dft-mcp
```

`numpy` is a hard dependency (Python orchestration + numpy reference kernels); `mcp`/`pydantic` come
via the `[mcp]` extra and `msgpack` via the `[rpc]` extra. On this machine `abk-gpu` already has
these packages, so a plain `-e .` without extras works as well.

### 3.4 Three compute backends

`init_session(backend=...)` selects the track; **a single server process can serve sessions on all
three tracks simultaneously** (no split into multiple servers).

- **threads (default, single-process multi-threaded)**: `init_session(backend="threads", n_threads=N)`;
  no extra environment variables beyond `PYTHONPATH` when running from the source tree.
- **mpi (pure-socket client ↔ C++ SPMD compute subprocess)**: the client side has **zero MPI**; the
  server launches `mpirun -n P adm_compute_server` itself, and Python only sends RPC. Build the
  server first:

  ```bash
  P=$HOME/data/micromamba/envs/adm-deps
  export PATH=$HOME/soft/abk-deps/usr/bin:$PATH   # build-tool prefix (cmake/ninja), not runtime deps
  export LD_LIBRARY_PATH=$P/lib:$LD_LIBRARY_PATH
  export OPAL_PREFIX=$P
  export CMAKE_PREFIX_PATH=$P
  cmake -S . -B build-server -G Ninja -DADM_HAS_MPI=ON -DADM_BUILD_SERVER=ON
  cmake --build build-server      # artifact: build-server/server/adm_compute_server
  ```

  The binary location can be overridden with `ADM_SERVER_BIN`; the default rank count with
  `ADM_MPI_RANKS`. When `msgpack` / the binary / `mpirun` is missing, the mpi track is **explicitly
  unavailable** (error metadata points the way) — no silent degradation.
- **gpu (cupy residency; cuSOLVER via pip-installed CUDA wheels)**:

  ```bash
  NV=~/data/micromamba/envs/abk-gpu/lib/python3.12/site-packages/nvidia
  export CUDA_PATH=~/data/cuda12-pyroot
  export LD_LIBRARY_PATH=$NV/cusolver/lib:$NV/cusparse/lib:$NV/curand/lib:$NV/cublas/lib:$CUDA_PATH/lib64:$LD_LIBRARY_PATH
  ```

  Residency is reported in `session_status` under `diagnostics.residency_bytes` (8 GB of VRAM;
  chunking / grouping is the agent's responsibility). The C libxc location can be set explicitly
  with `ADM_LIBXC_PATH`.

All three tracks share **the same Python orchestration and the same set of primitive names and
signatures** (switching backends across tracks requires no orchestration changes).

### 3.5 Start the server and let the agent connect

The MCP client needs only a single `command` (stdio; no port, zero MPI on the client):

```json
{
  "mcpServers": {
    "adm-scf": {
      "command": "/home/huangyike/data/micromamba/envs/abk-gpu/bin/agentic-dft-mcp",
      "args": []
    }
  }
}
```

Without installing the package, the source tree runs directly (equivalent entry):

```bash
cd /home/huangyike/devel/agentic-dft-mcp
PYTHONPATH=python ~/data/micromamba/envs/abk-gpu/bin/python -m adm.mcp          # default stdio
PYTHONPATH=python ~/data/micromamba/envs/abk-gpu/bin/python -m adm.mcp stdio    # explicit transport
```

### 3.6 The tool surface (49 tools)

| Family | Count | Tools |
|---|---|---|
| Session management & allocation | 12 | `init_session` `list_sessions` `session_status` `setup` `clean` `close` `allocate_eigensolve` `allocate_kb` `allocate_rho` `allocate_potential` `allocate_forces` `allocate_stress` |
| Operator expression (session state) | 1 | `edit_operator_expression` (`op=add/remove/reset`; additions only, lazy: the next `hpsi` evaluates it; only `reset` back to the default expression is bitwise). `kind="custom"` with a contract declaration plugs in agent-written operators: **code never enters the server** — two-round `hpsi` (first call exports the declared operands and returns `awaiting_custom_contribution`; the agent computes the contribution in its own process and submits it via `custom_contribution=`). Adding `structure="g_diagonal"` + `table` to the contract declares a **structured fast path** (`table(G)·ψ`, executed server-side in a single round: no awaiting, no client round-trip) |
| Setup preparation (sessionless) | 6 | `read_upf` `make_mp_kmesh` `generate_gbas_k` `estimate_nbands` `calc_vnn` `calc_symmetry_ops` |
| Hot kernels | 10 | `eigensolve` `hpsi` `rayleigh_ritz` `accept_wfc` `rho_from_wfc` `potential_grid` `grid_to_g` `g_to_grid` `forces` `calc_stress` |
| Non-hot numerics | 14 | `calc_occupation` `accumulate_rho` `calc_energy` `calc_drho` `check_rho_e_conv` `mix_rho` `init_wfc` `solve_warm` `init_rho_from_atomic` `init_kbproj_vloc_core_tables` `init_gplusk_ekin_kb` `calc_vh_vloc_vxc` `set_positions_charges` `symmetrize_rho_g` |
| Data plane | 2 | `inspect_field` `push_field` (30 views + 20 write entry points folded here, parameterized by field name) |
| Performance sanity | 1 | `performance_report` (per-primitive / per-operator-term call counts and timings, transport bytes/channel mix, two-round split of custom terms, hot ranking and corrective suggestions; read-only, `reset` clears metering only) |
| Skills / validation | 3 | `run_to_convergence` (optional wrapper around `reference_scf`) `validate_forces_fd` `validate_stress_fd` |

**Not exposed**: `run` (frozen oracle, not a product entry), `fill_forces_staging` (composite
internalized), the 21 scalar properties (merged into `session_status`).
Tool descriptions are **generated** from primitive docstrings + affordance rationales (single source).

**Performance sanity** (a performance-truth oracle: measure first, then fix): every tool return carries
`cost.wall_ms` (the GPU track additionally reports CUDA-event-measured `device_ms`), and
`performance_report` mechanically aggregates those measurements into "which step is expensive, and
where" — the agent reads the numbers and picks the correction (declare a structured fast path,
solidify a hot primitive, batch transport) instead of relying on prompt-level self-awareness.

## 4. This is an early version

**Covered** (the SCF loop of PW-KS-DFT): `nspin ∈ {1,2}` (collinear spin) / LDA-PZ and PBE /
norm-conserving pseudopotentials (NCPP, with NLCC as XC input) / **any number of species** /
no ir-k folding yet (reciprocal-space density symmetrization is available via `symmetrize_rho_g`);
units are Bohr and Hartree throughout (energy Hartree, forces Hartree/Bohr,
stress Hartree/Bohr³).

**v0.1.0 release-gate measurements** (2026-12-10, `abk-gpu` + `abk-py`):

| Gate | Result |
|---|---|
| Agent-style round-by-round primitive SCF (Si diamond, Γ-only) vs `reference_scf` | Energy / free energy / entropy / forces / eigenvalues / occupations / per-generation trajectory agree within 1e-8 |
| Skill path `run_to_convergence`, same configuration | Same converged quantities (identical iteration count) |
| threads / gpu / mpi, all three tracks | Each runs the same configuration; the mpi track runs for real through MCP, energy vs the threads reference within 1e-8 |
| `calc_stress` through MCP vs the FD harness | Diagonal components differ from the full-SCF energy-strain derivative by ~4e-9 Hartree/Bohr³ (tolerance 1e-3) |
| `pip install -e .` + entry-point stdio handshake | `tools/list`: 49 names verbatim identical to the registry; `server_info = adm-scf/0.1.0` |

**Stress-completeness measurements** (wave-7, 2026-12-11): analytic stress covers
**multi-species × collinear spin × GGA**, verified through MCP on all three tracks
(threads/GPU/MPI) — reference leg 15/15 within 1e-12; full-SCF energy-strain finite-difference leg:
multi-species LDA 9.0e-5 / spin LDA 1.2e-10 / GGA 3.1e-7 / spin GGA 3.1e-7 Hartree/Bohr³
(tolerance 1e-3). The multi-species × GGA FD cell is noted as missing, limited by a single PBE
pseudopotential dataset (a state-level two-species representation already covers orthogonality).

**Later versions**: code-structure consolidation (this repository is still in the
early stage of a from-scratch rewrite; interfaces settle before implementations), high-performance
engineering (GPU k-point stream parallelism, profiling-driven optimization, worker hard-crash
semantics), erf smooth cutoff, and ir-k folding (reduction of the symmetrized density/forces).

The complete changelog lives in [`CHANGELOG.md`](CHANGELOG.md); this document promises only what
has actually been run.

## 5. Acknowledgment

adm v0.1.0 was completed entirely with the support of the Qoder open-source support program.

## 6. Documentation map

| Topic | File |
|---|---|
| Changelog | [`CHANGELOG.md`](CHANGELOG.md) |
| Development rules | [`RULES.md`](RULES.md), [`AGENTS.md`](AGENTS.md) |
| Masked range-separation guide (atom-centered operators) | [`docs/range-separated-operators.md`](docs/range-separated-operators.md) |
| PW cross-ion-step warm-start & extrapolation orchestration guide, fixed cell (in Chinese) | [`docs/pw-ion-step-warm-start.md`](docs/pw-ion-step-warm-start.md) |