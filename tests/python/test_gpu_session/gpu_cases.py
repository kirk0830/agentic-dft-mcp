"""07a GpuSession 验收测试的共享常量 / helper（唯一命名，避免 sibling ``conftest`` 裸名碰撞）。

卡片（``docs/tasks/wave-4/07a-gpu-session.md``）要求**复用既有体系夹具而非重造物理**：Si / 多 k /
SiC / 展宽的输入构造、SCF 收敛门（``SCF_KWARGS`` / ``SIC_SCF_KWARGS`` / ``SMEARING_SIGMA``）、
``ORACLE_TOL`` 与 ``assert_matches_oracle`` 一律取自 T5b 参考环夹具
（``test_session/test_reference/conftest.py``），Si 几何取自 ``test_session/si_fixtures.py``。
本模块只加"怎么起 GPU 轨 Session、跑完怎么收尸、什么时候该 skip"这类测试基础设施。

导入顺序即数值契约：``numpy`` 必须先于 ``adm`` 载入（与 ``test_mpi_session/mpi_scf_cases.py``
同一理由）。

**数值门（ADR-0030 增补 A1 契约 7）**：GPU 的 cupy 归约/FFT 实现与 numpy CPU 归约序不同 ⇒
与 ``run`` oracle **逐位不可达**；全链收敛量按 ``ORACLE_TOL``（1e-8）紧容差对照。
GPU 轨**内部**的 run-to-run 逐位确定性另由 ``test_determinism.py`` 钉住。
"""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np  # noqa: I001  (必须先于 adm；见模块 docstring)

REPO_ROOT = Path(__file__).resolve().parents[3]
_EXTRA_PATHS = (REPO_ROOT / "python", REPO_ROOT / "tests" / "python", REPO_ROOT / "tests" / "python" / "test_session")
for _extra in _EXTRA_PATHS:
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import pytest  # noqa: E402

from adm.scf import enumerate_kpoints, enumerate_planewaves, run  # noqa: E402
from adm.scf.input import prepare_input  # noqa: E402
from adm.scf.planewave_gpu import gpu_available  # noqa: E402
from adm.session import Session, reference_scf  # noqa: E402
from adm.session._gpu.session import GpuSession  # noqa: E402  (cupy 延迟导入，CPU 环境可导入)
from adm.session._gpu.workspace import GpuWorkspace  # noqa: E402
from adm.session._threads import ThreadsSession  # noqa: E402
from si_fixtures import (  # noqa: E402
    SI_CELL_BOHR,
    SI_CUTOFF_HARTREE,
    SI_EXPANSION,
    SI_NBAND,
    si_input,
)
from test_session.test_reference.conftest import (  # noqa: E402  (T5b 权威容差 / 输入 / 对照 helper)
    ORACLE_TOL,
    SCF_KWARGS,
    SIC_SCF_KWARGS,
    SMEARING_SIGMA,
    assert_matches_oracle,
    multik_input,
    sic_input,
)


def gpu_unavailable_reason() -> str | None:
    """GPU 轨不可用的原因（``None`` = 可用）；缺 cupy / 缺设备 / 缺 ``_core`` 一律显式 skip。"""
    if not gpu_available():
        return "cupy 不可导入或无可用的 CUDA 设备 / cuFFT（adm.scf.planewave_gpu.gpu_available()）"
    import adm

    if getattr(adm, "_core", None) is None:
        return "缺 adm._core 扩展：GPU 轨状态枚举须与 binding 同一对象（ADR-0030 增补 A1 契约 2）"
    return None


#: 模块导入期一次探询；测试模块据此挂 ``pytestmark``（无 GPU 时显式 skip，绝不假装通过）。
GPU_SKIP_REASON = gpu_unavailable_reason()
GPU_AVAILABLE = GPU_SKIP_REASON is None
gpu_only = pytest.mark.skipif(not GPU_AVAILABLE, reason=GPU_SKIP_REASON or "")


@contextlib.contextmanager
def gpu_session() -> Iterator[Session]:
    """起一个 ``backend="gpu"`` 的 facade Session，出块无条件 ``clean``（释放 device 驻留）。"""
    problem = gpu_unavailable_reason()
    if problem is not None:
        pytest.skip(problem)
    session = Session(backend="gpu")
    try:
        yield session
    finally:
        if not session.closed:
            session.clean()


#: 验收门覆盖的四个 SCF 案例：名字 → (输入构造, 收敛门, 额外 kwargs)。容差与输入全取自 T5b 夹具。
CASES: dict[str, tuple[object, dict, dict]] = {
    "si-gamma": (si_input, SCF_KWARGS, {}),
    "si-multik": (multik_input, SCF_KWARGS, {}),
    "sic-multispecies": (sic_input, SIC_SCF_KWARGS, {}),
    "si-smearing": (si_input, SCF_KWARGS, {"smearing_sigma": SMEARING_SIGMA}),
}
CASE_NAMES = tuple(CASES)

#: GPU 轨相对 threads 轨允许的**唯一**额外公开方法（显存预算审计，卡外 affordance）。
SURFACE_GAP = frozenset({"residency_bytes"})

_ORACLE: dict[str, dict] = {}
_GPU_REFERENCE: dict[str, dict] = {}


def oracle_result(name: str) -> dict:
    """冻结的 ``run`` oracle（与参考环共用同一份收敛门；进程内缓存一次）。

    显式 ``use_symmetry=False``：参考环 ``reference_scf`` 只有全 MP 网格路径（wave-26 S1 翻转
    driver 默认后不显式关会让 oracle 走 ir-k 与参考环逐 k 形状/轨迹不一致）。
    """
    if name not in _ORACLE:
        builder, kwargs, extra = CASES[name]
        _ORACLE[name] = run(builder(), **kwargs, **extra, use_symmetry=False)
    return _ORACLE[name]


def gpu_reference(name: str) -> dict:
    """GpuSession 上的 ``reference_scf``（跑完 clean，返回 caller-owned plain dict；缓存一次）。"""
    if name not in _GPU_REFERENCE:
        builder, kwargs, extra = CASES[name]
        with gpu_session() as session:
            _GPU_REFERENCE[name] = reference_scf(session, prepare_input(builder()), **kwargs, **extra)
    return _GPU_REFERENCE[name]


def public_surface(cls: type) -> dict[str, object]:
    """类上非下划线开头的公开属性/方法表（方法面同形对照用）。"""
    return {name: getattr(cls, name) for name in dir(cls) if not name.startswith("_")}


def si_setup_args(kmesh: tuple[int, int, int] = (1, 1, 1)) -> tuple[np.ndarray, float, np.ndarray]:
    """Si 体系的 setup 入参 ``(cell, cutoff, k_cart)``：几何取夹具，k 点取 ``adm.scf`` 纯函数。"""
    basis = enumerate_planewaves(SI_CELL_BOHR, SI_CUTOFF_HARTREE)
    kpoints = enumerate_kpoints(list(kmesh), basis["reciprocal"])
    return SI_CELL_BOHR, SI_CUTOFF_HARTREE, np.asarray(kpoints["k_cart"], dtype=np.float64)


__all__ = [
    "CASE_NAMES",
    "CASES",
    "GPU_AVAILABLE",
    "GPU_SKIP_REASON",
    "GpuSession",
    "GpuWorkspace",
    "ORACLE_TOL",
    "SURFACE_GAP",
    "SI_EXPANSION",
    "SI_NBAND",
    "Session",
    "ThreadsSession",
    "assert_matches_oracle",
    "gpu_only",
    "gpu_reference",
    "gpu_session",
    "np",
    "oracle_result",
    "public_surface",
    "si_setup_args",
]
