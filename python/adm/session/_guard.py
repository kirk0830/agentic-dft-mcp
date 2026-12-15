"""面向用户的守卫措辞（三 backend 共用，16c-4c 项2）。

为什么单独一层：C++ 侧的消息与 assert 文案是**内部帧名/内部方法名**（生命周期帧 ``PREPARE_STRESS``、
pybind 断言 ``stress 原语须先 prepare_stress``），而 Python 公开面早就改名为 ``allocate_stress``
（ADR-0042 D3）。C++ 消息本体与数值核一律不动（硬门），故在 Python 边界做**一次性转译**：
调用方看到的永远是 ``allocate_*`` / ``stress_*`` 这一套公开名，内部帧名不外露。

两类消费：
- :func:`guard_message` —— 转译 server 回传的拒绝消息（MPI 轨的 ``RpcStatusError.message``）。
- :func:`require_stress` —— 七分项原语的**前置**守卫（threads 轨用它拦住 C++ pybind assert，
  使 ``prepare_stress`` 这类原文根本没机会出现）。
"""

from __future__ import annotations

#: 内部帧名 / op 名 → 公开原语名。**顺序即优先级**：长键先替换（``PREPARE_STRESS`` 先于
#: ``PREPARE_*``，``STRESS_KINETIC`` 先于 ``STRESS``），否则短键会把长键切碎。
_TOKEN_WORDING: tuple[tuple[str, str], ...] = (
    ("PREPARE_STRESS", "allocate_stress"),
    ("PREPARE_EIGENSOLVE", "allocate_eigensolve"),
    ("PREPARE_FORCES", "allocate_forces"),
    ("PREPARE_POTENTIAL", "allocate_potential"),
    ("PREPARE_RHO", "allocate_rho"),
    ("PREPARE_KB_PWPROJ", "prepare_kb_from_pwproj"),
    ("PREPARE_PWPROJ", "allocate_pwproj"),
    ("PREPARE_KB", "allocate_kb"),
    ("PREPARE_*", "allocate_*"),
    ("KB_FROM_PWPROJ", "kb_from_pwproj"),
    ("SETUP", "setup"),
    ("STRESS_KINETIC", "stress_kinetic"),
    ("STRESS_NONLOCAL", "stress_nonlocal"),
    ("STRESS_XC_SPIN", "stress_xc_spin"),
    ("STRESS_GGA_FLUX", "stress_gga_flux"),
    ("STRESS_FLUX_SPIN", "stress_flux_spin"),
    ("STRESS_HARTREE", "stress_hartree"),
    ("STRESS_XC", "stress_xc"),
    ("STRESS_LOCAL", "stress_local"),
    ("STRESS_NLCC", "stress_nlcc"),
    ("STRESS_EWALD", "stress_ewald"),
    ("STRESS", "stress"),
)

#: 未 ``allocate_stress`` 时的统一前置说明（七 op 共用，只换 op 名）。
_NOT_READY = (
    "{name} 须在 setup + allocate_eigensolve / allocate_kb / allocate_forces + "
    "allocate_stress(alpha) 之后调用（应力 staging 未预分配）"
)


def guard_message(message: str, name: str | None = None) -> str:
    """把内部帧名/op 名换成公开原语名。

    ``name``（可选）是当前调用的公开方法名：server 对四个**全局**应力项只回通用令牌 ``STRESS``
    （一个 dispatch 分支服务四个 op），故由调用方补上精确名字，消息才点得准。
    """
    for frame, public in _TOKEN_WORDING:
        replacement = name if (frame == "STRESS" and name) else public
        message = message.replace(frame, replacement)
    return message


def require_stress(ready: bool, name: str) -> None:
    """七分项原语的前置守卫：staging 未预分配 ⇒ RuntimeError（措辞统一，C++ 原文不外露）。"""
    if not ready:
        raise RuntimeError(_NOT_READY.format(name=name))


#: pwproj F 组径向表来源状态（存于 session 实现对象的私有属性；缺省 = A 路线未登记）。
PWPROJ_TABLE_SOURCE_ATTR = "_pwproj_table_source"
PWPROJ_SOURCE_A_ROUTE = "a_route"
PWPROJ_SOURCE_RESAMPLED = "resampled"

#: 应力径向表消费 F 组时的前置说明（threads 轨；message 点明公开入口 allocate_pwproj）。
_NOT_READY_PWPROJ = (
    "{name} 须先在 setup + allocate_kb + allocate_forces 之后调 allocate_pwproj"
    "（或 init_pwproj_tables；threads 轨应力径向表消费 pwproj F 组）"
)

#: resample 消费拒绝文案（裁决④ pin A 路线；自描述：点名重建 A 路线表的入口）。
_RESAMPLED_REJECTED = (
    "{name} 拒绝消费重采样 pwproj 径向表（init_pwproj_tables(resample_q_max≠None)）："
    "KB 驻留/力/应力 pin A 路线（UPF 原样 rab 网格表）；请先调 "
    "init_pwproj_tables(..., resample_q_max=None) 重建 A 路线表后再调 {name}"
)


def set_pwproj_table_source(session: object, *, resampled: bool) -> None:
    """登记 pwproj F 组径向表来源（session 实现对象私有属性；无全局状态）。"""
    impl = getattr(session, "_impl", session)
    setattr(
        impl,
        PWPROJ_TABLE_SOURCE_ATTR,
        PWPROJ_SOURCE_RESAMPLED if resampled else PWPROJ_SOURCE_A_ROUTE,
    )


def require_pwproj_a_route(session: object, name: str) -> None:
    """threads 消费入口（kb_from_pwproj/forces/stress）拒绝重采样表（A 路线 pin）。"""
    impl = getattr(session, "_impl", session)
    if getattr(impl, PWPROJ_TABLE_SOURCE_ATTR, None) == PWPROJ_SOURCE_RESAMPLED:
        raise RuntimeError(_RESAMPLED_REJECTED.format(name=name))


def require_pwproj_ready(ready: bool, name: str) -> None:
    """threads 应力径向表前置守卫：F 组未备料 ⇒ RuntimeError（措辞用公开入口名）。"""
    if not ready:
        raise RuntimeError(_NOT_READY_PWPROJ.format(name=name))


def require_stress_entry(
    session: object, context: object, name: str, *, needs_pwproj: bool
) -> None:
    """threads 应力入口统一守卫顺序：staging 就绪 → F 组就绪（所需时）→ resample 门。"""
    require_stress(bool(context.stress_ready), name)
    if needs_pwproj:
        require_pwproj_ready(bool(context.pwproj_ready), name)
    require_pwproj_a_route(session, name)
