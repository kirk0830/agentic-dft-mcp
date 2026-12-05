"""abk 包与 `_core` 扩展的装配（wave-2/01，ADR-0014）。

验证语义目录 → Python 子模块的映射，以及 `import abk.core` 这类按包路径的导入方式
（子模块由 C++ 侧 def_submodule 创建，再由 python/abk/__init__.py 登记进 sys.modules）。
另含 wave-2/05 回归：扩展缺失时纯 Python 子模块（abk.io）仍可导入（ADR-0017）。
"""

import shutil
import subprocess
import sys
from pathlib import Path

import abk
import abk.core
import abk.geometry
import abk.parallel
import abk.pw

import pytest

SUBMODULES = ("core", "geometry", "parallel", "pw")


def test_kernel_name_comes_from_the_cpp_library():
    assert abk.kernel_name == "abacus-kernel"


def test_extension_module_is_inside_the_package():
    assert abk._core.__name__ == "abk._core"


@pytest.mark.parametrize("name", SUBMODULES)
def test_submodule_is_registered_in_sys_modules(name):
    module = getattr(abk, name)
    assert sys.modules[f"abk.{name}"] is module
    assert module.__name__ == f"abk._core.{name}"
    assert module.__doc__


@pytest.mark.parametrize("name", SUBMODULES)
def test_submodule_is_importable_by_its_package_path(name):
    # 子进程里只写 `import abk.<name>`（不先 import abk），验证包语义真的成立。
    python_dir = str(Path(abk.__file__).resolve().parent.parent)
    script = f"import abk.{name} as sub; print(sub.__name__)"
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        cwd=python_dir,
        env={"PYTHONPATH": python_dir},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"abk._core.{name}"


def test_core_extension_does_not_own_the_io_layer():
    # 边界：UPF 解析属 wave-2/02，落在 python/abk/io，不由 _core 扩展提供。
    assert not hasattr(abk._core, "io")


def test_pure_python_layer_imports_without_the_extension(tmp_path):
    # wave-2/05 回归（ADR-0017 Python-first）：扩展未构建时 abk.io 必须照样可导入，
    # 只有 abk.core/geometry/parallel/pw/kernel_name 才报 ImportError。
    package = Path(abk.__file__).resolve().parent
    sandbox = tmp_path / "python"
    shutil.copytree(
        package,
        sandbox / "abk",
        ignore=shutil.ignore_patterns("_core*.so", "__pycache__"),
    )
    script = "\n".join(
        [
            "import abk",
            "from abk.io import read_upf",
            "assert abk._core is None",
            "assert read_upf.__name__ == 'read_upf'",
            "assert abk.__all__ == []",
            "try:",
            "    abk.core",
            "except ImportError as err:",
            "    assert 'abk._core' in str(err)",
            "else:",
            "    raise AssertionError('缺少扩展时 abk.core 必须报 ImportError')",
            "print('ok')",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env={"PYTHONPATH": str(sandbox)},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
