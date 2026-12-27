"""libxc 版本门：``_library()`` 仅接受 7.x（同源对拍契约；ADR-0082 D8 全仓钉 7.2.1）。

``xc_func_alloc`` 堆分配虽已消掉 struct 尺寸耦合，主版本 gate 仍守「Python 与 C++ 落在同一
7.2.1（ADR-0031 决策 1）」这条同源契约：头-库跨主版本混搭是 ABI 踩踏（7.1.0 明言 breaks ABI），
而 Python 侧静默接受另一套泛函数值会让 golden/对拍门失去意义。
"""

from __future__ import annotations

import pytest

from adm.scf import libxc


class _FakeLibrary:
    def __init__(self, version: bytes) -> None:
        self._version = version

    def xc_version_string(self) -> bytes:
        return self._version


def _install_fake(monkeypatch: pytest.MonkeyPatch, version: bytes) -> _FakeLibrary:
    fake = _FakeLibrary(version)
    monkeypatch.setattr(libxc, "library_path", lambda: "libxc-fake.so")
    monkeypatch.setattr(libxc.ctypes, "CDLL", lambda _path: fake)
    monkeypatch.setattr(libxc, "_bind_prototypes", lambda _library: None)
    # 同进程单库登记（D10④，N3b）：先清掉本进程已登记的库路径，假库才不会被判「双库」。
    monkeypatch.setattr(libxc, "_loaded_library_path", None)
    libxc._library.cache_clear()
    return fake


def test_library_accepts_major_7(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake(monkeypatch, b"7.2.1")
    try:
        assert libxc._library() is fake
    finally:
        libxc._library.cache_clear()


@pytest.mark.parametrize("version", [b"5.2.3", b"6.0.0", b"8.0.0"])
def test_library_rejects_other_majors(monkeypatch: pytest.MonkeyPatch, version: bytes) -> None:
    """旧版（5.x，升级前）与其它主版本都必须被拒：只有 7.x 是同源对拍契约的那一份。"""
    _install_fake(monkeypatch, version)
    try:
        with pytest.raises(OSError, match="钉死 libxc 7.x") as error:
            libxc._library()
        assert version.decode() in str(error.value)
    finally:
        libxc._library.cache_clear()
