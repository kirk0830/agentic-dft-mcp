"""26s libxc 版本门：``_library()`` 仅接受 5.x（512B over-allocate 假设仅对 5.x 成立）。"""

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
    libxc._library.cache_clear()
    return fake


def test_library_accepts_major_5(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake(monkeypatch, b"5.2.3")
    try:
        assert libxc._library() is fake
    finally:
        libxc._library.cache_clear()


def test_library_rejects_major_6(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake(monkeypatch, b"6.0.0")
    try:
        with pytest.raises(OSError, match="仅对 5.x 成立") as error:
            libxc._library()
        assert "6.0.0" in str(error.value)
    finally:
        libxc._library.cache_clear()
