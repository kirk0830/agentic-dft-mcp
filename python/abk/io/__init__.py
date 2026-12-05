"""abk.io — 文件格式读写层。

Python 先行（ADR-0017 step2/3）：IO 无营养，留 Python；纯 dict + numpy 输出，
不建框架（ADR-0017 原则）。

- :mod:`abk.io.upf` — UPF v2 赝势读取，见 docs/design/upf-parser.md。
"""

from .upf import UNITS, calc_rho_from_rhoatom, read_upf

__all__ = ["UNITS", "calc_rho_from_rhoatom", "read_upf"]
