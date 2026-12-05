"""block Davidson 迭代本征求解器自测包（ADR-0028 §3：原 ``test_davidson.py`` 按关注点包化）。

只作 pytest 采集的包边界，不承载夹具或测试（夹具与小工具在 :mod:`conftest`，测试在
:mod:`test_iteration` / :mod:`test_preconditioner_guard` / :mod:`test_forbid_ng_square` /
:mod:`test_cupy_cross`）。
"""
