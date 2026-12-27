"""解析应力自旋 / GGA 参考层自测包（ADR-0028 §3：原 ``test_stress_spin_gga.py`` 按关注点包化）。

只作 pytest 采集的包边界，不承载夹具或测试（共享常量 / 解析 helper 在 :mod:`conftest`，
测试在 :mod:`test_kernels` / :mod:`test_assembly` / :mod:`test_closed_loop`）。
"""
