"""smearing / 分数占据自测包（ADR-0028 §3：原 ``test_occupation.py`` 按关注点包化）。

只作 pytest 采集的包边界，不承载夹具或测试（夹具在 :mod:`conftest`，测试在
:mod:`test_kernel` / :mod:`test_scf_smearing`）。
"""
