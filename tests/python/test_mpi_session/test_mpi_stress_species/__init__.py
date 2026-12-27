"""解析应力多物种 MPI 轨自测包（ADR-0028 §3：原 ``test_mpi_stress_species.py`` 按关注点包化）。

只作 pytest 采集的包边界，不承载夹具或测试（共享常量 / helper / module-scope 夹具在
:mod:`conftest`，测试在 :mod:`test_reference` / :mod:`test_species_slots`）。
"""
