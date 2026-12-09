"""T5a 填充原语测试包（ADR-0028 §2 包化，原 ``tests/python/test_session/test_staging.py``）。

测试本体按关注点分模块：:mod:`test_band_cache`（kinetic/g_shifted/kb_p/kb_c + k 加权密度）、
:mod:`test_species_tables`（UPF ragged 表 / 形状因子）、:mod:`test_potential`（三势 staging）、
:mod:`test_initial_rho`（原子赝密度初猜）、:mod:`test_positions_charges`（位置/电荷直写）。
共享常量 / helper / module-scope 夹具见包级 :mod:`conftest`，断言 / 容差一字未改。
"""
