"""T5b 参考 SCF 环测试包（ADR-0028 §2 包化）。

测试本体按关注点分模块：:mod:`test_oracle_match`（G2：Si Γ 完整环对 ``run_scf`` oracle + 轨迹）、
:mod:`test_multik_multispecies`（G3：Si 2×2×2 非 Γ + SiC 多物种 + KB 秩护栏）、
:mod:`test_smearing`（G4：σ>0 Mermin 自由能）、:mod:`test_primitive_independence`
（G5：零拷消费 + 绕过参考环逐轮调原语达同一收敛）。共享输入构造 / oracle 夹具 / 对照 helper 见
包级 :mod:`conftest`。
"""
