"""Python 参考 SCF 流程自测（任务卡 wave-2/03 / wave-2/08 / wave-2/09 / wave-2/12）。

被测：``python/adm/scf/``（numpy 参考 kernels + ``run_scf`` 驱动，ADR-0017 step2/3）。

期望值来源（不是实现自证）：
- ``j₀``/``j₁`` 与傅里叶变换：解析积分（Gaussian 的 ``∫r²Ve^{-αr²}j₀`` 闭式）；
- 局域势小 ``G`` 极限：裸库仑 ``−4πZ/(ΩG²)``（wave-2/09 的长尾扣除判据）；
- Ewald 离子-离子能：教科书 Madelung 常数（见 ``test_ewald.py``）；
- LDA-PZ：Perdew-Zunger 1981 的教科书公式，在测试里独立重写一遍再对比；
- FFT 归一化：``ρ(G) = (1/Ω)∫ρe^{-iG·r}dr`` 的定义（单平面波的密度必须均匀）；
- Si 金刚石 SCF：断言"电荷守恒 + 能量各项装配 + 量级"；Gamma-only + 固定整数占据在
  wave-2/12 修好 KB 结构因子（``S(G−G')`` 逐原子）后**有**自洽解（12 步收敛，见 §7.0 记录）；
- NLCC：``N_eff = 4π∫r²ρ_c dr = 1.697610``（wave-0/09 净化事实，有效部分芯设计值，
  **不是** 10），峰值 ρ_c(0) ≈ 0.539 Bohr⁻³（远低于真实全芯的 ~699）。

自洽性（wave-2/12）：wave-2/09 曾观察到"Gamma 点价带 5 个能级（多出一个 ~94% 纯 ``G=0`` 的
A1 态）而只占据 4 个带 ⇒ 密度在对称等价的解之间轮转、``drho`` 停在 ~2.5e-2"的极限环，
其根因已定位为 ``kb.py`` 把多原子 KB 算符写成 ``S(G)S*(G')``（跨原子干涉 + 秩塌缩，见
``docs/tasks/wave-2/11-report-spectrum-rootcause.md``）。修复后价带正好 4 个态、固定占据与
展宽两条路径都自洽收敛，故本文件对 Si SCF 也断言收敛。

运行（abk-py 环境）：
    micromamba run -n abk-py python -m pytest tests/python/test_scf.py
"""
