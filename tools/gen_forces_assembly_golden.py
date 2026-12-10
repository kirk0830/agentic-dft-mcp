"""生成总力装配 golden（wave-3/16a-5）：参考 = 未修改的 ``adm.scf.forces.calc_forces`` 全网格一次调用。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

frepo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(frepo / "python"))

from adm.io import read_upf  # noqa: E402
from adm.scf import calc_rho_from_core, calc_vloc  # noqa: E402
from adm.scf.forces import (  # noqa: E402
    calc_force_ewald,
    calc_force_local,
    calc_force_nlcc,
    calc_force_nonlocal,
    calc_forces,
)
from adm.scf.planewave import fft_grid_to_g  # noqa: E402

fout = frepo / "tests" / "data" / "forces_assembly"
fpsp_si = frepo / "tests" / "data" / "Si.pz-n-nc.UPF"
fpsp_h = frepo / "tests" / "data" / "H.LDA.UPF"

#: 冻结场中心差分步长（Bohr）与一致性判据（沿用 16a-3 的口径）。
FD_STEP = 1.0e-5
FD_TOLERANCE = 1.0e-6
#: 分项重建 vs 原函数 total 的交叉判据，以及有限模式 FFT 锚。
CROSS_TOLERANCE = 1.0e-10
FFT_ANCHOR_TOLERANCE = 1.0e-12


def mesh_frequencies(count: int) -> np.ndarray:
    """``np.fft.fftfreq(count)*count`` 的整数化：偶数网格 Nyquist 取**负**号。"""
    return np.rint(np.fft.fftfreq(count) * count).astype(int)


def grid_shape(cell: np.ndarray, cutoff_kinetic: float) -> tuple[int, int, int]:
    """与 Python ``enumerate_planewaves`` 同一规则（padded 网格 4·half+1，奇数）。"""
    g_max = np.sqrt(2.0 * cutoff_kinetic)
    half = np.ceil(g_max * np.linalg.norm(cell, axis=1) / (2.0 * np.pi)).astype(int)
    return tuple(int(4 * count + 1) for count in half)


def reciprocal(cell: np.ndarray) -> np.ndarray:
    return 2.0 * np.pi * np.linalg.inv(cell).T


def mesh_triples(shape: tuple[int, int, int]) -> np.ndarray:
    """全网格带符号三元组，Python 展平序（末轴最快）。"""
    axes = [mesh_frequencies(count) for count in shape]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.int64)


def real_space_grid(cell: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """C++ slab 序 ``[iz][iy][ix]`` 展平的笛卡尔格点坐标 (npt, 3)。"""
    nx, ny, nz = shape
    ix = (np.arange(nx) / nx)[None, None, :, None]
    iy = (np.arange(ny) / ny)[None, :, None, None]
    iz = (np.arange(nz) / nz)[:, None, None, None]
    cell_rows = np.asarray(cell, dtype=np.float64)
    grid = ix * cell_rows[0] + iy * cell_rows[1] + iz * cell_rows[2]
    return grid.reshape(-1, 3)


def python_order(values: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """C++ ``[iz][iy][ix]`` 展平 → Python ``[ix][iy][iz]`` 展平。"""
    cube = np.asarray(values, dtype=np.float64).reshape(shape[2], shape[1], shape[0])
    return np.ascontiguousarray(cube.transpose(2, 1, 0)).reshape(-1)


def field_on_grid(points: np.ndarray, wave_vectors: np.ndarray, amplitudes: np.ndarray,
                  base: float) -> np.ndarray:
    """解析周期实场 base + Σ_m A_m cos(G_m·r + φ_m)（G_m 都是网格模式）。"""
    values = np.full(points.shape[0], base, dtype=np.float64)
    for g_row, amplitude in zip(wave_vectors, amplitudes):
        values += amplitude * np.cos(points @ np.asarray(g_row) + 0.31 * float(amplitude))
    return values


def wave_vector_picks(g_cart: np.ndarray) -> np.ndarray:
    """按 |G| 升序取低/中/最高模式：最高频必落球外（偶数网格含 Nyquist 分量）。"""
    g2 = np.einsum("ij,ij->i", g_cart, g_cart)
    order = np.flatnonzero(g2 > 0.0)
    order = order[np.argsort(g2[order], kind="stable")]
    return np.stack([g_cart[order[order.size // 4]], g_cart[order[order.size // 2]],
                     g_cart[order[-1]]])


def assert_fft_anchor(name: str, cell: np.ndarray, shape: tuple[int, int, int],
                      triples: np.ndarray) -> None:
    """有限模式锚：cos(G·r) 的单/双系数须落在 numpy 频率序正确行且归一为 1/npt。"""
    counts = np.asarray(shape)
    raw = np.abs(triples)
    candidate = np.flatnonzero(np.all(raw < (counts - 1) // 2 + 1, axis=1))
    candidate = candidate[candidate > 0]
    assert candidate.size > 0, f"{name}: no interior grid mode for FFT anchor"
    index = int(candidate[0])
    points = real_space_grid(cell, shape)
    values = np.cos(points @ (triples[index] @ reciprocal(cell)))
    coefficients = fft_grid_to_g(python_order(values, shape), shape)
    negative = (-triples[index]) % counts
    negative_index = int((negative[0] * counts[1] + negative[1]) * counts[2] + negative[2])
    gap = abs(coefficients[index] - 0.5) + abs(coefficients[negative_index] - 0.5)
    assert gap < FFT_ANCHOR_TOLERANCE, f"{name}: FFT anchor mismatch {gap:.3e}"
    assert abs(coefficients[0]) < FFT_ANCHOR_TOLERANCE, f"{name}: FFT anchor DC leak"


def load_pseudopotential(fpsp: Path) -> dict:
    """读取赝势文件（格式由 ``read_upf`` 决定）。"""
    return read_upf(fpsp)


def form_factors(pseudopotential: dict, g_cart: np.ndarray, volume: float) -> dict:
    mesh = pseudopotential["mesh"]
    unit = np.ones(g_cart.shape[0], dtype=np.complex128)
    vloc = calc_vloc(g_cart, unit, mesh["r"], mesh["rab"], pseudopotential["local"], volume,
                     float(pseudopotential["header"]["z_valence"]))
    nlcc = pseudopotential["nlcc"]
    core = None
    if nlcc is not None:
        core = calc_rho_from_core(np.linalg.norm(g_cart, axis=1), unit, mesh["r"], mesh["rab"],
                                  nlcc, volume)
    return {
        "vloc": np.asarray(vloc, dtype=np.complex128),
        "core": None if core is None else np.asarray(core, dtype=np.complex128),
        "beta": pseudopotential["nonlocal"]["beta"],
        "dij": np.asarray(pseudopotential["nonlocal"]["dij"], dtype=np.float64),
        "mesh_r": np.asarray(mesh["r"], dtype=np.float64),
        "mesh_rab": np.asarray(mesh["rab"], dtype=np.float64),
    }


def lcg_values(count: int, seed: int) -> np.ndarray:
    modulus = 1 << 64
    state = int(seed) % modulus
    out = np.empty(count, dtype=np.float64)
    for index in range(count):
        state = (state * 6364136223846793005 + 1442695040888963407) % modulus
        out[index] = float(state >> 11) / float(1 << 53) - 0.5
    return out


def wavefunction(kappa: int, shape: tuple[int, int], seed: int) -> np.ndarray:
    nband, ng = shape
    real = lcg_values(nband * ng, seed + 17 * kappa)
    imaginary = lcg_values(nband * ng, seed + 101 * kappa)
    return (real + 1j * imaginary).reshape(nband, ng)


def case_table() -> dict:
    si = load_pseudopotential(fpsp_si)
    h = load_pseudopotential(fpsp_h)
    cubic = 8.0 * np.eye(3)
    triclinic = np.array([[4.0, 0.0, 0.0], [0.6, 5.0, 0.0], [0.2, 0.4, 6.5]])
    cases = {}
    cases["si_gamma"] = {
        "cell": cubic,
        "fractional": np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]),
        "species_index": np.array([0, 0]),
        "pseudopotentials": [si],
        "cutoff_kinetic": 2.0,
        "kpoints": [np.zeros(3)],
        "occupations": [np.array([1.0, 1.0, 0.5])],
    }
    cases["h_multiprojector"] = {
        "cell": cubic,
        "fractional": np.array([[0.05, 0.05, 0.05], [0.45, 0.55, 0.5]]),
        "species_index": np.array([0, 0]),
        "pseudopotentials": [h],
        "cutoff_kinetic": 2.0,
        "kpoints": [np.zeros(3), np.array([0.21, -0.17, 0.13])],
        "occupations": [np.array([1.5, 1.0, 0.5]), np.array([1.25, 0.75])],
    }
    cases["triclinic_multi_atom"] = {
        "cell": triclinic,
        "fractional": np.array([[0.0, 0.0, 0.0], [0.173, 0.361, 0.529], [0.611, 0.107, 0.883]]),
        "species_index": np.array([0, 0, 0]),
        "pseudopotentials": [si],
        "cutoff_kinetic": 2.0,
        "kpoints": [np.zeros(3), np.array([0.14, 0.19, -0.11])],
        "occupations": [np.array([1.2, 0.8, 0.4]), np.array([1.0, 0.6])],
    }
    cases["single_atom_origin"] = {
        "cell": 6.0 * np.eye(3),
        "fractional": np.zeros((1, 3)),
        "species_index": np.array([0]),
        "pseudopotentials": [si],
        "cutoff_kinetic": 2.0,
        "kpoints": [np.zeros(3)],
        "occupations": [np.array([1.5, 0.5])],
    }
    # 合成 2 物种 scatter：H（无 NLCC，l=[0,0,1]，rank 5/atom）在前，Si（有 NLCC）后两原子。
    cases["two_species_scatter"] = {
        "cell": cubic,
        "fractional": np.array([[0.1, 0.2, 0.15], [0.3, 0.35, 0.4], [0.7, 0.65, 0.6]]),
        "species_index": np.array([0, 1, 1]),
        "pseudopotentials": [h, si],
        "cutoff_kinetic": 2.0,
        "kpoints": [np.zeros(3)],
        "occupations": [np.array([1.1, 0.9, 0.6])],
    }
    # 偶数网格 + Nyquist：max-|G| 选点带 -n/2 分量，正 Nyquist 约定会错位。
    cases["even_nyquist"] = {
        "cell": cubic,
        "fractional": np.array([[0.0, 0.0, 0.0], [0.3, 0.2, 0.4]]),
        "species_index": np.array([0, 0]),
        "pseudopotentials": [si],
        "cutoff_kinetic": 2.0,
        "kpoints": [np.zeros(3)],
        "occupations": [np.array([1.0, 0.5])],
        "shape": (12, 12, 12),
    }
    # 细长网格 1×1×5（有芯 Si）：P=4 时 nx·ny < nrank ≤ nz，零本地 G 行 rank 仍要进 NLCC 集合。
    cases["narrow_zero_row"] = {
        "cell": 10.0 * np.eye(3),
        "fractional": np.array([[0.07, 0.11, 0.13], [0.55, 0.42, 0.63]]),
        "species_index": np.array([0, 0]),
        "pseudopotentials": [si],
        "cutoff_kinetic": 2.0,
        "kpoints": [np.zeros(3)],
        "occupations": [np.array([1.0, 0.5])],
        "shape": (1, 1, 5),
    }
    return cases


def build_case(name: str, spec: dict) -> dict:
    cell = np.asarray(spec["cell"], dtype=np.float64)
    volume = float(abs(np.linalg.det(cell)))
    positions = np.asarray(spec["fractional"], dtype=np.float64) @ cell
    natom = positions.shape[0]
    cutoff = float(spec["cutoff_kinetic"])
    shape = tuple(spec.get("shape", grid_shape(cell, cutoff)))
    triples = mesh_triples(shape)
    g_cart = triples @ reciprocal(cell)
    assert_fft_anchor(name, cell, shape, triples)

    # 实空间场（周期、带非对称复相位 → 负 G 行与球外高频行都有实质贡献）。
    points = real_space_grid(cell, shape)
    wave_vectors = wave_vector_picks(g_cart)
    rho_values = field_on_grid(points, wave_vectors, np.array([0.45, 0.31, 0.22]), 1.05)
    rho_values += 0.17 * np.sin(points @ (wave_vectors[0] - wave_vectors[1]))
    rho_values += 0.11 * np.cos(points @ (wave_vectors[1] + wave_vectors[2]))
    vxc_values = field_on_grid(points, wave_vectors, np.array([-0.38, 0.27, 0.19]), -0.62)
    vxc_values += 0.23 * np.sin(points @ (wave_vectors[0] + 2.0 * wave_vectors[1]))

    # 参考侧的场输入是 Python 展平序；golden 存 C++ slab 序给测试喂 slab。
    rho_python = python_order(rho_values, shape)
    vxc_python = python_order(vxc_values, shape)
    density_g = fft_grid_to_g(rho_python, shape)
    vxc_g = fft_grid_to_g(vxc_python, shape)

    species_index = np.asarray(spec["species_index"], dtype=np.int64)
    species_data = [
        form_factors(pseudopotential, g_cart, volume)
        for pseudopotential in spec["pseudopotentials"]
    ]
    charges = np.array([
        float(spec["pseudopotentials"][int(species_index[atom])]["header"]["z_valence"])
        for atom in range(natom)
    ])
    cutoff_rho = float(spec["cutoff_rho_hartree"])

    kpoint_blocks = []
    for kappa, kpoint in enumerate(spec["kpoints"]):
        shifted = g_cart + np.asarray(kpoint, dtype=np.float64)
        inside = 0.5 * np.einsum("ij,ij->i", shifted, shifted) <= cutoff * (1.0 + 1e-12)
        gk = shifted[inside]
        occupations = np.asarray(spec["occupations"][kappa], dtype=np.float64)
        kpoint_blocks.append({
            "gk": gk,
            "wfc": wavefunction(kappa, (occupations.size, gk.shape[0]), seed=7919),
            "occupations": occupations,
        })
    kweights = np.full(len(kpoint_blocks), 1.0 / len(kpoint_blocks))

    # ① 参考 total：原函数在全网格上**一次**调用（不改物理、不裁参考）。
    force_total = calc_forces(
        cell, positions, volume, g_cart, shape, rho_python, vxc_python,
        [data["vloc"] for data in species_data],
        [data["core"] for data in species_data],
        [data["beta"] for data in species_data],
        [data["dij"] for data in species_data],
        [data["mesh_r"] for data in species_data],
        [data["mesh_rab"] for data in species_data],
        [block["wfc"] for block in kpoint_blocks],
        [block["occupations"] for block in kpoint_blocks],
        [block["gk"] for block in kpoint_blocks], kweights, charges, cutoff_rho,
        species_index=species_index,
    )
    # ② 分量交叉：同一装配序的公开分量核重建，仅作独立校验（不替代 total）。
    components = assembly_components(cell, positions, volume, g_cart, density_g, vxc_g,
                                     species_data, species_index, kpoint_blocks, kweights,
                                     charges, cutoff_rho)
    rebuilt = sum(components.values())
    gap = float(np.max(np.abs(rebuilt - force_total)))
    assert gap < CROSS_TOLERANCE, f"{name}: component rebuild vs calc_forces gap {gap:.3e}"

    # 冻结场中心差分（local / NLCC：form factor 与场冻结，只有结构因子随 R 变）。
    for label, field, form_key in (("local", density_g, "vloc"), ("nlcc", vxc_g, "core")):
        if all(data[form_key] is None for data in species_data):
            continue
        residual = fd_check(name, label, g_cart, positions, field, species_data, species_index,
                            form_key, volume)
        assert residual < FD_TOLERANCE, f"{name}/{label}: 冻结场中心差分残差 {residual:.3e}"

    return {
        "name": name,
        "cell": cell,
        "volume": volume,
        "positions": positions,
        "charges": charges,
        "species_index": species_index,
        "cutoff_kinetic": cutoff,
        "cutoff_rho_hartree": cutoff_rho,
        "shape": shape,
        "triples": triples,
        "g_cart": g_cart,
        "density_g": density_g,
        "vxc_g": vxc_g,
        "rho_values": rho_values,
        "vxc_values": vxc_values,
        "species_data": species_data,
        "kpoints": kpoint_blocks,
        "kweights": kweights,
        "forces": {**components, "total": force_total},
    }


def assembly_components(cell: np.ndarray, positions: np.ndarray, volume: float,
                        g_cart: np.ndarray, density_g: np.ndarray, vxc_g: np.ndarray,
                        species_data: list, species_index: np.ndarray, kpoint_blocks: list,
                        kweights: np.ndarray, charges: np.ndarray, cutoff_rho: float) -> dict:
    """按 original 装配序（local → KB → Ewald → NLCC）用公开分量核重建四项。"""
    natom = positions.shape[0]
    local = np.zeros((natom, 3))
    nonlocal_force = np.zeros((natom, 3))
    nlcc = np.zeros((natom, 3))
    for kappa, data in enumerate(species_data):
        mask = species_index == kappa
        local[mask] += calc_force_local(positions[mask], g_cart, density_g, data["vloc"], volume)
        nonlocal_force[mask] += calc_force_nonlocal(
            data["beta"], data["dij"], positions[mask], data["mesh_r"], data["mesh_rab"], volume,
            [block["wfc"] for block in kpoint_blocks],
            [block["occupations"] for block in kpoint_blocks],
            [block["gk"] for block in kpoint_blocks], kweights,
        )
        if data["core"] is not None:
            nlcc[mask] += calc_force_nlcc(positions[mask], g_cart, vxc_g, data["core"], volume)
    ewald = calc_force_ewald(cell, positions, charges, cutoff_rho)
    return {"local": local, "nonlocal": nonlocal_force, "ewald": ewald, "nlcc": nlcc}


def fd_check(name: str, label: str, g_cart: np.ndarray, positions: np.ndarray, field: np.ndarray,
             species_data: list, species_index: np.ndarray, form_key: str, volume: float) -> float:
    def energy(shifted_positions: np.ndarray) -> float:
        total = 0.0
        for kappa, data in enumerate(species_data):
            form = data[form_key]
            if form is None:
                continue
            mask = species_index == kappa
            structure = np.exp(-1j * (g_cart @ shifted_positions[mask].T)).sum(axis=1)
            total += float(volume * np.real(np.sum(np.conj(field) * form * structure)))
        return total

    analytic = np.zeros_like(positions)
    for kappa, data in enumerate(species_data):
        form = data[form_key]
        if form is None:
            continue
        mask = species_index == kappa
        reference = calc_force_local if label == "local" else calc_force_nlcc
        analytic[mask] = reference(positions[mask], g_cart, field, form, volume)
    numeric = np.zeros_like(positions)
    for atom in range(positions.shape[0]):
        for coordinate in range(3):
            plus = positions.copy()
            minus = positions.copy()
            plus[atom, coordinate] += FD_STEP
            minus[atom, coordinate] -= FD_STEP
            numeric[atom, coordinate] = -(energy(plus) - energy(minus)) / (2.0 * FD_STEP)
    return float(np.max(np.abs(analytic - numeric)))


def format_double(values: np.ndarray) -> str:
    return " ".join(f"{float(value):.17g}" for value in np.asarray(values, dtype=np.float64).ravel())


def format_complex(values: np.ndarray) -> str:
    pairs = np.asarray(values, dtype=np.complex128).ravel()
    return " ".join(f"{value.real:.17g} {value.imag:.17g}" for value in pairs)


def format_int(values: np.ndarray) -> str:
    return " ".join(str(int(value)) for value in np.asarray(values).ravel())


def write_case(case: dict) -> None:
    name = case["name"]
    shape = case["shape"]
    triples = case["triples"]
    npt = int(np.prod(shape))
    species_data = case["species_data"]
    lines = [
        "version 1",
        f"case {name}",
        "reference python_calc_forces_full_fft_mesh (unmodified adm.scf.forces.calc_forces)",
        f"natom {case['positions'].shape[0]}",
        f"nspecies {len(species_data)}",
        f"volume {case['volume']:.17g}",
        f"cutoff_kinetic {case['cutoff_kinetic']:.17g}",
        f"cutoff_rho_hartree {case['cutoff_rho_hartree']:.17g}",
        "cell 9 " + format_double(case["cell"]),
        "positions " + str(case["positions"].size) + " " + format_double(case["positions"]),
        "charges " + str(case["charges"].size) + " " + format_double(case["charges"]),
        "species_index " + str(case["species_index"].size) + " "
        + format_int(case["species_index"]),
        f"grid {shape[0]} {shape[1]} {shape[2]}",
        f"npt {npt}",
        "mesh_triples " + str(triples.size) + " " + format_int(triples),
        "g_cart " + str(case["g_cart"].size) + " " + format_double(case["g_cart"]),
        "density_g " + str(2 * npt) + " " + format_complex(case["density_g"]),
        "vxc_g " + str(2 * npt) + " " + format_complex(case["vxc_g"]),
        "rho_val_grid " + str(case["rho_values"].size) + " " + format_double(case["rho_values"]),
        "vxc_grid " + str(case["vxc_values"].size) + " " + format_double(case["vxc_values"]),
    ]
    for kappa, data in enumerate(species_data):
        nproj = len(data["beta"])
        nmesh = data["mesh_r"].size
        angular = [int(entry["angular_momentum"]) for entry in data["beta"]]
        radial = np.stack([np.asarray(entry["radial"], dtype=np.float64) for entry in data["beta"]])
        lines.extend([
            f"species {kappa} {nproj} {nmesh}",
            "vloc " + str(2 * npt) + " " + format_complex(data["vloc"]),
            "core " + (str(2 * npt) + " " + format_complex(data["core"])
                       if data["core"] is not None else "0"),
            "angular " + str(nproj) + " " + format_int(np.asarray(angular)),
            "dij " + str(data["dij"].size) + " " + format_double(data["dij"]),
            "mesh_r " + str(nmesh) + " " + format_double(data["mesh_r"]),
            "mesh_rab " + str(nmesh) + " " + format_double(data["mesh_rab"]),
            "beta_radial " + str(radial.size) + " " + format_double(radial),
        ])
    lines.append(f"kpoints {len(case['kpoints'])}")
    for ik, block in enumerate(case["kpoints"]):
        lines.extend([
            f"k {ik} {block['gk'].shape[0]} {block['occupations'].size}",
            "gk " + str(block["gk"].size) + " " + format_double(block["gk"]),
            "wfc " + str(2 * block["wfc"].size) + " " + format_complex(block["wfc"]),
            "occupations " + str(block["occupations"].size) + " "
            + format_double(block["occupations"]),
            f"kweight {case['kweights'][ik]:.17g}",
        ])
    natom = case["positions"].shape[0]
    for label, values in case["forces"].items():
        lines.append(f"force_{label} {3 * natom} " + format_double(values))

    fout.mkdir(parents=True, exist_ok=True)
    fcase = fout / f"{name}.txt"
    fcase.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {fcase}  (natom={natom}, npt={npt}, grid={shape})")
    print("  " + "  ".join(f"{label}: max|F|={np.max(np.abs(values)):.3e}"
                           for label, values in case["forces"].items()))


CASES = ("si_gamma", "h_multiprojector", "triclinic_multi_atom", "single_atom_origin",
         "two_species_scatter", "even_nyquist", "narrow_zero_row")


def main() -> int:
    table = case_table()
    for name in CASES:
        spec = dict(table[name])
        spec["cutoff_rho_hartree"] = 4.0 * float(spec["cutoff_kinetic"])
        write_case(build_case(name, spec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
