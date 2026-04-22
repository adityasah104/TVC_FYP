import torch
import numpy as np
import pickle
import os
import pandapower as pp
from torch_geometric.data import Data
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


BASE_MVA = 100.0  # per-unit base


def build_graph_from_scenario(scenario_path, vsm_path):
    """
    Build a PyTorch Geometric Data object from a scenario + VSM cache file.

    Returns a PyG Data object with fields:
      x           - node features (N_bus x 10)
      edge_index  - COO edge connectivity (2 x 2*N_branches)
      edge_attr   - edge features (2*N_branches x 8)
      y_mode      - mode label (scalar: 0=hard, 1=soft)
      y_vm        - voltage magnitude targets (N_bus,)
      y_va        - voltage angle targets in radians (N_bus,)
      y_shunt     - shunt step targets (N_shunts,)
      vsm_eigvals - top-3 VSM eigenvalues (3,)
      vsm_cond    - condition number (scalar)
      case_name   - string identifier
      n_shunts    - number of shunt elements
    """
    with open(scenario_path, 'rb') as f:
        scenario = pickle.load(f)

    vsm_data = np.load(vsm_path)
    S = vsm_data['S']               # (N-1 x N-1)
    eigvals = vsm_data['eigvals']   # (3,)
    cond_num = float(vsm_data['cond_num'])
    leverage = vsm_data['leverage'] # (N-1,)

    net = scenario.get('_net_ref')
    if net is None:
        return None

    n_bus = len(net.bus)
    n_internal = S.shape[0]  # N-1 (slack excluded)

    # Pad leverage to full bus count (slack bus gets leverage=0)
    # Assumes bus index 0 is slack (standard for IEEE cases)
    leverage_full = np.zeros(n_bus, dtype=np.float32)
    leverage_full[1:1 + n_internal] = leverage[:n_internal]

    # ---- Node Features ----
    vm = scenario['vm_pu']                                # (N_bus,)
    va = np.deg2rad(scenario['va_degree'])                # (N_bus,) in radians

    # Demand at each bus (in per-unit on 100 MVA base)
    pd_bus = np.zeros(n_bus)
    qd_bus = np.zeros(n_bus)
    bus_idx_map = {bus_id: i for i, bus_id in enumerate(net.bus.index)}
    for _, row in net.load.iterrows():
        idx = bus_idx_map.get(row['bus'], -1)
        if idx >= 0:
            pd_bus[idx] += row['p_mw'] / BASE_MVA
            qd_bus[idx] += row['q_mvar'] / BASE_MVA

    pg_bus = np.zeros(n_bus)
    qg_bus = np.zeros(n_bus)
    for i, row in enumerate(net.gen.itertuples()):
        idx = bus_idx_map.get(row.bus, -1)
        if idx >= 0 and i < len(scenario['p_mw_gen']):
            pg_bus[idx] += scenario['p_mw_gen'][i] / BASE_MVA
            qg_bus[idx] += scenario['q_mvar_gen'][i] / BASE_MVA

    is_gen = np.zeros(n_bus)
    for _, row in net.gen.iterrows():
        idx = bus_idx_map.get(row['bus'], -1)
        if idx >= 0:
            is_gen[idx] = 1.0

    is_load = np.zeros(n_bus)
    for _, row in net.load.iterrows():
        idx = bus_idx_map.get(row['bus'], -1)
        if idx >= 0:
            is_load[idx] = 1.0

    is_shunt = np.zeros(n_bus)
    shunt_buses = []
    for _, row in net.shunt.iterrows():
        idx = bus_idx_map.get(row['bus'], -1)
        if idx >= 0:
            is_shunt[idx] = 1.0
            shunt_buses.append(idx)

    node_features = np.stack([
        vm,                     # current voltage magnitude (normalized)
        va,                     # voltage angle in radians
        pd_bus,                 # active load demand (pu)
        qd_bus,                 # reactive load demand (pu)
        pg_bus,                 # active generation (pu)
        qg_bus,                 # reactive generation (pu)
        is_gen,                 # generator bus indicator
        is_load,                # load bus indicator
        is_shunt,               # shunt bus indicator
        leverage_full,          # VSM leverage score (NOVEL FEATURE)
    ], axis=1).astype(np.float32)   # shape: (N_bus, 10)

    # ---- Edge Construction ----
    src_list, dst_list, edge_feats_list = [], [], []

    # Build VSM lookup: S is indexed for non-slack buses (index offset by 1)
    def get_S_ij(i, j):
        # Convert bus index to internal VSM index (subtract 1 for slack)
        i_int = i - 1
        j_int = j - 1
        if 0 <= i_int < n_internal and 0 <= j_int < n_internal:
            return float(S[i_int, j_int])
        return 0.0

    def make_edge_feat(i, j, g, b, b_sh, tap, angle_shift):
        s_ij = get_S_ij(i, j)
        log_abs_s = float(np.log(abs(s_ij) + 1e-8))
        sign_s = float(np.sign(s_ij)) if s_ij != 0 else 0.0
        return [g, b, b_sh, tap, angle_shift, s_ij, log_abs_s, sign_s]

    # Transmission lines
    for _, row in net.line.iterrows():
        i = bus_idx_map.get(row['from_bus'], -1)
        j = bus_idx_map.get(row['to_bus'], -1)
        if i < 0 or j < 0:
            continue

        z = complex(row['r_ohm_per_km'] * row['length_km'],
                    row['x_ohm_per_km'] * row['length_km'])
        if abs(z) < 1e-10:
            continue
        y = 1.0 / z
        g_ij = float(y.real)
        b_ij = float(y.imag)
        b_sh_ij = float(row.get('c_nf_per_km', 0) * row['length_km'] * 1e-9 * 2 * np.pi * 60) / 2

        feat_ij = make_edge_feat(i, j, g_ij, b_ij, b_sh_ij, 1.0, 0.0)
        feat_ji = make_edge_feat(j, i, g_ij, b_ij, b_sh_ij, 1.0, 0.0)

        src_list += [i, j]
        dst_list += [j, i]
        edge_feats_list += [feat_ij, feat_ji]

    # Transformers
    for _, row in net.trafo.iterrows():
        i = bus_idx_map.get(row['hv_bus'], -1)
        j = bus_idx_map.get(row['lv_bus'], -1)
        if i < 0 or j < 0:
            continue

        sn = float(row['sn_mva'])
        if sn < 1e-3:
            continue
        vk = float(row['vk_percent']) / 100.0
        vkr = float(row['vkr_percent']) / 100.0
        b_ij = -vk / (vk**2 + vkr**2) if (vk**2 + vkr**2) > 1e-10 else 0.0
        g_ij = vkr / (vk**2 + vkr**2) if (vk**2 + vkr**2) > 1e-10 else 0.0
        tap = float(row.get('tap_pos', 0)) * float(row.get('tap_step_percent', 1.0)) / 100.0 + 1.0
        angle_shift = float(row.get('shift_degree', 0.0))

        feat_ij = make_edge_feat(i, j, g_ij, b_ij, 0.0, tap, angle_shift)
        feat_ji = make_edge_feat(j, i, g_ij, b_ij, 0.0, tap, angle_shift)

        src_list += [i, j]
        dst_list += [j, i]
        edge_feats_list += [feat_ij, feat_ji]

    if len(src_list) == 0:
        return None

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(edge_feats_list, dtype=torch.float32)

    # ---- Labels ----
    mode_label = torch.tensor(0 if scenario['mode'] == 'hard' else 1,
                               dtype=torch.long)
    vm_target = torch.tensor(scenario['vm_pu'], dtype=torch.float32)
    va_target = torch.tensor(np.deg2rad(scenario['va_degree']),
                              dtype=torch.float32)

    # Shunt targets: integer steps
    shunt_bsh = scenario.get('shunt_bsh', np.array([]))
    if len(shunt_bsh) > 0:
        shunt_target = torch.tensor(
            np.round(np.abs(shunt_bsh)).astype(np.int64), dtype=torch.long)
    else:
        shunt_target = torch.zeros(1, dtype=torch.long)

    data = Data(
        x=torch.tensor(node_features, dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y_mode=mode_label,
        y_vm=vm_target,
        y_va=va_target,
        y_shunt=shunt_target,
        vsm_eigvals=torch.tensor(eigvals, dtype=torch.float32),
        vsm_cond=torch.tensor([cond_num], dtype=torch.float32),
        case_name=scenario['case_name'],
        n_shunts=len(shunt_buses),
        solve_time=torch.tensor([scenario.get('solve_time_ms', 0.0)]),
    )

    return data


def build_all_graphs(scenario_dir='data/scenarios',
                     vsm_dir='data/vsm_cache',
                     graph_dir='data/graphs'):
    """
    Build and save PyG Data objects for all scenarios.
    """
    os.makedirs(graph_dir, exist_ok=True)
    scenario_files = sorted([
        f for f in os.listdir(scenario_dir) if f.endswith('.pkl')
    ])

    print(f"Building graphs for {len(scenario_files)} scenarios...")
    saved, failed = 0, 0

    for fname in tqdm(scenario_files):
        out_fname = fname.replace('.pkl', '_graph.pt')
        out_path = os.path.join(graph_dir, out_fname)

        if os.path.exists(out_path):
            saved += 1
            continue

        scen_path = os.path.join(scenario_dir, fname)
        vsm_fname = fname.replace('.pkl', '_vsm.npz')
        vsm_path = os.path.join(vsm_dir, vsm_fname)

        if not os.path.exists(vsm_path):
            failed += 1
            continue

        graph = build_graph_from_scenario(scen_path, vsm_path)
        if graph is None:
            failed += 1
            continue

        torch.save(graph, out_path)
        saved += 1

    print(f"Graphs built: {saved}. Failed: {failed}")


if __name__ == '__main__':
    build_all_graphs()
