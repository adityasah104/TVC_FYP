import pandapower as pp
import pandapower.networks as pn
import numpy as np
import pickle
import os
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


CASE_CONFIGS = {
    'case14':  {'n_scenarios': 475,  'load_scale_range': (0.7, 1.3)},
    'case30':  {'n_scenarios': 541,  'load_scale_range': (0.6, 1.4)},
    'case57':  {'n_scenarios': 728,  'load_scale_range': (0.65, 1.35)},
    'case118': {'n_scenarios': 364,  'load_scale_range': (0.8, 1.2)},
}

VOLTAGE_BOUNDS = {'min': 0.94, 'max': 1.06}


def load_case(case_name, raw_dir='data/raw'):
    """
    Load an IEEE test case from a MATPOWER .m file using pandapower.
    Returns a pandapower network object.
    """
    path = os.path.join(raw_dir, case_name + '.m')
    if os.path.exists(path):
        net = pp.converter.from_mpc(path, f_hz=60, validate_conversion=False)
    else:
        # Fallback: use pandapower built-in cases
        loader_map = {
            'case14':  pn.case14,
            'case30':  pn.case30,
            'case57':  pn.case57,
            'case118': pn.case118,
        }
        net = loader_map[case_name]()
    return net


def scale_loads(net, scale_range, seed=None):
    """
    Apply random scaling factors to active and reactive loads
    independently. This mimics realistic demand variation.
    scale_range: (min_factor, max_factor)
    """
    rng = np.random.default_rng(seed)
    n_loads = len(net.load)
    p_scales = rng.uniform(scale_range[0], scale_range[1], n_loads)
    q_scales = rng.uniform(scale_range[0], scale_range[1], n_loads)
    net.load['p_mw'] = net.load['p_mw'] * p_scales
    net.load['q_mvar'] = net.load['q_mvar'] * q_scales
    return net, p_scales, q_scales


def run_acopf(net):
    """
    Run AC Optimal Power Flow using pandapower's PYPOWER-based solver.
    Returns success flag, solve time (ms), and result dict.
    Hard mode: strict voltage bounds enforced.
    Soft mode: relaxed bounds with quadratic penalty (simulated via
               widened bounds + cost on voltage deviation).
    """
    import time

    net_hard = net.deepcopy()
    net_hard.bus['max_vm_pu'] = VOLTAGE_BOUNDS['max']
    net_hard.bus['min_vm_pu'] = VOLTAGE_BOUNDS['min']

    t0 = time.time()
    try:
        pp.runopp(net_hard, numba=False, calculate_voltage_angles=True,
                  enforce_q_lims=True)
        hard_success = net_hard.OPF_converged
    except Exception:
        hard_success = False
    hard_time = (time.time() - t0) * 1000  # ms

    if hard_success:
        return extract_result(net_hard, mode='hard', solve_time=hard_time)

    # Soft mode: relax voltage bounds
    net_soft = net.deepcopy()
    net_soft.bus['max_vm_pu'] = 1.10
    net_soft.bus['min_vm_pu'] = 0.90

    t1 = time.time()
    try:
        pp.runopp(net_soft, numba=False, calculate_voltage_angles=True,
                  enforce_q_lims=True)
        soft_success = net_soft.OPF_converged
    except Exception:
        soft_success = False
    soft_time = (time.time() - t1) * 1000

    if soft_success:
        return extract_result(net_soft, mode='soft', solve_time=soft_time)

    return None  # Both modes failed


def extract_result(net, mode, solve_time):
    """
    Extract the ACOPF solution from a solved pandapower network.
    Returns a dictionary of all relevant variables.
    """
    res = {
        'mode': mode,                      # 'hard' or 'soft'
        'solve_time_ms': solve_time,
        'vm_pu': net.res_bus['vm_pu'].values.copy(),
        'va_degree': net.res_bus['va_degree'].values.copy(),
        'p_mw_load': net.load['p_mw'].values.copy(),
        'q_mvar_load': net.load['q_mvar'].values.copy(),
        'q_mvar_gen': net.res_gen['q_mvar'].values.copy(),
        'p_mw_gen': net.res_gen['p_mw'].values.copy(),
        'objective': net.res_cost if hasattr(net, 'res_cost') else 0.0,
        # Bus topology (fixed across scenarios)
        'n_bus': len(net.bus),
        'n_branch': len(net.line) + len(net.trafo),
        # Shunt states (integer approximation)
        'shunt_bsh': net.shunt['q_mvar'].values.copy() if len(net.shunt) > 0
                     else np.array([]),
        # Store the network for VSM computation
        '_net_ref': net,
    }
    return res


def generate_scenarios(case_name, out_dir='data/scenarios',
                       raw_dir='data/raw', seed_offset=0):
    """
    Generate all ACOPF scenarios for a given case.
    Saves each scenario as a pickle file.
    Returns list of scenario file paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    cfg = CASE_CONFIGS[case_name]
    n = cfg['n_scenarios']
    scale_range = cfg['load_scale_range']

    print(f"Generating {n} scenarios for {case_name}...")
    saved = []
    base_net = load_case(case_name, raw_dir)
    failed = 0

    for i in tqdm(range(n)):
        net = base_net.deepcopy()
        net, p_scales, q_scales = scale_loads(net, scale_range, seed=seed_offset + i)

        result = run_acopf(net)
        if result is None:
            failed += 1
            continue

        result['case_name'] = case_name
        result['scenario_id'] = i
        result['p_scale'] = p_scales
        result['q_scale'] = q_scales

        fname = os.path.join(out_dir, f"{case_name}_scen_{i:04d}.pkl")
        with open(fname, 'wb') as f:
            pickle.dump(result, f)
        saved.append(fname)

    print(f"  Saved {len(saved)} scenarios. Failed: {failed}")
    return saved


def generate_all_scenarios():
    """Generate scenarios for all four IEEE test cases."""
    all_paths = []
    for case_name in CASE_CONFIGS:
        paths = generate_scenarios(case_name)
        all_paths.extend(paths)
    print(f"\nTotal scenarios generated: {len(all_paths)}")
    return all_paths


if __name__ == '__main__':
    generate_all_scenarios()
