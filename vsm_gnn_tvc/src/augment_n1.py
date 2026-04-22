import pandapower as pp
import numpy as np
import pickle
import os
from tqdm import tqdm
from src.scenario_generator import run_acopf, extract_result
from src.vsm_module import compute_vsm_from_net

def generate_n1_scenarios(scenario_dir='data/scenarios',
                           out_dir='data/scenarios',
                           vsm_dir='data/vsm_cache',
                           n_contingencies_per_scenario=2,
                           seed=9999):
    """
    For each base scenario, generate N-1 contingency variants by
    removing one randomly selected branch. Saves new scenario and VSM files.
    """
    scenario_files = sorted([
        f for f in os.listdir(scenario_dir)
        if f.endswith('.pkl') and 'n1' not in f
    ])

    rng = np.random.default_rng(seed)
    generated = 0

    print(f"Generating N-1 scenarios from {len(scenario_files)} base scenarios...")

    for fname in tqdm(scenario_files):
        scen_path = os.path.join(scenario_dir, fname)
        with open(scen_path, 'rb') as f:
            scenario = pickle.load(f)

        net = scenario.get('_net_ref')
        if net is None:
            continue

        n_lines = len(net.line)
        if n_lines < 2:
            continue

        for k in range(n_contingencies_per_scenario):
            # Remove one random line
            line_to_remove = int(rng.integers(0, n_lines))
            net_n1 = net.deepcopy()

            # Get the line index
            line_idx = net_n1.line.index[line_to_remove]
            net_n1.line.loc[line_idx, 'in_service'] = False

            result = run_acopf(net_n1)
            if result is None:
                continue

            result['case_name'] = scenario['case_name']
            result['scenario_id'] = f"{scenario['scenario_id']}_n1_{k}"
            result['p_scale'] = scenario.get('p_scale', [])
            result['q_scale'] = scenario.get('q_scale', [])
            result['contingency'] = {'type': 'line', 'index': line_to_remove}
            result['_net_ref'] = net_n1

            out_fname = fname.replace('.pkl', f'_n1_{k}.pkl')
            out_path = os.path.join(out_dir, out_fname)
            with open(out_path, 'wb') as f:
                pickle.dump(result, f)

            # Compute and cache VSM for the contingency
            vsm_data = compute_vsm_from_net(net_n1)
            if vsm_data is not None:
                vsm_fname = out_fname.replace('.pkl', '_vsm.npz')
                np.savez_compressed(
                    os.path.join(vsm_dir, vsm_fname),
                    S=vsm_data['S'],
                    eigvals=vsm_data['eigvals'],
                    cond_num=np.array([vsm_data['cond_num']]),
                    leverage=vsm_data['leverage']
                )
            generated += 1

    print(f"Generated {generated} N-1 contingency scenarios.")


if __name__ == '__main__':
    generate_n1_scenarios()
