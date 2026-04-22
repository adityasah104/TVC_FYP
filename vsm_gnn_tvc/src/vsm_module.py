import numpy as np
import pandapower as pp
from scipy.sparse.linalg import spsolve, eigs
from scipy.sparse import csc_matrix
import pickle
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


def compute_vsm_from_net(net):
    """
    Compute the Voltage Sensitivity Matrix from a solved pandapower network.

    Steps:
    1. Run a power flow to populate the Jacobian
    2. Extract the J_QV subblock (dQ/dV submatrix)
    3. Invert: S = -(J_QV)^{-1}
    4. Compute eigenspectrum and leverage scores

    Args:
        net: pandapower network (must have a converged power flow)

    Returns:
        dict with keys:
          'S'          - (N x N) VSM as numpy array (N = n_buses - 1, excl. slack)
          'eigvals'    - top-3 real eigenvalues of S
          'cond_num'   - condition number max(|eigval|) / min(|eigval|)
          'leverage'   - (N,) column sums of |S|, one per non-slack bus
          'n_buses'    - number of buses (including slack)
    """
    net_copy = net.deepcopy()

    # Run Newton-Raphson power flow to get Jacobian
    try:
        pp.runpp(net_copy, algorithm='nr', numba=False,
                 calculate_voltage_angles=True, init='results')
    except Exception:
        try:
            pp.runpp(net_copy, algorithm='nr', numba=False,
                     calculate_voltage_angles=True, init='flat')
        except Exception:
            return None

    if not net_copy.converged:
        return None

    try:
        # Access internal Jacobian from pandapower's PYPOWER backend
        ppc = net_copy._ppc
        if 'internal' not in ppc or 'J' not in ppc['internal']:
            return _vsm_from_ybus(net_copy)

        J = ppc['internal']['J']  # Full Newton-Raphson Jacobian (sparse)

        n_bus = len(net_copy.bus)
        # Pandapower Jacobian layout:
        # J = [ dP/dVa  dP/dVm ]
        #     [ dQ/dVa  dQ/dVm ]
        # Size: (2*(n-1)) x (2*(n-1)) where n = n_bus (slack excluded)
        n = n_bus - 1  # exclude slack bus

        if J.shape[0] < 2 * n:
            n = J.shape[0] // 2

        # Extract J_QV = dQ/dVm (lower-right block)
        J_QV = J[n:2*n, n:2*n].tocsc()

        if J_QV.shape[0] == 0:
            return _vsm_from_ybus(net_copy)

        # Compute VSM: S = -(J_QV)^{-1}
        # Solve: J_QV @ S = -I  => S = -J_QV^{-1}
        eye_n = np.eye(n)
        try:
            S = -np.linalg.solve(J_QV.toarray(), eye_n)
        except np.linalg.LinAlgError:
            # Fallback for singular/ill-conditioned matrices
            S = -np.linalg.lstsq(J_QV.toarray(), eye_n, rcond=None)[0]

        return _compute_vsm_features(S, n_bus)

    except Exception:
        return _vsm_from_ybus(net_copy)


def _vsm_from_ybus(net):
    """
    Fallback: approximate VSM from Y-bus inverse (DC-like approximation).
    Used when Jacobian is not accessible.
    S_approx = diag(1/Vm) * Im(Y_bus)^{-1} * diag(1/Vm)
    """
    try:
        pp.runpp(net, numba=False)
        ppc = net._ppc
        Ybus = ppc['internal']['Ybus']
        n_bus = len(net.bus)
        n = n_bus - 1

        B = -Ybus.imag.toarray()[1:, 1:]  # susceptance matrix, excl. slack
        try:
            S_approx = np.linalg.inv(B)
        except np.linalg.LinAlgError:
            S_approx = np.linalg.pinv(B)

        return _compute_vsm_features(S_approx, n_bus)
    except Exception:
        return None


def _compute_vsm_features(S, n_bus):
    """
    Compute VSM-derived features from the raw S matrix.
    """
    n = S.shape[0]

    # Eigenspectrum: top-3 eigenvalues by magnitude
    try:
        if n >= 6:
            k = min(3, n - 2)
            eigvals_complex = eigs(csc_matrix(S), k=k, which='LM',
                                   return_eigenvectors=False)
            eigvals = np.sort(np.abs(eigvals_complex.real))[::-1]
        else:
            eigvals_all = np.linalg.eigvals(S).real
            eigvals_all = np.sort(np.abs(eigvals_all))[::-1]
            eigvals = eigvals_all[:3]
        # Pad to exactly 3 values
        while len(eigvals) < 3:
            eigvals = np.append(eigvals, 0.0)
        eigvals = eigvals[:3]
    except Exception:
        eigvals = np.zeros(3)

    # Condition number
    if eigvals[-1] > 1e-10:
        cond_num = float(eigvals[0] / eigvals[-1])
    else:
        cond_num = float(eigvals[0] / 1e-10)
    cond_num = np.clip(cond_num, 0, 1e6)

    # Leverage scores: sum of |S[:,j]| for each bus j
    leverage = np.abs(S).sum(axis=0)  # shape (n,)

    return {
        'S': S.astype(np.float32),
        'eigvals': eigvals.astype(np.float32),
        'cond_num': float(cond_num),
        'leverage': leverage.astype(np.float32),
        'n_buses': n_bus,
        'n_internal': n,
    }


def precompute_all_vsm(scenario_dir='data/scenarios',
                       vsm_dir='data/vsm_cache'):
    """
    Precompute and cache VSM for all saved scenarios.
    This is a one-time preprocessing step.
    Expected runtime: ~5-15 seconds total for 2108 scenarios.
    """
    os.makedirs(vsm_dir, exist_ok=True)
    scenario_files = sorted([
        f for f in os.listdir(scenario_dir) if f.endswith('.pkl')
    ])

    print(f"Computing VSM for {len(scenario_files)} scenarios...")
    failed = 0

    for fname in tqdm(scenario_files):
        vsm_fname = fname.replace('.pkl', '_vsm.npz')
        vsm_path = os.path.join(vsm_dir, vsm_fname)

        if os.path.exists(vsm_path):
            continue  # Already computed

        scen_path = os.path.join(scenario_dir, fname)
        with open(scen_path, 'rb') as f:
            scenario = pickle.load(f)

        net = scenario.get('_net_ref')
        if net is None:
            # Reconstruct net from case name
            from scenario_generator import load_case, scale_loads
            net = load_case(scenario['case_name'])
            net, _, _ = scale_loads(net,
                                    CASE_CONFIGS_SCALE[scenario['case_name']],
                                    seed=scenario['scenario_id'])
            try:
                pp.runpp(net, numba=False)
            except Exception:
                failed += 1
                continue

        vsm_data = compute_vsm_from_net(net)
        if vsm_data is None:
            failed += 1
            continue

        # Remove the large S matrix from cache if memory is tight
        # (optional: set save_full_S=False for large cases)
        np.savez_compressed(vsm_path,
                            S=vsm_data['S'],
                            eigvals=vsm_data['eigvals'],
                            cond_num=np.array([vsm_data['cond_num']]),
                            leverage=vsm_data['leverage'])

    print(f"VSM precomputation done. Failed: {failed}")


CASE_CONFIGS_SCALE = {
    'case14':  (0.7, 1.3),
    'case30':  (0.6, 1.4),
    'case57':  (0.65, 1.35),
    'case118': (0.8, 1.2),
}


if __name__ == '__main__':
    precompute_all_vsm()
