# utils/neuro_alignment.py

import numpy as np
from scipy.stats import pearsonr

def load_fmri_data(task_id):
    # Load preprocessed fMRI time series for left/right PFC during task switching
    # Shape: (time, 2) where [:,0] = LH activation, [:,1] = RH activation
    # For simulation:
    if task_id % 2 == 0:
        lh_fmri = np.random.normal(0.7, 0.1, 100)  # High LH during familiar tasks
        rh_fmri = np.random.normal(0.3, 0.1, 100)
    else:
        lh_fmri = np.random.normal(0.3, 0.1, 100)  # High RH during novel tasks
        rh_fmri = np.random.normal(0.7, 0.1, 100)
    return np.column_stack([lh_fmri, rh_fmri])

def compute_alignment(agent_log, fmri_data):
    # Align agent b1 (LH engagement) with fMRI LH activation
    agent_alpha = np.array([log['alpha'] for log in agent_log])
    fmri_lh = fmri_data[:, 0]

    # Resample to same length
    if len(agent_alpha) > len(fmri_lh):
        agent_alpha = agent_alpha[:len(fmri_lh)]
    else:
        fmri_lh = fmri_lh[:len(agent_alpha)]

    correlation, p_value = pearsonr(agent_alpha, fmri_lh)
    return correlation
