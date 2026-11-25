import numpy as np

def energy_score(samples, observation):
    first = np.mean(np.linalg.norm(samples - observation[None, :], axis=1))
    second = np.mean(np.linalg.norm(samples[::2] - samples[1::2], axis=1))
    return float(first - .5 * second)

def historical_simulation_var(equal_weight_returns, lookback=252, alpha=.05):
    values = np.asarray(equal_weight_returns); return np.array([np.nan if i < lookback else np.quantile(values[i-lookback:i], alpha) for i in range(len(values))])
