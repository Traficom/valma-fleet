import pandas as pd
import numpy as np


def weibull_survival(t, min_level, lam=21.986213, k=3.450689):
    return min_level + ((1 - min_level) * np.exp(- (t/lam)**k))

def weibull_survival_zero(t, min_level, lam=21.986213, k=3.450689, taper_buffer=0.05, taper_years=20, return_taper_start=False):
    t_arr = np.asarray(t, dtype=float)

    base = min_level + (1 - min_level) * np.exp(- (t_arr/lam)**k)

    taper_start_level = min_level + taper_buffer
    z = (taper_start_level - min_level) / (1 - min_level)

    if not (0 < z < 1):
        raise ValueError('Invalid combination of min_level and taper_buffer')
    
    taper_start_age = lam * (-np.log(z)) ** (1 / k)

    if return_taper_start:
        return taper_start_age

    y0 = taper_start_level

    result = np.where(
        t_arr <= taper_start_age,
        base,
        np.where(
            t_arr <= taper_start_age + taper_years,
            y0 * (1 - (t_arr - taper_start_age) / taper_years),
            0.0
        )
    )

    return result.item() if np.isscalar(t) else result


def grandfather_factor(sim_year, grandfather_years=10):
    return max(0.0, 1.0 - sim_year / grandfather_years)

def calc_retention_by_age(max_age: int, weibull_min_level: float, lam: float, k: float,
                          taper_buffer: float = 0.05, taper_years: int = 20) -> dict[int, float]:

    survival_by_age = {
        age: weibull_survival_zero(
            t=age,
            min_level=weibull_min_level,
            lam=lam,
            k=k,
            taper_buffer=taper_buffer,
            taper_years=taper_years)
        for age in range(max_age + 1)
    }

    retention_by_age = {}
    retention_by_age[0] = max(0.0, min(1.0, survival_by_age[0]))

    for age in range(1, max_age + 1):
        s_prev = survival_by_age[age - 1]
        s_curr = survival_by_age[age]

        if s_prev > 0:
            retention = s_curr / s_prev
        else:
            retention = 0.0

        retention_by_age[age] = max(0.0, min(1.0, retention))

    return retention_by_age

def annual_grandfather_retention(simulation_year: int, grandfather_years: int = 10) -> float:
    g_prev = grandfather_factor(simulation_year, grandfather_years)
    g_next = grandfather_factor(simulation_year + 1, grandfather_years)

    if g_prev > 0:
        grandfather_retention = g_next / g_prev
    else:
        grandfather_retention = 0.0

    return max(0.0, min(1.0, grandfather_retention))

    