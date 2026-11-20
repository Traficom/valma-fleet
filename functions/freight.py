import pandas as pd
import numpy as np
import geopandas as gpd
import re
import logging
from pathlib import Path
from functions.classes import DataScaling, DataScalingContainer
from functions.common import *

logger = logging.getLogger(__name__)

def interpolate_all_years(data: dict[str, float], ey: int) -> dict[int, float]:
    years = np.array(sorted(map(int, data.keys())))
    values = np.array([data[str(y)] for y in years])

    all_years = np.arange(years[0], years[-1] + 1)

    d = dict(zip(all_years, np.interp(all_years, years, values)))

    last_year = max(d.keys())
    last_value = d[last_year]

    if last_year < ey:
        d.update({year: last_value for year in range(last_year + 1, ey + 1)})

    return d

def return_freight_subfolders(base_path, p):
    path = Path(p)
    if path.is_absolute():
        src = path
    else:
        src = base_path.joinpath(p)

    folders = {
        int(fp.name[:4]): fp
        for fp in src.iterdir()
        if fp.is_dir() and re.match(r'^20\d{2}', fp.name)
    }

    return folders

def read_annual_folder(p):
    dfs = []

    for fp in p.glob('*_road_*.csv'):
        m = re.search(r'stacked_(.*?)_road', fp.stem)
        cat = m.group(1) if m else None

        df = pd.read_csv(fp)
        df['freight_type'] = cat

        dfs.append(df)

    formed_df = pd.concat(dfs, ignore_index=True)

    freight_number_map = {
            "marita": 1,
            "metsat": 2,
            "kalevi": 1,
            "krhiil": 3,
            "metkai": 4,
            "turve": 3,
            "elint": 5,
            "tekst": 6,
            "puukor": 7,
            "papsel": 8,
            "pappai": 8,
            "kokbri": 3,
            "oljytu": 9,
            "oljyru": 9,
            "kemlaa": 10,
            "kummuo": 10,
            "minkai": 4,
            "rauter": 11,
            "jaloml": 11,
            "mltuot": 11,
            "elektr": 11,
            "konela": 11,
            "majon": 11,
            "huonek": 11,
            "jate": 12,
            "rkoljy": 3,
            "kaasu": 3
    }
    formed_df['freight_int'] = formed_df['freight_type'].map(freight_number_map).astype('Int64')
    formed_df.dropna(subset=['freight_int'], inplace=True)

    formed_df = formed_df.groupby(['freight_int', 'len_category', 'mode_id'], as_index=False).agg({'tons': 'sum'})
    
    return formed_df

def freight_multi_year_scaling(d):
    years = list(d.keys())
    result = DataScalingContainer()

    for i in range(len(years) - 1):
        last_period = i == (len(years) - 2)
        s_year, e_year = years[i], years[i+1]
        scaling_steps = e_year - s_year
        logger.info(f'Creating freight scaling for {s_year} to {e_year}.')

        start = d[s_year]
        end = d[e_year]

        assert start.columns.equals(end.columns)

        diff = start.copy()
        diff['tons'] = (end['tons'] - start['tons']) / scaling_steps

        if not last_period:
            e_year = e_year - 1

        scaling = DataScaling(
            start = start,
            diff = diff,
            s_year = s_year,
            e_year = e_year
        )

        result.add(scaling)

    return result

def get_annual_data(start, diff, s_year, t_year):
    scaling_steps = t_year - s_year
    df = start.copy()

    df['tons'] = start['tons'] + (diff['tons'] * scaling_steps)

    df['distance'] = [int(sum(map(int, x)) / 2) if len(x) == 2 else 1000 for x in df['len_category'].str.split('-')]
    df = df[['freight_int', 'distance', 'tons']].copy()

    return df


def get_alt_keys():
    alt_key_map = {
        'KAIP': {
            'ASC': 'ASC_KAIP',
            'ASC_DELTA': 'ASC_DELTA_KAIP',
            'cap': 'cap_KAIP',
            'minlen': 'minlen_KAIP',
            'maxlen': 'maxlen_KAIP' 
        },
        '64t': {
            'ASC': 'ASC_64t',
            'ASC_DELTA': 'ASC_DELTA_64t',
            'cap': 'cap_64t',
            'minlen': 'minlen_64t',
            'maxlen': 'maxlen_64t' 
        },
        '76t': {
            'ASC': 'ASC_64t',
            'ASC_DELTA': 'ASC_DELTA_64t',
            'cap': 'cap_64t',
            'minlen': 'minlen_64t',
            'maxlen': 'maxlen_64t' 
        },
        '40t': {
            'ASC': 'ASC_40t',
            'ASC_DELTA': 'ASC_DELTA_40t',
            'cap': 'cap_40t',
            'minlen': 'minlen_40t',
            'maxlen': 'maxlen_40t' 
        },
        'N2': {
            'ASC': 'ASC_N2',
            'ASC_DELTA': 'ASC_DELTA_N2',
            'cap': 'cap_N2',
            'minlen': 'minlen_N2',
            'maxlen': 'maxlen_N2' 
        }
    }

    return alt_key_map

def allocate_ev_km(g, tolerance=1e-9):
    vehicle = g.name
    g = g.copy()

    weights = g['allocation_weight'].clip(lower=0.0).to_numpy(dtype=float)
    capacities = g['total_km'].clip(lower=0.0).to_numpy(dtype=float)

    available = float(g['available'].iloc[0])
    target = min(max(available, 0.0) , capacities[weights > 0].sum())

    allocated = np.zeros(len(g), dtype=float)
    remaining = target

    while remaining > tolerance:
        residual_capacity = capacities - allocated

        eligible = (weights > 0) & (residual_capacity > tolerance)
        if not eligible.any():
            break

        eligible_weights = weights[eligible]
        weight_sum = eligible_weights.sum()

        if weight_sum <= 0:
            break

        proposed = remaining * eligible_weights / weight_sum
        addition = np.minimum(proposed, residual_capacity[eligible])
        allocated[eligible] += addition

        allocated_now = addition.sum()

        if allocated_now <= tolerance:
            break

        remaining -= allocated_now

    g['allocated_ev_km'] = allocated
    g['unallocated_ev_km'] = max(available - allocated.sum(), 0.0)

    g['vehicle'] = vehicle

    return g

def adjust_vehicle_probabilities(
        current,
        previous,
        group_cols=None,
        vehicle_col='vehicle',
        probability_col='P_vehicle',
        alpha_min=0.30,
        change_scale=0.05,
        tolerance=1e-10):
    
    if group_cols is None:
        group_cols = ['distance']

    current = current.copy()
    previous = previous.copy()

    merge_cols = group_cols + [vehicle_col]
    current['_original_row_order'] = np.arange(len(current))

    current_duplicates = current.duplicated(merge_cols, keep=False)
    if current_duplicates.any():
        duplicate_keys = current.loc[current_duplicates, merge_cols].sort_values(merge_cols).drop_duplicates()
        raise ValueError('Curent P_vehicle data contains duplicates')

    previous_duplicates = previous.duplicated(merge_cols, keep=False)
    if previous_duplicates.any():
        duplicate_keys = previous.loc[previous_duplicates, merge_cols].sort_values(merge_cols).drop_duplicates()
        raise ValueError('Previous P_vehicle data contains duplicates')

    key_check = current[merge_cols].merge(previous[merge_cols], on=merge_cols, how='outer', validate='one_to_one', indicator=True)
    unmatched_keys = key_check.loc[key_check['_merge'].ne('both')]

    if not unmatched_keys.empty:
        raise ValueError('Current and previous vehicle keys do not match')

    current = current.rename(columns={probability_col: 'P_vehicle_desired'})
    previous = previous[merge_cols + [probability_col]].rename(columns={probability_col: 'P_vehicle_previous'})

    result = current.merge(previous, on=merge_cols, how='left', validate='one_to_one', indicator='_previous_probability_merge')
    invalid_merge = result['_previous_probability_merge'].ne('both')

    if invalid_merge.any():
        raise ValueError('Some vehicles did not have a match of previous year')

    result = result.sort_values('_original_row_order').reset_index(drop=True)

    probability_columns = ['P_vehicle_desired', 'P_vehicle_previous']

    for c in probability_columns:
        if result[c].isna().any():
            raise ValueError(f'Missing values detected in {c}')

        if result[c].lt(-tolerance).any():
            raise ValueError(f'Negative values detected in {c}')

        if result[c].gt(1.0 + tolerance).any():
            raise ValueError(f'Over 1 probabilites detected in {c}')

        result[c] = result[c].clip(lower=0.0, upper=1.0)

    desired_sums = result.groupby(group_cols, dropna=False)['P_vehicle_desired'].sum()
    previous_sums = result.groupby(group_cols, dropna=False)['P_vehicle_previous'].sum()

    invalid_desired_sums = desired_sums[~np.isclose(desired_sums, 1.0, atol=tolerance, rtol=0.0)]
    if not invalid_desired_sums.empty:
        raise ValueError('Desired sums not summed to 1 in some groups')

    invalid_previous_sums = previous_sums[~np.isclose(previous_sums, 1.0, atol=tolerance, rtol=0.0)]
    if not invalid_previous_sums.empty:
        raise ValueError('Previous sums not summed to 1 in some groups')

    result['_absolute_probability_change'] = (result['P_vehicle_desired'] - result['P_vehicle_previous']).abs()
    result['probability_transfer'] = 0.5 * result.groupby(group_cols, dropna=False)['_absolute_probability_change'].transform('sum')
    result['adjustment_rate'] = alpha_min + (1.0 - alpha_min) * np.exp(-(result['probability_transfer'] / change_scale) ** 2)
    result['P_vehicle'] = result['P_vehicle_previous'] + result['adjustment_rate'] * (result['P_vehicle_desired'] - result['P_vehicle_previous'])
    result['P_vehicle'] = result['P_vehicle'].clip(lower=0.0, upper=1.0)

    adjusted_sum = result.groupby(group_cols, dropna=True)['P_vehicle'].transform('sum')
    result['P_vehicle'] = np.divide(result['P_vehicle'], adjusted_sum,
                                    out=np.zeros(len(result), dtype=float),
                                    where=adjusted_sum.gt(tolerance))
    result['P_vehicle_realized_change'] = result['P_vehicle'] - result['P_vehicle_previous']
    result['P_vehicle_remaining_gap'] = result['P_vehicle_desired'] - result['P_vehicle']

    final_sums = result.groupby(group_cols, dropna=False)['P_vehicle'].sum()
    invalid_final_sums = final_sums[~np.isclose(final_sums, 1.0, atol=1e-9, rtol=0.0)]

    if not invalid_final_sums.empty:
        raise ValueError('Adjusted P_vehicle does not sum to 1 in some groups!')

    if result['P_vehicle'].lt(-tolerance).any():
        raise ValueError('Negative adjusted P_vehicle probabilities detected!')
    
    if result['P_vehicle'].gt(1.0 + tolerance).any():
        raise ValueError('Adjusted P_vehicle probabilities over 1 detected!')

    return result.drop(columns=['_original_row_order', '_previous_probability_merge', '_absolute_probability_change'])
    

def return_vehicles_to_add(data, y):
    df = pd.DataFrame.from_dict(data, orient='index').reset_index(names='luokitus').rename(columns={0: 'count'})

    EV_mask = df['luokitus'].str.endswith('_EV')
    df.loc[EV_mask, 'kayttovoima_tiivis'] = 'EV'
    df['kayttovoima_tiivis'] = df['kayttovoima_tiivis'].fillna('Diesel')
    df['luokitus'] = df['luokitus'].str.removesuffix('_EV')
    df['model_generated'] = True

    df['import'] = 0
    df['kayttoonottovuosi'] = y
    df['ensirekisterointivuosi'] = y
    df['age_end_of_year'] = 0
    df['grandfathered_removal'] = False

    df = df.loc[df.index.repeat(df['count'])].reset_index(drop=True)
    df.drop(columns=['count'], inplace=True)

    return df

def list_vehicle_additions(df: pd.DataFrame, y: int, S_K: float, S_MID: float, euro: dict, vehicle_parameters: dict, ev_first_year: int = 2020) -> pd.DataFrame:
    df = df.copy()

    s_curve_delay_map = {
        vehicle: values.get('S_curve_delay', 0)
        for vehicle, values in vehicle_parameters.items()
    }

    df['S_curve_delay'] = df['vehicle'].map(s_curve_delay_map).fillna(0)
    df['S_adoption'] = 1 / (1 + np.exp(-S_K * (y - (S_MID + df['S_curve_delay']))))
    df['EV_adoption_rate'] = (df['ev_potential'] * df['S_adoption']).clip(lower=0.0, upper=1.0)
    df['EV_target'] = np.rint(df['rq'] * df['EV_adoption_rate']).astype(int)
    df['Other_target'] = df['rq'].astype(int) - df['EV_target']

    additions = []

    for row in df.itertuples(index=False):
        vehicle_type = row.vehicle
        total_target = int(row.rq)
        requested_ev_target = int(row.EV_target)

        parameters = vehicle_parameters.get(vehicle_type, {})
        age_import_shares = parameters.get('statistical_age_div_not_new', {})
        non_diesel_shares = parameters.get('statistical_dp_div_not_diesel', {})

        age_import_shares = {int(age): float(share) for age, share in age_import_shares.items()}
        non_diesel_shares = {
            dp: (float(values['2025_start']) + min((y - 2025), 2040) * float(values['annual_change']))
            for dp, values in non_diesel_shares.items()
        }

        age_counts = allocate_integer_counts(total=total_target, shares=age_import_shares, remainder_name=0)
        eligible_ages = [age for age, count in age_counts.items() if count > 0 and y - age >= ev_first_year]
        eligible_capacity = sum(age_counts[age] for age in eligible_ages)
        effective_ev_target = min(requested_ev_target, eligible_capacity)
        if effective_ev_target > 0:
            eligible_age_shares = {age: age_counts[age] / eligible_capacity for age in eligible_ages}
            ev_counts_by_age = allocate_integer_counts(total=effective_ev_target, shares=eligible_age_shares)
        else:
            ev_counts_by_age = {}

        for age, age_total in sorted(age_counts.items()):
            commissioning_year = y - age
            ev_count = ev_counts_by_age.get(age, 0)
            non_ev_count = age_total - ev_count

            dp_counts = allocate_integer_counts(total=non_ev_count, shares=non_diesel_shares, remainder_name='Diesel')
            if ev_count > 0:
                dp_counts['EV'] = ev_count

            euro_classes = euro.get(str(commissioning_year), {'Unknown': 1.0})

            for dp_type, dp_count in dp_counts.items():
                if dp_count <= 0:
                    continue

                euro_counts = allocate_integer_counts(total=dp_count, shares=euro_classes)
                for euro_class, count in euro_counts.items():
                    if count <= 0:
                        continue

                    additions.append({
                        'luokitus': vehicle_type,
                        'count': count,
                        'dp': dp_type,
                        'euro_class': euro_class,
                        'import': int(age > 0),
                        'kayttoonottovuosi': commissioning_year,
                        'entry': y,
                        'age_end_of_year': age,
                        'grandfathered_removal': False,
                        'model_generated': True
                    })

    output_columns = [
        'luokitus', 'count', 'dp', 'euro_class', 'import', 'kayttoonottovuosi', 'entry',
        'age_end_of_year', 'grandfathered_removal', 'model_generated'
    ]

    to_add = pd.DataFrame(additions, columns=output_columns)
    if to_add.empty:
        return to_add.drop(columns=['count'])

    return to_add.loc[to_add.index.repeat(to_add['count'])].reset_index(drop=True).drop(columns=['count'])

def list_other_vehicle_additions(y: int, euro: dict, data: dict, g:str, icev_last_year: int | None = None, ev_first_year: int = 2020) -> pd.DataFrame:
    annual_new = data['annual_new']
    bev_levels = data['bev_levels']
    age_divs = data['statistical_age_div_not_new']
    dp_divs = data['statistical_dp_div_not_diesel']

    fallback_group = 'Other'
    bev_cfg = bev_levels.get(g, bev_levels[fallback_group])
    age_import_shares = age_divs.get(g, age_divs[fallback_group])
    non_diesel_shares = dp_divs.get(g, dp_divs[fallback_group])

    total_target = int(annual_new[g])

    S_adoption = 1 / (1 + np.exp(-bev_cfg['S_K'] * (y - bev_cfg['S_MIDPOINT'])))
    requested_ev_target = int(np.rint(total_target * S_adoption))
    age_import_shares = {int(age): float(share) for age, share in age_import_shares.items()}
    non_diesel_shares = {dp: (float(values['2025_start']) + min((y-2025), 2040) * float(values['annual_change']))
                         for dp, values in non_diesel_shares.items()}
    age_counts = allocate_integer_counts(total=total_target, shares=age_import_shares, remainder_name=0)
    max_icev_cap = 0

    for age, count in age_counts.items():
        commissioning_year = y - age
        icev_allowed = (icev_last_year is None or commissioning_year <= icev_last_year)

        if icev_allowed:
            max_icev_cap += count

    requested_non_ev = total_target - requested_ev_target
    effective_non_ev = min(requested_non_ev, max_icev_cap)
    effective_ev_target = total_target - effective_non_ev

    if effective_ev_target > 0:
        eligible_ages = [age for age, count in age_counts.items() if count > 0 and y - age >= ev_first_year]
        eligible_capacity = sum(age_counts[age] for age in eligible_ages)
        effective_ev_target = min(effective_ev_target, eligible_capacity)
        if eligible_capacity > 0:
            eligible_age_shares = {
                age: age_counts[age] / eligible_capacity
                for age in eligible_ages
            }
            ev_counts_by_age = allocate_integer_counts(total=effective_ev_target, shares=eligible_age_shares)
        else:
            ev_counts_by_age = {}
    else:
        ev_counts_by_age = {}

    additions = []

    for age, age_total in sorted(age_counts.items()):
        commissioning_year = y - age
        icev_allowed = (icev_last_year is None or commissioning_year <= icev_last_year)
        ev_count = ev_counts_by_age.get(age, 0)
        non_ev_count = age_total - ev_count

        if not icev_allowed:
            ev_count += non_ev_count
            non_ev_count = 0

        dp_counts = allocate_integer_counts(total=non_ev_count, shares=non_diesel_shares, remainder_name='Diesel')
        if ev_count > 0:
            dp_counts['EV'] = dp_counts.get('EV', 0) + ev_count
        if euro:
            euro_classes = euro.get(str(commissioning_year), {'Unknown': 1.0})
        else:
            euro_classes = {'Not Defined': 1.0}

        for dp_type, dp_count in dp_counts.items():
            if dp_count <= 0:
                continue
            euro_counts = allocate_integer_counts(total=dp_count, shares=euro_classes)
            for euro_class, count in euro_counts.items():
                if count <= 0:
                    continue
                additions.append({
                    'logic': g,
                    'count': count,
                    'dp': dp_type,
                    'euro_class': euro_class,
                    'import': int(age > 0),
                    'kayttoonottovuosi': commissioning_year,
                    'entry': y,
                    'age_end_of_year': age,
                    'grandfathered_removal': False,
                    'model_generated': True
                })

    output_columns = [
        'logic',
        'count',
        'dp',
        'euro_class',
        'import',
        'kayttoonottovuosi',
        'entry',
        'age_end_of_year',
        'grandfathered_removal',
        'model_generated' 
    ]

    to_add = pd.DataFrame(additions, columns=output_columns)
    if to_add.empty:
        return to_add.drop(columns=['count'])

    return to_add.loc[to_add.index.repeat(to_add['count'])].reset_index(drop=True).drop(columns=['count'])