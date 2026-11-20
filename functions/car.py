import pandas as pd
import numpy as np
import geopandas as gpd
import json
from model_values.model_values import location_model_values, car_choice_model_values
import logging

logger = logging.getLogger(__name__)


def divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a), where=b!=0)

def find_location(df, cars_per_zone_owners, used_fleet, new_fleet, loc_key, aggregate_level):

    cars_cols = [col for col in df.columns if col.startswith('cars_') and col != 'cars_total']
    cars_cols_limited = [col for col in cars_cols if col.endswith('*car1')]

    for c in cars_cols_limited:
        col_name = c.replace('*car1', '')
        cols = [col for col in cars_cols if col.startswith(col_name)]
        cars_per_zone_owners[col_name] = cars_per_zone_owners[cols].sum(axis=1)

    cars_per_zone_owners.drop(columns=cars_cols, inplace=True)

    cars_per_zone_owners = cars_per_zone_owners.merge(loc_key, on='input_zone_id', how='left')

    PKS_locations = ['Helsinki', 'Espoo', 'Vantaa', 'Kauniainen']
    pks_urban_locator = (cars_per_zone_owners['KMS'] == 'urban') & (cars_per_zone_owners['municipality'].isin(PKS_locations))
    cars_per_zone_owners.loc[pks_urban_locator, 'KMS'] = 'pks'

    cars_per_zone_owners.drop(columns=loc_key.columns.difference(['input_zone_id']), inplace=True)

    car_sum_cols = cars_per_zone_owners.columns.difference(['input_zone_id', 'KMS'])
    car_sum_total = cars_per_zone_owners[car_sum_cols].sum(axis=1).sum()

    income_levels = {
    "LOW_INCOME": ['sh_income_0_19', 'sh_income_20_39'],
    'MID_INCOME': ['sh_income_40_59', 'sh_income_60_79'],
    'HIGH_INCOME': ['sh_income_80_99', 'sh_income_100_']
    }

    income_columns = {}

    for level, values in income_levels.items():
        cols = [c for c in cars_cols if c.split('*')[1] in values]
        income_columns[f'{level}_CHILDREN'] = [c for c in cols if not 'no_children' in c]
        income_columns[f'{level}_NO_CHILDREN'] = [c for c in cols if 'no_children' in c]

    for name, columns in income_columns.items():
        df[f'{name}_CAR_TOTAL'] = df[columns].sum(axis=1)

    df.drop(columns=cars_cols, inplace=True, errors='ignore')

    car_col_keys = pd.DataFrame(cars_cols)
    car_col_keys.rename(columns={car_col_keys.columns[0]: 'key'}, inplace=True)
    car_col_keys['income_info'] = car_col_keys['key'].str.split('*').str[1].str.lower()
    car_col_keys['children_info'] = car_col_keys['key'].str.split('*').str[2].str.lower()
    car_col_keys['children_raw'] = car_col_keys['children_info'].str.split('_').str[-2].str.lower()

    i_cond = [
        (car_col_keys['income_info'].isin(income_levels['LOW_INCOME'])),
        (car_col_keys['income_info'].isin(income_levels['MID_INCOME'])),
        (car_col_keys['income_info'].isin(income_levels['HIGH_INCOME']))
    ]
    i_res = ['low', 'mid', 'high']
    car_col_keys['income'] = np.select(i_cond, i_res, default=pd.NA)
    car_col_keys['children'] = car_col_keys['children_raw'].ne('no').astype(int)
    car_col_keys.drop(columns=['income_info', 'children_info', 'children_raw'], inplace=True)

    df = df.merge(loc_key, on='input_zone_id', how='left')

    pks_urban_locator = (df['KMS'] == 'urban') & (df['municipality'].isin(PKS_locations))
    df.loc[pks_urban_locator, 'KMS'] = 'pks'
    df.drop(columns=loc_key.columns.difference(['input_zone_id']), inplace=True)

    sum_columns = [col for col in df.columns if col.endswith('_CAR_TOTAL')]
    grouped = df.groupby('KMS')[sum_columns].sum().reset_index()

    grouped = grouped.melt(id_vars=['KMS'], var_name='income_segment', value_name='car_total')
    grouped['children'] = (~grouped['income_segment'].str.contains('_NO_CHILDREN')).astype(int)
    grouped['income'] = grouped['income_segment'].str.split('_').str[0].str.lower()
    grouped.rename(columns={'KMS': 'location'}, inplace=True)

    ALT_ATTR = {
        111: {'vintage':1, 'dp':1, 'size':1},  
        121: {'vintage':1, 'dp':2, 'size':1},  
        131: {'vintage':1, 'dp':3, 'size':1}, 
        141: {'vintage':1, 'dp':4, 'size':1}, 
        112: {'vintage':1, 'dp':1, 'size':2},  
        122: {'vintage':1, 'dp':2, 'size':2},  
        132: {'vintage':1, 'dp':3, 'size':2},  
        142: {'vintage':1, 'dp':4, 'size':2},  
        113: {'vintage':1, 'dp':1, 'size':3},  
        123: {'vintage':1, 'dp':2, 'size':3},  
        133: {'vintage':1, 'dp':3, 'size':3},  
        143: {'vintage':1, 'dp':4, 'size':3},  
        211: {'vintage':2, 'dp':1, 'size':1},  
        221: {'vintage':2, 'dp':2, 'size':1},  
        231: {'vintage':2, 'dp':3, 'size':1},  
        241: {'vintage':2, 'dp':4, 'size':1},  
        212: {'vintage':2, 'dp':1, 'size':2},  
        222: {'vintage':2, 'dp':2, 'size':2},  
        232: {'vintage':2, 'dp':3, 'size':2},  
        242: {'vintage':2, 'dp':4, 'size':2},  
        213: {'vintage':2, 'dp':1, 'size':3},  
        223: {'vintage':2, 'dp':2, 'size':3},  
        233: {'vintage':2, 'dp':3, 'size':3},  
        243: {'vintage':2, 'dp':4, 'size':3},  
        311: {'vintage':3, 'dp':1, 'size':1},  
        321: {'vintage':3, 'dp':2, 'size':1},
        331: {'vintage':3, 'dp':3, 'size':1},
        341: {'vintage':3, 'dp':4, 'size':1},  
        312: {'vintage':3, 'dp':1, 'size':2},  
        322: {'vintage':3, 'dp':2, 'size':2},  
        332: {'vintage':3, 'dp':3, 'size':2},  
        342: {'vintage':3, 'dp':4, 'size':2},  
        313: {'vintage':3, 'dp':1, 'size':3},  
        323: {'vintage':3, 'dp':2, 'size':3}, 
        333: {'vintage':3, 'dp':3, 'size':3}, 
        343: {'vintage':3, 'dp':4, 'size':3} 
    }

    HH_ATTR = {
        1: {'income':'low', 'children':0, 'location':'rural'},
        2: {'income':'low', 'children':1, 'location':'rural'},
        3: {'income':'low', 'children':0, 'location':'middle'},
        4: {'income':'low', 'children':1, 'location':'middle'},
        5: {'income':'low', 'children':0, 'location':'urban'},
        6: {'income':'low', 'children':1, 'location':'urban'},
        7: {'income':'mid', 'children':0, 'location':'rural'},
        8: {'income':'mid', 'children':1, 'location':'rural'},
        9: {'income':'mid', 'children':0, 'location':'middle'},
        10: {'income':'mid', 'children':1, 'location':'middle'},
        11: {'income':'mid', 'children':0, 'location':'urban'},
        12: {'income':'mid', 'children':1, 'location':'urban'},
        13: {'income':'high', 'children':0, 'location':'rural'},
        14: {'income':'high', 'children':1, 'location':'rural'},
        15: {'income':'high', 'children':0, 'location':'middle'},
        16: {'income':'high', 'children':1, 'location':'middle'},
        17: {'income':'high', 'children':0, 'location':'urban'},
        18: {'income':'high', 'children':1, 'location':'urban'},
        19: {'income':'low', 'children':0, 'location':'pks'},
        20: {'income':'low', 'children':1, 'location':'pks'},
        21: {'income':'mid', 'children':0, 'location':'pks'},
        22: {'income':'mid', 'children':1, 'location':'pks'},
        23: {'income':'high', 'children':0, 'location':'pks'},
        24: {'income':'high', 'children':1, 'location':'pks'}
    }

    hh_alternatives = pd.DataFrame.from_dict(HH_ATTR, orient='index').reset_index()
    grouped = grouped.merge(hh_alternatives, on=['location', 'income', 'children'], how='left')
    grouped['hh_id'] = grouped['index']
    hh_owned = grouped[['hh_id', 'car_total']].copy()
    hh_owned.sort_values(by='hh_id', inplace=True)

    location_values = location_model_values()

    ASC_DIESEL = location_values['ASC_DIESEL']
    ASC_EV = location_values['ASC_EV']
    ASC_NEW_M = location_values['ASC_NEW_M']
    ASC_NEW_L = location_values['ASC_NEW_L']
    ASC_OLD_M = location_values['ASC_OLD_M']
    ASC_OLD_L = location_values['ASC_OLD_L'] 
    ASC_PHEV = location_values['ASC_PHEV']
    ASC_SIZE_L = location_values['ASC_SIZE_L'] 
    ASC_SIZE_S = location_values['ASC_SIZE_S']
    B_CHILDREN_LARGE = location_values['B_CHILDREN_LARGE'] 
    B_CHILDREN_SMALL = location_values['B_CHILDREN_SMALL']
    B_MIDDLE_DIESEL = location_values['B_MIDDLE_DIESEL']
    B_MIDDLE_OLD = location_values['B_MIDDLE_OLD']
    B_RURAL_DIESEL = location_values['B_RURAL_DIESEL']
    B_RURAL_OLD = location_values['B_RURAL_OLD']
    B_PKS_EV = location_values['B_PKS_EV']
    B_PKS_OLD = location_values['B_PKS_OLD']

    rows = []

    for hh, hh_att in HH_ATTR.items():
        row = {}
        row['hh'] = hh
        for a, att in ALT_ATTR.items():
            util = (
                ASC_SIZE_S * (att['size'] == 1) + ASC_SIZE_L * (att['size'] == 3) +
                ASC_DIESEL * (att['dp'] == 2) + ASC_PHEV * (att['dp'] == 3) + ASC_EV * (att['dp'] == 4) + 
                ASC_NEW_M * (hh_att['income'] == 'mid') * (att['vintage'] == 1) + ASC_NEW_L * (hh_att['income'] == 'low') * (att['vintage'] == 1) + 
                ASC_OLD_M * (hh_att['income'] == 'mid') * (att['vintage'] == 3) + ASC_OLD_L * (hh_att['income'] == 'low') * (att['vintage'] == 3) + 
                B_CHILDREN_LARGE * hh_att['children'] * (att['size'] == 3) +
                B_CHILDREN_SMALL * hh_att['children'] * (att['size'] == 1) +
                B_RURAL_DIESEL * (att['dp'] == 2) * (hh_att['location'] == 'rural') + B_MIDDLE_DIESEL * (att['dp'] == 2) * (hh_att['location'] == 'middle') +
                B_PKS_EV * (att['dp'] == 4) * (hh_att['location'] == 'pks') +
                B_RURAL_OLD * (att['vintage'] == 3) * (hh_att['location'] == 'rural') +
                B_MIDDLE_OLD * (att['vintage'] == 3) * (hh_att['location'] == 'middle') +
                B_PKS_OLD * (att['vintage'] == 3) * (hh_att['location'] == 'pks')
            )
            row[a] = util
        rows.append(row)

    util_df = pd.DataFrame(rows)

    exp_df = util_df.copy()
    cols = exp_df.columns.difference(['hh'])
    exp_df[cols] = (exp_df[cols].apply(pd.to_numeric, errors='coerce').pipe(np.exp))
    exp_df['row_sum'] = (exp_df[cols].sum(axis=1))
    P_df = exp_df.copy()

    for col in cols:
        P_df[col] = P_df[col] / P_df['row_sum']
    
    P_df.drop(columns='row_sum', inplace=True)

    total_hh = hh_owned['car_total'].sum()
    total_avail = used_fleet['car_total'].sum() + new_fleet['cars'].sum()
    scale = total_avail / total_hh
    hh_owned['scaled'] = hh_owned['car_total'] * scale

    income_series = [v['income'] for v in HH_ATTR.values()]
    children_series = [v['children'] for v in HH_ATTR.values()]
    location_series = [v['location'] for v in HH_ATTR.values()]
    hh_owned['hh_type'] = [
        f"{income}_{'children' if children else 'no_children'}_{location}"
        for income, children, location in zip(income_series, children_series, location_series)
    ]
    hh_owned['hh_type_noloc'] =  [
        f"{income}_{'children' if children else 'no_children'}"
        for income, children in zip(income_series, children_series)
    ]

    group_sums = hh_owned.groupby('hh_type_noloc')['scaled'].sum().reset_index()
    group_sums.rename(columns={'scaled': 'scaled_sum'}, inplace=True)
    hh_owned = hh_owned.merge(group_sums, on='hh_type_noloc', how='left')
    hh_owned['share'] = hh_owned['scaled'] / hh_owned['scaled_sum']
    new_car_shares= hh_owned[['hh_id', 'hh_type', 'share']].copy()

    new_cars = new_fleet.groupby('owner_type')['cars'].sum().reset_index()
    new_cars['children'] = (~new_cars['owner_type'].str.contains('_no_children')).astype(int)
    new_cars['income'] = new_cars['owner_type'].str.split('_').str[0].str.lower()
    new_cars = new_cars.merge(hh_alternatives, on=['income', 'children'], how='left')
    new_cars.rename(columns={'index': 'hh_id'}, inplace=True)
    new_cars = new_cars.merge(new_car_shares[['hh_id', 'share']], on='hh_id', how='left')
    new_cars['new_cars'] = new_cars['cars'] * new_cars['share']
    hh_owned = hh_owned.merge(new_cars[['hh_id', 'new_cars']], on='hh_id', how='left')
    hh_owned['cars_to_locate'] = hh_owned['scaled'] - hh_owned['new_cars']

    total_used = hh_owned['cars_to_locate'].sum()
    new_scale = total_used / car_sum_total

    row_totals = hh_owned.set_index('hh_id')['cars_to_locate']
    row_totals.name = None

    col_totals = used_fleet.set_index('choice')['car_total'].sort_index()
    col_totals.name = None

    P = P_df.set_index('hh').loc[row_totals.index, col_totals.index]
    S = P.mul(row_totals, axis=0)

    def ipf(seed, target_rows, target_cols, max_iter=2000, tol=1e-9):
        X = seed.copy()

        for _ in range(max_iter):
            X = X.mul(target_cols / X.sum(axis=0), axis=1)
            X = X.mul(target_rows / X.sum(axis=1), axis=0)

            if (
                np.allclose(X.sum(axis=1), target_rows, atol=tol) and
                np.allclose(X.sum(axis=0), target_cols, atol=tol)
            ):
                break

        return X
    
    X_float = ipf(S, row_totals, col_totals).reset_index()
    cols = X_float.columns.difference(['hh_id'])
    X_float['sum'] = X_float[cols].sum(axis=1)
    X_shares = X_float.copy()

    for c in cols:
        X_shares[c] = X_shares[c] / X_shares['sum']


    grouped = grouped.merge(X_shares, on='hh_id', how='left').sort_values(by='hh_id').merge(car_col_keys, on=['income', 'children'], how='left')
    grouped.drop(columns=['income_segment', 'car_total', 'children', 'income', 'index', 'hh_id'], inplace=True)


    pivoted = grouped.set_index(['location', 'key']).unstack('key')
    pivoted.columns = [f'{k}*{c}' for c, k in pivoted.columns]

    pivoted = pivoted.reset_index()
    pivoted.rename(columns={'location': 'KMS'}, inplace=True)

    car_choice_columns = pivoted.columns.difference(['KMS'])

    car_choice_columns_car1 = [col for col in car_choice_columns if '*car1*' in col]

    rename_mapping = {col: col.replace('*car1*', '*') for col in car_choice_columns_car1}
    pivoted.rename(columns=rename_mapping, inplace=True)
    pivoted.drop(columns=car_choice_columns, errors='ignore', inplace=True)

    cars_per_zone_owners = cars_per_zone_owners.merge(pivoted, on='KMS', how='left')
    cols_to_remove = cars_per_zone_owners.columns.difference(['input_zone_id', 'municipality', 'KMS'])

    calc_cols = list(rename_mapping.values())
    car_choices = list(ALT_ATTR.keys())

    for car in car_choices:
        cars_per_zone_owners[f'total_{car}'] = 0.0
        car_string = f'*{car}'
        valid_columns = [col for col in calc_cols if col.endswith(car_string)]
        for c in valid_columns:
            share_col = c.replace(car_string, '')
            cars_per_zone_owners[f'total_{car}'] = cars_per_zone_owners[f'total_{car}'] + ( cars_per_zone_owners[share_col] *  cars_per_zone_owners[c] * new_scale)

    cars_per_zone_owners.fillna(0, inplace=True)
    cars_per_zone_owners.drop(columns=cols_to_remove, inplace=True)
    car_choice_cols = cars_per_zone_owners.columns.difference(['input_zone_id', 'KMS'])
    cars_per_zone_owners = cars_per_zone_owners.merge(loc_key, on='input_zone_id', how='left')
    cars_per_zone_owners.fillna('No region data', inplace=True)

    cars_per_region = cars_per_zone_owners.groupby(aggregate_level)[car_choice_cols].sum().reset_index()

    car_total_cols = [col for col in df.columns if col.endswith('_CAR_TOTAL')]
    df = df.merge(loc_key, on='input_zone_id', how='left')
    df[aggregate_level] = df[aggregate_level].fillna('No region data')
    location_shares = df.groupby(aggregate_level)[car_total_cols].sum().reset_index().transpose().reset_index()
    location_shares.columns = location_shares.iloc[0]
    location_shares = location_shares.iloc[1:]
    total_cols = location_shares.columns.difference([aggregate_level])
    location_shares['sum'] = location_shares[total_cols].sum(axis=1)
    location_shares['owner_type'] = (
        location_shares[aggregate_level].str.replace('_CAR_TOTAL', '')
        .str.replace('_INCOME', '').str.lower()
    )
    for c in total_cols:
        location_shares[c] = location_shares[c] / location_shares['sum']
    location_shares = location_shares[['owner_type'] + list(total_cols)].copy()

    vintage = np.where((new_fleet['kovuosi'].max() - new_fleet['kovuosi']) <= 4, 1, 2)
    new_fleet['full_choice'] = vintage * 100 + new_fleet['choice']
    new_choices = new_fleet.groupby(['full_choice', 'owner_type'])['cars'].sum().reset_index()
    new_choices = new_choices.pivot_table(index='owner_type', columns='full_choice', values='cars', fill_value=0).reset_index()
    choice_cols = new_choices.columns.difference(['owner_type'])
    new_choices = new_choices.merge(location_shares, on='owner_type', how='left')

    car_locations = {}

    for region in total_cols:
        for choice in choice_cols:
            car_locations[f'{choice}_{region}'] = new_choices[region] * new_choices[choice]

    car_locations_df = pd.DataFrame(car_locations)
    new_choices = pd.concat([new_choices, car_locations_df], axis=1)
    new_choices.drop(columns=list(set(total_cols) | set(choice_cols)), inplace=True, errors='ignore')
    new_choices = new_choices.transpose().reset_index()
    new_choices.columns = new_choices.iloc[0]
    new_choices = new_choices.iloc[1:]
    sum_cols = new_choices.columns.difference(['owner_type'])
    new_choices['total'] = new_choices[sum_cols].sum(axis=1)
    new_choices[['choice', 'region']] = new_choices['owner_type'].str.split('_', n=1, expand=True)
    new_choices = new_choices[['region', 'choice', 'total']].copy()

   
    new_choices_by_region = new_choices.pivot(index='region', columns='choice', values='total').reset_index()
    new_choices_by_region.rename(columns={'region': aggregate_level}, inplace=True)
    new_choices_by_region = new_choices_by_region.rename(columns=lambda c: f"new_cars_{c}" if str(c).isdigit() else c)
    new_choices_by_region.set_index(aggregate_level)
    cars_per_region.set_index(aggregate_level)

    return cars_per_region, new_choices_by_region

def get_income_shares(df, cars_per_zone_owners, total_fleet, loc_key):
    age_conditions = [
        total_fleet['age_end_of_year'] <= 4,
        total_fleet['age_end_of_year'] <= 10,
        total_fleet['age_end_of_year'] > 10
    ]

    age_results = [1, 2, 3]

    total_fleet['vintage'] = np.select(age_conditions, age_results, default=9)
    ### Since all cars need location, make not_estimated to mid-midsize-Petrol as default
    total_fleet['full_choice'] = np.where(
        (total_fleet['vintage'] == 9) | (total_fleet['choice'] == 99),
        212,
        total_fleet['vintage'] * 100 + total_fleet['choice']
    )

    total_fleet = total_fleet.groupby('full_choice').size().reset_index()
    total_fleet.rename(columns={'full_choice': 'choice', 0: 'car_total'}, inplace=True)

    cars_cols = [col for col in df.columns if col.startswith('cars_') and col != 'cars_total']
    cars_cols_limited = [col for col in cars_cols if col.endswith('*car1')]

    for c in cars_cols_limited:
        col_name = c.replace('*car1', '')
        cols = [col for col in cars_cols if col.startswith(col_name)]
        cars_per_zone_owners[col_name] = cars_per_zone_owners[cols].sum(axis=1)

    cars_per_zone_owners.drop(columns=cars_cols, inplace=True)

    cars_per_zone_owners = cars_per_zone_owners.merge(loc_key, on='input_zone_id', how='left')

    PKS_locations = ['Helsinki', 'Espoo', 'Vantaa', 'Kauniainen']
    pks_urban_locator = (cars_per_zone_owners['KMS'] == 'urban') & (cars_per_zone_owners['municipality'].isin(PKS_locations))
    cars_per_zone_owners.loc[pks_urban_locator, 'KMS'] = 'pks'

    cars_per_zone_owners.drop(columns=loc_key.columns.difference(['input_zone_id']), inplace=True)

    car_sum_cols = cars_per_zone_owners.columns.difference(['input_zone_id', 'KMS'])
    car_sum_total = cars_per_zone_owners[car_sum_cols].sum(axis=1).sum()

    income_levels = {
    "LOW_INCOME": ['sh_income_0_19', 'sh_income_20_39'],
    'MID_INCOME': ['sh_income_40_59', 'sh_income_60_79'],
    'HIGH_INCOME': ['sh_income_80_99', 'sh_income_100_']
    }

    income_columns = {}

    for level, values in income_levels.items():
        cols = [c for c in cars_cols if c.split('*')[1] in values]
        income_columns[f'{level}_CHILDREN'] = [c for c in cols if not 'no_children' in c]
        income_columns[f'{level}_NO_CHILDREN'] = [c for c in cols if 'no_children' in c]

    for name, columns in income_columns.items():
        df[f'{name}_CAR_TOTAL'] = df[columns].sum(axis=1)

    df.drop(columns=cars_cols, inplace=True, errors='ignore')

    car_col_keys = pd.DataFrame(cars_cols)
    car_col_keys.rename(columns={car_col_keys.columns[0]: 'key'}, inplace=True)
    car_col_keys['income_info'] = car_col_keys['key'].str.split('*').str[1].str.lower()
    car_col_keys['children_info'] = car_col_keys['key'].str.split('*').str[2].str.lower()
    car_col_keys['children_raw'] = car_col_keys['children_info'].str.split('_').str[-2].str.lower()

    i_cond = [
        (car_col_keys['income_info'].isin(income_levels['LOW_INCOME'])),
        (car_col_keys['income_info'].isin(income_levels['MID_INCOME'])),
        (car_col_keys['income_info'].isin(income_levels['HIGH_INCOME']))
    ]
    i_res = ['low', 'mid', 'high']
    car_col_keys['income'] = np.select(i_cond, i_res, default=pd.NA)
    car_col_keys['children'] = car_col_keys['children_raw'].ne('no').astype(int)
    car_col_keys.drop(columns=['income_info', 'children_info', 'children_raw'], inplace=True)

    df = df.merge(loc_key, on='input_zone_id', how='left')

    pks_urban_locator = (df['KMS'] == 'urban') & (df['municipality'].isin(PKS_locations))
    df.loc[pks_urban_locator, 'KMS'] = 'pks'
    df.drop(columns=loc_key.columns.difference(['input_zone_id']), inplace=True)

    sum_columns = [col for col in df.columns if col.endswith('_CAR_TOTAL')]
    grouped = df.groupby('KMS')[sum_columns].sum().reset_index()

    grouped = grouped.melt(id_vars=['KMS'], var_name='income_segment', value_name='car_total')
    grouped['children'] = (~grouped['income_segment'].str.contains('_NO_CHILDREN')).astype(int)
    grouped['income'] = grouped['income_segment'].str.split('_').str[0].str.lower()
    grouped.rename(columns={'KMS': 'location'}, inplace=True)

    ALT_ATTR = {
        111: {'vintage':1, 'dp':1, 'size':1},  
        121: {'vintage':1, 'dp':2, 'size':1},  
        131: {'vintage':1, 'dp':3, 'size':1}, 
        141: {'vintage':1, 'dp':4, 'size':1}, 
        112: {'vintage':1, 'dp':1, 'size':2},  
        122: {'vintage':1, 'dp':2, 'size':2},  
        132: {'vintage':1, 'dp':3, 'size':2},  
        142: {'vintage':1, 'dp':4, 'size':2},  
        113: {'vintage':1, 'dp':1, 'size':3},  
        123: {'vintage':1, 'dp':2, 'size':3},  
        133: {'vintage':1, 'dp':3, 'size':3},  
        143: {'vintage':1, 'dp':4, 'size':3},  
        211: {'vintage':2, 'dp':1, 'size':1},  
        221: {'vintage':2, 'dp':2, 'size':1},  
        231: {'vintage':2, 'dp':3, 'size':1},  
        241: {'vintage':2, 'dp':4, 'size':1},  
        212: {'vintage':2, 'dp':1, 'size':2},  
        222: {'vintage':2, 'dp':2, 'size':2},  
        232: {'vintage':2, 'dp':3, 'size':2},  
        242: {'vintage':2, 'dp':4, 'size':2},  
        213: {'vintage':2, 'dp':1, 'size':3},  
        223: {'vintage':2, 'dp':2, 'size':3},  
        233: {'vintage':2, 'dp':3, 'size':3},  
        243: {'vintage':2, 'dp':4, 'size':3},  
        311: {'vintage':3, 'dp':1, 'size':1},  
        321: {'vintage':3, 'dp':2, 'size':1},
        331: {'vintage':3, 'dp':3, 'size':1},
        341: {'vintage':3, 'dp':4, 'size':1},  
        312: {'vintage':3, 'dp':1, 'size':2},  
        322: {'vintage':3, 'dp':2, 'size':2},  
        332: {'vintage':3, 'dp':3, 'size':2},  
        342: {'vintage':3, 'dp':4, 'size':2},  
        313: {'vintage':3, 'dp':1, 'size':3},  
        323: {'vintage':3, 'dp':2, 'size':3}, 
        333: {'vintage':3, 'dp':3, 'size':3}, 
        343: {'vintage':3, 'dp':4, 'size':3} 
    }

    HH_ATTR = {
        1: {'income':'low', 'children':0, 'location':'rural'},
        2: {'income':'low', 'children':1, 'location':'rural'},
        3: {'income':'low', 'children':0, 'location':'middle'},
        4: {'income':'low', 'children':1, 'location':'middle'},
        5: {'income':'low', 'children':0, 'location':'urban'},
        6: {'income':'low', 'children':1, 'location':'urban'},
        7: {'income':'mid', 'children':0, 'location':'rural'},
        8: {'income':'mid', 'children':1, 'location':'rural'},
        9: {'income':'mid', 'children':0, 'location':'middle'},
        10: {'income':'mid', 'children':1, 'location':'middle'},
        11: {'income':'mid', 'children':0, 'location':'urban'},
        12: {'income':'mid', 'children':1, 'location':'urban'},
        13: {'income':'high', 'children':0, 'location':'rural'},
        14: {'income':'high', 'children':1, 'location':'rural'},
        15: {'income':'high', 'children':0, 'location':'middle'},
        16: {'income':'high', 'children':1, 'location':'middle'},
        17: {'income':'high', 'children':0, 'location':'urban'},
        18: {'income':'high', 'children':1, 'location':'urban'},
        19: {'income':'low', 'children':0, 'location':'pks'},
        20: {'income':'low', 'children':1, 'location':'pks'},
        21: {'income':'mid', 'children':0, 'location':'pks'},
        22: {'income':'mid', 'children':1, 'location':'pks'},
        23: {'income':'high', 'children':0, 'location':'pks'},
        24: {'income':'high', 'children':1, 'location':'pks'}
    }

    hh_alternatives = pd.DataFrame.from_dict(HH_ATTR, orient='index').reset_index()
    grouped = grouped.merge(hh_alternatives, on=['location', 'income', 'children'], how='left')
    grouped['hh_id'] = grouped['index']
    hh_owned = grouped[['hh_id', 'car_total']].copy()
    hh_owned.sort_values(by='hh_id', inplace=True)

    location_values = location_model_values()

    ASC_DIESEL = location_values['ASC_DIESEL']
    ASC_EV = location_values['ASC_EV']
    ASC_NEW_M = location_values['ASC_NEW_M']
    ASC_NEW_L = location_values['ASC_NEW_L']
    ASC_OLD_M = location_values['ASC_OLD_M']
    ASC_OLD_L = location_values['ASC_OLD_L'] 
    ASC_PHEV = location_values['ASC_PHEV']
    ASC_SIZE_L = location_values['ASC_SIZE_L'] 
    ASC_SIZE_S = location_values['ASC_SIZE_S']
    B_CHILDREN_LARGE = location_values['B_CHILDREN_LARGE'] 
    B_CHILDREN_SMALL = location_values['B_CHILDREN_SMALL']
    B_MIDDLE_DIESEL = location_values['B_MIDDLE_DIESEL']
    B_MIDDLE_OLD = location_values['B_MIDDLE_OLD']
    B_RURAL_DIESEL = location_values['B_RURAL_DIESEL']
    B_RURAL_OLD = location_values['B_RURAL_OLD']
    B_PKS_EV = location_values['B_PKS_EV']
    B_PKS_OLD = location_values['B_PKS_OLD']

    rows = []

    for hh, hh_att in HH_ATTR.items():
        row = {}
        row['hh'] = hh
        for a, att in ALT_ATTR.items():
            util = (
                ASC_SIZE_S * (att['size'] == 1) + ASC_SIZE_L * (att['size'] == 3) +
                ASC_DIESEL * (att['dp'] == 2) + ASC_PHEV * (att['dp'] == 3) + ASC_EV * (att['dp'] == 4) + 
                ASC_NEW_M * (hh_att['income'] == 'mid') * (att['vintage'] == 1) + ASC_NEW_L * (hh_att['income'] == 'low') * (att['vintage'] == 1) + 
                ASC_OLD_M * (hh_att['income'] == 'mid') * (att['vintage'] == 3) + ASC_OLD_L * (hh_att['income'] == 'low') * (att['vintage'] == 3) + 
                B_CHILDREN_LARGE * hh_att['children'] * (att['size'] == 3) +
                B_CHILDREN_SMALL * hh_att['children'] * (att['size'] == 1) +
                B_RURAL_DIESEL * (att['dp'] == 2) * (hh_att['location'] == 'rural') + B_MIDDLE_DIESEL * (att['dp'] == 2) * (hh_att['location'] == 'middle') +
                B_PKS_EV * (att['dp'] == 4) * (hh_att['location'] == 'pks') +
                B_RURAL_OLD * (att['vintage'] == 3) * (hh_att['location'] == 'rural') +
                B_MIDDLE_OLD * (att['vintage'] == 3) * (hh_att['location'] == 'middle') +
                B_PKS_OLD * (att['vintage'] == 3) * (hh_att['location'] == 'pks')
            )
            row[a] = util
        rows.append(row)

    util_df = pd.DataFrame(rows)

    exp_df = util_df.copy()
    cols = exp_df.columns.difference(['hh'])
    exp_df[cols] = (exp_df[cols].apply(pd.to_numeric, errors='coerce').pipe(np.exp))
    exp_df['row_sum'] = (exp_df[cols].sum(axis=1))
    P_df = exp_df.copy()

    for col in cols:
        P_df[col] = P_df[col] / P_df['row_sum']
    
    P_df.drop(columns='row_sum', inplace=True)

    total_hh = hh_owned['car_total'].sum()
    total_avail = total_fleet['car_total'].sum()
    scale = total_avail / total_hh
    hh_owned['scaled'] = hh_owned['car_total'] * scale

    income_series = [v['income'] for v in HH_ATTR.values()]
    children_series = [v['children'] for v in HH_ATTR.values()]
    hh_owned['hh_type_noloc'] =  [
        f"{income}_{'children' if children else 'no_children'}"
        for income, children in zip(income_series, children_series)
    ]

    hh_owned['cars_to_locate'] = hh_owned['scaled']

    row_totals = hh_owned.set_index('hh_id')['cars_to_locate']
    row_totals.name = None

    col_totals = total_fleet.set_index('choice')['car_total'].sort_index()
    col_totals.name = None


    P = P_df.set_index('hh').loc[row_totals.index, col_totals.index]
    S = P.mul(row_totals, axis=0)
    
    def ipf(seed, target_rows, target_cols, max_iter=2000, tol=1e-9):
        X = seed.copy()

        for _ in range(max_iter):
            X = X.mul(target_cols / X.sum(axis=0), axis=1)
            X = X.mul(target_rows / X.sum(axis=1), axis=0)

            if (
                np.allclose(X.sum(axis=1), target_rows, atol=tol) and
                np.allclose(X.sum(axis=0), target_cols, atol=tol)
            ):
                break

        return X
    
    X_float = ipf(S, row_totals, col_totals).reset_index()
    agg_cols = X_float.columns.difference(['hh_id'])
    X = X_float.merge(hh_owned[['hh_id', 'hh_type_noloc']], on='hh_id', how='left')
    X['income'] = X['hh_type_noloc'].str.split('_').str[0]

    for name, c in [('Petrol', '1'), ('Diesel', '2'), ('PHEV', '3'), ('EV', '4')]:
        cols = [col for col in agg_cols if str(col)[1] == c]
        X[name] = X[cols].sum(axis=1)

    sum_cols = ['Petrol', 'Diesel', 'PHEV', 'EV']
    X = X.groupby('income')[sum_cols].sum().reset_index()
    X['sum'] = X[sum_cols].sum(axis=1)

    return_cols = ['income']

    for col in sum_cols:
        colname = f'{col}_share'
        X[colname] = X[col] / X['sum']
        return_cols.append(colname)
    
    ### SHARES PER INCOME FOR REPORTING
    shares_per_income = X[return_cols]

    X_float['sum'] = X_float[agg_cols].sum(axis=1)
    X_shares = X_float.copy()

    for c in agg_cols:
        X_shares[c] = X_shares[c] / X_shares['sum']

    grouped = grouped.merge(X_shares, on='hh_id', how='left').sort_values(by='hh_id').merge(car_col_keys, on=['income', 'children'], how='left')
    grouped.drop(columns=['income_segment', 'car_total', 'children', 'income', 'index', 'hh_id'], inplace=True)


    pivoted = grouped.set_index(['location', 'key']).unstack('key')
    pivoted.columns = [f'{k}*{c}' for c, k in pivoted.columns]

    pivoted = pivoted.reset_index()
    pivoted.rename(columns={'location': 'KMS'}, inplace=True)

    car_choice_columns = pivoted.columns.difference(['KMS'])

    car_choice_columns_car1 = [col for col in car_choice_columns if '*car1*' in col]

    rename_mapping = {col: col.replace('*car1*', '*') for col in car_choice_columns_car1}
    pivoted.rename(columns=rename_mapping, inplace=True)
    pivoted.drop(columns=car_choice_columns, errors='ignore', inplace=True)

    cars_per_zone_owners = cars_per_zone_owners.merge(pivoted, on='KMS', how='left')
    cols_to_remove = cars_per_zone_owners.columns.difference(['input_zone_id', 'municipality', 'KMS'])

    calc_cols = list(rename_mapping.values())
    car_choices = list(ALT_ATTR.keys())

    for car in car_choices:
        cars_per_zone_owners[f'total_{car}'] = 0.0
        car_string = f'*{car}'
        valid_columns = [col for col in calc_cols if col.endswith(car_string)]
        for c in valid_columns:
            share_col = c.replace(car_string, '')
            cars_per_zone_owners[f'total_{car}'] = cars_per_zone_owners[f'total_{car}'] + ( cars_per_zone_owners[share_col] *  cars_per_zone_owners[c] )
    
    cars_per_zone_owners.fillna(0, inplace=True)
    cars_per_zone_owners.drop(columns=cols_to_remove, inplace=True)
    car_choice_cols = cars_per_zone_owners.columns.difference(['input_zone_id', 'KMS'])
    cars_per_zone_owners = cars_per_zone_owners.merge(loc_key, on='input_zone_id', how='left')
    cars_per_zone_owners.fillna('No region data', inplace=True)

    aggregate_level = 'input_zone_id'
    cars_per_region = cars_per_zone_owners.groupby(aggregate_level)[car_choice_cols].sum().reset_index()
    agg_cols = cars_per_region.columns.difference(['input_zone_id'])

    for name, c in [('Petrol', '1'), ('Diesel', '2'), ('PHEV', '3'), ('EV', '4')]:
        cols = [col for col in agg_cols if str(col)[7] == c]
        cars_per_region[name] = cars_per_region[cols].sum(axis=1)

    cars_per_region.drop(columns=agg_cols, inplace=True)

    driving_powers = ['Petrol', 'Diesel', 'PHEV', 'EV']
    cars_per_region['sum'] = cars_per_region[driving_powers].sum(axis=1)

    for dp in driving_powers:
        cars_per_region[f'{dp}_share'] = cars_per_region[dp] / cars_per_region['sum']

    income_cols = ['LOW_INCOME_CHILDREN_CAR_TOTAL',
       'LOW_INCOME_NO_CHILDREN_CAR_TOTAL', 'MID_INCOME_CHILDREN_CAR_TOTAL',
       'MID_INCOME_NO_CHILDREN_CAR_TOTAL', 'HIGH_INCOME_CHILDREN_CAR_TOTAL',
       'HIGH_INCOME_NO_CHILDREN_CAR_TOTAL']
    
    car_locations = cars_per_region.merge(df[['input_zone_id'] + income_cols], on='input_zone_id', how='left')

    car_locations['income_sum'] = car_locations[income_cols].sum(axis=1)
    car_locations = car_locations[car_locations['income_sum'] > 0].copy()

    for i in income_cols:
        car_locations[f'{i}_share'] = car_locations[i] / car_locations['income_sum']
    
    car_locations.drop(columns=income_cols + driving_powers + ['sum'], inplace=True)
    car_locations = car_locations.merge(loc_key[['input_zone_id', 'sh_row_or_detached']], on='input_zone_id', how='left')
    
    return car_locations
   
def fleet_share_divider(fleet_size):
    share_new = 0.7
    share_new_low = 0.168
    share_new_mid = 0.417
    share_import_low = 0.131
    share_import_mid = 0.383

    new_size = int(np.round(fleet_size * share_new, 0))
    import_size = fleet_size - new_size

    n_low_size = int(np.round(new_size * share_new_low, 0))
    n_mid_size = int(np.round(new_size * share_new_mid, 0))
    n_high_size = new_size - n_low_size - n_mid_size

    i_low_size = int(np.round(import_size * share_import_low, 0))
    i_mid_size = int(np.round(import_size * share_import_mid, 0))
    i_high_size = import_size - i_low_size - i_mid_size

    return n_low_size, n_mid_size, n_high_size, i_low_size, i_mid_size, i_high_size

def prep_new_choices(year, df, energy_costs, car_pricing, taxfile):

    import_deviation = {
        1:	0.162,
        2:	0.155,
        3:	0.199,
        4:	0.156,
        5:	0.080,
        6:	0.049,
        12:	0.199
    }

    lookup_years = [year - i for i in import_deviation.keys()]
    lookup_years.append(year)

    df = df[df['kovuosi'].isin(lookup_years)].copy()

    car_price_df = (
        pd.DataFrame(car_pricing)
        .stack()
        .reset_index()
        .rename(columns={'level_0': 'year', 'level_1': 'choice', 0: 'price'})
    )

    energy_prices = {c: v.get(year) for c, v in energy_costs.items()}

    PHEV_E_share = 0.35
    corr_E = 1.2
    df['corr_F'] = np.where(df['ConsT'] == 'WLTP', 1.1, 1.3)


    ### Limit pricing to current year levels, assuming they affect the relative pricing for imports
    car_price_df = car_price_df[car_price_df['year'] == year].copy()
    car_price_df['purchase_price'] = car_price_df['price']

    df = df.merge(car_price_df[['choice', 'purchase_price']], on='choice', how='left')

    tax_wltp = pd.read_excel(taxfile, sheet_name='WLTP')
    tax_nedc = pd.read_excel(taxfile, sheet_name='NEDC')
    tax_dp = pd.read_excel(taxfile, sheet_name='KV')
    tax_reg = pd.read_excel(taxfile, sheet_name='AUTOVERO')

    tax_dp.drop(columns=['massa-arvio', 'HUOM'], inplace=True)
    tax_dp.drop(tax_dp[tax_dp['dp'] == 'Missing'].index, inplace=True)

    tax_wltp.rename(columns={year: 'value', 'wltp': 'co2'}, inplace=True)
    tax_nedc.rename(columns={year: 'value', 'nedc': 'co2'}, inplace=True)
    tax_wltp['ConsT'] = 'WLTP'
    tax_nedc['ConsT'] = 'NEDC'

    co2_tax = pd.concat([tax_wltp[['co2', 'value', 'ConsT']], tax_nedc[['co2', 'value', 'ConsT']]], ignore_index=True)
    tax_dp.rename(columns={year: 'dp_tax'}, inplace=True)

    df['co2'] = np.round(df['CO2_em'], 0)
    df = df.merge(co2_tax, on=['co2', 'ConsT'], how='left').merge(tax_dp[['dp', 'dp_tax']], on='dp', how='left')
    df['annual_tax'] = (df['value'] + (df['dp_tax'] / 100 * df['dp_weight'])) * 365


    fuel_use_mapping = {
        'Petrol': 'Petrol',
        'Diesel': 'Diesel',
        'Gas': 'Gas',
        'PHEVb': 'Petrol',
        'PHEVd': 'Diesel'
    }

    fuel_cons = np.where(
        df['dp'].isin(['PHEVb', 'PHEVd']),
        df['ConsF'] * df['corr_F'] * (1 - PHEV_E_share),
        df['ConsF'] * df['corr_F']
    )
    elec_cons = np.where(
        df['dp'].isin(['PHEVb', 'PHEVd']),
        df['ConsE'] * corr_E * (PHEV_E_share),
        df['ConsE'] * corr_E
    )
    mapped_fuel_use = df['dp'].map(fuel_use_mapping)


    fuel_price = (fuel_cons / 100) * mapped_fuel_use.map(energy_prices).fillna(0)
    elec_price = (elec_cons / 1000) * (energy_prices.get('Elec', 0) or 0)
    df['use_costs'] = fuel_price + elec_price
    df['acost'] = df['use_costs'] * 14400 + df['annual_tax']

    return df, import_deviation

def calc_avg_cost(df, fl, y, aggregate_level, energy_costs, mileage_path, assumed_maintenance_cost):
    age_conditions = [
        df['age_end_of_year'] <= 4,
        df['age_end_of_year'] <= 10,
        df['age_end_of_year'] > 10
    ]

    age_results = [1, 2, 3]

    df['vintage'] = np.select(age_conditions, age_results, default=2)
    df['full_choice'] = np.where(
        df['choice'] == 99,
        df['vintage'] * 100 + 12,
        df['vintage'] * 100 + df['choice']
    )

    cols_to_remove = ['ajoneuvonkaytto', 'istumapaikkojenLkm', 'omamassa', 'teknSuurSallKokmassa', 'tieliikSuurSallKokmassa',
                      'ajonKokPituus', 'ajonLeveys', 'ajonKorkeus', 'iskutilavuus', 'suurinNettoteho', 'ahdin', 'mallimerkinta',
                      'kunta', 'matkamittarilukema', 'jarnro', 'entry', 'imported', 'exit', 'sizeClass', 'CO2_t',
                      'pickedValue', 'Kuntaryhma', 'Kuntaryhma_FI', 'CO2_em', 'AVGValue', 'model_generated',
                      'choice', 'vintage']
    df.drop(columns=cols_to_remove, inplace=True, errors='ignore')

    energy_prices = {c: v.get(y) for c, v in energy_costs.items()}
    PHEV_E_share = 0.35
    corr_E = 1.2
    df['corr_F'] = np.where(df['ConsT'] == 'WLTP', 1.1, 1.3)
    df['ConsE'] = df['ConsE'].fillna(0)
    df['ConsF'] = df['ConsF'].fillna(0)

    fuel_use_mapping = {
        'Petrol': 'Petrol',
        'Diesel': 'Diesel',
        'Gas': 'Gas',
        'PHEVb': 'Petrol',
        'PHEVd': 'Diesel'
    }

    fuel_cons = np.where(
        df['dp'].isin(['PHEVb', 'PHEVd']),
        df['ConsF'] * df['corr_F'] * (1 - PHEV_E_share),
        df['ConsF'] * df['corr_F']
    )
    elec_cons = np.where(
        df['dp'].isin(['PHEVb', 'PHEVd']),
        df['ConsE'] * corr_E * (PHEV_E_share),
        df['ConsE'] * corr_E
    )
    mapped_fuel_use = df['dp'].map(fuel_use_mapping)

    df['l_per_km'] = (fuel_cons / 100)
    df['kwh_per_km'] = (elec_cons / 1000)

    fuel_price = (fuel_cons / 100) * mapped_fuel_use.map(energy_prices).fillna(0)
    elec_price = (elec_cons / 1000) * (energy_prices.get('Elec', 0) or 0)
    df['use_costs'] = fuel_price + elec_price

    # ADD MILEAGE LEVELS FOR EACH FOR SCALING NEW VS OLD

    mileage_div = pd.read_csv(mileage_path, sep=';').rename(columns={'age': 'age_end_of_year'})
    mileage_div = mileage_div.loc[mileage_div['age_end_of_year'] <= 100, ['age_end_of_year', 'Petrol', 'Diesel', 'EV', 'Gas', 'Flex', 'PHEVb', 'PHEVd', 'Car_other']].copy()
    mileage_div = mileage_div.melt(id_vars=['age_end_of_year'], var_name='dp_mapping', value_name='mileage')
    df['dp_mapping'] = np.where(df['dp'].isin(mileage_div['dp_mapping'].unique()), df['dp'], 'Car_other')
    df = df.merge(mileage_div, on=['age_end_of_year', 'dp_mapping'], how='left')
    df.drop(columns='dp_mapping', inplace=True)


    df['assumed_annual_drop'] = df['EUR_value'] * 0.12
    df['assumed_per_km_drop'] = df['assumed_annual_drop'] * 0.3 / df['mileage']
    df['cost_per_km'] = df['use_costs'] + df['assumed_per_km_drop'] + assumed_maintenance_cost
    df['mileage_weighted'] = df['cost_per_km'] * df['mileage']
    df['liters_weighted'] = df['l_per_km'] * df['mileage']
    df['kwh_weighted'] = df['kwh_per_km'] * df['mileage']
    
    g = df.groupby('full_choice').agg({'mileage': 'mean', 'mileage_weighted': 'mean', 'liters_weighted': 'mean', 'kwh_weighted': 'mean'}).reset_index()

    fl.drop(columns=['totals'], inplace=True)
    fl = fl.melt(id_vars=[aggregate_level], var_name='full_choice', value_name='amount')

    fl['full_choice'] = fl['full_choice'].str.replace('sum_', '').astype(int)
    fl = fl.merge(g, on='full_choice', how='left')
    fl['total_mileage_weighted'] = fl['amount'] * fl['mileage_weighted']
    fl['total_mileage'] = fl['amount'] * fl['mileage']
    total_liters = fl['amount'] * fl['liters_weighted']
    total_kwh = fl['amount'] * fl['kwh_weighted']
    fl['av_l'] = total_liters / fl['total_mileage']
    fl['av_kwh'] = total_kwh / fl['total_mileage']

    dp_number = fl['full_choice'].astype(str).str[1]
    cond = [
        dp_number == '3',
        dp_number == '4'
    ]
    res = ['PHEV', 'EV']
    fl['type'] = np.select(cond, res, default='Others')
    fl['type_all'] = 'all'
    fl_g = fl.groupby([aggregate_level, 'type']).agg({'amount': 'sum', 'total_mileage_weighted': 'sum', 'total_mileage': 'sum'}).reset_index()
    fl_all = fl.groupby([aggregate_level, 'type_all']).agg({'amount': 'sum', 'total_mileage_weighted': 'sum', 'total_mileage': 'sum'}).reset_index()
    fl_g['cost_avg'] = divide(fl_g['total_mileage_weighted'], fl_g['total_mileage'])
    fl_all['cost_avg'] = divide(fl_all['total_mileage_weighted'], fl_all['total_mileage'])

    costs_location = fl_g.pivot_table(
        index=aggregate_level,
        columns='type',
        values=['amount', 'cost_avg', 'total_mileage']
    )
    all_costs = fl_all[[aggregate_level, 'cost_avg']].rename(columns={'cost_avg': 'cost_avg_all'}).set_index(aggregate_level)
    costs_location.columns = [f'{v}_{t}' for v, t in costs_location.columns]
    costs_location = costs_location.join(all_costs)
    summed_cols = ['amount_EV', 'amount_PHEV', 'amount_Others']
    mileage_summed = ['total_mileage_EV', 'total_mileage_PHEV', 'total_mileage_Others']
    car_sum = costs_location[summed_cols].sum(axis=1)
    mileage_sum = costs_location[mileage_summed].sum(axis=1)

    costs_location['share_EV'] = costs_location['amount_EV'] / car_sum
    costs_location['share_PHEV'] = costs_location['amount_PHEV'] / car_sum
    costs_location['share_Others'] = costs_location['amount_Others'] / car_sum
    costs_location['mileage_share_EV'] = costs_location['total_mileage_EV'] / mileage_sum
    costs_location['mileage_share_PHEV'] = costs_location['total_mileage_PHEV'] / mileage_sum
    costs_location['mileage_share_Others'] = costs_location['total_mileage_Others'] / mileage_sum

    costs_location.drop(columns=summed_cols, inplace=True)
    costs_location.drop(columns=mileage_summed, inplace=True)

    return costs_location

def cost_export_json(df, path):
    wf = df.loc['Whole Finland']

    vehicle_km_cost = {
        'icev': float(wf['cost_avg_Others']),
        'bev': float(wf['cost_avg_EV']),
        'phev': float(wf['cost_avg_PHEV']),
        'car': float(wf['cost_avg_all'])
    }

    car_shares = {}

    for county, row in df.iterrows():
        key = 'default' if county == 'Whole Finland' else county

        car_shares[key] = {
            'bev': float(row['mileage_share_EV']),
            'phev': float(row['mileage_share_PHEV'])
        }

    json_out = {
        'vehicle_km_cost': vehicle_km_cost,
        'car_shares': car_shares
    }

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(json_out, f, indent=4)

    
def car_choice(y, df, nc, id, new_size, av_proxy_path):
    betas = car_choice_model_values()

    ### Add model availability proxy for choices
    av_proxy = pd.read_json(av_proxy_path)
    nc = nc.merge(av_proxy, on=['mallimerkinta', 'kovuosi'], how='left')
    nc['av_proxy'] = nc['av_proxy'].fillna(1.0)

    gamma_map = {
        11: 0.0,
        12: 0.0,
        13: 0.0,
        21: 3.0344,
        22: 0.0,
        23: 0.0,
        31: 1.664,
        32: 0.0,
        33: 0.0,
        41: 1.157,
        42: 0.0,
        43: 0.0
    }

    children_1 = 0.48
    children_2 = 0.36
    children_3 = 0.16
    child_dist = np.array([0.48, 0.36, 0.16])
    child_dist = np.asarray(child_dist, dtype=float)
    child_dist = child_dist / child_dist.sum()

    n_l, n_m, n_h, i_l, i_m, i_h = fleet_share_divider(new_size)

    total_sum = df['income_sum'].sum()
    df['share_of_cars'] = df['income_sum'] / total_sum


    DP_COLS = ['Petrol_share', 'Diesel_share', 'PHEV_share' , 'EV_share']
    SIZE_ORDER = ['S', 'M', 'L']
    DP_ORDER = ['Petrol', 'Diesel', 'PHEVb', 'EV']

    INC6_COLS = [
        'LOW_INCOME_CHILDREN_CAR_TOTAL_share',  'LOW_INCOME_NO_CHILDREN_CAR_TOTAL_share',
        'MID_INCOME_CHILDREN_CAR_TOTAL_share',  'MID_INCOME_NO_CHILDREN_CAR_TOTAL_share',
        'HIGH_INCOME_CHILDREN_CAR_TOTAL_share',  'HIGH_INCOME_NO_CHILDREN_CAR_TOTAL_share'
    ]

    def availability_penalty(alt: pd.DataFrame, gamma_map: dict):
        key = alt['choice']

        gamma_vec = key.map(gamma_map).fillna(0.0).to_numpy()
        availability = alt['av_proxy'].to_numpy(dtype=float)

        penalty = gamma_vec * (1 - availability)
        return penalty

    def softmax_masked(U, mask, axis=-1):
        U_masked = np.where(mask, U, -np.inf)

        Umax = np.max(U_masked, axis=axis, keepdims=True)
        expU = np.where(mask, np.exp(U_masked - Umax), 0.0)

        denom = expU.sum(axis=axis, keepdims=True)
        return np.divide(expU, denom, out=np.zeros_like(expU), where=denom > 0)
    
    def build_alt_from_nc(nc: pd.DataFrame, y: int, diff_years: int) -> pd.DataFrame:
        nc_y = nc.loc[nc['kovuosi'].eq(y)].copy()
        nc_y = nc_y.loc[nc_y['dp'].isin(DP_ORDER) & nc_y['sizeClass'].isin(SIZE_ORDER)].copy()
        nc_y['purchase_price'] = nc_y['purchase_price'] * (0.88**diff_years)

        keep = ['dp', 'sizeClass', 'purchase_price', 'acost', 'Availability', 'choice', 'av_proxy']
        alt = nc_y[keep].copy()

        dup = alt.duplicated(subset=['dp', 'sizeClass'], keep=False)
        if dup.any():
            alt = alt.groupby(['dp', 'sizeClass'], as_index=False).mean(numeric_only=True)
            alt['Availability'] = (alt['Availability'] > 0).astype(int)


        alt['sizeClass'] = pd.Categorical(alt['sizeClass'], categories=SIZE_ORDER, ordered=True)
        alt['dp'] = pd.Categorical(alt['dp'], categories=DP_ORDER, ordered=True)
        alt = alt.sort_values(['sizeClass', 'dp']).reset_index(drop=True)

        return alt


    def allocate_cars_by_income(df, new_by_income, child_dist):
        new_by_income = np.asarray(new_by_income, dtype=float)
        child_dist = np.asarray(child_dist, dtype=float)
        child_dist = child_dist / child_dist.sum()

        N = len(df)

        share_of_cars = df['share_of_cars'].to_numpy(dtype=float)
        inc6 = df[INC6_COLS].to_numpy(dtype=float)
        
        low_tot = inc6[:, 0] + inc6[:, 1]
        mid_tot = inc6[:, 2] + inc6[:, 3]
        high_tot = inc6[:, 4] + inc6[:, 5]
        inc_tot = np.stack([low_tot, mid_tot, high_tot], axis=1)

        income_mass = share_of_cars[:, None] * inc_tot

        denom = income_mass.sum(axis=0, keepdims=True)
        denom_safe = np.where(denom == 0, 1.0, denom)
        zone_w = income_mass / denom_safe

        cars_n_income = zone_w * new_by_income[None, :]

        child_raw = np.stack([inc6[:, 0], inc6[:, 2], inc6[:, 4]], axis=1)
        noch_raw = np.stack([inc6[:, 1], inc6[:, 3], inc6[:, 5]], axis=1)

        tot_raw = child_raw + noch_raw
        tot_raw_safe = np.where(tot_raw == 0, 1.0, tot_raw)

        p_child = child_raw / tot_raw_safe
        p_noch = noch_raw / tot_raw_safe

        p_child3 = p_child[:, :, None] * child_dist[None, None, :]
        p_income_4 = np.concatenate([p_child3, p_noch[:, :, None]], axis=2)

        cars_n_income4 = cars_n_income[:, :, None] * p_income_4

        cars_nsocio = cars_n_income4.reshape(N, 12)

        dp = df[DP_COLS].to_numpy(dtype=float)
        cars_nsocio_o = cars_nsocio[:, :, None] * dp[:, None, :]

        det = df['sh_row_or_detached'].to_numpy(dtype=float)
        dw = np.stack([det, 1.0 - det], axis=1)
        cars_nsod = cars_nsocio_o[:, :, :, None] * dw[:, None, None, :]

        cars_ng = cars_nsod.reshape(N, -1)
        return cars_ng

    def build_group_indicators(G=96, S=12, O=4, D=2):
        g = np.arange(G)

        s = g // (O * D)
        o = (g // D) % O
        d = g % D

        inc = (s // 4)
        within = s % 4

        inc_low = (inc == 0).astype(float)
        inc_mid = (inc == 1).astype(float)
        inc_high = (inc == 2).astype(float)
        
        is_child = (within != 3).astype(float)
        child1 = (within == 0).astype(float)
        child2 = (within == 1).astype(float)
        child3 = (within == 2).astype(float)

        has_origin = np.zeros((G, O), dtype=float)
        has_origin[np.arange(G), o] = 1.0

        is_detached = (d == 0).astype(float)

        return {
            'inc_low': inc_low, 'inc_mid': inc_mid, 'inc_high': inc_high,
            'is_child': is_child, 'child1': child1, 'child2': child2, 'child3': child3,
            'is_detached': is_detached,
            'has_origin': has_origin
        }
    
    def owner_type_from_indicators(g: dict) -> np.ndarray:
        inc = np.full_like(g['inc_low'], fill_value='mid', dtype=object)
        inc[g['inc_low'] == 1] = 'low'
        inc[g['inc_high'] == 1] = 'high'

        child = np.where(g['is_child'] == 1, 'children', 'no_children')
        return np.char.add(np.char.add(inc.astype(str), '_'), child.astype(str))


    def build_alt_indicators(alt: pd.DataFrame):
        dp = alt['dp'].astype(str).to_numpy()
        sz = alt['sizeClass'].astype(str).to_numpy()

        is_ev = (dp == 'EV').astype(float)
        is_phevb = (dp == 'PHEVb').astype(float)
        is_diesel = (dp == 'Diesel').astype(float)
        is_petrol = (dp == 'Petrol').astype(float)

        is_S = (sz == 'S').astype(float)
        is_M = (sz == 'M').astype(float)
        is_L = (sz == 'L').astype(float)

        return {
            'is_ev': is_ev, 'is_phevb': is_phevb, 'is_diesel': is_diesel, 'is_petrol': is_petrol,
            'is_S': is_S, 'is_M': is_M, 'is_L': is_L
        }
    
    def fuel_asc(alt_ind, betas, import_corr, asc_year=2023):
        asc = np.zeros_like(alt_ind['is_petrol'], dtype=float)

        if asc_year > 2035:
            asc_year = 2035

        if import_corr:
            corr_import_diesel = betas.get('corr_import_diesel', 0.0)
            corr_import_phevb = betas.get('corr_import_phevb', 0.0)
            corr_import_ev = betas.get('corr_import_ev', 0.0)
        else:
            corr_import_diesel = 0.0
            corr_import_phevb = 0.0
            corr_import_ev = 0.0

        asc += (betas.get(f'd_fuel_petrol_{asc_year}', 0.0) + betas.get(f'corr_petrol', 0.0)) * alt_ind['is_petrol']
        asc += (betas.get('d_fuel_diesel', 0.0) + betas.get(f'd_fuel_diesel_{asc_year}', 0.0) + betas.get(f'corr_diesel', 0.0) + corr_import_diesel) * alt_ind['is_diesel']
        asc += (betas.get('d_fuel_phevb', 0.0) + betas.get(f'd_fuel_phevb_{asc_year}', 0.0) + betas.get(f'corr_phevb', 0.0) + corr_import_phevb) * alt_ind['is_phevb']
        asc += (betas.get('d_fuel_ev', 0.0) + betas.get(f'd_fuel_ev_{asc_year}', 0.0) + betas.get(f'corr_ev', 0.0) + corr_import_ev) * alt_ind['is_ev']

        return asc
    
    def compute_utilities(cars_ng, alt, betas, gamma_map, import_corr, asc_year):
        N, G = cars_ng.shape
        A = len(alt)

        grp = build_group_indicators(G=G, S=12, O=4, D=2)
        
        ai = build_alt_indicators(alt)

        price_a = alt['purchase_price'].to_numpy(dtype=float)
        acost = alt['acost'].to_numpy(dtype=float)

        U = np.zeros((N, G, A), dtype=float)

        price_coef_g = (
            betas['b_price'] +
            betas.get('b_price_inc2', 0.0) * grp['inc_mid'] +
            betas.get('b_price_inc3', 0.0) * grp['inc_high']
        )

        U += price_coef_g[None, :, None] * price_a[None, None, :]
        U += betas['b_acost'] * acost[None, None, :]
        U += fuel_asc(ai, betas, import_corr, asc_year=asc_year)[None, None, :]
        U += betas.get('b_house_ev', 0.0) * grp['is_detached'][None, :, None] * ai['is_ev'][None, None, :]
        U += betas.get('b_house_phevb', 0.0) * grp['is_detached'][None, :, None] * ai['is_phevb'][None, None, :]
        U += betas.get('d_size_medium', 0.0) * ai['is_M'][None, None, :]
        U += betas.get('d_size_large', 0.0) * ai['is_L'][None, None, :]
        U += betas.get('d_size_medium_children1', 0.0) * grp['child1'][None, :, None] * ai['is_M'][None, None, :]
        U += betas.get('d_size_medium_children2', 0.0) * grp['child2'][None, :, None] * ai['is_M'][None, None, :]
        U += betas.get('d_size_medium_children3', 0.0) * grp['child3'][None, :, None] * ai['is_M'][None, None, :]
        U += betas.get('d_size_large_children1', 0.0) * grp['child1'][None, :, None] * ai['is_L'][None, None, :]
        U += betas.get('d_size_large_children2', 0.0) * grp['child2'][None, :, None] * ai['is_L'][None, None, :]
        U += betas.get('d_size_large_children3', 0.0) * grp['child3'][None, :, None] * ai['is_L'][None, None, :]

        U += betas.get('d_large_corr_petrol', 0.0) * ai['is_L'][None, None, :] * ai['is_petrol'][None, None, :]
        U += betas.get('d_large_corr_diesel', 0.0) * ai['is_L'][None, None, :] * ai['is_diesel'][None, None, :]
        U += betas.get('d_large_corr_phevb', 0.0) * ai['is_L'][None, None, :] * ai['is_phevb'][None, None, :]
        U += betas.get('d_large_corr_ev', 0.0) * ai['is_L'][None, None, :] * ai['is_ev'][None, None, :]
        U += betas.get('d_medium_corr_diesel', 0.0) * ai['is_M'][None, None, :] * ai['is_diesel'][None, None, :]
        U += betas.get('d_medium_corr_phevb', 0.0) * ai['is_M'][None, None, :] * ai['is_phevb'][None, None, :]

        has_origin = grp['has_origin']
        U += betas.get('d_has_petrol_petrol', 0.0) * has_origin[:, 0][None, :, None] * ai['is_petrol'][None, None, :]
        U += betas.get('d_has_diesel_diesel', 0.0) * has_origin[:, 1][None, :, None] * ai['is_diesel'][None, None, :]
        U += betas.get('d_has_phevb_phevb', 0.0) * has_origin[:, 2][None, :, None] * ai['is_phevb'][None, None, :]
        U += betas.get('d_has_ev_ev', 0.0) * has_origin[:, 3][None, :, None] * ai['is_ev'][None, None, :]

        penalty_a = availability_penalty(alt, gamma_map)
        U -= penalty_a[None, None, :]

        # Import corrections
        if import_corr:
            U += betas.get('corr_import_large_ev', 0.0) * ai['is_L'][None, None, :] * ai['is_ev'][None, None, :]
            U += betas.get('corr_import_large_phevb', 0.0) * ai['is_L'][None, None, :] * ai['is_phevb'][None, None, :]
            U += betas.get('corr_import_large_petrol', 0.0) * ai['is_L'][None, None, :] * ai['is_petrol'][None, None, :]
            U += betas.get('corr_import_small_ev', 0.0) * ai['is_S'][None, None, :] * ai['is_ev'][None, None, :]
            U += betas.get('corr_import_small_petrol', 0.0) * ai['is_S'][None, None, :] * ai['is_petrol'][None, None, :]
            U += betas.get('corr_import_medium_petrol', 0.0) * ai['is_M'][None, None, :] * ai['is_petrol'][None, None, :]

        return U

    def probabilities_with_availability(U, alt: pd.DataFrame, year: int):
        base_availability = alt['Availability'].to_numpy(dtype=int)
        mask = (base_availability > 0)[None, None, :]
        U_masked = np.where(mask, U, -np.inf)
        P = softmax_masked(U_masked, mask, axis=-1)
        return P, mask
    
    def simulate_new_cars(df: pd.DataFrame, nc: pd.DataFrame, y: int,
                          new_by_income, child_dist, betas: dict, diff_years: int, asc_year: int, gamma_map: dict):
        
        import_status = diff_years != 0

        alt = build_alt_from_nc(nc, y, diff_years)
        cars_ng = allocate_cars_by_income(df, new_by_income=new_by_income, child_dist=child_dist)
        U = compute_utilities(cars_ng=cars_ng, alt=alt, betas=betas, gamma_map=gamma_map, import_corr=import_status, asc_year=asc_year)
        P, mask = probabilities_with_availability(U, alt, y)
        
        sales_ga = np.einsum('ng,nga->ga', cars_ng, P)
        sales_na = np.einsum('ng,nga->na', cars_ng, P)
        sales_a = sales_na.sum(axis=0)

        out = {
            'alt': alt,
            'sales_na': sales_na,
            'sales_a': sales_a,
            'sales_ga': sales_ga
        }

        return out

   
    def results_to_owner_choice(res: dict, y: int) -> pd.DataFrame:
        alt = res['alt'].reset_index(drop=True)
        sales_ga = res['sales_ga']

        G, A = sales_ga.shape

        grp = build_group_indicators(G=G, S=12, O=4, D=2)
        owner_type_g = owner_type_from_indicators(grp)

        choice_a = alt['choice'].to_numpy()

        out = pd.DataFrame({
            'owner_type': np.repeat(owner_type_g, A),
            'choice': np.tile(choice_a, G),
            'cars': sales_ga.reshape(-1)
        })

        out = out.groupby(['choice', 'owner_type'], as_index=False)['cars'].sum()
        out.insert(0, 'kovuosi', y)

        out = (out[['kovuosi', 'choice', 'owner_type', 'cars']]
               .sort_values(['kovuosi', 'owner_type', 'choice'])
               .reset_index(drop=True))

        return out
    
    new_by_income = [n_l, n_m, n_h]
  
    res = simulate_new_cars(df=df, nc=nc, y=y, new_by_income=new_by_income, child_dist=child_dist, betas=betas, diff_years=0, asc_year=y, gamma_map=gamma_map)
    df_out = results_to_owner_choice(res, y=y)
    prices_out = res['alt']
    prices_out['kovuosi'] = y

    a = res['alt']
    s = res['sales_a']
    a['sales'] = s

    
    for k, v in id.items():
        vuosi = y-k
        imports_by_income = [(i_l*v), (i_m*v), (i_h*v)]
        r = simulate_new_cars(df=df, nc=nc, y=vuosi, new_by_income=imports_by_income, child_dist=child_dist, betas=betas, diff_years=k, asc_year=y, gamma_map=gamma_map)
        temp_df = results_to_owner_choice(r, y=vuosi)
        temp_prices = r['alt']
        temp_prices['kovuosi'] = vuosi
        df_out = pd.concat([df_out, temp_df], ignore_index=True)
        prices_out = pd.concat([prices_out, temp_prices], ignore_index=True)

    df_out['new_car'] = df_out['kovuosi'] == y
    df_out['cars'] = np.round(df_out['cars'], 0).astype(int)

    prices_out['mallimerkinta'] = prices_out['dp'].astype(str) + '_' + prices_out['sizeClass'].astype(str)
    prices_out['EUR_value'] = prices_out['purchase_price']
    prices_keep = ['kovuosi', 'mallimerkinta', 'EUR_value']
    prices_out = prices_out[prices_keep].copy()

    return df_out, prices_out

def correct_PHEVd(df, specs, share=0.06):
    large_PHEV_mask = df['choice'] == 33
    org_df = df.loc[~large_PHEV_mask].copy()
    corr_df = df.loc[large_PHEV_mask].copy()

    PHEVb_count = np.round((corr_df['cars'] * (1-share)), 0).astype(int)
    PHEVd_count = (corr_df['cars'] - PHEVb_count).astype(int)
    phevb_df = corr_df.copy()
    phevd_df = corr_df.copy()
    phevb_df['cars'] = PHEVb_count
    phevd_df['cars'] = PHEVd_count
    phevd_df['dp'] = 'PHEVd'
    phevd_df['mallimerkinta'] = 'PHEVd_L'
    phevd_df = phevd_df.merge(
        specs,
        on=['kovuosi', 'choice'],
        how='left',
        validate='one_to_one',
        suffixes=['', '_specs'])

    fix_cols = ['CO2_em', 'ConsF', 'ConsE', 'ConsT', 'Weight', 'euro_class']
    for f in fix_cols:
        phevd_df[f] = phevd_df[f'{f}_specs']

    phevd_df = phevd_df.drop(columns=phevd_df.filter(regex='_specs$').columns)
    phevd_df['dp_weight'] = (np.floor(phevd_df['Weight']/100) + 1).astype(int)

    return pd.concat([org_df, phevb_df, phevd_df], ignore_index=True)

def starting_cost_data(df, y):
    df = df.copy()
    df['age_end_of_year'] = (y - df['kovuosi']).clip(upper=100, lower=0)

    age_conditions = [
            df['age_end_of_year'] <= 4,
            df['age_end_of_year'] <= 10,
            df['age_end_of_year'] > 10
        ]
    
    age_results = [1, 2, 3]

    df['vintage'] = np.select(age_conditions, age_results, default=9)

    df['full_choice'] = np.where(
        (df['vintage'] == 9) | (df['choice'] == 99),
        212,
        df['vintage'] * 100 + df['choice']
    )

    cars_in_fleet = df.groupby('full_choice').size().reset_index()
    cars_in_fleet.rename(columns={'full_choice': 'choice', 0: 'car_total'}, inplace=True)

    return cars_in_fleet
