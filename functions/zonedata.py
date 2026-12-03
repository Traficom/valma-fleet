import pandas as pd
import geopandas as gpd
import numpy as np
import logging

from functions.classes import DataScaling, DataScalingContainer
from functions.car import *


logger = logging.getLogger(__name__)

def zonedata_multi_year_scaling(d):
    years = list(d.keys())
    result = DataScalingContainer()
    lockey = pd.DataFrame()
    
    for i in range(len(years) - 1):
        last_period = i == (len(years) - 2)
        s_year, e_year = years[i], years[i+1]
        scaling_steps = e_year - s_year
        logger.info(f'Creating zonedata scaling for {s_year} to {e_year}.')
        start_path, end_path = d[s_year], d[e_year]

        start = gpd.read_file(start_path)
        end = gpd.read_file(end_path)

        start.rename(columns={'zone_id': 'input_zone_id'}, inplace=True)
        end.rename(columns={'zone_id': 'input_zone_id'}, inplace=True)

        if i == 0:
            loc_cols = [
                'municipality', 'county', 'aggregate_results_subarea',
                'submodel', 'aggregate_results_ykr_km', 'sh_row_or_detached'
            ]
            location_key = start[['input_zone_id'] + loc_cols].copy()
            location_key['input_zone_id'] = (location_key['input_zone_id']).astype(int)
            lockey = location_key

        scale_cols = [
            'population', 'sh_adult_license',
            'sh_income_0_19', 'sh_income_20_39', 'sh_income_40_59', 'sh_income_60_79',
            'sh_income_80_99', 'sh_income_100_',
            'sh_hh1', 'sh_hh2', 'sh_hh3'
        ]

        start = pd.DataFrame(start[['input_zone_id'] +  scale_cols].copy())
        end = pd.DataFrame(end[['input_zone_id'] + scale_cols].copy())

        for df in [start, end]:
            df['input_zone_id'] = df['input_zone_id'].astype(int)
            df.set_index('input_zone_id', inplace=True)

        diff = (end - start) / scaling_steps

        ### e_year should be -1 as for last year, calculation should use next step
        # unless last period, when it provides data for last year as well
        # fix e_year accordingly

        if not last_period:
            e_year = e_year - 1


        scaling = DataScaling(
            start=start,
            diff=diff,
            s_year = s_year,
            e_year = e_year
        )

        result.add(scaling)

    return result, lockey


def zonedata_calc_target(start, diff, s_year, t_year):
    scaling_steps = t_year - s_year
    df = start + (diff * scaling_steps)

    return df

def ow_data_multi_year_scaling(d):
    years = list(d.keys())
    result = DataScalingContainer()

    for i in range(len(years) - 1):
        last_period = i == (len(years) - 2)
        s_year, e_year = years[i], years[i+1]
        scaling_steps = e_year - s_year
        logger.info(f'Creating ownership scaling for {s_year} to {e_year}.')
        start_path, end_path = d[s_year], d[e_year]

        start = pd.read_csv(start_path, sep='\t')
        end = pd.read_csv(end_path, sep='\t')

        start.rename(columns=lambda column: column.replace('adults1_lic1', 'hh1_lic1')
                .replace('adults2_lic1', 'hh2_lic1')
                .replace('adults2_lic2', 'hh2_lic2'), inplace=True)
        end.rename(columns=lambda column: column.replace('adults1_lic1', 'hh1_lic1')
                        .replace('adults2_lic1', 'hh2_lic1')
                        .replace('adults2_lic2', 'hh2_lic2'), inplace=True)
        
        start.set_index('analysis_zone_id', inplace=True)
        end.set_index('analysis_zone_id', inplace=True)

        diff = (end - start) / scaling_steps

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

def ow_share_calc_target(start, diff, s_year, t_year):
    scaling_steps = t_year - s_year
    df = start + (diff * scaling_steps)

    return df


def fleet_size_calc(df, ow, kms_key):
    df = df.merge(ow, left_on='input_zone_id', right_on='analysis_zone_id', how='left')

    income_levels = ['sh_income_0_19', 'sh_income_20_39', 'sh_income_40_59', 'sh_income_60_79', 'sh_income_80_99', 'sh_income_100_']
    license_levels = [['hh1_lic1', 'hh_1'], ['hh2_lic1', 'hh_2'], ['hh2_lic2', 'hh_2']]

    for i in income_levels:
        for l in license_levels:
            df[f'{l[0]}*{i}*sh_{l[1]}'] = df[i] * df[f'{l[0]}'] * df['households']

    cols = [col for col in df.columns if col.endswith(('car0', 'car1', 'car2'))]

    cols_to_drop = []
    new_cols = {}

    df = df.merge(kms_key[['input_zone_id', 'aggregate_results_ykr_km']], on='input_zone_id', how='left')
    df.rename(columns={'aggregate_results_ykr_km': 'Luokka'}, inplace=True)
    
    KMS_map = {
        'K1': 'urban',
        'K2': 'urban',
        'K3': 'middle',
        'M4': 'middle',
        'M5': 'middle',
        'M6': 'rural',
        'M7': 'rural'
    }

    df['KMS'] = df['Luokka'].map(KMS_map).fillna('middle')

    for c in cols:
        clean_c = c.replace('_adults_no_children', '').replace('_adults_children', '').replace('_adult_no_children', '').replace('_adult_children', '')[:-5]
        hh_share = c[len(clean_c):-5]
        cars = int(c[-1])
        new_cols[f'cars_{c}'] = (df[c] * df[hh_share] * df[clean_c] * cars).fillna(0)
        cols_to_drop.append(clean_c)

    new_cols_df = pd.DataFrame(new_cols, index=df.index)
    df = pd.concat([df, new_cols_df], axis=1, copy=False)

    df.drop(columns=list(set(cols) | set(cols_to_drop)), inplace=True, errors='ignore')

    cars_cols = [col for col in df.columns if col.startswith('cars_')]
    df['cars_total'] = df[cars_cols].sum(axis=1)

    cars_per_zone_owners = (df[['input_zone_id', 'KMS'] + cars_cols]).copy()

    annual_children_share = df.copy()
    annual_children_share['hh_childrens_share'] = (
        (annual_children_share['_adult_children'] * annual_children_share['hh_1']).fillna(0) +
        (annual_children_share['_adults_children'] * annual_children_share['hh_2']).fillna(0)
    )
    annual_children_share = annual_children_share[['input_zone_id', 'households', 'hh_childrens_share', 'Luokka']].fillna(0).copy()

    annual_children_share['hh_with_children'] = annual_children_share['households'] * annual_children_share['hh_childrens_share']

    children_share = divide(annual_children_share['hh_with_children'].sum(), annual_children_share['households'].sum())

    return df, cars_per_zone_owners, children_share