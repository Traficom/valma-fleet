import pandas as pd
import numpy as np
import logging
import shutil
from pathlib import Path
from datetime import datetime
from functions.freight import *
from functions.common import *
from functions.weibull import *
from functions.classes import DataScaling, DataScalingContainer

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s %(levelname)s [%(name)s]: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('log_collection.log', mode='w')
    ])

logger = logging.getLogger('main_freightfleet')
folder_path = Path(__file__).parent
scen_start = datetime.now()
logger.debug('This is as debugger run!')

EPS = 0.000001

config = load_json(folder_path, 'run-config.json')

scen_name = config['SCENARIO_NAME']
result_path = config['RESULTS_FOLDER']
pop_scen = config['POPULATION_SCENARIO']
START_YEAR = config['START_YEAR'] - 1
END_YEAR = config['END_YEAR']
out_dir = Path(result_path) / pop_scen / scen_name
costs_dir = out_dir / 'avg_cost'
costs_dir.mkdir(parents=True, exist_ok=True)
fleet_dir = out_dir / 'fleets'
fleet_dir.mkdir(parents=True, exist_ok=True)
freight_dir = out_dir / 'freight_data'
freight_dir.mkdir(parents=True, exist_ok=True)
log_dir = Path(result_path) / pop_scen / scen_name / 'logs'
log_dir.mkdir(parents=True, exist_ok=True)


vat_data = load_json(folder_path, config['VAT_LEVELS'])
fuel_prices = load_json(folder_path, config['FUEL_COSTS'])
truck_uc = load_json(folder_path, config['TRUCK_UNIT_COSTS'])
freight_types = load_json(folder_path, config['FREIGHT_TYPE_DATA'])
freight_params = load_json(folder_path, config['FREIGHT_PARAMETERS'])
euro_key = load_json(folder_path, config['EURO_KEY'])
freight_folders = return_freight_subfolders(folder_path, config['FREIGHT_TONNAGE_FOLDER'])
governance_cost_factor = config['GOVERNANCE_COST_FACTOR']
vehicle_weibull = config['VEHICLE_WEIBULL_PARAMETERS']
mileage_data = config['MILEAGE_DEVELOPMENT']

SNAPSHOT_YEARS = config['SNAPSHOT_YEARS'] 

annual_freight_data = {}
for key, p in freight_folders.items():
    logger.info(f'Processing year {key}')
    annual_freight_data[key] = read_annual_folder(p)

annual_freight = freight_multi_year_scaling(annual_freight_data)

ev_alt_factor = {}
ev_asc_factor = {}
ev_range_factor = {}

for a in truck_uc.keys():

    alt_ev_data = truck_uc[a]['ev_day_multiplier']
    asc_ev_data = truck_uc[a]['EV_UTILITY_EFFECT']
    range_ev_data = truck_uc[a]['EV_RANGE']

    if alt_ev_data is None:
        ev_alt_factor[a] = None
        ev_asc_factor[a] = None
        ev_range_factor[a] = None
    else:
        ev_alt_factor[a] = interpolate_all_years(alt_ev_data, END_YEAR)
        ev_asc_factor[a] = interpolate_all_years(asc_ev_data, END_YEAR)
        ev_range_factor[a] = interpolate_all_years(range_ev_data, END_YEAR)

alts = []

for a in ev_alt_factor:
    alts.append(a)

    if ev_alt_factor[a] is not None:
        alts.append(f'{a}_alt')

model_vars = freight_params['model_variables']    
avg_tonnage_distance = freight_params['avg_tonnage_distance']    
avg_tonnage_vehicle = freight_params['avg_tonnage_vehicle']    

alt_key_map = get_alt_keys()

all_demand = []

### PULL CURRENT FLEET TO START ###########
logger.info('Read freight fleet data')

stored_fleet_data = Path(config['STORED_FLEET_DATA'])
fleet_data_path = stored_fleet_data / 'truck_fleet.csv'
cf = pd.read_csv(fleet_data_path, sep=';')
cf.drop(columns=['jarnro', 'sallittuMassa'], errors='ignore', inplace=True)
cf.rename(columns={'ensirekisterointivuosi': 'entry', 'kayttovoima_tiivis': 'dp'}, inplace=True)
cf['model_generated'] = False
cf['exit'] = pd.NA
cf['luokitus'] = cf['luokitus'].replace({
    'KAP40t': '40t',
    'KAP64t': '64t',
    'KAP76t': '76t',
    'N3 (KAIP)': 'KAIP',
    'OHI2': '64t',
})

cf['age_end_of_year'] = (2025 - cf['kayttoonottovuosi']).clip(lower=0, upper=60)

vehicle_list = ['N2', 'KAIP', '40t', '64t', '76t']
cf['grandfathered_removal'] = False
for v in vehicle_list:
    weibull_variables = vehicle_weibull[v]
    weibull_taper_start = weibull_survival_zero(0, min_level=weibull_variables['min_level'],
                                                lam=weibull_variables['lam'], k=weibull_variables['k'],
                                                return_taper_start=True)
    weibull_taper_start = int(np.ceil(weibull_taper_start))

    veh_mask = cf['luokitus'] == v
    cf.loc[veh_mask, 'grandfathered_removal'] = (cf.loc[veh_mask, 'age_end_of_year'] >= weibull_taper_start)


s = pd.read_csv(mileage_data, sep=';').melt('age')
s.rename(columns={'variable': 'luokitus', 'age': 'age_end_of_year'}, inplace=True)
s['luokitus'] = s['luokitus'].replace({
    'KAP40t': '40t',
    'KAP64t': '64t',
    'KAP76t': '76t',
    'N3 (KAIP)': 'KAIP'
})
s = s[s['luokitus'].isin(vehicle_list)].reset_index().copy()


removed_fleet = pd.DataFrame(columns=cf.columns)
km_demand = []
annual_potential = []
last_year_P = {}

for y in range(START_YEAR, END_YEAR + 1):
    logger.info(f'Calculating year {y}.')
    freight = annual_freight.get_for_year(y)
    full_freight_data = get_annual_data(freight.start, freight.diff, freight.s_year, y)

    annual_demand = []

    for f in model_vars.keys():
        diesel_price = fuel_prices['Diesel'][str(y)]
        elec_price = fuel_prices['Elec'][str(y)]
        VAT_level = vat_data[str(y)]

        freight_diesel_price = diesel_price / (1 + VAT_level)
        freight_elec_price = elec_price / (1 + VAT_level)
        tlaji = None
        freight_type_data = None
        for key, values in freight_types.items():
            if values['freight_type_int'] == int(f):
                tlaji = key
                freight_type_data = values
                break
        
        # print(f'Calculating shares for freight type {f}, {tlaji}.')
        sub = full_freight_data[full_freight_data['freight_int'] == int(f)].copy()

        # Pull variables for the freight type
        vars = model_vars[f]
        avg_t_dist = avg_tonnage_distance[f]
        distances = avg_tonnage_distance[f].keys()
        avg_t_veh = avg_tonnage_vehicle[f]
        
        B_DRIVE = vars['B_DRIVE']
        B_OVERCAP = vars['B_OVERCAP']
        if B_OVERCAP is None:
            B_OVERCAP = 0.0

        INC_N2 = vars['INC_N2']
        empty_share = freight_type_data['empty_share']

        freight_alts = alts
        if not INC_N2:
            freight_alts = [alt for alt in freight_alts if alt not in {'N2', 'N2_alt'}]

        df = pd.DataFrame(
            [(distance, alt) for distance in distances for alt in freight_alts],
            columns=['distance', "alt"]
        )
        df = df[['alt', 'distance']]
        df['vehicle'] = df['alt'].str.replace('_alt', '')
        df['isElectric'] = df['alt'].str.endswith('_alt')

        df['distance'] = df['distance'].astype(int)
        df['time'] = 0.7583413 * df['distance'] + 5.5053582

        df['ev_factor'] = np.where(df['isElectric'], df['vehicle'].map(lambda v: ev_alt_factor[v][y]), 1.0)
        df['ev_asc_effect'] = np.where(df['isElectric'], df['vehicle'].map(lambda v: ev_asc_factor[v][y]), 0.0)
        df['ev_max_range'] = np.where(df['isElectric'], df['vehicle'].map(lambda v: ev_range_factor[v][y]), 1000.0)


        for col in ['ASC', 'ASC_DELTA', 'cap', 'minlen', 'maxlen']:
            df[col] = df['vehicle'].map(lambda v: vars.get(alt_key_map[v][col]))

        df['ASC'] = df['ASC'].fillna(0)
        df['avg_tonnage'] = df['distance'].astype(str).map(avg_t_dist)
        df['avg_tonnage_in_vehicle'] = df['vehicle'].map(avg_t_veh)

        cols_to_add = ['diesel_cons', 'elec_cons', 'hour_cost', 'day_cost', 'day_cost_multiplier', 'EV_UTILITY',
                       'EV_capacity_ratio', 'repair_part_maintenance', 'load_time', 'cardays', 'hours_per_year', 'mileage_per_year']
        for col in cols_to_add:
            df[col] = df['vehicle'].map(lambda v: truck_uc.get(v, {}).get(col))

        df['EV_capacity_ratio'] = df['EV_capacity_ratio'].fillna(1.0)
        df['EV_UTILITY'] = df['EV_UTILITY'].fillna(0.0)
        funding_fixed_cost = (df['day_cost'] * df['day_cost_multiplier']) / (df['hours_per_year'] / df['cardays'])
        total_hour_cost = (df['hour_cost'] + funding_fixed_cost * df['ev_factor']) * empty_share * governance_cost_factor
        df['time_cost'] = df['time'] * (total_hour_cost / 60)

        dp_cost = np.where(df['isElectric'],
                        df['elec_cons'] * freight_elec_price,
                        df['diesel_cons'] / 100 * freight_diesel_price)
        df['km_cost'] = (dp_cost + df['repair_part_maintenance']) * empty_share * governance_cost_factor * df['distance']

        df['load_cost'] = total_hour_cost * (2 * df['load_time']) / empty_share
        df['trip_cost'] = df['time_cost'] + df['km_cost'] + df['load_cost']
        df['cap_constrained'] = df['avg_tonnage'] > df['cap']
        df['ln_cost'] = np.log(df['trip_cost'] + EPS)
        KA_costs = df[df['alt'] == 'KAIP'][['distance', 'ln_cost']].rename(columns={'ln_cost': 'ln_cost_KAIP'}).copy()
        df = df.merge(KA_costs, on='distance', how='left')
        df['cost_delta'] = df['ln_cost'] - df['ln_cost_KAIP']
        df['calibrated_ASC'] = df['ASC'] + df['ASC_DELTA'] + (df['EV_UTILITY'] * df['ev_asc_effect'])
        df['possible_distance'] = (df['minlen'] <= df['distance']) & (df['distance'] <= np.minimum(df['maxlen'], df['ev_max_range']))
        df['U'] = df['calibrated_ASC'] + B_DRIVE * df['cost_delta'] + B_OVERCAP * df['cap_constrained']
 
        df['EXP_U_vehicle_level'] = np.where((df['possible_distance']) & ~(df['isElectric']), np.exp(df['U']), 0.0)
        df['EXP_U_SUM_vehicle'] = df.groupby('distance')['EXP_U_vehicle_level'].transform('sum')
        df['P_vehicle'] = df['EXP_U_vehicle_level'] / df['EXP_U_SUM_vehicle']


        probability_key_cols = ['vehicle', 'distance']
        current_vehicle_probabilities = df.loc[~df['isElectric'], probability_key_cols + ['P_vehicle']].copy()
        duplicate_keys = current_vehicle_probabilities.duplicated(probability_key_cols, keep=False)

        if duplicate_keys.any():
            raise ValueError('Duplicate vehicle-distances detected')

        if f not in last_year_P:
            adjusted_vehicle_probabilities = current_vehicle_probabilities.copy()
            adjusted_vehicle_probabilities['P_vehicle_desired'] = adjusted_vehicle_probabilities['P_vehicle']
            adjusted_vehicle_probabilities['P_vehicle_previous'] = adjusted_vehicle_probabilities['P_vehicle']
            adjusted_vehicle_probabilities['probability_transfer'] = 0.0
            adjusted_vehicle_probabilities['adjustment_rate'] = 1.0
            adjusted_vehicle_probabilities['P_vehicle_realized_change'] = 0.0
            adjusted_vehicle_probabilities['P_vehicle_remaining_gap'] = 0.0
        else:
            adjusted_vehicle_probabilities = adjust_vehicle_probabilities(
                current=current_vehicle_probabilities, previous=last_year_P[f],
                group_cols=['distance'], vehicle_col='vehicle', probability_col='P_vehicle',
                alpha_min=0.20, change_scale=0.02)

        diesel_rows = df.loc[~df['isElectric']].drop(columns=['P_vehicle']).copy()
        electric_rows = df.loc[df['isElectric']].copy()

        probability_columns = [
            'vehicle', 'distance', 'P_vehicle', 'P_vehicle_desired',
            'P_vehicle_previous', 'probability_transfer', 'adjustment_rate',
            'P_vehicle_realized_change', 'P_vehicle_remaining_gap'
        ]

        diesel_rows = diesel_rows.merge(adjusted_vehicle_probabilities[probability_columns],
                                        on=probability_key_cols, how='left', validate='one_to_one',
                                        indicator='_probability_merge')
        unmatched_diesel_rows = diesel_rows['_probability_merge'].ne('both')

        if unmatched_diesel_rows.any():
            raise ValueError(f'Adjusted P_vehicle could not be merged fully back for {f}')
        diesel_rows = diesel_rows.drop(columns=['_probability_merge'])

        electric_rows['P_vehicle'] = 0.0
        for column in [
            'P_vehicle_desired', 'P_vehicle_previous', 'probability_transfer',
            'adjustment_rate', 'P_vehicle_realized_change', 'P_vehicle_remaining_gap'
        ]:
            electric_rows[column] = np.nan

        df = pd.concat([diesel_rows, electric_rows], ignore_index=True)
        df.sort_values(['distance', 'vehicle', 'isElectric'], ascending=[True, True, True], inplace=True)

        last_year_P[f] = adjusted_vehicle_probabilities[probability_key_cols + ['P_vehicle']].sort_values(probability_key_cols).reset_index(drop=True).copy()        

        df['P_tons'] = (
            df['P_vehicle'] * df['avg_tonnage_in_vehicle'] /
            (df['P_vehicle'] * df['avg_tonnage_in_vehicle']).groupby(df['distance']).transform('sum')
        )

        assert not (
            df.loc[~df['isElectric'], ['distance', 'vehicle']].duplicated().any()
        ), 'Multiple diesel rows per instance'

        baseline_cost = df.loc[~df['isElectric'], ['distance', 'vehicle', 'trip_cost']].rename(columns={'trip_cost': 'baseline_trip_cost'})
        df = df.merge(baseline_cost, on=['distance', 'vehicle'], how='left')
        df['capacity_adjusted_trip_cost'] = np.where(df['isElectric'], df['trip_cost'] / df['EV_capacity_ratio'], df['trip_cost'])
        df['trip_cost_diff'] = df['capacity_adjusted_trip_cost'] - df['baseline_trip_cost']
        df['cost_diff'] = df['trip_cost_diff'] / df['baseline_trip_cost']


        df['dp_tons'] = df.groupby(['distance', 'vehicle'])['P_tons'].transform('sum')

        shares = df[['vehicle', 'isElectric', 'distance', 'avg_tonnage_in_vehicle', 'P_vehicle', 'dp_tons', 'cost_diff', 'possible_distance']].copy()

        shares = shares.merge(sub[['distance', 'tons']], on='distance', how='left')
        shares['freight_int'] = int(f)
        shares['empty_share'] = empty_share
        shares['vehicle_tons'] = shares['dp_tons'] * shares['tons']
        shares = shares[shares['isElectric']].copy()
        
        annual_demand.append(shares)
        

    annual_df = pd.concat(annual_demand, ignore_index=True)
    annual_df['vuosi'] = int(y)
    annual_df['vehicle_trips'] = annual_df['vehicle_tons'] / annual_df['avg_tonnage_in_vehicle']
    annual_df['total_km'] = annual_df['vehicle_trips'] * annual_df['distance'] * annual_df['empty_share']
    annual_df['total_tkm'] = annual_df['vehicle_tons'] * annual_df['distance']
    annual_df['EV_potential_share'] = np.clip((0.02 - annual_df['cost_diff'])/0.04, 0.0, 1.0)
    annual_df.loc[~annual_df['possible_distance'], 'EV_potential_share'] = 0.0
    annual_df['ev_km'] = annual_df['total_km'] * annual_df['EV_potential_share']
    g = annual_df.groupby('vehicle')[['total_km', 'ev_km']].sum().reset_index()
    g['ev_km_potential'] = g['ev_km'] / g['total_km']


    if y == 2025:
        logger.info('Calculate first starting mileage')
        # cf['age_end_of_year'] = (2025 - cf['kayttoonottovuosi']).clip(lower=0, upper=60)
        mileage = cf.merge(s, on=['age_end_of_year', 'luokitus'], how='left')
        annual_all_mileages = mileage.groupby('luokitus')['value'].sum().reset_index()
        annual_ev_mileages = mileage[mileage['dp'] == 'EV'].groupby('luokitus')['value'].sum().reset_index()
        annual_all_mileages = annual_all_mileages.merge(annual_ev_mileages, on='luokitus', how='left', suffixes=('', '_ev'))
        annual_all_mileages['ev_share'] = annual_all_mileages['value_ev'].fillna(0) / annual_all_mileages['value']
        annual_all_mileages.drop(columns=['value_ev'], inplace=True)

        last_year_mileages = annual_all_mileages.copy()
        last_year_potential = g.copy()

        vehicles_last_year = cf['luokitus'].value_counts(dropna=False).rename_axis('vehicle').reset_index(name='count')

    else:
        km_demand_diff = last_year_potential.merge(g, on='vehicle', how='left', suffixes=('_prev', '_curr'))

        km_demand_diff['change'] = km_demand_diff['total_km_curr'] / km_demand_diff['total_km_prev']
        vehicle_target = vehicles_last_year.merge(km_demand_diff[['vehicle', 'change', 'ev_km_potential_curr']], on='vehicle', how='left')
        vehicle_target.rename(columns={'ev_km_potential_curr': 'ev_potential'}, inplace=True)
        vehicle_target['target'] = np.round(vehicle_target['count'] * vehicle_target['change'], 0).astype(int)

        logger.info(f'Calculate {y} fleet')
        cf['age_end_of_year'] = (y - cf['kayttoonottovuosi']).clip(lower=0, upper=60)

        for v in vehicle_list:
                sub = cf[cf['luokitus'] == v].copy()
                weibull_variables = vehicle_weibull[v]
        
                veh_available = {}
                veh_removed = {}
                max_age = int(sub['age_end_of_year'].max())
        
                retention_by_age = calc_retention_by_age(
                    max_age = max_age,
                    weibull_min_level = weibull_variables['min_level'],
                    lam = weibull_variables['lam'],
                    k = weibull_variables['k']
                )
        
                grandfather_retention = annual_grandfather_retention(simulation_year = (y - 2026))
        
                for age in range(0, max_age + 1):
                    age_mask = sub['age_end_of_year'] == age
                    normal_available = sub[age_mask & (~sub['grandfathered_removal'])].shape[0]
                    gf_available = sub[age_mask & (sub['grandfathered_removal'])].shape[0]
        
                    normal_removed = normal_available * (1 - retention_by_age[age])
                    gf_removed = gf_available * (1 - grandfather_retention)
        
                    total_available = normal_available + gf_available
                    total_removed = normal_removed + gf_removed
        
                    total_removed = int(np.round(max(0, min(total_removed, total_available)), 0))
        
                    veh_available[age] = total_available
                    veh_removed[age] = total_removed
        
                ages_to_remove = {age: n for age, n in veh_removed.items() if n > 0}
                if not ages_to_remove:
                    continue
        
                rem = cf.loc[(cf['luokitus'] == v) & (cf['age_end_of_year'].isin(ages_to_remove.keys()))]
        
                def _sample_per_age(g):
                    n = min(ages_to_remove.get(g.name, 0), len(g))
                    return g.sample(n=n, random_state=None)
        
                to_remove = (rem.groupby('age_end_of_year', group_keys=False).apply(_sample_per_age, include_groups=False))
                to_remove['exit'] = int(y)
        
                if not to_remove.empty:
                    if removed_fleet.empty:
                        removed_fleet = to_remove.copy()
                    else:
                        removed_fleet = pd.concat([removed_fleet, to_remove], ignore_index=True)
                    cf.drop(index=to_remove.index, inplace=True)

        removed_this_year = removed_fleet[removed_fleet['exit'] == y].shape[0]
        logger.info(f'Removed for {y} total of {removed_this_year} vehicles')

        vehicles_on_fleet = cf['luokitus'].value_counts(dropna=False).rename_axis('vehicle').reset_index(name='count')
        vehicles_on_fleet = vehicles_on_fleet.merge(vehicle_target[['vehicle', 'target', 'ev_potential']], on='vehicle', how='left')
        vehicles_on_fleet['rq'] = vehicles_on_fleet['target'] - vehicles_on_fleet['count']

        if vehicles_on_fleet['rq'].lt(0).any():
            vehicles_on_fleet['rq'] = vehicles_on_fleet['rq'].clip(lower=0)
            logger.warning('Vehicle amount needed is negative, clipped to zero!')

        to_add = list_vehicle_additions(df=vehicles_on_fleet, y=y,
                                        S_K=0.35, S_MID=2033.7, euro=euro_key['truck'],
                                        vehicle_parameters=truck_uc)


        cf = pd.concat([cf, to_add], ignore_index=True)
        logger.info(f'Added {to_add.shape[0]} cars, new size is {cf.shape[0]}')



        mileage = cf.merge(s, on=['age_end_of_year', 'luokitus'], how='left')
        annual_all_mileages = mileage.groupby('luokitus')['value'].sum().reset_index()
        annual_ev_mileages = mileage[mileage['dp'] == 'EV'].groupby('luokitus')['value'].sum().reset_index()
        annual_all_mileages = annual_all_mileages.merge(annual_ev_mileages, on='luokitus', how='left', suffixes=('', '_ev'))
        annual_all_mileages['ev_share'] = annual_all_mileages['value_ev'].fillna(0) / annual_all_mileages['value']
        annual_all_mileages.drop(columns=['value_ev'], inplace=True)

        last_year_mileages = annual_all_mileages.copy()
        last_year_potential = g.copy()

        potential_list = g.copy()
        potential_list['vuosi'] = y
        annual_potential.append(potential_list)

        vehicles_last_year = cf['luokitus'].value_counts(dropna=False).rename_axis('vehicle').reset_index(name='count')
        
        

    ev_kms_available = annual_all_mileages.merge(g, left_on='luokitus', right_on='vehicle', how='left')
    ev_kms_available['available'] = ev_kms_available['ev_share'] * ev_kms_available['total_km']

    annual_df = annual_df.merge(ev_kms_available[['vehicle', 'available']], on='vehicle', how='left', validate='many_to_one')
    annual_df['available'] = annual_df['available'].fillna(0.0)
    annual_df['cost_advantage'] = np.where(annual_df['possible_distance'] & annual_df['cost_diff'].lt(0),
                                           -annual_df['cost_diff'], 0.0)
    annual_df['allocation_weight'] = annual_df['cost_advantage'] * annual_df['total_km']
    annual_df = annual_df.groupby('vehicle', group_keys=False).apply(allocate_ev_km, include_groups=False).reset_index(drop=True)
    annual_df['allocated_ev_share'] = np.divide(annual_df['allocated_ev_km'], annual_df['total_km'],
                                                out=np.zeros(len(annual_df), dtype=float),
                                                where=annual_df['total_km'].gt(0))    
    annual_df['allocated_ev_tkm'] = annual_df['allocated_ev_share'] * annual_df['total_tkm']

    if y in SNAPSHOT_YEARS:
        logger.info(f'{y} is a snapshot year, calculate vehicle costs')
        
        diesel_price = fuel_prices['Diesel'][str(y)]
        elec_price = fuel_prices['Elec'][str(y)]
        VAT_level = vat_data[str(y)]
    
        freight_diesel_price = diesel_price / (1 + VAT_level)
        freight_elec_price = elec_price / (1 + VAT_level)
    
        type_dfs = []
    
        for f in model_vars.keys():
            tlaji = None
            freight_type_data = None
            for key, values in freight_types.items():
                if values['freight_type_int'] == int(f):
                    tlaji = key
                    freight_type_data = values
                    break
    
            avg_t_veh = avg_tonnage_vehicle[f]
            empty_share = freight_type_data['empty_share']
            freight_alts = alts
    
            df_cost = pd.DataFrame(freight_alts, columns=['alt'])
            df_cost['vehicle'] = df_cost['alt'].str.replace('_alt', '')
            df_cost['isElectric'] = df_cost['alt'].str.endswith('_alt')
            df_cost['empty_share'] = empty_share
            df_cost['tlaji'] = int(f)
            df_cost['tlaji_text'] = tlaji
            df_cost['avg_tonnage'] = df_cost['vehicle'].map(avg_t_veh)
    
            df_cost = df_cost[['tlaji', 'tlaji_text', 'vehicle', 'alt', 'isElectric', 'empty_share', 'avg_tonnage']]
    
            type_dfs.append(df_cost)
    
        cost_df = pd.concat(type_dfs, ignore_index=True)
        cost_df['ev_factor'] = np.where(cost_df['isElectric'], cost_df['vehicle'].map(lambda v: ev_alt_factor[v][y]), 1.0)
    
        cols_to_add = ['diesel_cons', 'elec_cons', 'hour_cost', 'day_cost', 'day_cost_multiplier', 'repair_part_maintenance', 'load_time', 'cardays', 'hours_per_year', 'mileage_per_year']
        for col in cols_to_add:
            cost_df[col] = cost_df['vehicle'].map(lambda v: truck_uc.get(v, {}).get(col))
    
        funding_fixed_cost = (cost_df['day_cost']) / (cost_df['hours_per_year'] / cost_df['cardays'])
        cost_df['total_hour_cost'] = (cost_df['hour_cost'] + funding_fixed_cost * cost_df['ev_factor'])
        dp_cost = np.where(cost_df['isElectric'],
                            cost_df['elec_cons'] * freight_elec_price,
                            cost_df['diesel_cons'] / 100 * freight_diesel_price)
        cost_df['km_cost'] = (dp_cost + cost_df['repair_part_maintenance'])

        tkm_share = annual_df.groupby(['vuosi', 'freight_int', 'vehicle'])[['total_tkm', 'allocated_ev_tkm']].sum().reset_index()
        tkm_share['allocated_non_ev_tkm'] = tkm_share['total_tkm'] - tkm_share['allocated_ev_tkm']
        annual_tkm_share = tkm_share[tkm_share['vuosi'] == y].copy().rename(columns={'freight_int': 'tlaji'})
        annual_tkm_share['freight_type_total_tkm'] = annual_tkm_share.groupby('tlaji')['total_tkm'].transform('sum')
        annual_tkm_share['non_ev_tkm_share'] = annual_tkm_share['allocated_non_ev_tkm'] / annual_tkm_share['freight_type_total_tkm']
        annual_tkm_share['etkm_share'] = annual_tkm_share['allocated_ev_tkm'] / annual_tkm_share['freight_type_total_tkm']

        cost_df = cost_df.merge(annual_tkm_share[['tlaji', 'vehicle', 'non_ev_tkm_share', 'etkm_share']], on=['tlaji', 'vehicle'], how='left')
        cost_df['domestic_distribution'] = np.where(cost_df['isElectric'], cost_df['etkm_share'], cost_df['non_ev_tkm_share'])
        cost_df['alt_to_print'] = cost_df['alt'].replace({
            'N2': 'truck_2n',
            'N2_alt': 'truck_2n_ev',
            'KAIP': 'truck',
            'KAIP_alt': 'truck_ev',
            '40t': 'semi_trailer',
            '40t_alt': 'semi_trailer_ev',
            '64t': 'trailer_truck',
            '64t_alt': 'trailer_truck_ev',
            '76t': 'trailer_truck_76t',
            '76t_alt': 'trailer_truck_76ev'
        })

        vehicle_level = cost_df.groupby('alt_to_print', as_index=False).first()[['alt_to_print', 'total_hour_cost', 'km_cost']]
        check_results = cost_df.groupby('alt_to_print')[['total_hour_cost', 'km_cost']].nunique()
        assert check_results.eq(1).all().all(), 'Min/max cost mismatch!'

        result = {
                'vehicle_km_cost': vehicle_level.set_index('alt_to_print')['km_cost'].to_dict(),
                'vehicle_hour_cost': vehicle_level.set_index('alt_to_print')['total_hour_cost'].to_dict(),
                'freight': {}
            }
        
        freight_df = cost_df[[
            'tlaji_text',
            'alt_to_print',
            'empty_share',
            'avg_tonnage',
            'load_time',
            'domestic_distribution'
        ]].drop_duplicates()
    
        
    
        for _, row in freight_df.iterrows():
            tlaji = row['tlaji_text']
            alt = row['alt_to_print']
    
            if (pd.isna(row['domestic_distribution'])) | (pd.isna(row['avg_tonnage'])):
                continue
    
            tlajit = ['energy', 'kaasu', 'rkoljy'] if tlaji == 'energy' else [tlaji]
    
            for target_tlaji in tlajit:
                result['freight'].setdefault(target_tlaji, {})
                result['freight'][target_tlaji].setdefault('truck', {})
    
                result['freight'][target_tlaji]['truck'][alt] = {
                    'empty_share': float(row['empty_share'] - 1.0),
                    'avg_load': float(row['avg_tonnage']),
                    'load_time': float(row['load_time']),
                    'domestic_distribution': float(row['domestic_distribution'])
                }
    
        logger.info(f'Exporting JSON-costs for {y}')
    
        with open(costs_dir / f'{y}_freight_costs.json', 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


    unallocated = annual_df.groupby('vehicle')['unallocated_ev_km'].first()
    unallocated = unallocated[unallocated.gt(1e-6)]
    if not unallocated.empty:
        logger.warning(f'EV-kilometres could not be fully allocated for: {unallocated.to_dict()}')

    g1 = annual_df.groupby('vehicle')[['allocated_ev_km', 'total_km']].sum().reset_index()
    g1['share'] = g1['allocated_ev_km'] / g1['total_km']
    g1['vuosi'] = y
    km_demand.append(g1)

    all_demand.append(annual_df)



df = pd.concat(all_demand, ignore_index=True)
allocated_km = pd.concat(km_demand, ignore_index=True)
full_fleet = pd.concat([cf, removed_fleet], ignore_index=True)
potential = pd.concat(annual_potential, ignore_index=True)


df.to_csv(freight_dir / 'tkm_demand.csv', sep=';')
full_fleet.to_csv(fleet_dir / 'freight_fleet.csv', sep=';')
allocated_km.to_csv(freight_dir / 'km_demand.csv', sep=';')
potential.to_csv(freight_dir / 'vehicle_potential.csv', sep=';')


scen_end = datetime.now()

elapsed_time = scen_end - scen_start
minutes = elapsed_time.total_seconds() // 60
seconds = elapsed_time.total_seconds() % 60
logger.info(f'Fleet generation (from {START_YEAR} to {END_YEAR}) completed, with execution time of {int(minutes)} minutes and {int(seconds)} seconds.')
logger.info('Freight fleet generation complete!')
shutil.copy('log_collection.log', log_dir / 'freightfleet_log.log')
