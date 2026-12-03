import pandas as pd
import numpy as np
import geopandas as gpd
import logging
import shutil

from functions.common import *
from functions.zonedata import *

from pathlib import Path
from datetime import datetime
from functions.car import *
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

logger = logging.getLogger('main_carfleet')
folder_path = Path(__file__).parent
config = load_json(folder_path, 'run-config.json')

scen_start = datetime.now()
result_path = config['RESULTS_FOLDER']
pop_scen = config['POPULATION_SCENARIO']
scenario_name = config['SCENARIO_NAME']

out_dir = Path(result_path) / pop_scen / scenario_name
costs_dir = out_dir / 'avg_cost'
costs_dir.mkdir(parents=True, exist_ok=True)
fleet_dir = out_dir / 'fleets'
fleet_dir.mkdir(parents=True, exist_ok=True)
car_dir = out_dir / 'car'
car_dir.mkdir(parents=True, exist_ok=True)
log_dir = Path(result_path) / pop_scen / scenario_name / 'logs'
log_dir.mkdir(parents=True, exist_ok=True)
logger.info(f'Output will be stored in {out_dir}')
logger.info('Saving config')
shutil.copy(folder_path / 'run-config.json', out_dir / 'used_config.json')

FORCE_FLEET_IMPORT = 'FORCE_FLEET_IMPORT' in config['OPTIONAL_FLAGS']
DO_NOT_STORE_FLEETDATA = 'DO_NOT_STORE_FLEETDATA' in config['OPTIONAL_FLAGS']
ANNUAL_SNAPSHOTS = 'ANNUAL_SNAPSHOTS' in config['OPTIONAL_FLAGS']

year_start, year_end = config['START_YEAR'], config['END_YEAR']
snapshot_years = config['SNAPSHOT_YEARS']
simulation_steps = year_end - year_start + 1

stored_fleet_data = Path(config['STORED_FLEET_DATA'])
fleet_data_path = stored_fleet_data / 'car_fleet.feather'
future_fleet_path = config['FUTURE_FLEET_PATH']
car_pricing = load_json('', config['CAR_COSTS'])
energy_costs = load_json('', config['FUEL_COSTS'])

energy_costs = {
    fuel: {int(y): price for y, price in values.items()}
    for fuel, values in energy_costs.items()
}
car_pricing = {
    int(size_class): {
        int(year): price
        for year, price in yearly_prices.items()
    }
    for size_class, yearly_prices in car_pricing.items()
}

zonedatas = {int(year): data for year, data in config['ZONEDATAS'].items()}
ow_datas = {int(year): data for year, data in config['OWNERSHIP_DATAS'].items()}

### Zone- and ownership data should cover the timeframe of calculation
assert min(zonedatas.keys()) <= year_start, 'First zonedata is dated later than model start'
assert max(zonedatas.keys()) >= year_end, 'Last zonedata is dated earlier than model end'
assert min(ow_datas.keys()) <= year_start, 'First ownershipdata is dated later than model start'
assert max(ow_datas.keys()) >= year_end, 'Last ownershipdata is dated earlier than model end'


### Calculate the scaling for both zone and ownership shares
logger.info(f'Calculating the scaling factors for population and ownership shares from {year_start} to {year_end}.')
logger.info(f'Using {len(zonedatas)} zonedatas and {len(ow_datas)} ownershipdatas for scaling.')
zonedata_scaled, loc_key = zonedata_multi_year_scaling(zonedatas)
owdata_scaled = ow_data_multi_year_scaling(ow_datas)


annual_data_dict = {}
zone_owners_dict = {}
childrens_sh_per_zone = {}
car_fleet_size_dict = {}

for y in range(year_start - 1, year_end + 1):
    zone = zonedata_scaled.get_for_year(y)
    ow = owdata_scaled.get_for_year(y)

    zonedata_dict = zonedata_calc_target(zone.start, zone.diff, zone.s_year, y).reset_index()
    ow_data_dict = ow_share_calc_target(ow.start, ow.diff, ow.s_year, y).reset_index()
    annual_data_dict[y], zone_owners_dict[y], childrens_sh_per_zone[y] = fleet_size_calc(zonedata_dict, ow_data_dict, loc_key)
    car_fleet_size_dict[y] = annual_data_dict[y]['cars_total'].sum() / annual_data_dict[year_start-1]['cars_total'].sum()

rel_change = car_fleet_size_dict[year_end] - 1
logger.info(f'Calculated relative change in fleet size from {year_start} to {year_end} is {rel_change:.2%}, which equals corrected fleet size development as:')

### Pull the starting point based on the fleet data
cf = pd.read_feather(fleet_data_path)
cf['EUR_value'] = pd.to_numeric(cf['EUR_value'], errors='coerce').astype(float)

cf['model_generated'] = False
data_start_size = cf.shape[0]

prev_fleet_size = data_start_size

for y in range(year_start, year_end + 1):
    fleet_size = int(np.round(data_start_size * car_fleet_size_dict[y], 0))
    change = fleet_size - prev_fleet_size
    logger.info(f'End of year {y}: {fleet_size} cars, with a change of {change} cars.')
    prev_fleet_size = fleet_size


size_choice_mapping = {
    'S': 1,
    'M': 2,
    'L': 3
}
dp_choice_mapping = {
    'Petrol': 1,
    'Diesel': 2,
    'PHEVb': 3,
    'PHEVd': 3,
    'EV': 4
}

### Removal of vehicles based on the choices. All use currently the same weibull survival.
# With better data, the Weibull parameters can be varied by choice.

### Calculate fleet types for all vehicles currently in fleet (new vehicles get these in their generation process)
cf['choice'] = (
    cf['dp'].map(dp_choice_mapping).fillna(9) * 10 +
    cf['sizeClass'].map(size_choice_mapping).fillna(9)
).astype(int)

### Bundle all with unknown size or driving power to one category
cond = cf['choice'].astype(str).str[0].isin(['9']) | cf['choice'].astype(str).str[1].isin(['9'])
cf.loc[cond, 'choice'] = 99

removed_fleet = pd.DataFrame(columns=cf.columns)


### Pull future fleet specifications
# Availability here only notes when they started to be available
# If an option will stop beiing available, it should be be handled here
# according to the scenario

future_fleet = pd.read_excel(future_fleet_path)
future_fleet = future_fleet.drop_duplicates(subset=['kovuosi', 'mallimerkinta'], keep='first')
future_fleet.loc[(future_fleet['dp'] == 'Gas') & (future_fleet['kovuosi'] > 2024), 'Availability'] = 0
future_fleet.loc[(future_fleet['dp'] != 'EV') & (future_fleet['kovuosi'] >= 2035), 'Availability'] = 0
future_fleet['choice'] = (
    future_fleet['dp'].map(dp_choice_mapping).fillna(9) * 10 +
    future_fleet['sizeClass'].map(size_choice_mapping).fillna(9)
).astype(int)
cond = future_fleet['choice'].astype(str).str[0].isin(['9']) | future_fleet['choice'].astype(str).str[1].isin(['9'])
phev_d_locator = future_fleet['dp'] == 'PHEVd'
phev_d_specs = future_fleet.loc[phev_d_locator].copy()
future_fleet.loc[cond, 'choice'] = 99
future_fleet.loc[phev_d_locator, 'choice'] = 99 # Handle PHEVs through PHEVb only
future_fleet = future_fleet[future_fleet['choice'] != 99].copy()
future_fleet['dp_weight'] = (np.floor(future_fleet['Weight']/100) + 1).astype(int)

weibull_params = config['VEHICLE_WEIBULL_PARAMETERS']['car']

weibull_min_level = weibull_params['min_level']
LAM = weibull_params['lam']
K = weibull_params['k']
weibull_taper_start = weibull_survival_zero(0, min_level=weibull_min_level, lam=LAM, k=K, return_taper_start=True)
weibull_taper_start = int(np.ceil(weibull_taper_start))

cf['age_end_of_year'] = (year_start - cf['kovuosi']).clip(upper=100, lower=0)
cf['grandfathered_removal'] = (cf['age_end_of_year'] >= weibull_taper_start)

pricedata = []
removals_temp = []
entries_temp = []
new_car_co2 = {}
fleet_locations = []
cf_at_start = cf.copy()
starting_cf = starting_cost_data(cf_at_start, year_start - 1)


for y in range(year_start, year_end + 1):
    cf['age_end_of_year'] = (y - cf['kovuosi']).clip(upper=100, lower=0)

    simulation_year = y - year_start

    car_loc = get_income_shares(annual_data_dict[y-1].copy(), zone_owners_dict[y-1].copy(), cf, loc_key)

    logger.info(f'Process removals for {y}.')

    removal_total = 0
    for choice in cf['choice'].unique():
        cars_available = {}
        cars_removed= {}
        fleet = cf[cf['choice'] == choice].copy()
        fleet['grandfathered_removal'] = fleet['grandfathered_removal'].fillna(False).astype(bool)
        max_age = int(fleet['age_end_of_year'].max())
        
        retention_by_age = calc_retention_by_age(
            max_age = max_age,
            weibull_min_level = weibull_min_level,
            lam = LAM,
            k = K
        )

        grandfather_retention = annual_grandfather_retention(simulation_year = (y - 2026))

        for age in range(0, max_age + 1):
            age_mask = fleet['age_end_of_year'] == age

            normal_available = fleet[age_mask & (~fleet['grandfathered_removal'])].shape[0]
            gf_available = fleet[age_mask & (fleet['grandfathered_removal'])].shape[0]

            normal_removed = normal_available * (1 - retention_by_age[age])
            gf_removed = gf_available * (1 - grandfather_retention)

            total_available = normal_available + gf_available
            total_removed = normal_removed + gf_removed

            total_removed = int(np.round(max(0, min(total_removed, total_available)), 0))

            cars_available[age] = total_available
            cars_removed[age] = total_removed

        ages_to_remove = {age: n for age, n in cars_removed.items() if n > 0}
        if not ages_to_remove:
            continue       
        
        sub = cf.loc[(cf['choice'] == choice) & (cf['age_end_of_year'].isin(ages_to_remove.keys()))]

        def _sample_per_age(g):
            n = min(ages_to_remove.get(g.name, 0), len(g))
            return g.sort_values('jarnro').head(n)
        
        to_remove = (sub.groupby('age_end_of_year', group_keys=False).apply(_sample_per_age, include_groups=False))
        to_remove['exit'] = int(y)

        if not to_remove.empty:
            if removed_fleet.empty:
                removed_fleet = to_remove.copy()
            else:
                removed_fleet = pd.concat([removed_fleet, to_remove], ignore_index=True)
            cf.drop(index=to_remove.index, inplace=True)

    removed_this_year = removed_fleet[removed_fleet["exit"] == y].shape[0]

    logger.info(f'Removed for {y} total of {removed_this_year} cars.')

    target_size = int(np.round(data_start_size * car_fleet_size_dict[y], 0))
    current_size = cf.shape[0]
    fleet_diff = target_size - current_size
    logger.info(f'With the target size for end of {y} of {target_size} cars, a change of {fleet_diff} cars is needed.')
    logger.info(f'Current fleet size is {current_size} cars.')

    new_choices, import_deviation = prep_new_choices(
        year = y,
        df = future_fleet,
        energy_costs = energy_costs,
        car_pricing = car_pricing,
        taxfile = config['CAR_TAX_LEVELS'],
        PHEV_E_share = config['PHEV_ELECTRIC_SHARE'])
    entering_cars_with_hh_type, new_prices = car_choice(y, car_loc, new_choices, import_deviation, fleet_diff, config['AV_PROXY'])

    logger.info(f'Calculated choices for {fleet_diff} new and imported cars.')
    entering_cars = entering_cars_with_hh_type.groupby(['kovuosi', 'choice', 'new_car'])['cars'].sum().reset_index()
    
    cars_to_add_orig = entering_cars.merge(future_fleet, on=['kovuosi', 'choice'], how='left')

    cars_to_add = correct_PHEVd(df=cars_to_add_orig, specs=phev_d_specs)
    
    cars_to_add = cars_to_add.loc[cars_to_add.index.repeat(cars_to_add['cars'])].reset_index(drop=True)

    cars_to_add = cars_to_add.merge(new_prices, on=['kovuosi', 'mallimerkinta'], how='left')
    cars_to_add['entry'] = y
    cars_to_add['model_generated'] = True
    cars_to_add['age_end_of_year'] = cars_to_add['age_end_of_year'] = (y - cars_to_add['kovuosi'])
    cars_to_add['imported'] = (~cars_to_add['new_car']).astype(int)
    cars_to_add['tieliikSuurSallKokmassa'] = cars_to_add['Weight']

    cars_to_add.drop(columns=['new_car', 'cars', 'Availability', 'Weight', 'dp_weight'], inplace=True)

    cf = pd.concat([cf, cars_to_add], ignore_index=True)

    this_year_entry = (cf['entry'] == y)
    cf_loc = cf.loc[~this_year_entry].copy()
    new_data = cf.loc[this_year_entry & (cf['age_end_of_year'] == 0)].copy()
    new_car_co2[y] = new_data['CO2_em'].mean()
    
    logger.info(f'Car fleet generated for year {y}, fleet size at the end of year: {cf.shape[0]} cars.')

    agg_level = 'county'

    age_conditions = [
        cf_loc['age_end_of_year'] <= 4,
        cf_loc['age_end_of_year'] <= 10,
        cf_loc['age_end_of_year'] > 10
    ]

    age_results = [1, 2, 3]

    cf_loc['vintage'] = np.select(age_conditions, age_results, default=9)
    ### Since all cars need location, make not_estimated to mid-midsize-Petrol as default
    cf_loc['full_choice'] = np.where(
        (cf_loc['vintage'] == 9) | (cf_loc['choice'] == 99),
        212,
        cf_loc['vintage'] * 100 + cf_loc['choice']
    )

    cars_in_fleet = cf_loc.groupby('full_choice').size().reset_index()
    cars_in_fleet.rename(columns={'full_choice': 'choice', 0: 'car_total'}, inplace=True)

    cars_region, new_cars_region = find_location(annual_data_dict[y].copy(), zone_owners_dict[y].copy(), cars_in_fleet, entering_cars_with_hh_type, loc_key, agg_level)

    car_choices = cars_region.columns.difference([agg_level])
    car_choices = car_choices.str.replace('total_', '', regex=False).tolist()
    
    fleet_location = cars_region.merge(new_cars_region, on=agg_level, how='left')

    sum_cols = {}
    to_remove = []

    for c in car_choices:
        if f'new_cars_{c}' in fleet_location.columns:
            sum_cols[f'sum_{c}'] = fleet_location[f'total_{c}'] + fleet_location[f'new_cars_{c}']
            to_remove.append(f'new_cars_{c}')
        else:
            sum_cols[f'sum_{c}'] = fleet_location[f'total_{c}']
        to_remove.append(f'total_{c}')

    fleet_location = fleet_location.assign(**sum_cols)
    fleet_location.drop(columns=to_remove, inplace=True)

    cols_to_sum = fleet_location.columns.difference([agg_level])
    fleet_location['totals'] = fleet_location[cols_to_sum].sum(axis=1)

    cols = fleet_location.columns.difference([agg_level])
    col_totals = fleet_location[cols].sum(axis=0)
    col_totals[agg_level] = 'Whole Finland'
    fleet_location = pd.concat([fleet_location, col_totals.to_frame().T], ignore_index=True)

    zero_totals = fleet_location.loc[fleet_location['totals'] == 0, agg_level].tolist()
    fleet_location = fleet_location[~fleet_location[agg_level].isin(zero_totals)].copy()
    export_fleet_loc = fleet_location.copy()
    export_fleet_loc['year'] = y
    fleet_locations.append(export_fleet_loc)

    cost_data = calc_avg_cost(cf.copy(), fleet_location, y, agg_level, energy_costs, config['MILEAGE_DEVELOPMENT'], config['PASSENGER_CAR_MAINT_COST_KM'], config['PHEV_ELECTRIC_SHARE'])
    annual_avg_cost = cost_data.loc[['Whole Finland'], cost_data.columns.str.startswith('cost_avg_')].copy()
    annual_avg_cost['vuosi'] = y
    pricedata.append(annual_avg_cost)

    if y == year_start:
        # Since the find_location function expects a certain structure
        # for new vehicles (here not known), a zeroed data will be sent
        zero_entering = entering_cars_with_hh_type.copy()
        zero_entering['cars'] = 0

        cars_region, new_cars_region = find_location(
            annual_data_dict[y-1].copy(),
            zone_owners_dict[y-1].copy(),
            starting_cf,
            zero_entering,
            loc_key,
            agg_level
        )

        cars_region.columns = cars_region.columns.str.replace('total_', 'sum_', regex=False)
        cars_region['totals'] = cars_region[cols_to_sum].sum(axis=1)
        col_totals = cars_region[cols].sum(axis=0)
        col_totals[agg_level] = 'Whole Finland'

        starting_cars_region = pd.concat([cars_region, col_totals.to_frame().T], ignore_index=True)
        zero_totals = starting_cars_region.loc[starting_cars_region['totals'] == 0, agg_level].tolist()
        starting_cars_region = starting_cars_region[~starting_cars_region[agg_level].isin(zero_totals)].copy()
        starting_loc_export = starting_cars_region.copy()
        starting_loc_export['year'] = y-1
        fleet_locations.append(starting_loc_export)
        
        cost_data_start = calc_avg_cost(cf_at_start.copy(), starting_cars_region, y-1, agg_level, energy_costs, config['MILEAGE_DEVELOPMENT'], config['PASSENGER_CAR_MAINT_COST_KM'])
        annual_avg_cost = cost_data_start.loc[['Whole Finland'], cost_data_start.columns.str.startswith('cost_avg_')].copy()
        annual_avg_cost['vuosi'] = y-1
        pricedata.append(annual_avg_cost)

        logger.info(f'{y-1} is generalised model starting year, saving JSON data process.')
        cost_export_json(cost_data_start, costs_dir / f'{y-1}_car_cost.json')
        
    
    if (y in snapshot_years) or ANNUAL_SNAPSHOTS:
            logger.info(f'{y} is a snapshot year, saving JSON data process.')
            cost_export_json(cost_data, costs_dir / f'{y}_car_cost.json')
            
    ### Calculate annual value drop from vehicles for this year
    cf['EUR_value'] = cf['EUR_value'] * 0.88


### EXPORT ALL DATA
logger.info('Preparing and writing output data')
af = pd.concat([cf, removed_fleet], ignore_index=True)
af.to_csv(fleet_dir / 'passenger_car.csv', sep=';')
avg_cost = pd.concat(pricedata, ignore_index=True)
avg_cost.sort_values(by=['vuosi'], inplace=True)
avg_cost.to_csv(costs_dir /  'annual_avg_costs.csv', sep=';')
co2_df = pd.DataFrame.from_dict(new_car_co2, orient='index', columns=['co2'])
co2_df.to_csv(car_dir / 'new_car_co2.csv', sep=';')    
pd.concat(fleet_locations, ignore_index=True).to_csv(car_dir / 'fleet_location.csv', sep=';')
    
    
scen_end = datetime.now()

elapsed_time = scen_end - scen_start
minutes = elapsed_time.total_seconds() // 60
seconds = elapsed_time.total_seconds() % 60
logger.info(f'Fleet generation (from {year_start} to {year_end}) completed, with execution time of {int(minutes)} minutes and {int(seconds)} seconds.')
logger.info('Passenger car fleet generation complete!')
shutil.copy('log_collection.log', log_dir / 'carfleet_log.log')
