import pandas as pd
import numpy as np
import logging
from pathlib import Path
from functions.additional_fleet import *

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s %(levelname)s [%(name)s]: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('log_collection.log', mode='w')
    ])

logger = logging.getLogger('additional_fleet')

folder_path = Path(__file__).parent

logger.info('Read config and data')

config = load_json(folder_path, 'run-config.json')

scen_name = config['SCENARIO_NAME']
logger.info(f'Calculate additional fleet for scenario {scen_name}')
START_YEAR = config['START_YEAR']
END_YEAR = config['END_YEAR']
result_path = config['RESULTS_FOLDER']
pop_scen = config['POPULATION_SCENARIO']

fleet_dir = Path(result_path) / pop_scen / scen_name / 'fleets'
fleet_dir.mkdir(parents=True, exist_ok=True)
log_dir = Path(result_path) / pop_scen / scen_name / 'logs'
log_dir.mkdir(parents=True, exist_ok=True)

euro_key = load_json(folder_path, config['EURO_KEY'])
euro_key_map = {'N1': 'van', 'M2': 'truck', 'M3': 'truck'}

stored_fleet_data = Path(config['STORED_FLEET_DATA'])
van_data_path = stored_fleet_data / 'van_fleet.csv'
bus_data_path = stored_fleet_data / 'bus_fleet.csv'
mc_data_path = stored_fleet_data / 'motorcycle_fleet.csv'

van_df = pd.read_csv(van_data_path, sep=';')
bus_df = pd.read_csv(bus_data_path, sep=';')
mc_df = pd.read_csv(mc_data_path, sep=';')

van_df['logic'] = 'N1'
bus_df['logic'] = bus_df['luokitus']
mc_df['logic'] = mc_df['luokitus']

df = pd.concat([van_df, bus_df, mc_df], ignore_index=True)
df['model_generated'] = False
df['entry'] = pd.to_numeric(df['ensirekisterointivuosi'], errors='coerce').astype('Int64')
df['dp'] = df['kayttovoima_tiivis']

renewal_data = load_json(folder_path, config['ADDITIONAL_FLEET_PARAMETERS'])
renewal_data['fleet_size'] = {
    group: {int(year): value for year, value in yearly_values.items()}
    for group, yearly_values in renewal_data['fleet_size'].items()
}
renewal_data['statistical_age_div_not_new'] = {
    group: {int(age): share for age, share in age_shares.items()}
    for group, age_shares in renewal_data['statistical_age_div_not_new'].items()
}

LAM = renewal_data['LAM']
K = renewal_data['K']

df['logic'] = df['logic'].replace({
    'Moottoripyörä': 'MotorC',
    'Mopo': 'Moped',
    'Nelipyörä': 'Nelip',
    'Kevyt nelipyörä': 'KevytN',
    'Kolmipyörä': 'Kolmip',
    'Kolmi- tai nelipyör': 'KolmiNeli',
})

logger.info('Starting data created')

groups = df['logic'].unique()
fleet_size = renewal_data['fleet_size']
annual_new = renewal_data['annual_new']

removed_fleet = pd.DataFrame(columns=df.columns)
subfleets = []

for g in groups:
    logger.info(f'Calculating renevals for {g}.')
   

    sub = df[df['logic'] == g].copy()
    lookup_euro = euro_key_map.get(g) if g in euro_key_map else None
    if lookup_euro is not None:
        correct_euro = euro_key[lookup_euro]
    else:
        correct_euro = {}

    co2_targets = renewal_data.get('CO2_target', {}).get(g, [])
    bev_cfg = renewal_data['bev_levels'].get(g, renewal_data['bev_levels']['Other'])

    bev_trajectory, adaptions = create_bev_share_trajectory(
        start_year = START_YEAR,
        end_year = END_YEAR,
        bev_cfg = bev_cfg,
        co2_targets=co2_targets,
        acceleration_years=3
    )

    target_by_year = {int(target['year']): target for target in co2_targets}

    for adaption in adaptions:
        logger.warning(
            "%s original BEV trajectory did not meet the %s CO2 target. "
            "The trajectory was accelerated during the final three years. "
            "Original BEV share: %.2f%%; "
            "required BEV share: %.2f%%; "
            "adjusted BEV share: %.2f%%.",
            g,
            adaption['year'],
            adaption['original_share'] * 100,
            adaption['required_share'] * 100,
            adaption['adjusted_share'] * 100,
        )


    for y in range(START_YEAR, END_YEAR + 1):
        if y == 2025:
            continue

        starting_amount = sub.shape[0]
        target_amount = np.round(starting_amount * (fleet_size.get(g, {}).get(y, 1.0)), 0).astype(int)
        amount_new = annual_new[g]
        removals_needed = target_amount - (starting_amount + amount_new)

        sub['age_end_of_year'] = (y - sub['kayttoonottovuosi']).clip(lower=0, upper=60)
        ages = sub['age_end_of_year'].astype(int)
        survival = np.exp(-(ages / LAM) ** K)
        weights = 1 - survival
        weights = np.maximum(weights, 1e-12)
        to_remove = sub.sample(n=abs(removals_needed), weights=weights, replace=False, random_state=42)

        removed = to_remove.copy()
        removed['exit'] = y
        if not removed.empty:
            if removed_fleet.empty:
                removed_fleet = removed.copy()
            else:
                removed_fleet = pd.concat([removed_fleet, removed], ignore_index=True)

        sub.drop(index=to_remove.index, inplace=True)

        to_add = list_other_vehicle_additions(y=y, euro=correct_euro, data=renewal_data, g=g, bev_share = bev_trajectory[y])
        current_target = target_by_year.get(y)

        if current_target is not None:
            (passed, actual_co2, actual_bev_share, vehicle_count) = validate_new_vehicle_co2(
                additions=to_add, target_year=y, target_level=float(current_target['level']), non_ev_est=float(current_target['non_ev_est'])
            )

            if not passed:
                raise RuntimeError(
                    f"{g} failed the {y} new-vehicle CO2 target "
                    f"after trajectory adaptation: "
                    f"actual={actual_co2:.2f} g/km, "
                    f"target={float(current_target['level']):.2f} g/km, "
                    f"BEV share={actual_bev_share:.2%}, "
                    f"new vehicles={vehicle_count}."
                )

            logger.info(
                "%s passed the %s new-vehicle CO2 target: "
                "actual %.2f g/km, target %.2f g/km, "
                "realized BEV share %.2f%%, new vehicles %s.",
                g,
                y,
                actual_co2,
                float(current_target['level']),
                actual_bev_share * 100,
                vehicle_count,
            )

        sub = pd.concat([sub, to_add], ignore_index=True)

        logger.debug(
            "Size %s in %s: starting=%s, removed=%s, "
            "added=%s, new size=%s, BEV trajectory share=%.2f%%.",
            g,
            y,
            starting_amount,
            to_remove.shape[0],
            to_add.shape[0],
            sub.shape[0],
            bev_trajectory[y] * 100,
        )   
        
    subfleets.append(sub)

logger.info('Writing output data')
temp_fleet = pd.concat(subfleets, ignore_index=True)
all_fleet = pd.concat([temp_fleet, removed_fleet], ignore_index=True)
all_fleet['luokitus'] = all_fleet['logic']
all_fleet.drop(columns=['logic', 'kayttovoima_tiivis', 'ensirekisterointivuosi', 'jarnro'], inplace=True)
all_fleet.to_csv(fleet_dir / 'additional_vehicles.csv', sep=';')
logger.info('Additional fleet calculation complete')
shutil.copy('log_collection.log', log_dir / 'additional_fleet_log.log')
