import pandas as pd
import numpy as np
import logging
import shutil
from datetime import datetime
from pathlib import Path
from functions.export import *
from functions.common import *

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s %(levelname)s [%(name)s]: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
            logging.StreamHandler(),
            logging.FileHandler('log_collection.log', mode='w')
    ])

logger = logging.getLogger('main_export')
folder_path = Path(__file__).parent
config = load_json(folder_path, 'run-config.json')
export_config = load_json(folder_path, 'export-config.json')
scen_start = datetime.now()

COST_ELASTICITY = export_config['COST_ELASTICITY']
START_YEAR = config['START_YEAR'] - 1
END_YEAR = config['END_YEAR']
MILEAGE_CHANGES = {int(year): changes for year, changes in export_config['MILEAGE_CHANGES'].items()}
EXPORT_VEHICLE_LOGIC = load_json('', export_config['EXPORT_VEHICLE_LOGIC'])

basepath = Path(export_config['BASE_FOLDER'])
scenpath = Path(export_config['SCENARIO_FOLDER'] or basepath)
export_dir = scenpath / 'export'
export_dir.mkdir(parents=True, exist_ok=True)
log_dir = scenpath / 'logs'
log_dir.mkdir(parents=True, exist_ok=True)

EXPORT_CSV = export_config['EXPORT_CSV']
EXPORT_CONS_CSV = export_config['EXPORT_CONS_CSV']
EXPORT_COPERT = export_config['EXPORT_COPERT']
EXPORT_DIAGNOSTICS = export_config['EXPORT_DIAGNOSTICS']
EXPORT_ENRICHED_HA = export_config['EXPORT_ENRICHED_HA']
SHOW_PLOT = export_config['SHOW_PLOT']

BASE_HA_PATH = basepath / 'fleets/passenger_car.csv'
SCENARIO_HA_PATH = scenpath / 'fleets/passenger_car.csv'
TRUCK_FLEET_PATH = scenpath / 'fleets/freight_fleet.csv'
OTHER_FLEET_PATH = scenpath / 'fleets/additional_vehicles.csv'
BASE_COST_PATH = basepath / 'avg_cost/annual_avg_costs.csv'
SCENARIO_COST_PATH = scenpath / 'avg_cost/annual_avg_costs.csv'
MILEAGE_PATH = config['MILEAGE_DEVELOPMENT']
COPERT_TEMPLATE_PATH = export_config['COPERT_TEMPLATE_PATH']


results = run_mileage_exports(
    base_ha_path=BASE_HA_PATH,
    scenario_ha_path=SCENARIO_HA_PATH,
    truck_fleet_path=TRUCK_FLEET_PATH,
    base_cost_path=BASE_COST_PATH,
    scenario_cost_path=SCENARIO_COST_PATH,
    mileage_changes=MILEAGE_CHANGES,
    other_fleet_path=OTHER_FLEET_PATH,
    mileage_path=MILEAGE_PATH,
    copert_template_path=COPERT_TEMPLATE_PATH,
    start_year=START_YEAR,
    end_year=END_YEAR,
    elasticity=COST_ELASTICITY,
    output_dir=export_dir,
    export_vehicle_logic=EXPORT_VEHICLE_LOGIC,
    export_csv=EXPORT_CSV,
    export_cons_csv=EXPORT_CONS_CSV,
    export_copert=EXPORT_COPERT,
    export_diagnostics=EXPORT_DIAGNOSTICS,
    export_enriched_ha=EXPORT_ENRICHED_HA,
    export_plot=SHOW_PLOT,
)

scen_end = datetime.now()

elapsed_time = scen_end - scen_start
minutes = elapsed_time.total_seconds() // 60
seconds = elapsed_time.total_seconds() % 60
logger.info(f'Exports (from {START_YEAR} to {END_YEAR}) completed, with execution time of {int(minutes)} minutes and {int(seconds)} seconds.')
shutil.copy('log_collection.log', log_dir / 'export_log.log')