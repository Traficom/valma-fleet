import json
from copy import deepcopy
from pathlib import Path
from datetime import datetime
import logging
import shutil

from functions.common import *
from functions.cost_json import *

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s %(levelname)s [%(name)s]: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('log_collection.log', mode='w')
    ])

logger = logging.getLogger('main_costs')
folder_path = Path(__file__).parent
config = load_json(folder_path, 'run-config.json')


scen_start = datetime.now()
result_path = config['RESULTS_FOLDER']
pop_scen = config['POPULATION_SCENARIO']
scenario_name = config['SCENARIO_NAME']

costs_dir = Path(result_path) / pop_scen / scenario_name / 'avg_cost'
if not costs_dir.is_dir():
    logger.error('No cost folder found!')
    raise FileNotFoundError(f'Costs directory does not exist: {costs_dir}')

log_dir = Path(result_path) / pop_scen / scenario_name / 'logs'
log_dir.mkdir(parents=True, exist_ok=True)

car_cost_years = sorted(int(f.name[:4]) for f in Path(costs_dir).iterdir() if f.name.endswith('_car_cost.json'))
freight_cost_years = sorted(int(f.name[:4]) for f in Path(costs_dir).iterdir() if f.name.endswith('_freight_costs.json'))

if car_cost_years == freight_cost_years:
    years = car_cost_years
    logger.info(f'Same cost data years exist for both car and freight costs: {years}')
else:
    years = sorted(set(car_cost_years) & set(freight_cost_years))

    if years:
        logger.warning(f'There are differences in car and freight cost years, using overlapping: {years}')
    else:
        logger.error(f'There are no overlapping years found between car and freight cost years')
        raise ValueError('No overlapping years between car and freight cost years')

for y in years:
    logger.info(f'Creating road costs for year {y}')

    car_cost_json = costs_dir / f'{y}_car_cost.json'
    freight_cost_json = costs_dir / f'{y}_freight_costs.json'
    output_file = costs_dir / f'{scenario_name}_pop_forecast_{pop_scen}_road_costs_{y}.json'

    car_data = load_json_direct(car_cost_json)
    truck_data = load_json_direct(freight_cost_json)

    result = build_combined_json(car_data, truck_data)
    result = round_floats(result, sig=5)
    result['vehicle_km_cost']['van'] = 0.24

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=4, ensure_ascii=False)

logger.info('Road cost JSON generation complete')
shutil.copy('log_collection.log', log_dir / 'road_json_log.log')