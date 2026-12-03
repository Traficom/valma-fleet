import pandas as pd
import numpy as np
import logging
from datetime import datetime
from pathlib import Path
from functions.common import *

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s %(levelname)s [%(name)s]: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

logger = logging.getLogger('main_data_import')
folder_path = Path(__file__).parent
config = load_json(folder_path, 'run-config.json')
scen_start = datetime.now()

fleet_data_folder = Path(config['LOADED_FLEET_DATA'])
stored_data_folder = Path(config['STORED_FLEET_DATA'])
stored_data_folder.mkdir(parents=True, exist_ok=True)
expected_fleets = ['car', 'bus', 'motorcycle', 'truck', 'van']
paths = {}

for fleet in expected_fleets:
    path = fleet_data_folder / f'{fleet}_fleet.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Data for fleet: {fleet} does not exist!')
    paths[fleet] = path

for vehicle_type, file_path in paths.items():
    logger.info(f'Processing {vehicle_type} data')
    
    if vehicle_type != 'car':
        df = pd.read_csv(file_path, sep=';', encoding='iso-8859-2')
        df['jarnro'] = range(1, len(df) + 1)
        df.to_csv(
            stored_data_folder / f'{vehicle_type}_fleet.csv',
            sep=';',
            index=False,
            encoding='iso-8859-2'
        )
        continue

    dtypedict = {
    "SuurSallKokmassa": "Int64",
    "dp": "object",
    "entry": "Int64",
    "kovuosi": "Int64",
    "imported": "Int64",
    "exit": "Int64",
    "SizeClass": "object",
    "CO2_em": "float64",
    "CO2_t": "object",
    "AVGValue": "Int64",
    "ConsF": "float64",
    "ConsE": "float64",
    "Cons_Et": "object",
    "Cons_Ft": "object",
    "arviohinta": "object",
    "euro_class": "object"
}
    df = pd.read_csv(file_path, sep=';', encoding='iso-8859-2', dtype=dtypedict)
    df.rename(columns={
        'SizeClass': 'sizeClass',
        'arviohinta': 'EUR_value',
        'Cons_E': 'ConsE',
        'Cons_F': 'ConsF'
        }, inplace=True)
    df['jarnro'] = range(1, len(df) + 1)

    df['ConsT'] = df['Cons_Ft'].fillna(df['Cons_Et'].fillna('NEDC'))
    df.drop(columns=['Cons_Ft', 'Cons_Et'], inplace=True)

    df.to_feather(stored_data_folder / f'{vehicle_type}_fleet.feather')

scen_end = datetime.now()

elapsed_time = scen_end - scen_start
minutes = elapsed_time.total_seconds() // 60
seconds = elapsed_time.total_seconds() % 60
logger.info(f'Data import completed, with execution time of {int(minutes)} minutes and {int(seconds)} seconds.')