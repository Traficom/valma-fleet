import json
from copy import deepcopy
from pathlib import Path


def load_json_direct(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def merge_dicts(*sources):
    result = {}

    for source in sources:
        if source:
            result.update(deepcopy(source))

    return result

def round_sig(x, sig=5):
    if x == 0:
        return 0
    return float(f'{x:.{sig}g}')

def round_floats(obj, sig=5):
    if isinstance(obj, float):
        return round_sig(obj, sig)
    elif isinstance(obj, dict):
        return {k: round_floats(v, sig) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [round_floats(v, sig) for v in obj]
    return obj

def convert_truck_data(source_truck, freight_name):
    if not source_truck:
        return {}

    result = {}

    empty_shares = {
        vehicle_values['empty_share']
        for vehicle_values in source_truck.values()
        if 'empty_share' in vehicle_values
    }

    if len(empty_shares) > 1:
        raise ValueError(f'Different empty share -values for freight type {freight_name}')
    if empty_shares:
        result['empty_share'] = empty_shares.pop()

    fleet = {}
    param = {}

    for vehicle, values in source_truck.items():
        if vehicle in fleet:
            raise ValueError(f'Duplicate vehicle data for {vehicle} in {freight_name}')

        fleet_values = {}
        if 'domestic_distribution' in values:
            fleet_values['domestic_distribution'] = deepcopy(values['domestic_distribution'])

        if fleet_values:
            fleet[vehicle] = fleet_values

        if not vehicle.endswith('ev'):
            parameter_values = {}

            if 'avg_load' in values:
                parameter_values['avg_load'] = deepcopy(values['avg_load'])
            if 'load_time' in values:
                parameter_values['load_time'] = deepcopy(values['load_time'])            

            if parameter_values:
                param[vehicle] = parameter_values

    if fleet:
        result['fleet'] = fleet
    if param:
        result['param'] = param

    return result

def convert_freight(freight_source):
    result = {}

    for freight_name, freight_data in freight_source.items():
        source_truck = freight_data.get('truck', {})

        converted_truck = convert_truck_data(source_truck, freight_name)
        if converted_truck:
            result[freight_name] = {'truck': converted_truck}

    return result

def build_combined_json(car_costs, freight_costs):
    result = {}

    car_vehicle_km_cost = car_costs.get('vehicle_km_cost', {})
    freight_vehicle_km_cost = freight_costs.get('vehicle_km_cost', {})
    result['vehicle_km_cost'] = merge_dicts(car_vehicle_km_cost, freight_vehicle_km_cost)

    freight_vehicle_hour_cost = freight_costs.get('vehicle_hour_cost', {})
    if freight_vehicle_hour_cost:
        result['vehicle_hour_cost'] = freight_vehicle_hour_cost

    if 'car_shares' in car_costs:
        result['car_shares'] = deepcopy(car_costs['car_shares'])

    converted_freight = convert_freight(freight_costs.get('freight', {}))
    if converted_freight:
        result['freight'] = converted_freight

    return result