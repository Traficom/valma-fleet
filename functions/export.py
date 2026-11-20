import pandas as pd
import numpy as np
import logging
from functions.common import *
from pathlib import Path

logger = logging.getLogger(__name__)

#### MAPPINGS ###########################
VARIANTS = ('icev', 'phev', 'bev')

SEGMENT_MAP_HA = {
    'S': 'Small',
    'M': 'Medium',
    'L': 'Large-SUV-Executive'
}

COPERT_GROUPING_COLUMNS = ['Category', 'Fuel', 'Segment', 'Euro Standard']

COPERT_CNG_HEAVY_SEGMENT_MAP = {
    'Articulated 20 - 28 t': 'Articulated < 40 t',
    'Articulated 28 - 34 t': 'Articulated < 40 t',
    'Articulated 34 - 40 t': 'Articulated < 40 t',
    'Articulated 40 - 50 t': 'Articulated < 40 t',
    'Articulated 50 - 60 t': 'Articulated < 40 t',
    'Rigid <=7,5 t': 'Rigid <=7,5 t',
    'Rigid 7,5 - 12 t': 'Rigid 7,5 - 12 t',
    'Rigid 12 - 14 t': 'Rigid >12 t',
    'Rigid 14 - 20 t': 'Rigid >12 t',
    'Rigid 20 - 26 t': 'Rigid >12 t',
    'Rigid 26 - 28 t': 'Rigid >12 t',
    'Rigid 28 - 32 t': 'Rigid >12 t'
}


def require_columns(data, rq_columns, data_name):
    missing_columns = set(rq_columns) - set(data.columns)
    if missing_columns:
        raise ValueError(
            f'{data_name} is missing required columns: {sorted(missing_columns)}'
        )

def validate_positive_finite(value, value_name):
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f'Invalid value for {value_name}: {value}')

def calculate_variant_km(data, variant, mileage_column):
    variant_mask = data['variant'].eq(variant)
    total_km = float((
        data.loc[variant_mask, 'count'] *
        data.loc[variant_mask, mileage_column]
    ).sum())

    validate_positive_finite(total_km, f'{variant} total using {mileage_column}')

    return total_km

def calculate_fleet_km(data, mileage_column, mask=None):
    require_columns(data, ['count', mileage_column], 'Fleet data')

    if mask is None:
        mask = pd.Series(True, index=data.index)

    total_km = float((data.loc[mask, 'count'] * data.loc[mask, mileage_column]).sum())
    validate_positive_finite(total_km, f'fleet total using {mileage_column}')

    return total_km

def calculate_fleet_count(data, mask=None):
    require_columns(data, ['count'], 'Fleet data')

    if mask is None:
        mask = pd.Series(True, index=data.index)

    total_count = float(data.loc[mask, 'count'].sum())
    validate_positive_finite(total_count, 'fleet vehicle count')

    return total_count


def interpolate_geometric(year, start_year, end_year, start_value, end_value):
    validate_positive_finite(start_value, f'interpolation start value in {start_year}')
    validate_positive_finite(end_value, f'interpolation start value in {end_year}')

    if start_year == end_year:
        return float(start_value)

    weight = (year - start_year) / (end_year - start_year)
    return float(np.exp((1.0 - weight) * np.log(start_value) + weight * np.log(end_value)))

def add_variant(data):
    result = data.copy()
    result['variant'] = np.select(
        [result['dp'].eq('EV'),
         result['dp'].isin(['PHEVb', 'PHEVd'])],
        ['bev', 'phev'],
        default='icev'
    )

    return result

def get_variant_mask(data, variant):
    if variant not in VARIANTS:
        raise ValueError(f'Unknown passenger-car variant: {variant}')

    if 'variant' in data.columns:
        return data['variant'].eq(variant)
    if variant == 'bev':
        return data['dp'].eq('EV')
    if variant == 'phev':
        return data['dp'].isin(['PHEVb', 'PHEVd'])

    return ~data['dp'].isin(['EV', 'PHEVb', 'PHEVd'])

def create_copert_fuel_lookup(motive_power_config, context):
    valid_contexts = {'passenger_car', 'other'}

    if context not in valid_contexts:
        raise ValueError(f'Unknown COPERT fuel context: {context!r}')

    lookup = {}

    for motive_power, values in motive_power_config.items():
        copert_config = values.get('copert')

        if not isinstance(copert_config, dict):
            raise ValueError(
                f'MOTIVE_POWER_CONFIG entry {motive_power!r} is missing for the COPERT-configuration'
            )

        if context not in copert_config:
            raise ValueError(
                f'MOTIVE_POWER_CONFIG entry {motive_power!r} is missing COPERT context {context!r}'
            )

        copert_fuel = copert_config[context]

        if copert_fuel is None:
            raise ValueError(
                f'MOTIVE_POWER_CONFIG entry {motive_power!r} has no COPERT fuel for context {context!r}'
            )

        lookup[motive_power] = copert_fuel

    return lookup

def map_lookup_values(
        data, source_column, lookup, mapping_name
):

    require_columns(data, [source_column], mapping_name)

    mapped = data[source_column].map(lookup)
    missing_mask = mapped.isna()

    if missing_mask.any():
        missing_values = sorted(
            data.loc[missing_mask, source_column].dropna().astype(str).unique()
        )
        missing_source_rows = int(missing_mask.sum())

        raise ValueError(
            f'{mapping_name} is missing for source values '
            f'{missing_values}. Affected rows: '
            f'{missing_source_rows}'
        )

    return mapped

def create_copert_share_logic(vehicle_class_config):
    share_logic = {}

    for vehicle_class, values in vehicle_class_config.items():
        segment_shares = values.get('copert_segment_shares')

        if not isinstance(segment_shares, dict):
            raise ValueError(
                f'VEHICLE_CLASS_CONFIG entry {vehicle_class!r} is missing COPERT segment shares'
            )

        if not segment_shares:
            raise ValueError(
                f'VEHICLE_CLASS_CONFIG entry {vehicle_class!r} has empty COPERT segment shares'
            )

        share_logic[vehicle_class] = segment_shares.copy()

    return share_logic

def validate_copert_share_logic(share_logic):
    if not isinstance(share_logic, dict):
        raise ValueError('COPERT share logic must be a dictionary')

    if not share_logic:
        raise ValueError('COPERT share logic cannot be empty')

    for source_class, segment_shares in share_logic.items():
        if not isinstance(segment_shares, dict):
            raise ValueError(f'COPERT segment shares for {source_class!r} must be a dictionary')

        if not segment_shares:
            raise ValueError(f'COPERT segment shares for {source_class!r} cannot be empty')

        shares = np.array(
            list(segment_shares.values()),
            dtype=float
        )

        if not np.isfinite(shares).all():
            raise ValueError(
                f'COPERT segment shares for {source_class!r} contain non-finite values'
            )

        if (shares < 0).any():
            raise ValueError(
                f'COPERT segment shares for {source_class!r} contain negative values'
            )

        share_sum = float(shares.sum())

        if not np.isclose(share_sum, 1.0, rtol=0, atol=1e-12):
            raise ValueError(f'COPERT segment shares for {source_class!r} sum to {share_sum}, expected 1.0')


def read_copert_template(path):
    logger.info('reading COPERT template: %s', path)
    template = pd.read_excel(path)
    require_columns(template, COPERT_GROUPING_COLUMNS, 'COPERT template')

    template = template[COPERT_GROUPING_COLUMNS].copy()
    for column in COPERT_GROUPING_COLUMNS:
        template[column] = template[column].astype('string').str.strip()

    if template.duplicated(COPERT_GROUPING_COLUMNS, keep=False).any():
        raise ValueError('Duplicate cols in COPERT')

    template['copert_row_order'] = np.arange(len(template), dtype=int)

    return template

def normalize_euro_class(
        data, euro_column,
        euro_class_aliases,
        euro_class_config,
        data_name
):
    require_columns(
        data,
        [euro_column],
        data_name
    )

    source_values = data[euro_column].astype('string').str.strip().fillna('Not defined')
    canonical_values = source_values.replace(euro_class_aliases)
    valid_euro_classes = set(euro_class_config)
    missing_mask = ~canonical_values.isin(valid_euro_classes)
    if missing_mask.any():
        missing_values = sorted(
            source_values.loc[missing_mask].dropna().astype(str).unique()
        )

        raise ValueError(
            f'{data_name}: EURO_CLASS_CONFIG is missing canonical definitions for source values: {missing_values}'
        )

    return canonical_values

def create_euro_consumption_factor_lookup(euro_class_config):
    factors = {}

    for euro_class, values in euro_class_config.items():
        if 'consumption_factor' not in values:
            raise ValueError(
                f'EURO_CLASS_CONFIG entry {euro_class!r} is missing consumption_factor'
            )

        factor = float(values['consumption_factor'])

        if not np.isfinite(factor) or factor <= 0:
            raise ValueError(
                f'Invalid consumption factor for Euro class {euro_class!r}: {factor}'
            )

        factors[euro_class] = factor

    return factors

def map_copert_values(
        data,
        source_column,
        mapping,
        mapping_name
):
    mapped = data[source_column].map(mapping)

    missing = mapped.isna()

    if missing.any():
        unknown_values = sorted(
            data.loc[missing, source_column]
            .dropna()
            .astype(str)
            .unique()
        )

        raise ValueError(
            f'{mapping_name} missing for source values: '
            f'{unknown_values}'
        )

    return mapped

def allocate_integer_stock(total_stock, segment_shares):
    total_stock_float = float(total_stock)
    total_stock_int = int(round(total_stock_float))

    segments = list(segment_shares)
    allocations = {}
    allocated_so_far = 0

    for position, segment in enumerate(segments):
        is_last = position == len(segments) - 1
        if is_last:
            allocated_stock = total_stock_int - allocated_so_far
        else:
            share = float(segment_shares[segment])
            allocated_stock = int(np.floor(total_stock_int * share + 0.5))
            remaining_stock = total_stock_int - allocated_so_far
            allocated_stock = min(allocated_stock, remaining_stock)

        allocations[segment] = allocated_stock
        allocated_so_far += allocated_stock

    if sum(allocations.values()) != total_stock_int:
        raise ValueError('Copert allocation failed!')

    return allocations

def expand_copert_segments(
        data,
        source_class_column,
        share_logic,
        stock_column='stock',
        activity_column='total_activity'
):
    required_columns = [
        source_class_column,
        stock_column,
        activity_column,
        'Category',
        'Fuel',
        'Euro Standard',
        'inventory_year'
    ]

    require_columns(
        data,
        required_columns,
        'COPERT source data'
    )

    expanded_rows = []

    # to_dict('records') preserves column names containing spaces.
    for row_data in data.to_dict(orient='records'):
        source_class = row_data[source_class_column]
        source_stock = row_data[stock_column]
        source_activity = float(
            row_data[activity_column]
        )

        if source_class not in share_logic:
            raise ValueError(
                f'No COPERT share logic defined for source class '
                f'{source_class!r}'
            )

        segment_shares = share_logic[source_class]

        stock_allocations = allocate_integer_stock(
            total_stock=source_stock,
            segment_shares=segment_shares
        )

        source_stock_int = int(round(float(source_stock)))
        allocated_activity_so_far = 0.0

        segments = list(stock_allocations)

        for position, segment in enumerate(segments):
            allocated_stock = stock_allocations[segment]
            is_last = position == len(segments) - 1

            if source_stock_int == 0:
                allocated_activity = 0.0

            elif is_last:
                # Final row receives any floating-point remainder.
                allocated_activity = (
                    source_activity
                    - allocated_activity_so_far
                )

            else:
                allocated_activity = (
                    source_activity
                    * allocated_stock
                    / source_stock_int
                )

            output_row = row_data.copy()

            output_row['Segment'] = segment
            output_row['stock'] = allocated_stock
            output_row['total_activity'] = allocated_activity

            expanded_rows.append(output_row)

            allocated_activity_so_far += allocated_activity

    result = pd.DataFrame(expanded_rows)

    if result.empty:
        return pd.DataFrame(
            columns=list(data.columns) + ['Segment']
        )

    require_columns(
        result,
        COPERT_GROUPING_COLUMNS
        + ['inventory_year', 'stock', 'total_activity'],
        'Expanded COPERT data'
    )

    source_stock_total = int(
        data[stock_column].sum()
    )

    expanded_stock_total = int(
        result['stock'].sum()
    )

    if source_stock_total != expanded_stock_total:
        raise ValueError(
            f'COPERT stock allocation changed total stock: '
            f'before={source_stock_total}, '
            f'after={expanded_stock_total}'
        )

    source_activity_total = float(
        data[activity_column].sum()
    )

    expanded_activity_total = float(
        result['total_activity'].sum()
    )

    if not np.isclose(
        source_activity_total,
        expanded_activity_total,
        rtol=1e-12,
        atol=1e-6
    ):
        raise ValueError(
            f'COPERT activity allocation changed total activity: '
            f'before={source_activity_total}, '
            f'after={expanded_activity_total}'
        )

    return result

def apply_copert_fuel_aliases(data, copert_template_rules):
    result = data.copy()
    require_columns(result, ['Category', 'Fuel'], 'COPERT template fuel normalization')
    configured_categories = set(copert_template_rules)
    source_categories = set(result['Category'].dropna().unique())
    missing_categories = source_categories - configured_categories
    if missing_categories:
        raise ValueError(f'COPERT_TEMPLATE_RULES is missing categories: {sorted(missing_categories)}')

    for c, cr in copert_template_rules.items():
        fuel_aliases = cr.get('fuel_aliases', {})
        if not isinstance(fuel_aliases, dict):
            raise ValueError(
                f'COPERT_TEMPLATE_RULES[{c!r}] fuel_aliases must be a dictionary'
            )
        cm = result['Category'].eq(c)
        result.loc[cm, 'Fuel'] = result.loc[cm, 'Fuel'].replace(fuel_aliases)

    return result

def read_mileage_data(path, vehicle_class_config, motive_power_config):
    logger.info('Reading unified mileage data: %s', path)
    mileage_data = pd.read_csv(path, sep=';')

    require_columns(mileage_data, ['age'], 'Unified mileage data')

    mileage_data.columns = [str(column).strip() for column in mileage_data.columns]
    mileage_data['age'] = pd.to_numeric(mileage_data['age'], errors='coerce')
    invalid_age = (
        mileage_data['age'].isna() |
        ~np.isfinite(mileage_data['age']) |
        mileage_data['age'].lt(0) |
        mileage_data['age'].mod(1).ne(0)
    )

    if invalid_age.any():
        invalid_rows = mileage_data.loc[invalid_age, ['age']]
        raise ValueError(
            'Unified mileage data contains invalid ages:\n'
            f'{invalid_rows.to_string(index=False)}')

    mileage_data['age'] = mileage_data['age'].astype(int)
    rq_vehicle_lookups = {
        values['mileage_lookup'] for values in vehicle_class_config.values()
    }
    rq_motive_power_lookups = {
        values['mileage_lookup'] for values in motive_power_config.values()
    }
    rq_lookups = (rq_vehicle_lookups | rq_motive_power_lookups)
    missing_lookups = (rq_lookups - set(mileage_data.columns))

    if missing_lookups:
        raise ValueError(
            'Unified mileage data is missing configured lookup columns: '
            f'{sorted(missing_lookups)}'
        )

    mileage_data = mileage_data[['age', *sorted(rq_lookups)]].copy()
    mileage_data = mileage_data.melt(
        id_vars='age',
        var_name='mileage_lookup',
        value_name='mileage_unscaled'
    )

    mileage_data['mileage_lookup'] = mileage_data['mileage_lookup'].astype('string').str.strip()
    mileage_data['mileage_unscaled'] = pd.to_numeric(
        mileage_data['mileage_unscaled'],
        errors='coerce'
    )
    duplicate_mask = mileage_data.duplicated(['mileage_lookup', 'age'], keep=False)
    if duplicate_mask.any():
        duplicate_rows = mileage_data.loc[
            duplicate_mask,
            ['mileage_lookup', 'age', 'mileage_unscaled']
        ]
        raise ValueError(
            'Duplicate unified mileage rows detected:\n'
            f'{duplicate_rows.to_string(index=False)}'
        )

    invalid_mileage = (
        mileage_data['mileage_unscaled'].isna() |
        ~np.isfinite(mileage_data['mileage_unscaled']) |
        mileage_data['mileage_unscaled'].lt(0)
    )
    if invalid_mileage.any():
        invalid_rows = mileage_data.loc[
            invalid_mileage,
            ['mileage_lookup', 'age', 'mileage_unscaled']
        ]
        raise ValueError(
            'Invalid unified mileage values:\n'
            f'{invalid_rows.to_string(index=False)}'
        )

    return mileage_data

def create_config_lookup(source_config, property_name, config_name):
    lookup = {}

    for source_value, values in source_config.items():
        if property_name not in values:
            raise ValueError(
                f'{config_name} entry {source_value!r} is missing f{property_name!r}'
            )
        property_value = values[property_name]
        if property_value is None:
            raise ValueError(
                f'{config_name} entry {source_value!r} has no value for {property_name!r}'
            )
        lookup[source_value] = property_value

    return lookup

def map_config_property(data, source_column, source_config, property_name, config_name, mapping_name):
    require_columns(data, [source_column], mapping_name)
    lookup = create_config_lookup(source_config=source_config, property_name=property_name, config_name=config_name)
    mapped = data[source_column].map(lookup)
    missing_mask = mapped.isna()
    if missing_mask.any():
        missing_values = sorted(data.loc[missing_mask, source_column].dropna().astype(str).unique())
        raise ValueError(
            f'{mapping_name}: {property_name!r} is missing '
            f'for source values: {missing_values}'
        )

    return mapped
        
def read_cost_data(path, data_name):
    logger.info('Reading %s: %s', data_name, path)
    costs = pd.read_csv(path, sep=';')
    costs.rename(columns={'cost_avg_EV': 'bev',
                            'cost_avg_Others': 'icev',
                            'cost_avg_PHEV': 'phev',}, inplace=True)
    require_columns(costs, ['vuosi', *VARIANTS], data_name)
    costs['vuosi'] = costs['vuosi'].astype(int)
    costs.set_index('vuosi', inplace=True)
    costs.sort_index(inplace=True)
    costs = costs[list(VARIANTS)].copy()

    cost_values = costs.to_numpy(dtype=float)
    if (not np.isfinite(cost_values).all() or (cost_values <= 0).any()):
        raise ValueError(f'{data_name} contains, missing, non-finite, zero or negative costs')

    return costs

def prepare_ha_source(data, motive_power_config, data_name):
    required_columns = ['entry', 'exit', 'kovuosi', 'dp', 'sizeClass', 'ConsT', 'ConsE', 'ConsF']
    require_columns(data, required_columns, data_name)
    result = data.copy()

    result['ConsF'] = pd.to_numeric(result['ConsF'], errors='coerce')
    result['ConsE'] = pd.to_numeric(result['ConsE'], errors='coerce')
    fuel_factor = np.where(result['ConsT'].eq('NEDC'), 1.3, 1.1)
    fuel_share = np.select(
        [result['dp'].isin(['PHEVb', 'PHEVd']), result['dp'].eq('EV')],
        [0.65, 0.00],
        default = 1.00
    )
    elec_share = 1 - fuel_share
    result['ConsF'] = (result['ConsF'] * fuel_share * fuel_factor / 100).fillna(0.0)
    result['ConsE'] = (result['ConsE'] * elec_share * 1.2 / 1000).fillna(0.0)
    result.rename(columns={
        'ConsE': 'elec_consumption_per_km',
        'ConsF': 'fuel_consumption_per_km',
    }, inplace=True)

    ### Correct GAS-errors before they are corrected in source
    gas_locator = (result['dp'].eq('Gas')) & (result['fuel_consumption_per_km'] >= 1.0)
    result.loc[gas_locator, 'fuel_consumption_per_km'] = result.loc[gas_locator, 'fuel_consumption_per_km'] / 100 

    result['exit'] = result['exit'].fillna(9999).astype(int)
    result['entry'] = result['entry'].astype(int)
    result['kovuosi'] = result['kovuosi'].astype(int)

    motive_power_mileage_lookup = create_config_lookup(
        source_config=motive_power_config,
        property_name='mileage_lookup',
        config_name='MOTIVE_POWER_CONFIG'
    )
    result['mileage_lookup'] = result['dp'].map(motive_power_mileage_lookup)
    missing_lookup = result['mileage_lookup'].isna()
    if missing_lookup.any():
        missing_motive_powers = sorted(
            result.loc[missing_lookup, 'dp'].dropna().astype(str).unique()
        )
        raise ValueError(
            f'{data_name}: MOTIVE_POWER_CONFIG mileage lookup is missing for motive powers: {missing_motive_powers}'
        )

    result['luokitus'] = 'passenger_vehicle'
    if 'euro_class' not in result.columns:
        result['euro_class'] = 'Not defined'

    result['euro_class'] = result['euro_class'].fillna('Not defined')
    result['sizeClass'] = result['sizeClass'].fillna('Not Defined')
    result = add_variant(result)

    return result

def prepare_other_source(data):
    result = data.copy()

    result['exit'] = result['exit'].fillna(9999).astype(int)
    result['entry'] = result['entry'].fillna(result['kayttoonottovuosi']).astype(int)
    result['kayttoonottovuosi'] = result['kayttoonottovuosi'].astype(int)
    if 'euro_class' not in result.columns:
        result['euro_class'] = 'Not defined'

    result['euro_class'] = result['euro_class'].fillna('Not Defined')

    return result
    

def prepare_truck_source(data):
    result = data.copy()
    column_aliases = {}

    if 'entry' in result.columns:
        column_aliases['entry'] = 'first_registration'
    elif 'ensirekisterointivuosi' in result.columns:
        column_aliases['ensirekisterointivuosi'] = 'first_registration'
    else:
        raise ValueError('Truck fleet missing entry or ensirekisterointivuosi')

    if 'dp' in result.columns:
        column_aliases['dp'] = 'motive_power'
    elif 'kayttovoima_tiivis' in result.columns:
        column_aliases['kayttovoima_tiivis'] = 'motive_power'
    else:
        raise ValueError('Truck fleet missing dp or kayttovoima_tiivis')

    if 'kayttoonottovuosi' in result.columns:
        column_aliases['kayttoonottovuosi'] = 'year_of_manufacture'
    elif 'kovuosi' in result.columns:
        column_aliases['kovuosi'] = 'year_of_manufacture'
    else:
        raise ValueError('Truck fleet missing kayttoonottovuosi or kovuosi')

    if 'luokitus' in result.columns:
        column_aliases['luokitus'] = 'vehicle_type'
    else:
        raise ValueError('Truck fleet is missing luokitus')

    result.rename(columns=column_aliases, inplace=True)

    require_columns(
        result,
        ['first_registration', 'exit', 'year_of_manufacture', 'motive_power', 'vehicle_type'],
        'Truck fleet')

    result['exit'] = result['exit'].fillna(9999).astype(int)
    result['first_registration'] = pd.to_numeric(result['first_registration'], errors='coerce')
    result['first_registration'] = result['first_registration'].fillna(result['year_of_manufacture']).astype(int)
    result['year_of_manufacture'] = result['year_of_manufacture'].astype(int)
    
    if 'euro_class' in result.columns:
        result['euro_standard'] = result['euro_class'].fillna('Not Defined')
    else:
        result['euro_standard'] = 'Not Defined'

    return result

def get_unscaled_ha_year(df, mileage_data, year, maximum_mileage_age):
    ha_mask = (
        (df['entry'] <= year) &
        (df['exit'] > year)
    )

    sub = df.loc[ha_mask].copy()
    sub['inventory_year'] = year
    sub['age'] = (year - sub['kovuosi']).clip(
        upper=maximum_mileage_age, lower=0).astype('int16')

    cohort_cols = [
        'inventory_year', 'variant', 'dp', 'kovuosi', 'entry',
        'sizeClass', 'euro_class', 'age', 'mileage_lookup',
        'elec_consumption_per_km', 'fuel_consumption_per_km'
    ]

    sub = sub.groupby(cohort_cols, observed=True, as_index=False, dropna=False).size().rename(columns={'size': 'count'})
    sub = sub.merge(mileage_data, on=['mileage_lookup', 'age'], how='left', validate='many_to_one')

    if sub['mileage_unscaled'].isna().any():
        raise ValueError('Missing mileage values for calculation')

    sub.rename(columns={'mileage': 'mileage_unscaled'}, inplace=True)

    return sub

def get_unscaled_truck_fleet_year(truck_fleet,
                                  mileage_data,
                                  vehicle_class_config,
                                  year,
                                  maximum_mileage_age):
    active_mask = (
        (truck_fleet['first_registration'] <= year) &
        (truck_fleet['exit'] > year)
    )

    sub = truck_fleet.loc[active_mask].copy()
    sub['inventory_year'] = year
    sub['age'] = (year - sub['year_of_manufacture']).clip(
        upper=maximum_mileage_age, lower=0).astype('int16')

    vehicle_mileage_lookup = create_config_lookup(source_config=vehicle_class_config,
                                                  property_name='mileage_lookup',
                                                  config_name='VEHICLE_CLASS_CONFIG')

    sub['mileage_lookup'] = sub['vehicle_type'].map(vehicle_mileage_lookup)
    if sub['mileage_lookup'].isna().any():
        raise ValueError(
            'Truck mileage lookup missing for vehicle types'
        )


    cohort_columns = [
        'inventory_year', 'vehicle_type', 'motive_power', 'year_of_manufacture',
        'first_registration', 'euro_standard', 'age', 'mileage_lookup'
    ]

    sub = sub.groupby(cohort_columns, observed=True, dropna=False, as_index=False).size().rename(columns={'size': 'count'})
    sub = sub.merge(mileage_data, on=['mileage_lookup', 'age'], how='left', validate='many_to_one')

    if sub['mileage_unscaled'].isna().any():
        raise ValueError('Missing truck mileage values for calculation')

    return sub

def get_unscaled_other_fleet_year(
        fleet, mileage_data, vehicle_class_config, 
        year, maximum_mileage_age):
    active_mask = (
        (fleet['entry'] <= year) &
        (fleet['exit'] > year)
    )

    sub = fleet.loc[active_mask].copy()
    sub['inventory_year'] = year
    sub['vehicle_type'] = sub['luokitus']
    sub['age'] = (year - sub['kayttoonottovuosi']).clip(
        upper=maximum_mileage_age, lower=0).astype('int16')

    vehicle_mileage_lookup = create_config_lookup(
        source_config=vehicle_class_config,
        property_name='mileage_lookup',
        config_name='VEHICLE_CLASS_CONFIG'
    )

    sub['mileage_lookup'] = sub['vehicle_type'].map(vehicle_mileage_lookup)

    if sub['mileage_lookup'].isna().any():
        raise ValueError(
            'Additional vehicle mileage lookup is missing for some vehicle types'
        )

    cohort_columns = [
        'inventory_year', 'vehicle_type', 'dp', 'kayttoonottovuosi',
        'entry', 'euro_class', 'age', 'mileage_lookup'
    ]

    sub = sub.groupby(cohort_columns, observed=True, dropna=False, as_index=False).size().rename(columns={'size': 'count'})
    sub = sub.merge(mileage_data, on=['mileage_lookup', 'age'], how='left', validate='many_to_one')

    if sub['mileage_unscaled'].isna().any():
        raise ValueError('Missing truck mileage values for calculation')

    return sub

def get_surrounding_anchors(year, anchor_years):
    anchor_years = sorted(anchor_years)

    if len(anchor_years) < 2:
        raise ValueError('At least 2 anchor years required!')

    if year < anchor_years[0] or year > anchor_years[-1]:
        raise ValueError(f'Year {year} is outside supported range')

    end_position = np.searchsorted(anchor_years, year, side='left')
    if end_position == 0:
        return anchor_years[0], anchor_years[1]

    return anchor_years[end_position - 1], anchor_years[end_position]

def create_mileage_scaler(df, mileage_data, mileage_changes, cost_df, maximum_mileage_age):
    anchor_years = sorted(mileage_changes)

    missing_cost_years = [year for year in range(anchor_years[0], anchor_years[-1] + 1) if year not in cost_df.index]
    if missing_cost_years:
        raise ValueError(f'Annual cost data missing for years: {missing_cost_years}')

    missing_cost_columns = [variant for variant in VARIANTS if variant not in cost_df.columns]
    if missing_cost_columns:
        raise ValueError(f'Cost variant data missing for: {missing_cost_columns}')

    relevant_costs = cost_df.loc[anchor_years[0]:anchor_years[-1], list(VARIANTS)].copy()
    if (relevant_costs.isna().any().any()) | ((relevant_costs <= 0).any().any()):
        raise ValueError('Missing or invalid cost values')

    anchor_calibrations = {}
    for year in anchor_years:
        annual_fleet = get_unscaled_ha_year(
            df=df, mileage_data=mileage_data,
            year=year, maximum_mileage_age=maximum_mileage_age
        )

        anchor_calibrations[year] = {}

        for variant in VARIANTS:
            if variant not in mileage_changes[year]:
                raise ValueError(f'Demand anchor for {variant} in {year} missing')

            target_daily_km = float(mileage_changes[year][variant])
            validate_positive_finite(target_daily_km, f'{variant}, demand anchor in {year}')

            unscaled_annual_km = calculate_variant_km(annual_fleet, variant, 'mileage_unscaled')
            target_annual_km = target_daily_km * 365
            calibration_factor = target_annual_km / unscaled_annual_km

            anchor_calibrations[year][variant] = calibration_factor
            logger.info(f'%s %s anchor: target=%.0f, unscaled=%.0f, calibration=%.6f',
                        year, variant, target_annual_km, unscaled_annual_km, calibration_factor)

    return {
        'demand_anchors': mileage_changes,
        'anchor_calibrations': anchor_calibrations,
        'costs': relevant_costs,
        'anchor_years': anchor_years,
        'variants': VARIANTS
    }

def get_annual_target(scaler, variant, year, unscaled_annual_km, elasticity):
    anchor_years = scaler['anchor_years']
    anchor_calibrations = scaler['anchor_calibrations']
    costs = scaler['costs']

    if variant not in scaler['variants']:
        raise ValueError(f'Unknown dp variant: {variant}')

    if year < anchor_years[0] or year > anchor_years[-1]:
        raise ValueError(f'Year {year} is outside supported range')
    validate_positive_finite(unscaled_annual_km, f'unscaled {variant} mileage in {year}')

    start_year, end_year = get_surrounding_anchors(year=year, anchor_years=anchor_years)
    weight = (year - start_year) / (end_year - start_year)

    calibration_start = float(anchor_calibrations[start_year][variant])
    calibration_end = float(anchor_calibrations[end_year][variant])
    calibration_factor = np.exp((1.0 - weight) * np.log(calibration_start) + weight * np.log(calibration_end))

    cost_start = float(costs.loc[start_year, variant])
    cost_end = float(costs.loc[end_year, variant])
    actual_cost = float(costs.loc[year, variant])

    baseline_cost = np.exp((1.0 - weight) * np.log(cost_start) + weight * np.log(cost_end))
    price_adjustment = (actual_cost / baseline_cost) ** elasticity
    effective_ratio = calibration_factor * price_adjustment
    target_annual_km = unscaled_annual_km * effective_ratio
    return {
        'target_annual_km': target_annual_km,
        'calibration_factor': calibration_factor,
        'price_adjustment': price_adjustment,
        'effective_ratio': effective_ratio,
        'reference_cost': baseline_cost,
        'actual_cost': actual_cost
    }

def build_base_reference(base_fleet, mileage_data, scaler, years, elasticity, maximum_mileage_age):
    rows = []

    for year in years:
        logger.info('Calculating base reference for %s', year)

        annual_fleet = get_unscaled_ha_year(
            df=base_fleet,
            mileage_data=mileage_data,
            year=year,
            maximum_mileage_age=maximum_mileage_age
        )

        for variant in VARIANTS:
            unscaled_km = calculate_variant_km(annual_fleet, variant, 'mileage_unscaled')
            target = get_annual_target(scaler=scaler, variant=variant, year=year, unscaled_annual_km=unscaled_km, elasticity=elasticity)

            rows.append({
                'year': year,
                'variant': variant,
                'base_unscaled_annual_km': unscaled_km,
                'base_annual_km': target['target_annual_km'],
                'calibration_factor': target['calibration_factor'],
                'base_price_adjustment': target['price_adjustment'],
                'base_effective_ratio': target['effective_ratio'],
                'base_reference_cost': target['reference_cost'],
                'base_actual_cost': target['actual_cost'],
            })

    base_reference = pd.DataFrame(rows)
    if base_reference.duplicated(['year', 'variant']).any():
        raise ValueError('Duplicate base-reference rows detenced')

    base_reference.sort_values(['year', 'variant'], inplace=True)
    base_reference.reset_index(drop=True, inplace=True)

    return base_reference

def build_scenario_fleet(
        scenario_fleet,
        mileage_data,
        scenario_costs,
        base_reference,
        years,
        elasticity,
        maximum_mileage_age
) -> tuple:

    rq_base_cols = {
        'year', 'variant',
        'base_unscaled_annual_km',
        'base_annual_km',
        'calibration_factor',
        'base_effective_ratio',
        'base_reference_cost',
        'base_actual_cost'
    }
    missing_rq_cols = rq_base_cols - set(base_reference.columns)
    if missing_rq_cols:
        raise ValueError('Some required base reference columns missing')
    if base_reference.duplicated(['year', 'variant']).any():
        raise ValueError('Duplicates in base reference')

    annual_fleets = []
    decomposition_rows = []

    for y in years:
        logger.info(f'Working on scenario year {y}')
        if y not in scenario_costs.index:
            raise ValueError(f'Scenario cost missing for {y}')

        annual_fleet = get_unscaled_ha_year(scenario_fleet, mileage_data, y, maximum_mileage_age)
        
        output_cols = [
            'calibration_factor', 'base_effective_ratio', 'cost_multiplier', 'scenario_scaling_ratio',
            'mileage_base_conditions', 'mileage_scenario', 'cost_effect_mileage_per_vehicle', 'allocated_fleet_effect_km',
            'allocated_total_effect_km', 'base_annual_km', 'fleet_adjusted_annual_km', 'scenario_annual_km', 'fleet_effect_km',
            'cost_effect_km', 'total_effect_km', 'base_reference_cost', 'base_actual_cost', 'scenario_cost'
        ]

        for col in output_cols:
            annual_fleet[col] = np.nan

        for v in VARIANTS:
            variant_mask = annual_fleet['variant'].eq(v)
            if not variant_mask.any():
                raise ValueError(f'No scenario vehicles found for {v} in {y}')
            scenario_unscaled_km = calculate_variant_km(annual_fleet, v, 'mileage_unscaled')

            base_match = base_reference.loc[base_reference['year'].eq(y) & base_reference['variant'].eq(v)]
            if len(base_match) != 1:
                raise ValueError(f'Expected 1 base-ref row for {v} at {y}')
            base_row = base_match.iloc[0]
            base_unscaled_km = float(base_row['base_unscaled_annual_km'])
            base_annual_km = float(base_row['base_annual_km'])
            calibration_factor = float(base_row['calibration_factor'])
            base_effective_ratio = float(base_row['base_effective_ratio'])
            base_reference_cost = float(base_row['base_reference_cost'])
            base_actual_cost = float(base_row['base_actual_cost'])
            scenario_cost = float(scenario_costs.loc[y, v])

            values_to_validate = {
                'base_unscaled_km': base_unscaled_km,
                'base_annual_km': base_annual_km,
                'calibration_factor': calibration_factor,
                'base_effective_ratio': base_effective_ratio,
                'base_reference_cost': base_reference_cost,
                'base_actual_cost': base_actual_cost,
                'scenario_cost': scenario_cost
            }

            for value_name, value in values_to_validate.items():
                validate_positive_finite(value, f'{value_name}. {v}, {y}')
  
            fleet_multiplier = scenario_unscaled_km / base_unscaled_km

            cost_multiplier = (scenario_cost / base_actual_cost) ** elasticity
            scenario_scaling_ratio = base_effective_ratio * cost_multiplier
            annual_fleet.loc[variant_mask, 'calibration_factor'] = calibration_factor
            annual_fleet.loc[variant_mask, 'base_effective_ratio'] = base_effective_ratio
            annual_fleet.loc[variant_mask, 'cost_multiplier'] = cost_multiplier
            annual_fleet.loc[variant_mask, 'scenario_scaling_ratio'] = scenario_scaling_ratio
            annual_fleet.loc[variant_mask, 'mileage_base_conditions'] = annual_fleet.loc[variant_mask, 'mileage_unscaled'] * base_effective_ratio
            annual_fleet.loc[variant_mask, 'mileage_scenario'] = annual_fleet.loc[variant_mask, 'mileage_unscaled'] * scenario_scaling_ratio
            annual_fleet.loc[variant_mask, 'cost_effect_mileage_per_vehicle'] = annual_fleet.loc[variant_mask, 'mileage_scenario'] - annual_fleet.loc[variant_mask, 'mileage_base_conditions']
            annual_fleet.loc[variant_mask, 'allocated_cost_effect_km'] = annual_fleet.loc[variant_mask, 'count'] * annual_fleet.loc[variant_mask, 'cost_effect_mileage_per_vehicle']
            
            fleet_adjusted_km = calculate_variant_km(annual_fleet, v, 'mileage_base_conditions')
            scenario_annual_km = calculate_variant_km(annual_fleet, v, 'mileage_scenario')
            fleet_effect_km = fleet_adjusted_km - base_annual_km
            cost_effect_km = scenario_annual_km - fleet_adjusted_km
            total_effect_km = scenario_annual_km - base_annual_km
            cohort_unscaled_km = annual_fleet.loc[variant_mask, 'count'] * annual_fleet.loc[variant_mask, 'mileage_unscaled']
            scaling_weights = cohort_unscaled_km / scenario_unscaled_km
            weight_check = float(scaling_weights.sum())
            if not np.isclose(weight_check, 1.0, rtol=1e-12, atol=1e-12):
                raise ValueError(f'Fleet allocation weights do not sum to 1 for {v} in {y}: {weight_check}')

            annual_fleet.loc[variant_mask, 'allocated_fleet_effect_km'] = scaling_weights * fleet_effect_km
            annual_fleet.loc[variant_mask, 'allocated_total_effect_km'] = annual_fleet.loc[variant_mask, 'allocated_fleet_effect_km'] + annual_fleet.loc[variant_mask, 'allocated_cost_effect_km']

            repeated_values = {
                'base_annual_km': base_annual_km,
                'fleet_adjusted_annual_km': fleet_adjusted_km,
                'scenario_annual_km': scenario_annual_km,
                'fleet_effect_km': fleet_effect_km,
                'cost_effect_km': cost_effect_km,
                'total_effect_km': total_effect_km,
                'base_reference_cost': base_reference_cost,
                'base_actual_cost': base_actual_cost,
                'scenario_cost': scenario_cost
            }

            for column, value in repeated_values.items():
                annual_fleet.loc[variant_mask, column] = value
            
            scaled_check = calculate_variant_km(annual_fleet, v, 'mileage_scenario')
            if not np.isclose(scaled_check, scenario_annual_km, rtol=1e-10, atol=1.0):
                raise ValueError(f'Scenario scaling failed for {v} in {y}: target={scenario_annual_km}, result={scaled_check}')

            decomposition_check = base_annual_km + fleet_effect_km + cost_effect_km
            if not np.isclose(decomposition_check, scenario_annual_km, rtol=1e-10, atol=1.0):
                raise ValueError(f'Decomposition failed for {v} in {y}')

            allocated_fleet_check = float(annual_fleet.loc[variant_mask, 'allocated_fleet_effect_km'].sum())
            if not np.isclose(allocated_fleet_check, fleet_effect_km, rtol=1e-10, atol=1.0):
                raise ValueError(f'fleet-effect allocation failed for {v} in {y}')

            allocated_cost_check = float(annual_fleet.loc[variant_mask, 'allocated_cost_effect_km'].sum())
            if not np.isclose(allocated_cost_check, cost_effect_km, rtol=1e-10, atol=1.0):
                raise ValueError(f'cost-effect allocation failed for {v} in {y}')

            allocated_total_check = float(annual_fleet.loc[variant_mask, 'allocated_total_effect_km'].sum())
            if not np.isclose(allocated_total_check, total_effect_km, rtol=1e-10, atol=1.0):
                raise ValueError(f'total-effect allocation failed for {v} in {y}')
            
            decomposition_rows.append({
                'year': y,
                'variant': v,
                'base_unscaled_annual_km': base_unscaled_km,
                'scenario_unscaled_annual_km': scenario_unscaled_km,
                'base_annual_km': base_annual_km,
                'fleet_adjusted_annual_km': fleet_adjusted_km,
                'scenario_annual_km': scenario_annual_km,
                'fleet_effect_km': fleet_effect_km,
                'cost_effect_km': cost_effect_km,
                'total_effect_km': total_effect_km,
                'fleet_multiplier': fleet_multiplier,
                'base_reference_cost': base_reference_cost,
                'base_actual_cost': base_actual_cost,
                'scenario_cost': scenario_cost,
                'cost_multiplier': cost_multiplier,
                'base_effective_ratio': base_effective_ratio,
                'scenario_scaling_ratio': scenario_scaling_ratio
            })

        if annual_fleet['mileage_scenario'].isna().any():
            raise ValueError(f'Some scenario fleet rows were not scaled in {y}')
        annual_fleets.append(annual_fleet)

    enriched_fleet = pd.concat(annual_fleets, ignore_index=True)
    decomposition = pd.DataFrame(decomposition_rows)
    decomposition.sort_values(['year', 'variant'], inplace=True)
    decomposition.reset_index(drop=True, inplace=True)
    
    return enriched_fleet, decomposition

def build_annual_truck_fleet(
        truck_fleet,
        mileage_data,
        vehicle_class_config,
        years,
        maximum_mileage_age
) -> pd.DataFrame:
    annual_fleets = []

    for year in years:
        logger.info('Preparing truck fleet for %s', year)

        annual_fleet = get_unscaled_truck_fleet_year(
            truck_fleet=truck_fleet,
            mileage_data=mileage_data,
            vehicle_class_config=vehicle_class_config,
            year=year,
            maximum_mileage_age=maximum_mileage_age
        )

        annual_fleets.append(annual_fleet)

    if not annual_fleets:
        return pd.DataFrame()

    return pd.concat(annual_fleets, ignore_index=True)

def build_annual_other_fleet(
        other_fleet,
        mileage_data,
        vehicle_class_config,
        years,
        van_scaler,
        maximum_mileage_age
) -> tuple:
    annual_fleets = []
    diagnostic_rows = []

    base_year = int(van_scaler['base_year'])
    base_van_count = float(van_scaler['base_van_count'])
    base_van_annual_km = float(van_scaler['base_van_annual_km'])

    for year in years:
        logger.info('Preparing additional vehicle fleet for %s', year)

        annual_fleet = get_unscaled_other_fleet_year(
            fleet=other_fleet,
            mileage_data=mileage_data,
            vehicle_class_config=vehicle_class_config,
            year=year,
            maximum_mileage_age=maximum_mileage_age
        )

        # By default, all other vehicle groups remain unscaled.
        annual_fleet['mileage_scenario'] = annual_fleet['mileage_unscaled'].astype(float)
        annual_fleet['mileage_calibration_factor'] = 1.0

        van_mask = annual_fleet['vehicle_type'].eq('N1')

        if not van_mask.any():
            raise ValueError(f'No N1 vans found in {year}')

        current_van_count = calculate_fleet_count(
            annual_fleet,
            mask=van_mask
        )

        current_unscaled_van_km = calculate_fleet_km(
            annual_fleet,
            mileage_column='mileage_unscaled',
            mask=van_mask
        )

        fleet_count_ratio = current_van_count / base_van_count
        target_van_annual_km = base_van_annual_km * fleet_count_ratio
        van_calibration_factor = target_van_annual_km / current_unscaled_van_km

        annual_fleet.loc[van_mask,'mileage_calibration_factor'] = van_calibration_factor

        annual_fleet.loc[van_mask,'mileage_scenario'] = (
            annual_fleet.loc[van_mask, 'mileage_unscaled']
            * van_calibration_factor
        )

        calculated_van_annual_km = calculate_fleet_km(
            annual_fleet,
            mileage_column='mileage_scenario',
            mask=van_mask
        )

        if year == base_year:
            if not np.isclose(
                van_calibration_factor,
                1.0, rtol=1e-10, atol=1e-10):
                raise ValueError(
                    f'N1 calibration factor in base year {base_year} '
                    f'must be 1.0, calculated={van_calibration_factor}'
                )

        if not np.isclose(
            calculated_van_annual_km,
            target_van_annual_km,
            rtol=1e-10,
            atol=1.0
        ):
            raise ValueError(
                f'N1 mileage scaling failed in {year}: '
                f'target={target_van_annual_km}, '
                f'calculated={calculated_van_annual_km}'
            )

        diagnostic_rows.append({
            'year': year,
            'base_year': base_year,
            'base_van_count': base_van_count,
            'current_van_count': current_van_count,
            'van_count_ratio': fleet_count_ratio,
            'base_van_annual_km': base_van_annual_km,
            'van_unscaled_annual_km':
                current_unscaled_van_km,
            'van_target_annual_km':
                target_van_annual_km,
            'van_calibration_factor':
                van_calibration_factor,
            'van_scaled_annual_km':
                calculated_van_annual_km
        })

        logger.debug(
            '%s N1 vans: count=%.0f, count ratio=%.6f, '
            'target=%.0f, calibration=%.6f',
            year, current_van_count, fleet_count_ratio,
            target_van_annual_km, van_calibration_factor
        )

        annual_fleets.append(annual_fleet)

    enriched_other_fleet = pd.concat(
        annual_fleets,
        ignore_index=True
    )

    van_diagnostics = pd.DataFrame(diagnostic_rows)
    van_diagnostics.sort_values('year', inplace=True)
    van_diagnostics.reset_index(drop=True, inplace=True)

    return enriched_other_fleet, van_diagnostics

def create_van_mileage_scaler(
        other_fleet,
        mileage_data,
        vehicle_class_config,
        years,
        base_year,
        maximum_mileage_age):
    if base_year not in years:
        raise ValueError(f'Van base year {base_year} is not included in calculation years')

    base_fleet = get_unscaled_other_fleet_year(
        fleet=other_fleet,
        mileage_data=mileage_data,
        vehicle_class_config=vehicle_class_config,
        year=base_year,
        maximum_mileage_age=maximum_mileage_age
    )

    base_van_mask = base_fleet['vehicle_type'].eq('N1')

    if not base_van_mask.any():
        raise ValueError(f'No N1 vans for base year {base_year} found')

    base_van_count = calculate_fleet_count(base_fleet, mask=base_van_mask)
    base_van_annual_km = calculate_fleet_km(base_fleet, mileage_column='mileage_unscaled', mask=base_van_mask)
    logger.info('%s N1 base: count= %.0f, total mileage=%.0f',
                base_year, base_van_count, base_van_annual_km)

    return {
        'base_year': base_year,
        'base_van_count': base_van_count,
        'base_van_annual_km': base_van_annual_km
    }



def validate_scenario_totals(enriched_ha, decomposition):
    data = enriched_ha.copy()
    data['calculated_scenario_activity'] = data['count'] * data['mileage_scenario']
    data['calculated_base_condition_activity'] = data['count'] * data['mileage_base_conditions']

    calculated = data.groupby(['inventory_year', 'variant'], as_index=False).agg(
        calculated_scenario_km=('calculated_scenario_activity', 'sum'),
        calculated_base_condition_km=('calculated_base_condition_activity', 'sum'),
        calculated_cost_effect_km=('allocated_cost_effect_km', 'sum'),
        calculated_allocated_fleet_effect_km=('allocated_fleet_effect_km', 'sum'),
        calculated_total_effect_km=('allocated_total_effect_km', 'sum'),
    )

    expected = decomposition[[
        'year', 'variant', 'fleet_adjusted_annual_km',
        'scenario_annual_km', 'fleet_effect_km', 'cost_effect_km',
        'total_effect_km'
    ]].copy()

    check = calculated.merge(
        expected,
        left_on=['inventory_year', 'variant'],
        right_on=['year', 'variant'],
        how='outer',
        validate='one_to_one'
    )

    validations = {
        'scenario mileage': ('calculated_scenario_km', 'scenario_annual_km'),
        'base-condition mileage': ('calculated_base_condition_km', 'fleet_adjusted_annual_km'),
        'fleet-effect allocation': ('calculated_allocated_fleet_effect_km', 'fleet_effect_km'),
        'cost-effect allocation': ('calculated_cost_effect_km', 'cost_effect_km'),
        'total_effect allocation': ('calculated_total_effect_km', 'total_effect_km')
    }

    for validation_name, (calculated_column, expected_column) in validations.items():
        failed = ~np.isclose(check[calculated_column], check[expected_column], rtol=1e-10, atol=1.0)
        if failed.any():
            failed_rows = check.loc[failed, ['inventory_year', 'variant', calculated_column, expected_column]]
            raise ValueError(f'{validation_name} check failed: {failed_rows.to_string(index=False)}')

    logger.info('Scenario fleet passed all mileage checks')

def get_fuel_consumption_base(vehicle_type, consumption_group, consumption_base):
    vehicle_config = consumption_base.get(vehicle_type)
    if vehicle_config is None:
        return np.nan

    fuel_config = vehicle_config.get('fuel', {})
    
    if consumption_group in fuel_config:
        return float(fuel_config[consumption_group])

    if 'Other' in fuel_config:
        return float(fuel_config['Other'])

    return np.nan

def add_estimated_consumption(
        data,
        vehicle_type_column,
        fuel_column,
        euro_column,
        consumption_base,
        motive_power_config,
        euro_class_aliases,
        euro_class_config,
        data_name
):
    result = data.copy()

    require_columns(
        result,
        [vehicle_type_column, fuel_column, euro_column],
        data_name
    )

    result[vehicle_type_column] = result[vehicle_type_column].astype('string').str.strip()
    result[fuel_column] = result[fuel_column].astype('string').str.strip()
    result[euro_column] = result[euro_column].astype('string').str.strip().fillna('Not defined')

    motive_power_consumption_lookup = create_config_lookup(
        source_config=motive_power_config,
        property_name='consumption_group',
        config_name='MOTIVE_POWER_CONFIG'
    )
    motive_power_electric_lookup = create_config_lookup(
        source_config=motive_power_config,
        property_name='is_electric',
        config_name='MOTIVE_POWER_CONFIG'
    )

    result['consumption_group'] = result[fuel_column].map(motive_power_consumption_lookup)
    result['is_electric'] = result[fuel_column].map(motive_power_electric_lookup)
    missing_motive_power = result['consumption_group'].isna() | result['is_electric'].isna()

    if missing_motive_power.any():
        missing_values = sorted(
            result.loc[missing_motive_power, fuel_column].dropna().astype(str).unique()
        )

        raise ValueError(
            f'{data_name}: MOTIVE_POWER_CONFIG is missing consumption settings for motive powers: {missing_values}'
        )

    result['is_electric'] = result['is_electric'].astype(bool)
    result['canonical_euro_class'] = normalize_euro_class(
        data=result,
        euro_column=euro_column,
        euro_class_aliases=euro_class_aliases,
        euro_class_config=euro_class_config,
        data_name=data_name
    )

    euro_factor_lookup = create_euro_consumption_factor_lookup(euro_class_config)
    result['euro_consumption_factor'] = result['canonical_euro_class'].map(euro_factor_lookup)
    result['fuel_consumption_per_km'] = 0.0
    result['elec_consumption_per_km'] = 0.0

    electric_mask = result['is_electric']
    fuel_mask = ~electric_mask

    if fuel_mask.any():
        result.loc[
            fuel_mask,
            'base_fuel_consumption_per_km'
        ] = result.loc[fuel_mask].apply(
            lambda row: get_fuel_consumption_base(
                vehicle_type=row[vehicle_type_column],
                consumption_group=row['consumption_group'],
                consumption_base=consumption_base
            ), axis=1
        )

        missing_base = result.loc[fuel_mask, 'base_fuel_consumption_per_km'].isna()
        if missing_base.any():
            missing_index = result.loc[fuel_mask].index[missing_base]

            missing_combinations = result.loc[
                missing_index,
                [
                    vehicle_type_column, fuel_column, 'consumption_group'
                ]].drop_duplicates().sort_values([vehicle_type_column, fuel_column])

            raise ValueError(
                f'{data_name}: fuel consumption base is missing and no fallback (Other) exists:\n'
                f'{missing_combinations.to_string(index=False)}'
            )

        result.loc[fuel_mask, 'fuel_consumption_per_km'] = result.loc[fuel_mask, 'base_fuel_consumption_per_km'] * result.loc[fuel_mask, 'euro_consumption_factor']


    if electric_mask.any():
        result.loc[electric_mask, 'elec_consumption_per_km'] = result.loc[electric_mask, vehicle_type_column].map(
            lambda vehicle_type: consumption_base.get(vehicle_type, {}).get('electricity', np.nan)
        )    

        missing_electricity = result.loc[electric_mask, 'elec_consumption_per_km'].isna()
        if missing_electricity.any():
            missing_index = result.loc[electric_mask].index(missing_electricity)
            missing_vehicle_types = sorted(result.loc[missing_index, vehicle_type_column].dropna().astype(str).unique())

            raise ValueError(
                f'{data_name}: electricity consumption is missing for vehicle types: {missing_vehicle_types}'
            )

    consumption_columns = [
        'fuel_consumption_per_km',
        'elec_consumption_per_km'
    ]

    invalid_consumption = (
        result[consumption_columns].isna().any(axis=1) |
        ~np.isfinite(result[consumption_columns]).all(axis=1) |
        result[consumption_columns].lt(0).any(axis=1)
    )

    if invalid_consumption.any():
        invalid_rows = result.loc[
            invalid_consumption,
            [
                vehicle_type_column,
                fuel_column,
                euro_column,
                'canonical_euro_class',
                'consumption_group',
                *consumption_columns
                ]
            ]

        raise ValueError(f'{data_name}: invalid consumption values:\n {invalid_rows.to_string(index=False)}')

    result.drop(
        columns=[
            'base_fuel_consumtion_per_km',
            'euro_consumption_factor',
            'canonical_euro_class',
            'consumption_group',
            'is_electric'
        ],
        errors='ignore', inplace=True
    )

    return result

def create_standard_ha_export(enriched_ha):
    data = enriched_ha.copy()
    data['total_activity'] = data['count'] * data['mileage_scenario']

    result = data.groupby(['inventory_year', 'dp', 'kovuosi', 'entry'], observed=True, as_index=False).agg(
        count=('count', 'sum'),
        total_activity=('total_activity', 'sum')
    )

    result['avg_mileage_per_vehicle'] = np.divide(
        result['total_activity'],
        result['count'],
        out=np.zeros(len(result), dtype=float),
        where=result['count'].gt(0)
    )
    result['vehicle_type'] = 'passenger_vehicle'
    result.rename(columns={
        'dp': 'motive_power',
        'kovuosi': 'year_of_manufacture',
        'entry': 'first_registration'
    }, inplace=True)

    result.drop(columns='total_activity', inplace=True)

    return result

def create_standard_truck_export(enriched_trucks, vehicle_class_config):
    data = enriched_trucks.copy()
    require_columns(data, [
        'inventory_year',
        'vehicle_type',
        'motive_power',
        'year_of_manufacture',
        'first_registration',
        'count',
        'mileage_unscaled'
    ], 'Truck standard export')    
    data['total_activity'] = data['count'] * data['mileage_unscaled']

    data['vehicle_type'] = map_config_property(
        data=data,
        source_column='vehicle_type',
        source_config=vehicle_class_config,
        property_name='standard_vehicle_type',
        config_name='VEHICLE_CLASS_CONFIG',
        mapping_name='Truck standard export'
    )

    result = data.groupby(['inventory_year', 'vehicle_type', 'motive_power', 'year_of_manufacture', 'first_registration'],
                          observed=True, as_index=False, dropna=False).agg(
        count=('count', 'sum'),
        total_activity=('total_activity', 'sum')
    )

    result['avg_mileage_per_vehicle'] = np.divide(
        result['total_activity'],
        result['count'],
        out=np.zeros(len(result), dtype=float),
        where=result['count'].gt(0)
    )

    result.drop(columns='total_activity', inplace=True)

    return result

def create_standard_other_export(other_fleet, vehicle_class_config):
    data = other_fleet.copy()

    require_columns(data, [
        'inventory_year',
        'vehicle_type',
        'dp',
        'kayttoonottovuosi',
        'entry',
        'count',
        'mileage_scenario'
    ], 'Additional vehicle standard export')

    data['total_activity'] = data['count'] * data['mileage_scenario']
    data['vehicle_type'] = map_config_property(
        data=data,
        source_column='vehicle_type',
        source_config=vehicle_class_config,
        property_name='standard_vehicle_type',
        config_name='VEHICLE_CLASS_CONFIG',
        mapping_name='Additional_vehicle_standard_export'
    )
    data.rename(columns={
        'dp': 'motive_power',
        'kayttoonottovuosi': 'year_of_manufacture',
        'entry': 'first_registration'
    }, inplace=True)
    
    result = data.groupby(['inventory_year', 'vehicle_type', 'motive_power', 'year_of_manufacture', 'first_registration'],
                          observed=True, as_index=False, dropna=False).agg(
        count=('count', 'sum'),
        total_activity=('total_activity', 'sum')
    )

    result['avg_mileage_per_vehicle'] = np.divide(
        result['total_activity'],
        result['count'],
        out=np.zeros(len(result), dtype=float),
        where=result['count'].gt(0)
    )

    result.drop(columns='total_activity', inplace=True)

    return result 

def create_standard_export(enriched_ha, enriched_trucks, other_fleet, vehicle_class_config):
    ha_export = create_standard_ha_export(enriched_ha)
    truck_export = create_standard_truck_export(enriched_trucks, vehicle_class_config)
    other_export = create_standard_other_export(other_fleet, vehicle_class_config)

    export_data = pd.concat([truck_export, ha_export, other_export], ignore_index=True)
    output_columns = [
        'inventory_year', 'vehicle_type', 'motive_power', 'year_of_manufacture',
        'first_registration', 'count', 'avg_mileage_per_vehicle'
    ]

    export_data = export_data[output_columns].copy()
    export_data.sort_values([
        'inventory_year', 'vehicle_type', 'motive_power',
        'year_of_manufacture', 'first_registration'
    ], inplace=True)
    export_data.reset_index(drop=True, inplace=True)

    return export_data

def create_summary_pivot(data, value_column, aggfunc='sum'):
    result = data.pivot_table(
        index='inventory_year',
        columns='motive_power',
        values=value_column,
        aggfunc=aggfunc,
        fill_value=0,
        observed=True
    )

    result = result.sort_index()
    if aggfunc == 'sum':
        result['Total'] = result.sum(axis=1)

    return result.reset_index()

def create_avg_mileage_pivot(data):
    temp = data.copy()

    temp['total_activity'] = temp['count'] * temp['avg_mileage_per_vehicle']

    g = temp.groupby(['inventory_year', 'motive_power'], observed=True, as_index=False).agg(
        count=('count', 'sum'),
        total_activity=('total_activity', 'sum')
    )

    g['avg_mileage'] = np.divide(
        g['total_activity'],
        g['count'],
        out=np.zeros(len(g), dtype=float),
        where=g['count'].gt(0)
    )

    p = g.pivot(
        index='inventory_year',
        columns='motive_power',
        values='avg_mileage'
    ).fillna(0)

    total_year = temp.groupby('inventory_year', observed=True).agg(
        count=('count', 'sum'),
        total_activity=('total_activity', 'sum')
    )

    p['Total'] = total_year['total_activity'] / total_year['count']

    return p.reset_index()

def write_vehicle_tables(
        writer,
        sheet_name,
        source_data,
        build_table_func
):
    workbook = writer.book
    ws = workbook.create_sheet(sheet_name)

    current_row = 0

    vehicle_types = sorted(source_data['vehicle_type'].dropna().unique())

    for v in vehicle_types:
        subset = source_data.loc[source_data['vehicle_type'].eq(v)].copy()
        table = build_table_func(subset)

        ws.cell(row=current_row + 1, column=1, value=v)
        table.to_excel(
            writer,
            sheet_name = sheet_name,
            startrow = current_row + 1,
            startcol = 0,
            index = False
        )

        current_row += len(table) + 4

def export_summary_excel(
        standard_export,
        output_path
):
    fleet_size = standard_export.copy()
    entering = standard_export.loc[standard_export['first_registration'] == standard_export['inventory_year']].copy()
    new_vehicles = standard_export.loc[
        (standard_export['first_registration'] == standard_export['inventory_year']) &
        (standard_export['year_of_manufacture'] == standard_export['inventory_year'])
    ].copy()
    imports = standard_export.loc[
        (standard_export['first_registration'] == standard_export['inventory_year']) &
        (standard_export['year_of_manufacture'] < standard_export['inventory_year'])
    ].copy()
    mileage = standard_export.copy()
    mileage['total_mileage'] = mileage['count'] * mileage['avg_mileage_per_vehicle']

    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        write_vehicle_tables(writer, 'FleetSize', fleet_size, lambda x: create_summary_pivot(x, 'count'))
        write_vehicle_tables(writer, 'EnteringFleet', entering, lambda x: create_summary_pivot(x, 'count'))
        write_vehicle_tables(writer, 'NewVehicles', new_vehicles, lambda x: create_summary_pivot(x, 'count'))
        write_vehicle_tables(writer, 'Imports', imports, lambda x: create_summary_pivot(x, 'count'))
        write_vehicle_tables(writer, 'AverageMileage', mileage, create_avg_mileage_pivot)
        write_vehicle_tables(
            writer,
            'TotalMileage',
            mileage,
            lambda x: create_summary_pivot(x.assign(total_mileage=x['count'] * x['avg_mileage_per_vehicle']), 'total_mileage')
        )


def prepare_ha_consumption_export_source(enriched_ha):
    rq_cols = [
        'inventory_year',
        'dp',
        'count',
        'mileage_scenario',
        'fuel_consumption_per_km',
        'elec_consumption_per_km'
    ]

    require_columns(enriched_ha, rq_cols, 'Passenger car consumption export-source')

    result = enriched_ha[rq_cols].copy()
    result['vehicle_type'] = 'passenger_vehicle'

    result.rename(columns={
        'dp': 'fuel_type',
        'mileage_scenario': 'mileage_per_vehicle'
    }, inplace=True)

    return result

def prepare_truck_consumption_export_source(enriched_trucks, vehicle_class_config):
    rq_cols = [
        'inventory_year',
        'vehicle_type',
        'motive_power',
        'count',
        'mileage_unscaled',
        'fuel_consumption_per_km',
        'elec_consumption_per_km'
    ]

    require_columns(enriched_trucks, rq_cols, 'Truck consumption export-source')

    result = enriched_trucks[rq_cols].copy()

    result['vehicle_type'] = map_config_property(
        data=result,
        source_column='vehicle_type',
        source_config=vehicle_class_config,
        property_name='consumption_vehicle_type',
        config_name='VEHICLE_CLASS_CONFIG',
        mapping_name='Truck consumption export'
    )

    result.rename(columns={
        'motive_power': 'fuel_type',
        'mileage_unscaled': 'mileage_per_vehicle'
    }, inplace=True)

    return result

def validate_vehicle_class_config(vehicle_class_config):
    if not isinstance(vehicle_class_config, dict) or not vehicle_class_config:
        raise ValueError('VEHICLE_CLASS_CONFIG must be a non-empty dictionary')

    required_properties = {
        'standard_vehicle_type',
        'consumption_vehicle_type',
        'copert_category',
        'copert_segment_shares',
        'mileage_lookup',
        'euro_system'
    }

    valid_euro_systems = {
        'light',
        'heavy',
        'l_category'
    }

    for vehicle_class, class_config in vehicle_class_config.items():
        if not isinstance(class_config, dict):
            raise ValueError(
                f'VEHICLE_CLASS_CONFIG[{vehicle_class!r}] '
                'must be a dictionary'
            )

        missing_properties = required_properties - set(class_config)

        if missing_properties:
            raise ValueError(
                f'VEHICLE_CLASS_CONFIG[{vehicle_class!r}] '
                f'is missing: {sorted(missing_properties)}'
            )

        for property_name in [
            'standard_vehicle_type',
            'consumption_vehicle_type',
            'copert_category',
            'mileage_lookup',
            'euro_system'
        ]:
            value = class_config[property_name]

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f'VEHICLE_CLASS_CONFIG[{vehicle_class!r}]'
                    f'[{property_name!r}] must be a non-empty string'
                )

        if class_config['euro_system'] not in valid_euro_systems:
            raise ValueError(
                f'VEHICLE_CLASS_CONFIG[{vehicle_class!r}] '
                f'has unsupported euro_system '
                f'{class_config["euro_system"]!r}'
            )

        validate_copert_share_logic({vehicle_class: class_config['copert_segment_shares']})

def validate_motive_power_config(motive_power_config):
    if not isinstance(motive_power_config, dict) or not motive_power_config:
        raise ValueError('MOTIVE_POWER_CONFIG must be a non-empty dictionary')

    required_properties = {
        'variant',
        'mileage_lookup',
        'copert',
        'consumption_group',
        'is_electric',
        'is_phev'
    }

    required_copert_contexts = {'passenger_car', 'other'}

    for motive_power, power_config in motive_power_config.items():
        if not isinstance(power_config, dict):
            raise ValueError(
                f'MOTIVE_POWER_CONFIG[{motive_power!r}] '
                'must be a dictionary'
            )

        missing_properties = required_properties - set(power_config)

        if missing_properties:
            raise ValueError(
                f'MOTIVE_POWER_CONFIG[{motive_power!r}] '
                f'is missing: {sorted(missing_properties)}'
            )

        variant = power_config['variant']

        if variant not in VARIANTS:
            raise ValueError(
                f'MOTIVE_POWER_CONFIG[{motive_power!r}] '
                f'has unsupported variant {variant!r}'
            )

        mileage_lookup = power_config['mileage_lookup']

        if (not isinstance(mileage_lookup, str) or not mileage_lookup.strip()):
            raise ValueError(
                f'MOTIVE_POWER_CONFIG[{motive_power!r}] '
                'has invalid mileage_lookup'
            )

        copert_config = power_config['copert']

        if not isinstance(copert_config, dict):
            raise ValueError(
                f'MOTIVE_POWER_CONFIG[{motive_power!r}]'
                '["copert"] must be a dictionary'
            )

        missing_contexts = required_copert_contexts - set(copert_config)

        if missing_contexts:
            raise ValueError(
                f'MOTIVE_POWER_CONFIG[{motive_power!r}] '
                f'is missing COPERT contexts: '
                f'{sorted(missing_contexts)}'
            )

        for context in required_copert_contexts:
            value = copert_config[context]

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f'MOTIVE_POWER_CONFIG[{motive_power!r}]'
                    f'["copert"][{context!r}] must be '
                    'a non-empty string'
                )

        if not isinstance(power_config['is_electric'], bool):
            raise ValueError(
                f'MOTIVE_POWER_CONFIG[{motive_power!r}]'
                '["is_electric"] must be boolean'
            )

        if not isinstance(power_config['is_phev'], bool):
            raise ValueError(
                f'MOTIVE_POWER_CONFIG[{motive_power!r}]'
                '["is_phev"] must be boolean'
            )

        is_electric = power_config['is_electric']
        is_phev = power_config['is_phev']

        if is_electric and is_phev:
            raise ValueError(
                f'MOTIVE_POWER_CONFIG[{motive_power!r}] '
                'cannot be both fully electric and PHEV'
            )

        if variant == 'bev' and not is_electric:
            raise ValueError(
                f'MOTIVE_POWER_CONFIG[{motive_power!r}] '
                'uses variant "bev" but is_electric is false'
            )

        if variant == 'phev' and not is_phev:
            raise ValueError(
                f'MOTIVE_POWER_CONFIG[{motive_power!r}] '
                'uses variant "phev" but is_phev is false'
            )

        if is_phev and variant != 'phev':
            raise ValueError(
                f'MOTIVE_POWER_CONFIG[{motive_power!r}] '
                f'has is_phev=true with variant {variant!r}'
            )

def validate_euro_config(euro_class_aliases, euro_class_config):
    if not isinstance(euro_class_aliases, dict):
        raise ValueError(
            'EURO_CLASS_ALIASES must be a dictionary'
        )

    if not isinstance(euro_class_config, dict) or not euro_class_config:
        raise ValueError(
            'EURO_CLASS_CONFIG must be a non-empty dictionary'
        )

    canonical_classes = set(euro_class_config)

    invalid_targets = sorted({
        target
        for target in euro_class_aliases.values()
        if target not in canonical_classes
    })

    if invalid_targets:
        raise ValueError(
            'EURO_CLASS_ALIASES contains targets missing from '
            f'EURO_CLASS_CONFIG: {invalid_targets}'
        )

    required_properties = {
        'copert_light',
        'copert_heavy',
        'consumption_factor'
    }

    for euro_class, class_config in euro_class_config.items():
        if not isinstance(class_config, dict):
            raise ValueError(
                f'EURO_CLASS_CONFIG[{euro_class!r}] '
                'must be a dictionary'
            )

        missing_properties = required_properties - set(class_config)

        if missing_properties:
            raise ValueError(
                f'EURO_CLASS_CONFIG[{euro_class!r}] '
                f'is missing: {sorted(missing_properties)}'
            )

        for property_name in [
            'copert_light',
            'copert_heavy'
        ]:
            value = class_config[property_name]

            if (value is not None and (not isinstance(value, str) or not value.strip())):
                raise ValueError(
                    f'EURO_CLASS_CONFIG[{euro_class!r}]'
                    f'[{property_name!r}] must be null or '
                    'a non-empty string'
                )

        factor = float(class_config['consumption_factor'])

        if not np.isfinite(factor) or factor <= 0:
            raise ValueError(
                f'EURO_CLASS_CONFIG[{euro_class!r}] '
                f'has invalid consumption_factor {factor}'
            )

def validate_copert_template_rules(copert_template_rules):
    if (not isinstance(copert_template_rules, dict) or not copert_template_rules):
        raise ValueError('COPERT_TEMPLATE_RULES must be a non-empty dictionary')

    required_categories = {
        'Passenger Cars',
        'Light Commercial Vehicles',
        'Buses',
        'Heavy Duty Trucks',
        'L-Category'
    }

    missing_categories = required_categories - set(copert_template_rules)

    if missing_categories:
        raise ValueError(
            'COPERT_TEMPLATE_RULES is missing categories: '
            f'{sorted(missing_categories)}'
        )

    for category, rules in copert_template_rules.items():
        if not isinstance(rules, dict):
            raise ValueError(
                f'COPERT_TEMPLATE_RULES[{category!r}] '
                'must be a dictionary'
            )

        fuel_aliases = rules.get('fuel_aliases')

        if not isinstance(fuel_aliases, dict):
            raise ValueError(
                f'COPERT_TEMPLATE_RULES[{category!r}]'
                '["fuel_aliases"] must be a dictionary'
            )

        for source_fuel, target_fuel in fuel_aliases.items():
            if (
                not isinstance(source_fuel, str)
                or not source_fuel.strip()
                or not isinstance(target_fuel, str)
                or not target_fuel.strip()
            ):
                raise ValueError(
                    f'Invalid fuel alias in '
                    f'COPERT_TEMPLATE_RULES[{category!r}]'
                )

def validate_export_config(
        vehicle_class_config,
        motive_power_config,
        euro_class_aliases,
        euro_class_config,
        l_cat_euro_rules,
        copert_template_rules
):
    validate_vehicle_class_config(vehicle_class_config)
    validate_motive_power_config(motive_power_config)
    validate_euro_config(euro_class_aliases=euro_class_aliases, euro_class_config=euro_class_config)
    normalized_l_cat_rules = validate_l_cat_euro_rules(l_cat_euro_rules)
    validate_copert_template_rules(copert_template_rules)
    configured_categories = {config['copert_category'] for config in vehicle_class_config.values()}
    template_rule_categories = set(copert_template_rules)
    missing_rule_categories = configured_categories - template_rule_categories

    if missing_rule_categories:
        raise ValueError(
            'COPERT_TEMPLATE_RULES is missing categories used by '
            'VEHICLE_CLASS_CONFIG: '
            f'{sorted(missing_rule_categories)}'
        )

    return normalized_l_cat_rules

def prepare_other_consumption_export_source(enriched_other_fleet, vehicle_class_config):
    rq_cols = [
        'inventory_year',
        'vehicle_type',
        'dp',
        'count',
        'mileage_scenario',
        'fuel_consumption_per_km',
        'elec_consumption_per_km'
    ]

    require_columns(enriched_other_fleet, rq_cols, 'Additional vehicle consumption export-source')

    result = enriched_other_fleet[rq_cols].copy()

    result['vehicle_type'] = map_config_property(
        data=result,
        source_column='vehicle_type',
        source_config=vehicle_class_config,
        property_name='consumption_vehicle_type',
        config_name='VEHICLE_CLASS_CONFIG',
        mapping_name='Additional vehicle consumption export'
    )

    result.rename(columns={
        'dp': 'fuel_type',
        'mileage_scenario': 'mileage_per_vehicle'
    }, inplace=True)

    return result

def aggregate_consumption_export(data):
    rq_cols = [
        'inventory_year',
        'vehicle_type',
        'fuel_type',
        'count',
        'mileage_per_vehicle',
        'fuel_consumption_per_km',
        'elec_consumption_per_km'
    ]

    require_columns(data, rq_cols, 'Combined consumption export source')

    result = data.copy()

    numeric_cols = ['count', 'mileage_per_vehicle', 'fuel_consumption_per_km', 'elec_consumption_per_km']

    for column in numeric_cols:
        result[column] = pd.to_numeric(result[column], errors='coerce')

    invalid_values = (
        result[numeric_cols].isna().any(axis=1) |
        ~np.isfinite(result[numeric_cols]).all(axis=1) |
        result[numeric_cols].lt(0).any(axis=1)
    )
    if invalid_values.any():
        invalid_rows = result.loc[invalid_values, rq_cols]
        raise ValueError(
            'Invalid values in export source:\n'
            f'{invalid_rows.to_string(index=False)}'
        )
    result['total_activity_km'] = result['count'] * result['mileage_per_vehicle']
    result['total_fuel_cons'] = result['total_activity_km'] * result['fuel_consumption_per_km']
    result['total_elec_cons'] = result['total_activity_km'] * result['elec_consumption_per_km']

    grouped = result.groupby(['inventory_year', 'vehicle_type', 'fuel_type'], observed=True, as_index=False, dropna=False).agg(
        count=('count', 'sum'),
        total_activity_km=('total_activity_km', 'sum'),
        total_fuel_cons=('total_fuel_cons', 'sum'),
        total_elec_cons=('total_elec_cons', 'sum')
    )

    grouped['avg_mileage_per_vehicle'] = np.divide(
        grouped['total_activity_km'],
        grouped['count'],
        out=np.zeros(
            len(grouped),
            dtype=float
        ),
        where=grouped['count'].gt(0)
    )

    grouped['avg_fuel_cons_per_km'] = np.divide(
        grouped['total_fuel_cons'],
        grouped['total_activity_km'],
        out=np.zeros(
            len(grouped),
            dtype=float
        ),
        where=grouped['total_activity_km'].gt(0)
    )

    grouped['avg_elec_cons_per_km'] = np.divide(
        grouped['total_elec_cons'],
        grouped['total_activity_km'],
        out=np.zeros(
            len(grouped),
            dtype=float
        ),
        where=grouped['total_activity_km'].gt(0)
    )

    output_cols = [
        'inventory_year', 'vehicle_type', 'fuel_type', 'count',
        'total_activity_km', 'avg_mileage_per_vehicle', 'avg_fuel_cons_per_km',
        'avg_elec_cons_per_km', 'total_fuel_cons', 'total_elec_cons'
    ]

    grouped = grouped[output_cols].copy()

    grouped.sort_values(['inventory_year', 'vehicle_type', 'fuel_type'], inplace=True)
    grouped.reset_index(drop=True, inplace=True)

    return grouped

def create_consumption_export(enriched_ha, enriched_trucks, enriched_other_fleet, vehicle_class_config):
    ha_source = prepare_ha_consumption_export_source(enriched_ha)
    truck_source = prepare_truck_consumption_export_source(enriched_trucks, vehicle_class_config)
    other_source = prepare_other_consumption_export_source(enriched_other_fleet, vehicle_class_config)

    combined = pd.concat([ha_source, truck_source, other_source], ignore_index=True)
    
    return aggregate_consumption_export(combined)

def normalize_copert_cng_heavy_segments(data):
    result = data.copy()

    require_columns(
        result,
        [
            'Category',
            'Fuel',
            'Segment',
            'stock',
            'total_activity'
        ],
        'COPERT truck data before CNG normalization'
    )

    cng_truck_mask = (result['Category'].eq('Heavy Duty Trucks') & result['Fuel'].eq('CNG'))
    original_cng_stock = float(result.loc[cng_truck_mask, 'stock'].sum())
    original_cng_activity = float(result.loc[cng_truck_mask, 'total_activity'].sum())

    source_segments = result.loc[cng_truck_mask, 'Segment'].dropna().unique()

    unmapped_segments = sorted(segment for segment in source_segments if segment not in COPERT_CNG_HEAVY_SEGMENT_MAP)
    if unmapped_segments:
        raise ValueError('CNG heavy-duty truck segment mapping is missing for: '
                         f'{unmapped_segments}')

    result.loc[cng_truck_mask, 'Segment'] = result.loc[cng_truck_mask, 'Segment'].map(COPERT_CNG_HEAVY_SEGMENT_MAP)
    if result.loc[cng_truck_mask, 'Segment'].isna().any():
        raise ValueError('CNG heavy-duty truck segment normalzation produced missing segments')

    normalized_cng_stock = float(result.loc[cng_truck_mask, 'stock'].sum())
    normalized_cng_activity = float(result.loc[cng_truck_mask, 'total_activity'].sum())

    if not np.isclose(
        original_cng_stock,
        normalized_cng_stock,
        rtol=0,
        atol=0
    ):
        raise ValueError('CNG segment normalization changes total stock:'
                         f'before={original_cng_stock}'
                         f'after={normalized_cng_stock}')

    if not np.isclose(
        original_cng_activity,
        normalized_cng_activity,
        rtol=1e-12,
        atol=1.0
    ):
        raise ValueError('CNG segment normalization changes total activity:'
                         f'before={original_cng_activity}'
                         f'after={normalized_cng_activity}')

    return result

def create_copert_ha_long(enriched_ha, motive_power_config, euro_class_aliases, euro_class_config):
    data = enriched_ha.copy()

    passenger_car_fuel_lookup = create_copert_fuel_lookup(motive_power_config=motive_power_config, context='passenger_car')

    data['Category'] = 'Passenger Cars'
    data['Fuel'] = map_copert_values(
        data=data,
        source_column='dp',
        mapping=passenger_car_fuel_lookup,
        mapping_name='Passenger car COPERT fuel mapping'
    )
    data['Segment'] = data['sizeClass'].map(SEGMENT_MAP_HA)
    data['Euro Standard'] = map_configured_copert_euro_standard(
        data=data,
        source_column = 'euro_class',
        euro_system = 'light',
        euro_class_aliases = euro_class_aliases,
        euro_class_config = euro_class_config,
        mapping_name='Passenger car EURO mapping',
        fallback_value='PRE ECE'
    )
    data['total_activity'] = (
        data['count'] * data['mileage_scenario']
    )

    unmapped_segment = data['Segment'].isna()
    if unmapped_segment.any():
        values = sorted(
            data.loc[unmapped_segment, 'sizeClass']
            .dropna()
            .astype(str)
            .unique()
        )
        raise ValueError(
            f'Passenger-car COPERT segment mapping missing for: '
            f'{values}'
        )

    result = data.groupby(
        COPERT_GROUPING_COLUMNS + ['inventory_year'],
        observed=True,
        as_index=False,
        dropna=False
    ).agg(
        stock=('count', 'sum'),
        total_activity=('total_activity', 'sum')
    )

    result['stock'] = result['stock'].round().astype('int64')

    return result

def create_copert_truck_long(enriched_trucks, vehicle_class_config, motive_power_config,
                             euro_class_aliases, euro_class_config, copert_share_logic):
    data = enriched_trucks.copy()

    data['Category'] = map_config_property(
        data=data,
        source_column='vehicle_type',
        source_config=vehicle_class_config,
        property_name='copert_category',
        config_name='VEHICLE_CLASS_CONFIG',
        mapping_name='Truck COPERT category mapping'
    )
    other_fuel_lookup = create_copert_fuel_lookup(motive_power_config, context='other')
    data['Fuel'] = map_copert_values(
        data=data,
        source_column='motive_power',
        mapping=other_fuel_lookup,
        mapping_name='Truck COPERT fuel mapping'
    )
    
    data['Euro Standard'] = map_configured_copert_euro_standard(
        data=data,
        source_column = 'euro_standard',
        euro_system = 'heavy',
        euro_class_aliases = euro_class_aliases,
        euro_class_config = euro_class_config,
        mapping_name='Truck EURO mapping',
        fallback_value='Conventional'
    )
    data['total_activity'] = (
        data['count'] * data['mileage_unscaled']
    )

    unmapped_fuel = data['Fuel'].isna()
    if unmapped_fuel.any():
        values = sorted(
            data.loc[unmapped_fuel, 'motive_power']
            .dropna()
            .astype(str)
            .unique()
        )
        raise ValueError(
            f'Truck COPERT fuel mapping missing for: {values}'
        )

    source = data.groupby(
        [
            'inventory_year',
            'vehicle_type',
            'Category',
            'Fuel',
            'Euro Standard'
        ],
        observed=True,
        as_index=False,
        dropna=False
    ).agg(
        stock=('count', 'sum'),
        total_activity=('total_activity', 'sum')
    )

    source['stock'] = source['stock'].round().astype('int64')

    result = expand_copert_segments(
        data=source,
        source_class_column='vehicle_type',
        share_logic=copert_share_logic
    )

    result = normalize_copert_cng_heavy_segments(result)

    result = result.groupby(
        COPERT_GROUPING_COLUMNS + ['inventory_year'],
        observed=True,
        as_index=False,
        dropna=False
    ).agg(
        stock=('stock', 'sum'),
        total_activity=('total_activity', 'sum')
    )

    result['stock'] = result['stock'].astype('int64')

    return result

def validate_l_cat_euro_rules(l_cat_euro_rules):
    if not isinstance(l_cat_euro_rules, list):
        raise ValueError('L_CATEGORY_EURO_RULES must be a list')

    if not l_cat_euro_rules:
        raise ValueError('L_CATEGORY_EURO_RULES cannot be empty')

    normalized_rules = []

    for position, rule in enumerate(l_cat_euro_rules):
        if not isinstance(rule, dict):
            raise ValueError(f'L_CATEGORY_EURO_RULES entry {position} must be a dictionary')

        rq_keys = {
            'start_year', 'end_year', 'copert_euro_standard'
        }
        missing_keys = rq_keys - set(rule)
        if missing_keys:
            raise ValueError(f'L_CATEGORY_EURO_RULES entry {position} is missing: {sorted(missing_keys)}')

        start_year = rule['start_year']
        end_year = rule['end_year']
        euro_standard = rule['copert_euro_standard']

        if start_year is not None:
            start_year = int(start_year)
        if end_year is not None:
            end_year = int(end_year)

        if (start_year is not None and end_year is not None and start_year > end_year):
            raise ValueError(f'L_CATEGORY_EURO_RULES entry {position} has start_year ({start_year}) after end_year ({end_year})')

        if (not isinstance(euro_standard, str) or not euro_standard.strip()):
            raise ValueError(f'L_CATEGORY_EURO_RULES entry {position} has invalid COPERT EURO standard')

        normalized_rules.append({
            'start_year': start_year,
            'end_year': end_year,
            'copert_euro_standard': euro_standard.strip()
        })

    for lp, lr in enumerate(normalized_rules):
        ls = lr['start_year'] if lr['start_year'] is not None else -np.inf
        le = lr['end_year'] if lr['end_year'] is not None else np.inf

        for rp in range(lp + 1, len(normalized_rules)):
            rr = normalized_rules[rp]
            rs = rr['start_year'] if rr['start_year'] is not None else -np.inf
            re = rr['end_year'] if rr['end_year'] is not None else np.inf

            rules_overlap = max(ls, rs) <= min(le, re)
            if rules_overlap:
                raise ValueError(
                    f'Overlapping L-category EURO rules entries: {lp} and {rp}'
                )

    return normalized_rules

def map_l_cat_euro_standard(years, l_cat_euro_rules, mapping_name):
    years = pd.to_numeric(years, errors='coerce')
    invalid_year_mask = (
        years.isna() | ~np.isfinite(years) | years.mod(1).ne(0)
    )
    if invalid_year_mask.any():
        invalid_values = years.loc[invalid_year_mask].drop_duplicates().tolist()
        raise ValueError(f'{mapping_name}: missing or invalid years: {invalid_values}')

    years = years.astype(int)
    rules = validate_l_cat_euro_rules(l_cat_euro_rules)
    result = pd.Series(pd.NA, index=years.index, dtype='string')
    matched_count = pd.Series(0, index=years.index, dtype='int16')

    for r in rules:
        rule_mask = pd.Series(True, index=years.index)
        if r['start_year'] is not None:
            rule_mask &= years.ge(r['start_year'])
        if r['end_year'] is not None:
            rule_mask &= years.le(r['end_year'])
        result.loc[rule_mask] = r['copert_euro_standard']
        matched_count.loc[rule_mask] += 1

    multiple_match_mask = matched_count.gt(1)
    if multiple_match_mask.any():
        conflicting_years = sorted(years.loc[multiple_match_mask].unique().tolist())
        raise ValueError(f'{mapping_name}: multiple rules mathced years {conflicting_years}')

    missing_match_mask = matched_count.eq(0)
    if missing_match_mask.any():
        missing_years = sorted(years.loc[missing_match_mask].unique().tolist())
        raise ValueError(f'{mapping_name}: no rule matched years {missing_years}')

    return result   

def map_configured_copert_euro_standard(
        data,
        source_column,
        euro_system,
        euro_class_aliases,
        euro_class_config,
        mapping_name,
        fallback_value
):
    require_columns(data, [source_column], mapping_name)
    euro_property_by_system = {
        'light': 'copert_light',
        'heavy': 'copert_heavy'
    }

    if euro_system not in euro_property_by_system:
        raise ValueError(
            f'Unsupported EURO logic'
        )

    copert_property = euro_property_by_system[euro_system]

    source_values = data[source_column].astype('string').str.strip().fillna('Not defined')
    canonical_values = source_values.replace(euro_class_aliases)
    configured_mask = canonical_values.isin(euro_class_config)
    if not configured_mask.all():
        unknown_values = sorted(source_values.loc[~configured_mask].dropna().astype(str).unique())
        logger.warning('%s: assigning fallback %r to %s rows. Classes missing from EURO_CLASS_CONFIG: %s',
                       mapping_name, fallback_value, int((~configured_mask).sum()), unknown_values)

    copert_lookup = {}
    for euro_class, class_config in euro_class_config.items():
        copert_value = class_config.get(copert_property)
        if copert_value is not None:
            copert_lookup[euro_class] = copert_value
    mapped = canonical_values.map(copert_lookup)
    fallback_mask = mapped.isna()
    if fallback_mask.any():
        fallback_values = sorted(source_values.loc[fallback_mask].dropna().astype(str).unique())
        logger.warning('%s: assigning fallback %r to %s rows. Unmapped source values: %s',
                       mapping_name, fallback_value, int(fallback_mask.sum()), fallback_values)

    return mapped.fillna(fallback_value)

def create_copert_other_long(
    enriched_other_fleet,
    vehicle_class_config,
    motive_power_config,
    euro_class_aliases,
    euro_class_config,
    l_cat_euro_rules,
    copert_share_logic
):
    data = enriched_other_fleet.copy()

    require_columns(
        data,
        [
            'inventory_year',
            'vehicle_type',
            'dp',
            'euro_class',
            'count',
            'mileage_scenario',
            'kayttoonottovuosi'
        ],
        'Additional vehicle fleet for COPERT'
    )

    data['Category'] = map_config_property(
        data=data,
        source_column='vehicle_type',
        source_config=vehicle_class_config,
        property_name='copert_category',
        config_name='VEHICLE_CLASS_CONFIG',
        mapping_name='Additional-vehicle COPERT category mapping'
    )

    other_fuel_lookup = create_copert_fuel_lookup(
        motive_power_config=motive_power_config,
        context='other'
    )

    data['Fuel'] = map_copert_values(
        data=data,
        source_column='dp',
        mapping=other_fuel_lookup,
        mapping_name='Additional-vehicle COPERT fuel mapping'
    )
   
    data['euro_system'] = map_config_property(
        data=data,
        source_column='vehicle_type',
        source_config=vehicle_class_config,
        property_name='euro_system',
        config_name='VEHICLE_CLASS_CONFIG',
        mapping_name='Additional-vehicle Euro-system mapping'
    )

    valid_euro_systems = {'light', 'heavy', 'l_category'}
    invalid_system_mask = ~data['euro_system'].isin(valid_euro_systems)
    if invalid_system_mask.any():
        invalid_values = sorted(data.loc[invalid_system_mask, 'euro_system'].dropna().astype(str).unique())
        raise ValueError(f'Additional-vehicle Euro-system mapping contains unsupported values: {invalid_values}')

    light_mask = data['euro_system'].eq('light')
    heavy_mask = data['euro_system'].eq('heavy')
    l_cat_mask = data['euro_system'].eq('l_category')
    
    data['Euro Standard'] = pd.Series(pd.NA, index=data.index, dtype='string')
    if light_mask.any():
        data.loc[
            light_mask,
            'Euro Standard'
        ] = map_configured_copert_euro_standard(
            data=data.loc[light_mask],
            source_column='euro_class',
            euro_system='light',
            euro_class_aliases=euro_class_aliases,
            euro_class_config=euro_class_config,
            mapping_name = 'Light-vehicle COPERT EURO mapping',
            fallback_value='PRE ECE'
        )

    if heavy_mask.any():
        data.loc[
            heavy_mask,
            'Euro Standard'
        ] = map_configured_copert_euro_standard(
            data=data.loc[heavy_mask],
            source_column='euro_class',
            euro_system='heavy',
            euro_class_aliases=euro_class_aliases,
            euro_class_config=euro_class_config,
            mapping_name = 'Heavy-vehicle COPERT EURO mapping',
            fallback_value='Conventional'
        )

    if l_cat_mask.any():
        data.loc[
            l_cat_mask,
            'Euro Standard'
        ] = map_l_cat_euro_standard(
            years = data.loc[l_cat_mask, 'kayttoonottovuosi'],
            l_cat_euro_rules=l_cat_euro_rules,
            mapping_name='L_category COPERT Euro mapping'
        )

    missing_euro_mask = data['Euro Standard'].isna()
    if missing_euro_mask.any():
        missing_rows = data.loc[missing_euro_mask, ['vehicle_type', 'euro_system', 'euro_class', 'kayttoonottovuosi']].drop_duplicates()
        raise ValueError(f'COPERT EURO Standard could not be assigned:\n {missing_rows.to_string(index=False)}')

    data['total_activity'] = data['count'] * data['mileage_scenario']
    source = data.groupby(['inventory_year', 'vehicle_type', 'Category', 'Fuel', 'Euro Standard'], observed=True, as_index=False, dropna=False).agg(
        stock=('count', 'sum'), total_activity=('total_activity', 'sum'))

    source['stock'] = source['stock'].round().astype('int64')
    result = expand_copert_segments(data=source, source_class_column='vehicle_type', share_logic=copert_share_logic)
    result = result.groupby(COPERT_GROUPING_COLUMNS + ['inventory_year'], observed=True, as_index=False, dropna=False).agg(
        stock=('stock', 'sum'), total_activity=('total_activity', 'sum'))
    result['stock'] = result['stock'].astype('int64')

    return result


def normalize_copert_for_template(calculated_long, copert_template_rules):
    result = apply_copert_fuel_aliases(calculated_long, copert_template_rules)

    ha_mask = result['Category'].eq('Passenger Cars')

    mask = (
        ha_mask &
        result['Fuel'].eq('Diesel') &
        result['Euro Standard'].eq('PRE ECE')
    )
    result.loc[mask, 'Euro Standard'] = 'Conventional'

    mask = (
        ha_mask &
        result['Fuel'].eq('CNG Bifuel') &
        result['Euro Standard'].isin(['PRE ECE', 'Euro 1', 'Euro 2', 'Euro 3'])
    )
    result.loc[mask, 'Euro Standard'] = 'Euro 4'

    mask = (
        ha_mask &
        result['Fuel'].isin(['Battery electric', 'Petrol PHEV', 'Diesel PHEV']) &
        result['Euro Standard'].isin(['PRE ECE', 'Euro 1', 'Euro 2', 'Euro 3', 'Euro 4', 'Euro 5'])
    )
    result.loc[mask, 'Euro Standard'] = 'Euro 6 a/b/c'

    lcv_mask = result['Category'].eq('Light Commercial Vehicles')
    result.loc[lcv_mask & result['Fuel'].isin(['Diesel', 'Petrol']) & result['Euro Standard'].eq('PRE ECE'), 'Euro Standard'] = 'Conventional'
    result.loc[lcv_mask & result['Fuel'].eq('Battery electric') & result['Euro Standard'].isin(['PRE ECE', 'Euro 1', 'Euro 2', 'Euro 3', 'Euro 4', 'Euro 5']), 'Euro Standard'] = 'Euro 6 a/b/c'

    bus_mask = result['Category'].eq('Buses')
    bev_bus_mask = (bus_mask & result['Fuel'].eq('Battery electric'))
    result.loc[bev_bus_mask, 'Segment'] = '-'
    result.loc[bev_bus_mask & result['Euro Standard'].isin([
        'Conventional',
        'Euro I',
        'Euro II',
        'Euro III',
        'Euro IV',
        'Euro V'
    ]), 'Euro Standard'] = 'Euro VI A/B/C'
    cng_bus_mask = (bus_mask & result['Fuel'].eq('CNG'))
    segment_map = {
        'Urban Buses Midi <=15 t': 'Urban CNG Buses <=15 t',
        'Urban Buses Standard 15 - 18 t': 'Urban CNG Buses 15 - 18 t',
        'Urban Buses Articulated >18 t': 'Urban CNG Buses >18 t',
        'Coaches Standard <=18 t': 'Urban CNG Buses 15 - 18 t',
        'Coaches Articulated >18 t': 'Urban CNG Buses >18 t'
    }
    result.loc[cng_bus_mask, 'Segment'] = result.loc[cng_bus_mask, 'Segment'].replace(segment_map)
    cng_bus_old_mask = (cng_bus_mask & result['Euro Standard'].isin([
        'Conventional', 'Euro I', 'Euro II', 'Euro III', 'Euro IV', 'Euro V', 'EEV', 'Euro VI A/B/C'
    ]))
    result.loc[cng_bus_old_mask, 'Segment'] = 'Urban CNG Buses'
    result.loc[cng_bus_mask & result['Segment'].eq('Urban CNG Buses') & result['Euro Standard'].isin(['Conventional', 'Euro IV', 'Euro VI A/B/C']), 'Euro Standard'] = 'EEV'
    eev_mask = (cng_bus_mask & result['Euro Standard'].eq('Euro V'))
    result.loc[eev_mask, 'Euro Standard'] = 'EEV'

    hdt_mask = result['Category'].eq('Heavy Duty Trucks')
    petrol_mask = (hdt_mask & result['Fuel'].eq('Petrol'))
    result.loc[petrol_mask, 'Segment'] = '>3,5 t'
    result.loc[petrol_mask, 'Euro Standard'] = 'Conventional'
    bev_truck_mask = (hdt_mask & result['Fuel'].eq('Battery electric'))
    result.loc[bev_truck_mask & ~result['Euro Standard'].eq('Euro VII'), 'Euro Standard'] = 'Euro VI D/E'
    cng_truck_mask = (hdt_mask & result['Fuel'].eq('CNG'))
    result.loc[cng_truck_mask & ~result['Euro Standard'].eq('Euro VII'), 'Euro Standard'] = 'Euro VI D/E'

    result = result.groupby(COPERT_GROUPING_COLUMNS + ['inventory_year'],
                            observed=True, as_index=False, dropna=False).agg(
                                stock=('stock', 'sum'),
                                total_activity=('total_activity', 'sum')
                            )
    result['stock'] = result['stock'].round().astype('int64')

    return result


def fit_copert_results_to_template(
        copert_long,
        copert_template,
        years,
        allow_unmatched_calculated=True
):
    require_columns(
        copert_long,
        COPERT_GROUPING_COLUMNS
        + [
            'inventory_year',
            'stock',
            'total_activity'
        ],
        'Calculated COPERT data'
    )

    require_columns(
        copert_template,
        COPERT_GROUPING_COLUMNS
        + ['copert_row_order'],
        'COPERT template'
    )

    calculated = copert_long.copy()

    template_keys = (
        copert_template[
            COPERT_GROUPING_COLUMNS
        ]
        .drop_duplicates()
        .copy()
    )

    calculated = calculated.merge(
        template_keys.assign(
            _exists_in_copert_template=True
        ),
        on=COPERT_GROUPING_COLUMNS,
        how='left',
        validate='many_to_one'
    )

    unmatched_mask = (
        calculated['_exists_in_copert_template']
        .isna()
    )

    unmatched = calculated.loc[unmatched_mask].drop(columns='_exists_in_copert_template').copy()

    if not unmatched.empty:
        unmatched_summary = unmatched.groupby(
            COPERT_GROUPING_COLUMNS,
            observed=True,
            as_index=False,
            dropna=False
        ).agg(
            unmatched_stock=('stock', 'sum'),
            unmatched_total_activity=('total_activity', 'sum')
        )

        unmatched_stock = float(unmatched_summary['unmatched_stock'].sum())
        unmatched_activity = float(unmatched_summary['unmatched_total_activity'].sum())

        if not allow_unmatched_calculated:
            raise ValueError('Calculated COPERT classification does not exist in the template')

        logger.warning(
            'Moving %s calculated COPERT classification not existing in template to extra-pages',
            len(unmatched_summary)
        )
        logger.debug('Extra COPERT classifications:\n%s',
                     unmatched_summary.to_string(index=False))

    calculated = calculated[~unmatched_mask].drop(columns='_exists_in_copert_template').copy()
    year_frame = pd.DataFrame({
        'inventory_year': list(years)
    })

    template_grid = (
        copert_template
        .assign(_join_key=1)
        .merge(
            year_frame.assign(_join_key=1),
            on='_join_key',
            how='inner'
        )
        .drop(columns='_join_key')
    )

    fitted = template_grid.merge(
        calculated,
        on=(
            COPERT_GROUPING_COLUMNS
            + ['inventory_year']
        ),
        how='left',
        validate='one_to_one'
    )

    # Template combinations without calculated source data
    # are retained with zero values.
    fitted['stock'] = (
        fitted['stock']
        .fillna(0)
        .round()
        .astype('int64')
    )

    fitted['total_activity'] = (
        fitted['total_activity']
        .fillna(0.0)
        .astype(float)
    )

    fitted['mean_activity'] = np.divide(
        fitted['total_activity'],
        fitted['stock'],
        out=np.zeros(len(fitted), dtype=float),
        where=fitted['stock'].gt(0)
    )

    fitted.sort_values(['copert_row_order', 'inventory_year'], inplace=True)
    fitted.reset_index(drop=True, inplace=True)

    if unmatched.empty:
        unmatched = pd.DataFrame(
            columns=COPERT_GROUPING_COLUMNS + ['inventory_year', 'stock', 'total_activity', 'mean_activity']
        )
    else:
        unmatched = unmatched.groupby(
            COPERT_GROUPING_COLUMNS + ['inventory_year'],
            observed=True,
            as_index=False,
            dropna=False
        ).agg(
            stock=('stock', 'sum'),
            total_activity=('total_activity', 'sum')
        )

        unmatched['stock'] = unmatched['stock'].round().astype('int64')
        unmatched['total_activity'] = unmatched['total_activity'].astype(float)
        unmatched['mean_activity'] = np.divide(
            unmatched['total_activity'],
            unmatched['stock'],
            out=np.zeros(
                len(unmatched),
                dtype=float
            ),
            where=unmatched['stock'].gt(0)
        )

    return fitted, unmatched

def create_copert_extra_wide(
        copert_extra_long,
        value_column,
        years
):

    output_columns = COPERT_GROUPING_COLUMNS + list(years)

    if copert_extra_long.empty:
        return pd.DataFrame(columns=output_columns)

    extra_wide = copert_extra_long.pivot(
        index=COPERT_GROUPING_COLUMNS,
        columns='inventory_year',
        values=value_column
    )

    extra_wide = extra_wide.reindex(columns=list(years), fill_value=0)
    extra_wide = extra_wide.fillna(0).reset_index()
    extra_wide.sort_values(COPERT_GROUPING_COLUMNS, inplace=True)
    extra_wide.reset_index(drop=True, inplace=True)
    if value_column == 'stock':
        extra_wide[list(years)] = extra_wide[list(years)].round().astype('int64')

    return extra_wide


def create_copert_tables(
        enriched_ha,
        enriched_trucks,
        enriched_other_fleet,
        copert_template,
        years,
        vehicle_class_config,
        motive_power_config,
        euro_class_aliases,
        euro_class_config,
        l_cat_euro_rules,
        copert_template_rules
):

    copert_share_logic = create_copert_share_logic(vehicle_class_config)
    validate_copert_share_logic(copert_share_logic)
    
    ha_long = create_copert_ha_long(
        enriched_ha, motive_power_config, euro_class_aliases, euro_class_config
    )

    truck_long = create_copert_truck_long(
        enriched_trucks, vehicle_class_config, motive_power_config, euro_class_aliases, euro_class_config, copert_share_logic
    )

    other_long = create_copert_other_long(
        enriched_other_fleet, vehicle_class_config, motive_power_config, euro_class_aliases, euro_class_config, l_cat_euro_rules, copert_share_logic
    )

    calculated_long = pd.concat(
        [
            ha_long,
            truck_long,
            other_long
        ],
        ignore_index=True
    )

    calculated_long = calculated_long.groupby(
        COPERT_GROUPING_COLUMNS + ['inventory_year'],
        observed=True,
        as_index=False,
        dropna=False
    ).agg(
        stock=('stock', 'sum'),
        total_activity=('total_activity', 'sum')
    )

    calculated_long = normalize_copert_for_template(calculated_long, copert_template_rules)

    copert_long, copert_extra_long = fit_copert_results_to_template(
        copert_long=calculated_long,
        copert_template=copert_template,
        years=years
    )

    stock = copert_long.pivot(
        index='copert_row_order',
        columns='inventory_year',
        values='stock'
    )

    mean_activity = copert_long.pivot(
        index='copert_row_order',
        columns='inventory_year',
        values='mean_activity'
    )

    total_activity = copert_long.pivot(
        index='copert_row_order',
        columns='inventory_year',
        values='total_activity'
    )

    stock_extra = create_copert_extra_wide(copert_extra_long, 'stock', years)
    mean_activity_extra = create_copert_extra_wide(copert_extra_long, 'mean_activity', years)
    total_activity_extra = create_copert_extra_wide(copert_extra_long, 'total_activity', years)

    template_index = (
        copert_template
        .set_index('copert_row_order')
        [COPERT_GROUPING_COLUMNS]
    )

    stock = (
        template_index
        .join(stock, how='left')
        .fillna(0)
        .reset_index(drop=True)
    )

    mean_activity = (
        template_index
        .join(mean_activity, how='left')
        .fillna(0.0)
        .reset_index(drop=True)
    )

    total_activity = (
        template_index
        .join(total_activity, how='left')
        .fillna(0.0)
        .reset_index(drop=True)
    )

    stock[list(years)] = (
        stock[list(years)]
        .round()
        .astype('int64')
    )

    return {
        'long': copert_long.drop(
            columns='copert_row_order'
        ),
        'stock': stock,
        'stock_extra': stock_extra,
        'mean_activity': mean_activity,
        'mean_activity_extra': mean_activity_extra,
        'total_activity': total_activity,
        'total_activity_extra': total_activity_extra
    }

def plot_scenario_decomposition(
        s_res,
        years=None,
        scale=1e9,
        scale_label='mrd km'
):

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    df = s_res.copy()

    if years is not None:
        df = df[df['year'].isin(years)].copy()

    if df.empty:
        raise ValueError('No scenario results to plot')

    variants = [variant for variant in VARIANTS if variant in df['variant'].unique()]
    figure, axes = plt.subplots(nrows=len(variants), ncols=1, figsize=(16, 4.5 * len(variants)), sharex=True)
    if len(variants) == 1:
        axes = [axes]

    for axis, variant in zip(axes, variants):
        variant_df = df.loc[df['variant'].eq(variant)].sort_values('year').copy()
        x = np.arange(len(variant_df))

        base = variant_df['base_annual_km'].to_numpy() / scale
        fleet_adjusted = variant_df['fleet_adjusted_annual_km'].to_numpy() / scale
        scenario = variant_df['scenario_annual_km'].to_numpy() / scale
        fleet_effect = fleet_adjusted - base
        cost_effect = scenario - fleet_adjusted

        axis.bar(
            x=x,
            height=base,
            color='#4C78A8',
            width=0.72,
            label='Perussuorite'
        )

        fleet_bottom = np.minimum(base, fleet_adjusted)
        axis.bar(
            x=x,
            height=np.abs(fleet_effect),
            bottom=fleet_bottom,
            color=np.where(
                fleet_effect >= 0,
                '#54A24B',
                '#E45756'
            ),
            width=0.72
        )

        cost_bottom = np.minimum(fleet_adjusted, scenario)
        axis.bar(
            x=x,
            height=np.abs(cost_effect),
            bottom=cost_bottom,
            color=np.where(
                cost_effect >= 0,
                "#F2A541",
                '#B22222'
            ),
            width=0.72
        )

        axis.scatter(
            x,
            scenario,
            color='black',
            marker='_',
            s=220,
            linewidths=2.5,
            zorder=5
        )

        for position, base_value, fleet_value, final_value in zip(x, base, fleet_adjusted, scenario):
            axis.plot(
                [position - 0.32,
                 position + 0.32],
                [fleet_value, fleet_value],
                color='black',
                linewidth=0.7,
                alpha=0.6
            )

            axis.plot(
                [position - 0.36,
                 position + 0.36],
                [final_value, final_value],
                color='black',
                linewidth=1.3
            )

        axis.axhline(0, color='black', linewidth=0.8)
        axis.set_title(f'{variant.upper()} suoritevaikutukset')
        axis.set_ylabel(scale_label)
        axis.grid(axis='y', alpha=0.3)
    axes[-1].set_xticks(
        np.arange(len(df['year'].drop_duplicates().sort_values()))
    )

    axes[-1].set_xticklabels(
        sorted(df['year'].unique()),
        rotation=90
    )

    legend_elements = [
        Patch(
            facecolor='#4C78A8',
            label='Perussuorite'
        ),
        Patch(
            facecolor='#54A24B',
            label='Pos. kannan vaikutus'
        ),
        Patch(
            facecolor='#E45756',
            label='Neg. kannan vaikutus'
        ),
        Patch(
            facecolor='#F2A541',
            label='Pos. hinnan vaikutus'
        ),
        Patch(
            facecolor='#B22222',
            label='Neg. hinnan vaikutus'
        ),
        Line2D(
            [0],
            [0],
            color='black',
            marker='_',
            linestyle='None',
            markersize=14,
            markeredgewidth=2.5,
            label='Skenaarion suorite'
        )
    ]

    figure.legend(
        handles=legend_elements,
        loc='lower center',
        ncol=3,
        frameon=False
    )

    figure.suptitle(
        'Skenaarion suoritteen muodustuminen',
        fontsize=14
    )

    figure.tight_layout(
        rect=[0, 0.09, 1, 0.96]
    )

    return figure, axes

def run_mileage_exports(
        base_ha_path,
        scenario_ha_path,
        truck_fleet_path,
        base_cost_path,
        scenario_cost_path,
        mileage_changes,
        other_fleet_path,
        mileage_path,
        copert_template_path,
        start_year,
        end_year,
        elasticity,
        output_dir,
        export_vehicle_logic,
        export_csv=True,
        export_cons_csv=True,
        export_copert=True,
        export_diagnostics=True,
        export_enriched_ha=False,
        export_plot=False
):

    if start_year > end_year:
        raise ValueError('start_year cannot be greater than end_year')

    vehicle_class_config = export_vehicle_logic['VEHICLE_CLASS_CONFIG']
    motive_power_config = export_vehicle_logic['MOTIVE_POWER_CONFIG']
    euro_class_aliases = export_vehicle_logic['EURO_CLASS_ALIASES']
    euro_class_config = export_vehicle_logic['EURO_CLASS_CONFIG']
    consumption_base = export_vehicle_logic['CONSUMPTION_BASE']
    copert_template_rules = export_vehicle_logic['COPERT_TEMPLATE_RULES']
    l_cat_euro_rules = export_vehicle_logic['L_CATEGORY_EURO_RULES']
    
    l_cat_euro_rules = validate_export_config(
        vehicle_class_config, motive_power_config, euro_class_aliases,
        euro_class_config, l_cat_euro_rules, copert_template_rules
    )

    anchor_years = sorted(mileage_changes)

    if start_year < anchor_years[0]:
        raise ValueError(f'start_year {start_year} is before the first acnhor {anchor_years[0]}')
    if end_year > anchor_years[-1]:
        raise ValueError(f'end_year {end_year} is after the last acnhor {anchor_years[-1]}')

    years = list(range(start_year, end_year + 1))

    if not any([
        export_csv,
        export_copert,
        export_diagnostics,
        export_enriched_ha,
        export_plot,
        export_cons_csv
    ]):
        logger.warning('All output switches are False.')
        logger.warning('Calculation will run, but nothing is exported or plotted')

    mileage_data = read_mileage_data(
        path=mileage_path,
        vehicle_class_config=vehicle_class_config,
        motive_power_config=motive_power_config
    )

    maximum_mileage_age = int(mileage_data['age'].max())

    base_costs = read_cost_data(path=base_cost_path, data_name='base cost data')
    scenario_costs = read_cost_data(path=scenario_cost_path, data_name='scenario cost data')

    logger.info('Reading base passenger-car fleet: %s', base_ha_path)
    base_ha_raw = pd.read_csv(base_ha_path, sep=';', low_memory=False)
    logger.info('Reading scenario passenger-car fleet: %s', scenario_ha_path)
    scenario_ha_raw = pd.read_csv(scenario_ha_path, sep=';', low_memory=False)
    logger.info('Reading truck fleet: %s', truck_fleet_path)
    truck_raw = pd.read_csv(truck_fleet_path, sep=';', low_memory=False)
    logger.info('Reading additional vehicle fleet: %s', other_fleet_path)
    other_raw = pd.read_csv(other_fleet_path, sep=';', low_memory=False)

    base_ha = prepare_ha_source(
        data=base_ha_raw,
        motive_power_config=motive_power_config,
        data_name='Base passenger car-fleet'
    )
    scenario_ha = prepare_ha_source(
        data=scenario_ha_raw,
        motive_power_config=motive_power_config,
        data_name='Scenario passenger car-fleet'
    )
    truck_fleet = prepare_truck_source(truck_raw)
    other_fleet = prepare_other_source(other_raw)

    logger.info('Creating passenger-car mileage scaler')

    scaler = create_mileage_scaler(
        df=base_ha,
        mileage_data=mileage_data,
        mileage_changes=mileage_changes,
        cost_df=base_costs,
        maximum_mileage_age=maximum_mileage_age
    )

    logger.info('Creting N1 van milaege scaler')

    van_scaler = create_van_mileage_scaler(
        other_fleet=other_fleet,
        mileage_data=mileage_data,
        vehicle_class_config=vehicle_class_config,
        years=years,
        base_year=start_year,
        maximum_mileage_age=maximum_mileage_age
    )

    logger.info('Creating annual base reference')

    base_reference = build_base_reference(
        base_fleet=base_ha,
        mileage_data=mileage_data,
        scaler=scaler,
        years=years,
        elasticity=elasticity,
        maximum_mileage_age=maximum_mileage_age
    )

    logger.info('Calculating scenario passenger-car fleet')

    enriched_ha, decomposition = build_scenario_fleet(
        scenario_fleet=scenario_ha,
        mileage_data=mileage_data,
        scenario_costs=scenario_costs,
        base_reference=base_reference,
        years=years,
        elasticity=elasticity,
        maximum_mileage_age=maximum_mileage_age
    )

    validate_scenario_totals(
        enriched_ha=enriched_ha,
        decomposition=decomposition
    )

    logger.info('Creating annual truck fleet')

    enriched_trucks = build_annual_truck_fleet(
        truck_fleet = truck_fleet,
        mileage_data = mileage_data,
        vehicle_class_config = vehicle_class_config,
        years = years,
        maximum_mileage_age = maximum_mileage_age
    )

    enriched_trucks = add_estimated_consumption(
        data = enriched_trucks,
        vehicle_type_column = 'vehicle_type',
        fuel_column='motive_power',
        euro_column='euro_standard',
        consumption_base=consumption_base,
        motive_power_config=motive_power_config,
        euro_class_aliases=euro_class_aliases,
        euro_class_config=euro_class_config,
        data_name='Truck consumption'
    )

    enriched_other_fleet, van_diagnostics = build_annual_other_fleet(
        other_fleet = other_fleet,
        mileage_data = mileage_data,
        vehicle_class_config = vehicle_class_config,
        years = years,
        van_scaler = van_scaler,
        maximum_mileage_age = maximum_mileage_age
    )

    enriched_other_fleet = add_estimated_consumption(
        data = enriched_other_fleet,
        vehicle_type_column = 'vehicle_type',
        fuel_column='dp',
        euro_column='euro_class',
        consumption_base=consumption_base,
        motive_power_config=motive_power_config,
        euro_class_aliases=euro_class_aliases,
        euro_class_config=euro_class_config,
        data_name='Additional vehicle consumption'
    )


    if export_diagnostics:
        base_reference_path = create_output_path(output_dir, 'base_reference.csv')
        decomposition_path = create_output_path(output_dir, 'mileage_decomp.csv')

        logger.info('Exporting base reference: %s', base_reference_path)
        base_reference.to_csv(base_reference_path, sep=';', index=False)

        logger.info('Exporting mileage decomposition: %s', decomposition_path)
        decomposition.to_csv(decomposition_path, sep=';', index=False)

        van_diagnostics_path = create_output_path(output_dir, 'van_mileage_diagnostics.csv')
        
        logger.info('Exporting N1 mileage diagnostics: %s', van_diagnostics_path)
        van_diagnostics.to_csv(van_diagnostics_path, sep=';', index=False)

    if export_enriched_ha:
        enriched_ha_path = create_output_path(output_dir, 'enriched_HA.csv')

        logger.info('Exporting enriched HA fleet: %s', enriched_ha_path)
        enriched_ha.to_csv(enriched_ha_path, sep=';', index=False)

    standard_export = None

    if export_csv:
        standard_export = create_standard_export(
            enriched_ha=enriched_ha,
            enriched_trucks=enriched_trucks,
            other_fleet=enriched_other_fleet,
            vehicle_class_config=vehicle_class_config
        )

        standard_csv_path = create_output_path(output_dir, 'mileage.csv')

        logger.info('Exporting standard mileage CSV: %s', standard_csv_path)
        standard_export.to_csv(standard_csv_path, sep=';', index=False)

        summary_xlsx_path = create_output_path(output_dir, 'summary.xlsx')
        logger.info('Exporting summary workbook: %s', summary_xlsx_path)
        export_summary_excel(standard_export=standard_export, output_path=summary_xlsx_path)

    consumption_export = None
    if export_cons_csv:
        consumption_export = create_consumption_export(
            enriched_ha=enriched_ha,
            enriched_trucks=enriched_trucks,
            enriched_other_fleet=enriched_other_fleet,
            vehicle_class_config=vehicle_class_config
        )

        cons_csv_path = create_output_path(output_dir, 'consumption.csv')
        
        logger.info('Exporting standard consumption data CSV: %s', cons_csv_path)
        consumption_export.to_csv(cons_csv_path, sep=';', index=False)


    copert_tables = None
    copert_template = None

    if export_copert:
        copert_template = read_copert_template(copert_template_path)

        copert_tables = create_copert_tables(
            enriched_ha=enriched_ha,
            enriched_trucks=enriched_trucks,
            enriched_other_fleet=enriched_other_fleet,
            copert_template=copert_template,
            years=years,
            vehicle_class_config=vehicle_class_config,
            motive_power_config=motive_power_config,
            euro_class_aliases=euro_class_aliases,
            euro_class_config=euro_class_config,
            l_cat_euro_rules=l_cat_euro_rules,
            copert_template_rules=copert_template_rules
        )

        copert_path = create_output_path(output_dir, 'COPERT.xlsx')

        logger.info('Exporting COPERT workbook: %s', copert_path)

        with pd.ExcelWriter(copert_path, engine='openpyxl') as writer:
            copert_tables['stock'].to_excel(writer, sheet_name='STOCK', index=False)
            copert_tables['stock_extra'].to_excel(writer, sheet_name='STOCK_EXTRA', index=False)
            copert_tables['mean_activity'].to_excel(writer, sheet_name='MEAN_ACTIVITY', index=False)
            copert_tables['mean_activity_extra'].to_excel(writer, sheet_name='MEAN_ACTIVITY_EXTRA', index=False)
            copert_tables['total_activity'].to_excel(writer, sheet_name='TOTAL_ACTIVITY', index=False)
            copert_tables['total_activity_extra'].to_excel(writer, sheet_name='TOTAL_ACTIVITY_EXTRA', index=False)
        
                
    if export_plot:
        import matplotlib.pyplot as plt

        plot_path = create_output_path(output_dir, 'scenario_decomposition.png')
        logger.info('Exporting scenario decomposition plot: %s', plot_path)

        figure, _ = plot_scenario_decomposition(s_res=decomposition)
        figure.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close(figure)

    logger.info('All requested calculations and exports completed')

    return {
        'base_reference': base_reference,
        'decomposition': decomposition,
        'ha_fleet': enriched_ha,
        'truck_fleet': enriched_trucks,
        'van_diagnostics': van_diagnostics,
        'standard_export': standard_export,
        'consumption_export': consumption_export,
        'copert_tables': copert_tables,
        'scaler': scaler,
        'van_scaler': van_scaler,
        'enriched_other_fleet': enriched_other_fleet
    }



