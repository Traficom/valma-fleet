import pandas as pd
import numpy as np
import logging
import shutil
from functions.common import *

logger = logging.getLogger(__name__)

def list_other_vehicle_additions(y: int, euro: dict, data: dict, g:str, bev_share: float | None = None, ev_first_year: int = 2020) -> pd.DataFrame:
    annual_new = data['annual_new']
    bev_levels = data['bev_levels']
    age_divs = data['statistical_age_div_not_new']
    dp_divs = data['statistical_dp_div_not_diesel']

    fallback_group = 'Other'
    bev_cfg = bev_levels.get(g, bev_levels[fallback_group])
    age_import_shares = age_divs.get(g, age_divs[fallback_group])
    non_diesel_shares = dp_divs.get(g, dp_divs[fallback_group])

    if bev_share is None:
        S_adoption = calculate_s_curve_share(year=y, k=bev_cfg['S_K'], midpoint=bev_cfg['S_MIDPOINT'])
    else:
        S_adoption = float(np.clip(bev_share, 0.0, 1.0))

    total_target = int(annual_new[g])

    age_import_shares = {int(age): float(share) for age, share in age_import_shares.items()}
    non_diesel_shares = {dp: (float(values['2025_start']) + min((y-2025), 2040) * float(values['annual_change']))
                         for dp, values in non_diesel_shares.items()}
    age_counts = allocate_integer_counts(total=total_target, shares=age_import_shares, remainder_name=0)

    ev_counts_by_age = {}

    for age, age_total in age_counts.items():
        if age_total <= 0:
            continue

        commissioning_year = y - age

        if commissioning_year < ev_first_year:
            ev_counts_by_age[age] = 0
            continue

        if age == 0:
            ev_count = int(np.ceil(age_total * S_adoption))
        else:
            ev_count = int(np.rint(age_total * S_adoption))

        ev_counts_by_age[age] = min(max(ev_count, 0), age_total)

    additions = []

    for age, age_total in sorted(age_counts.items()):
        commissioning_year = y - age

        ev_count = ev_counts_by_age.get(age, 0)
        non_ev_count = age_total - ev_count

        dp_counts = allocate_integer_counts(
            total=non_ev_count,
            shares=non_diesel_shares,
            remainder_name='Diesel'
        )

        if ev_count > 0:
            dp_counts['EV'] = dp_counts.get('EV', 0) + ev_count

        if euro:
            euro_classes = euro.get(str(commissioning_year), {'Unknown': 1.0})
        else:
            euro_classes = {'Not Defined': 1.0}

        for dp_type, dp_count in dp_counts.items():
            if dp_count <= 0:
                continue    

            euro_counts = allocate_integer_counts(
                total=dp_count,
                shares=euro_classes
            )

            for euro_class, count in euro_counts.items():
                if count <= 0:
                    continue

                additions.append({
                    'logic': g,
                    'count': count,
                    'dp': dp_type,
                    'euro_class': euro_class,
                    'import': int(age > 0),
                    'kayttoonottovuosi': commissioning_year,
                    'entry': y,
                    'age_end_of_year': age,
                    'grandfathered_removal': False,
                    'model_generated': True
                })

    output_columns = [
        'logic',
        'count',
        'dp',
        'euro_class',
        'import',
        'kayttoonottovuosi',
        'entry',
        'age_end_of_year',
        'grandfathered_removal',
        'model_generated' 
    ]

    to_add = pd.DataFrame(additions, columns=output_columns)
    if to_add.empty:
        return to_add.drop(columns=['count'])

    return to_add.loc[to_add.index.repeat(to_add['count'])].reset_index(drop=True).drop(columns=['count'])

def calculate_s_curve_share(year: int, k: float, midpoint: int) -> float:
    return float(1 / (1 + np.exp(-k * (year - midpoint))))

def calculate_co2_from_bev_share(bev_share: float, non_ev_est: float, bev_co2: float = 0.0) -> float:
    return (bev_share * bev_co2 + (1 - bev_share) * non_ev_est)

def validate_new_vehicle_co2(
        additions: pd.DataFrame,
        target_year: int,
        target_level: float,
        non_ev_est: float,
        ev_label: str = 'EV'
) -> tuple[bool, float, float, int]:
    new_vehicles = additions.loc[
        (additions['entry'] == target_year) &
        (additions['import'] == 0)
    ]
    
    if new_vehicles.empty:
        raise ValueError(f'No new vehicles found for CO2_validation in {target_year}')

    bev_share = new_vehicles['dp'].eq(ev_label).mean()
    actual_co2 = calculate_co2_from_bev_share(bev_share=bev_share, non_ev_est=non_ev_est)
    passed = actual_co2 <= target_level + 1e-9

    return passed, float(actual_co2), bev_share, len(new_vehicles)

def base_bev_share(year: int, bev_cfg: dict) -> float:
    return float(1 / (1 + np.exp(-bev_cfg['S_K'] * (year - bev_cfg['S_MIDPOINT']))))

def required_bev_share(target_level: float, non_ev_est: float) -> float:
    if non_ev_est <= 0:
        raise ValueError('Negative non_ev_est set!')

    return float(np.clip(1 - target_level / non_ev_est, 0.0, 1.0))


def adjusted_bev_share(year: int, bev_cfg: dict, co2_targets: list[dict] | None, acceleration_years: int = 3) -> tuple[float, list[int]]:
    share = base_bev_share(year, bev_cfg)
    adapted_targets = []

    if not co2_targets:
        return share, adapted_targets
    
    targets = sorted(co2_targets, key=lambda target: target['year'])

    previous_target_share = 0.0

    for target in targets:
        target_year = int(target['year'])
        target_share = required_bev_share(
            target_level=float(target['level']),
            non_ev_est=float(target['non_ev_est'])
        )

        target_share = max(target_share, previous_target_share)
        acceleration_start = target_year - acceleration_years

        existing_target_share, _ = adjusted_bev_share(
            year=target_year,
            bev_cfg=bev_cfg,
            co2_targets=[
                earlier_target for earlier_target in targets
                if earlier_target['year'] < target_year
            ],
            acceleration_years = acceleration_years
        )

        if existing_target_share + 1e-12 < target_share:
            adapted_targets.append(target_year)

            if acceleration_start < year <= target_year:
                start_share, _ = adjusted_bev_share(
                    year=acceleration_start,
                    bev_cfg=bev_cfg,
                    co2_targets=[
                        earlier_target for earlier_target in targets
                        if earlier_target['year'] < target_year
                    ],
                    acceleration_years=acceleration_years
                )

                progress = (year - acceleration_start) / acceleration_years
                accelerated_share = start_share + progress * (target_share - start_share)
                share = max(share, accelerated_share)

            elif year > target_year:
                share = max(share, target_share)

        previous_target_share = max(previous_target_share, target_share)

    return float(np.clip(share, 0.0, 1.0)), adapted_targets

def create_bev_share_trajectory(
    start_year: int,
    end_year: int,
    bev_cfg: dict,
    co2_targets: list[dict] | None,
    acceleration_years: int = 3,
) -> tuple[dict[int, float], list[dict]]:
    """
    Create a BEV-share trajectory and adjust it sequentially
    to meet all CO2 targets.
    """
    shares = {
        year: base_bev_share(year, bev_cfg)
        for year in range(start_year, end_year + 1)
    }

    adaptations = []

    if not co2_targets:
        return shares, adaptations

    targets = sorted(co2_targets, key=lambda target: target["year"])
    previous_required_share = 0.0

    for target in targets:
        target_year = int(target["year"])

        if target_year not in shares:
            raise ValueError(
                f"CO2 target year {target_year} is outside "
                f"the simulation period {start_year}-{end_year}."
            )

        required_share = required_bev_share(
            target_level=float(target["level"]),
            non_ev_est=float(target["non_ev_est"]),
        )

        required_share = max(required_share, previous_required_share)

        original_target_share = shares[target_year]

        if original_target_share + 1e-12 < required_share:
            acceleration_start = max(
                start_year,
                target_year - acceleration_years,
            )

            start_share = shares[acceleration_start]

            for year in range(acceleration_start + 1, target_year + 1):
                progress = (
                    (year - acceleration_start)
                    / (target_year - acceleration_start)
                )

                accelerated_share = (
                    start_share
                    + progress * (required_share - start_share)
                )

                shares[year] = max(
                    shares[year],
                    accelerated_share,
                )

            # Do not allow the share to fall below the achieved target.
            for year in range(target_year + 1, end_year + 1):
                shares[year] = max(
                    shares[year],
                    shares[year - 1],
                    required_share,
                )

            adaptations.append({
                "year": target_year,
                "original_share": original_target_share,
                "required_share": required_share,
                "adjusted_share": shares[target_year],
            })

        previous_required_share = max(
            previous_required_share,
            required_share,
        )

    return shares, adaptations