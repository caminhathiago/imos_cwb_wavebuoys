import pandas as pd

from wavebuoy_nrt.config.config import (
    AODN_COLUMNS_TEMPLATE,
    AODN_SPECTRAL_COLUMNS_TEMPLATE,
)

def get_time_col_name(data: pd.DataFrame) -> str:
    return [col for col in data.columns if col.lower() == "time" or col.lower() == "timestamp"][0]

def combine_previous_new(
    previous_data: pd.DataFrame, new_data: pd.DataFrame
) -> pd.DataFrame:

    if previous_data is None or previous_data.empty:
        return new_data

    combined_data = pd.concat([previous_data, new_data], axis=0)
    # keep the newly extracted record on overlapping timestamps so OMC revisions are picked up
    combined_data = (
        combined_data.drop_duplicates(subset="TIME", keep="last")
        .sort_values("TIME")
        .reset_index(drop=True)
    )

    return combined_data


def convert_to_datetime(data: pd.DataFrame) -> pd.DataFrame:
    
    time_col_name = get_time_col_name(data)
    
    data["TIME"] = pd.to_datetime(data[time_col_name], utc=True).dt.tz_localize(
        None
    )  # making sure to generate tz naive times following AODN previous data and templates
    
    if time_col_name != "TIME":
        data = data.drop(columns=[time_col_name])

    data = data.sort_values("TIME")

    return data


def create_timeseries_aodn_column(data: pd.DataFrame) -> pd.DataFrame:
    data["timeSeries"] = float(1)
    return data


def conform_columns_names_aodn(
    data: pd.DataFrame,
    parameters_type: str = "bulk"
) -> pd.DataFrame:

    if parameters_type == "bulk":
        columns_template = AODN_COLUMNS_TEMPLATE
    elif parameters_type == "spectral":
        columns_template = AODN_SPECTRAL_COLUMNS_TEMPLATE

    rename_dict = {k: v for k, v in columns_template.items() if v != ""}
    return data.rename(columns=rename_dict)

def drop_unwanted_parameters(data: pd.DataFrame, parameters_type: str = "bulk") -> pd.DataFrame:
    
    if parameters_type == "bulk":
            columns_template = AODN_COLUMNS_TEMPLATE
    elif parameters_type == "spectral":
        columns_template = AODN_SPECTRAL_COLUMNS_TEMPLATE
    
    unwanted_parameters = [k for k, v in columns_template.items() if v == ""]
    
    return data.drop(columns=unwanted_parameters, errors="ignore")

def create_latlon_column(data: pd.DataFrame, site_buoys_metadata: pd.DataFrame) -> pd.DataFrame:
    # Implementation for creating latitude and longitude columns
    
    data['LATITUDE'] = site_buoys_metadata['DeployLat']
    data['LONGITUDE'] = site_buoys_metadata['DeployLon']
    
    return data

def create_processing_source_column(data: pd.DataFrame, source: str="omc") -> pd.DataFrame:
    """
    Dummy implementation for creating a processing source to leverage existing
    netcdf dataset generation functions.
    
    """
    data["processing_source"] = source
    return data

def drop_duplicates(data: pd.DataFrame, subset: str = "TIME") -> pd.DataFrame:
    return data.drop_duplicates(subset=subset)