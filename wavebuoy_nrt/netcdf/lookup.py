import os
import logging
from datetime import datetime, timedelta, timezone
from dateutil.relativedelta import relativedelta
from typing import Union, List

import pandas as pd
import numpy as np
import xarray as xr
import glob
import re
from dotenv import load_dotenv

from wavebuoy_nrt.config.config import NC_FILE_NAME_TEMPLATE, NC_SPECTRAL_FILE_NAME_TEMPLATE

GENERAL_LOGGER = logging.getLogger("general_logger")
SITE_LOGGER = logging.getLogger("site_logger")

load_dotenv()

# Pilbara Ports Authority (OMC-processed) sites are listed internally with a "PPA" suffix
# (e.g. "DampierPPA"); the suffix is dropped from netcdf products. For these sites only,
# the station tokens below are kept whole instead of being split by the digit rule
# (e.g. "PORT-HEDLAND-B15", not "PORT-HEDLAND-B-15").
PPA_SITE_SUFFIX = "PPA"
PPA_UNSPLIT_TOKENS = ("B15", "C02", "CO2")


def _format_camel_case_site_id(site_id: str) -> str:
    site_id = re.sub(r'([a-z])([A-Z])', r'\1-\2', site_id)   # lower→UPPER boundary
    site_id = re.sub(r'([A-Za-z])(\d+)', r'\1-\2', site_id)
    return site_id.upper()


def format_site_id_to_filename(site_id: str) -> str:
    """
    Convert an internal site id (buoys_metadata index) to the site id used in netcdf
    products (file names and the site_name attribute).

    - Non-PPA sites: unchanged behaviour (e.g. "TorbayInshore" -> "TORBAY-INSHORE").
    - PPA sites: suffix removed and B15/C02/CO2 kept whole
      (e.g. "DampierPPA" -> "DAMPIER", "PortHedlandB15PPA" -> "PORT-HEDLAND-B15").
    """
    if not site_id.endswith(PPA_SITE_SUFFIX):
        return _format_camel_case_site_id(site_id)

    base = site_id.removesuffix(PPA_SITE_SUFFIX)
    for token in PPA_UNSPLIT_TOKENS:
        if base.endswith(token):
            return f"{_format_camel_case_site_id(base.removesuffix(token))}-{token}"

    return _format_camel_case_site_id(base)


class NetCDFFileHandler():
    """
    Class used to handle NetCDF files.
    """

    WAVE_COLS = ['WSSH', 'WPPE', 'WPFM', 'WPDI', 'WPDS', 'SSWMD', 'WMDS', 'WMXH', 'WAVE_quality_control']
    TEMP_COLS = ["TEMP","TEMP_quality_control"]
    
    def __init__(self):
        pass

    def generate_filename(self, site_id: str, institution: str,date_time_month: datetime) -> str:
        """
        Generates an IMOS-compliant wave buoy data file name given a site ID and a datetime.

        PARAMETERS:
        ----------
        site_id : str
            The identifier for the wave buoy site.
        
        date_time_month : datetime
            A datetime object representing the month for which the data is being generated. Must always be composed of the 1st of the month.

        RETURNS:
        -------
        str
            A string representing the generated IMOS-compliant filename in the format:
            '{IMOS/UNIVERSITY}_{YYYYMMDD}_{site_id}_RT_WAVE-PARAMETERS_monthly.nc'
        """
        if date_time_month.day != 1:
            raise ValueError("Provide a datetime of the 1st of the desired month.")

        site_id = site_id.upper()

        date_time_month_str = date_time_month.strftime("%Y%m%d")
        return NC_FILE_NAME_TEMPLATE.format(date_time_month=date_time_month_str,
                                            site_id=site_id+2,
                                            operating_institution=institution)

    def lookup_netcdf_files_needed(self, 
                            deployment_metadata: pd.DataFrame,
                            regional_metadata: pd.DataFrame,
                            site_id: str, 
                            latest_available_datetime: datetime,
                            #minimum_datetime_recursion:datetime=datetime(2020,1,1), # This should be less than the minimum Datetime of the first spotter we ever deployed
                            incoming_path: str,
                            window: int=24,
                            window_unit: str="hours",
                            data_type: str = "bulk") -> str:
            
        window_start_date = self.generate_window_start_time(latest_available_datetime=latest_available_datetime,
                                                                window=window,
                                                                window_unit=window_unit)
        monthly_daterange = self._generate_monthly_daterange(start_date=window_start_date,
                                                            end_date=latest_available_datetime)
        
        operating_institution = self._get_operating_institution(deployment_metadata=deployment_metadata,
                                                                regional_metadata=regional_metadata)
        
        if data_type == "bulk":
            file_name_template = NC_FILE_NAME_TEMPLATE
        elif data_type == "spectral":
            file_name_template = NC_SPECTRAL_FILE_NAME_TEMPLATE
        else:
            error = "Please select a valid data type: 'bulk' or 'spectral'"
            SITE_LOGGER.error(error)
            raise TypeError(error)

        site_name, _ = self._check_drifter(site_id)

        # use the (possibly drifter-converted) name so it matches the file names the writer produces
        site_name = self._format_site_id_to_filename(site_id=site_name)

        nc_file_paths_needed = []

        for month in monthly_daterange:
            nc_file_name = file_name_template.format(operating_institution=operating_institution,# Temporary data
                                                monthly_datetime=month.strftime("%Y%m%d"),
                                                site_id=site_name.replace("_","").upper())
            site_id_processed = site_id.replace("_","")
            nc_file_path = os.path.join(incoming_path, "sites", site_id_processed, nc_file_name)
            nc_file_paths_needed.append(nc_file_path)

        return nc_file_paths_needed

    def _check_drifter(self, site_id:str) -> str:
        
        site_lower = site_id.lower()
        if "drift" not in site_lower:
            return site_id, False

        match = re.match(r"^TIDE_SouthAfricaDrifting(\d+)$", site_id)
        if match:
            number = match.group(1)
            return f"UWA-Drifter-{number}", True

        return site_id, True

    def generate_window_start_time(self,
                                       latest_available_datetime: datetime, 
                                       window: int, 
                                       window_unit: str="hours"):
        kwargs = {window_unit:window}
        return latest_available_datetime - relativedelta(**kwargs)
    
    def _generate_monthly_daterange(self, start_date: datetime, end_date: datetime):
        
        monthly_daterange = pd.date_range(start_date, end_date, freq="MS")
        
        window_start_date_str = (start_date
                                .replace(day=1)
                                .date()
                                .strftime("%Y-%m-%d"))

        if window_start_date_str not in monthly_daterange:
                monthly_daterange = monthly_daterange.insert(item=window_start_date_str, loc=0)

        return monthly_daterange    

    def _get_operating_institution(self, deployment_metadata: pd.DataFrame, regional_metadata: pd.DataFrame) -> str:
        operating_institution = deployment_metadata.loc["Operating institution","metadata_wave_buoy"]
        if "IMOS" in operating_institution:
            return "IMOS_COASTAL-WAVE-BUOYS"
        elif "IMOS" not in operating_institution:
            try:
                # operating_institution = OPERATING_INSTITUTIONS[operating_institution]
                return (regional_metadata
                        .loc[regional_metadata["operating_institution"] == operating_institution,"operating_institution_nc_preffix"]
                        .values[0]
                    )


            except:
                raise ValueError(f"{operating_institution} not valid. Please make sure the operating institution code is valid in the deployment metadata file")

    def _format_site_id_to_filename(self, site_id: str) -> str:
        return format_site_id_to_filename(site_id)

    def get_available_nc_files(self, 
                               files_path: str, 
                               deployment_metadata: pd.DataFrame, 
                               site_id: str, 
                               parameters_type: str = "bulk") -> list:
        # operating_institution = self._get_operating_institution(deployment_metadata=deployment_metadata)
        # nc_file_filter = NC_FILE_NAME_TEMPLATE.format(operating_institution=operating_institution,# Temporary data
        #                                             monthly_datetime="*",
        #                                             site_id=site_id.upper())
        
        site_name_folder = site_id.replace("_","")
        site_name_processed = self._format_site_id_to_filename(site_id)

        if parameters_type == "bulk":
            nc_file_filter = f"*_RT_WAVE-PARAMETERS*.nc"
        elif parameters_type == "spectral":
            nc_file_filter = f"*_RT_WAVE-SPECTRA*.nc"
        else:
            error = "Please select a valid data type: 'bulk' or 'spectral'"
            SITE_LOGGER.error(error)
            raise TypeError(error)

        sites_path = os.path.join(files_path, "sites")
        if not os.path.exists(sites_path):
            os.mkdir(sites_path)

        nc_file_path = os.path.join(sites_path, site_name_folder)
        if not os.path.exists(nc_file_path):
            os.mkdir(nc_file_path)

        return glob.glob(os.path.join(nc_file_path, nc_file_filter))
    
    def get_latest_nc_file_available(self, files_path: str,deployment_metadata: pd.DataFrame, site_id:str, parameters_type: str = "bulk") -> str:
        
        available_nc_files = self.get_available_nc_files(deployment_metadata=deployment_metadata,
                                                          site_id=site_id,
                                                          files_path=files_path,
                                                          parameters_type=parameters_type)
        date_pattern = re.compile(r"_(\d{8})_")
        most_recent_file_path = max(available_nc_files, key=lambda x: int(date_pattern.search(x).group(1)))

        return most_recent_file_path

    def get_latest_processed_time(self, nc_file_path: str) -> datetime:
        
        with xr.open_dataset(nc_file_path) as ds:
            latest_time = pd.to_datetime(
                ds["TIME"].max().values
            )

        return latest_time.to_pydatetime().replace(tzinfo=timezone.utc)


    def get_earliest_nc_file_available(self, files_path: str,deployment_metadata: pd.DataFrame, site_id:str, parameters_type: str = "bulk") -> str:

        available_nc_files = self.get_available_nc_files(deployment_metadata=deployment_metadata,
                                                          site_id=site_id,
                                                          files_path=files_path,
                                                          parameters_type=parameters_type)
        date_pattern = re.compile(r"_(\d{8})_")
        earliest_file_path = min(available_nc_files, key=lambda x: int(date_pattern.search(x).group(1)))

        return earliest_file_path

    def get_earliest_processed_time(self, nc_file_path: str) -> datetime:
        
        with xr.open_dataset(nc_file_path) as ds:
            earliest_time = pd.to_datetime(
                ds["TIME"].min().values
            )

        return earliest_time.to_pydatetime().replace(tzinfo=timezone.utc)

    def check_nc_files_needed_available(self, nc_files_needed: list, nc_files_available: list):
        
        check = [file in nc_files_available for file in nc_files_needed]
        nc_file_paths = [file for file in nc_files_needed if file in nc_files_available]

        if all(check) or any(check):
            availability_check = True
        elif not all(check):
            availability_check = False
            
        return availability_check, nc_file_paths 
        
    def load_datasets(self, nc_file_paths: Union[List[str], str, None], flag_previous_new: str = False, parameters_type: str = "bulk"):
        """
        Load previously processed nc files.

        Always returns the same shape for a given parameters_type, even when there is nothing to load:
            bulk     -> (waves: pd.DataFrame, temp: pd.DataFrame)
            spectral -> pd.DataFrame
        nc_file_paths can be a single path, a list of paths, or None/empty.
        """

        if parameters_type not in ("bulk", "spectral"):
            raise ValueError(f"Invalid parameters_type '{parameters_type}'. Choose 'bulk' or 'spectral'.")

        if isinstance(nc_file_paths, str):
            nc_file_paths = [nc_file_paths]

        if not nc_file_paths:
            if parameters_type == "bulk":
                return pd.DataFrame(), pd.DataFrame()
            return pd.DataFrame()

        if isinstance(nc_file_paths, list):

            if parameters_type == "bulk":
            
                waves_global = pd.DataFrame([])
                temp_global = pd.DataFrame([])
                
                for nc_file in nc_file_paths:
                    ds = xr.open_dataset(nc_file, engine="netcdf4")
                    
                    wave_cols = [col for col in self.WAVE_COLS if col in ds.variables]
                    
                    waves_dataframe = ds[wave_cols].to_dataframe().reset_index()
                    waves_global = pd.concat([waves_global, waves_dataframe])
                    
                    if "TEMP" in list(ds.variables):
                        temp_dataframe = ds[self.TEMP_COLS].to_dataframe().reset_index()
                        temp_global = pd.concat([temp_global, temp_dataframe])

                return waves_global, temp_global
        
            elif parameters_type == "spectral":
                    
                global_dataframe = pd.DataFrame([])
                for nc_file in nc_file_paths:
                    dataframe = (xr.open_dataset(nc_file, engine="netcdf4")
                                .to_dataframe()
                                .reset_index())
                    global_dataframe = pd.concat([global_dataframe,dataframe])

                return self._pivot_previous_spectral(global_dataframe)

    def _pivot_previous_spectral(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        
        return dataframe.drop_duplicates().groupby("TIME").agg({
                                        "FREQUENCY": list,
                                        "A1": list,
                                        "B1": list,
                                        "A2": list,
                                        "B2": list,
                                        "ENERGY": list,
                                        "timeSeries": "first",
                                        "LATITUDE": "first",
                                        "LONGITUDE": "first",
                                    }).reset_index()

    def get_site_ids(self, buoys_metadata: pd.DataFrame) -> list:
        return buoys_metadata.name.list()

    def _validade_site_id(self, site_id: str, site_ids: list) -> bool:
        if site_id in site_ids:
            return True
        else:
            return False


    # def check_period(self, 
    #                 window: timedelta,
    #                 nc_dataset: xr.Dataset,
    #                 latest_available_datetime: datetime,
    #                 latest_processed_datetime: datetime):
        
    #     min_datetime = datetime.fromtimestamp(nc_dataset["TIME"].min().values.astype('datetime64[s]').astype(int))
        
    #     if (latest_processed_datetime - min_datetime) > window:
    #         print("Enough data points to be processed.")
    #         return True 
    #     else:
    #         print("NC File does not have enough data points to be processed.")
    #         return False


    # def get_latest_processed_datetime(self, nc_dataset:xr.Dataset):
    #     return datetime.fromtimestamp(
    #                                 (nc_dataset["TIME"]
    #                                  .max()
    #                                  .values
    #                                  .astype('datetime64[s]')
    #                                  .astype(int))
    #                                 )

    # def lookup_netcdf_files1(self, 
    #                         institution:str,
    #                         site_id:str, 
    #                         latest_available_datetime:datetime,
    #                         minimum_datetime_recursion:datetime=datetime(2020,1,1), # This should be less than the minimum Datetime of the first spotter we ever deployed
    #                         window:timedelta=timedelta(hours=24)) -> str:

        
    #     if latest_available_datetime < minimum_datetime_recursion:
    #         print(f"""No stored data from {minimum_datetime_recursion}.
    #               Considering {site_id} as a new site (i.e. New NetCDF created for {latest_available_datetime.year}-{latest_available_datetime.month}).
    #               """)
    #         return

    #     # nc_file_datetime = latest_available_datetime.replace(day=1).strftime("%Y%m%d") 
    #     year = latest_available_datetime.year  
    #     month = latest_available_datetime.month
    #     nc_file_name = NC_FILE_NAME_TEMPLATE.format(institution=REGION_TO_INSTITUTION[institution],# Temporary data
    #                                                 year=year,
    #                                                 month=month,
    #                                                 site_id=site_id.upper())
    #     nc_file_path = os.path.join(FILES_OUTPUT_PATH, nc_file_name)

    #     if os.path.isfile(nc_file_path):
    #         self.nc_file_paths_to_process.append(nc_file_path)
    #         nc_dataset = xr.open_dataset(nc_file_path)
            
    #         if self.latest_processed_datetime is None:
    #             latest_processed_datetime = self.get_latest_processed_date_time(nc_dataset)
        
    #         period_enough = self.check_period(window=window,
    #                                           nc_dataset=nc_dataset,
    #                                           latest_available_datetime=latest_available_datetime,
    #                                           latest_processed_datetime=latest_processed_datetime)
            
    #         if not period_enough:
    #             self.lookup_netcdf_files(institution=institution,
    #                                     site_id=site_id,
    #                                     latest_available_datetime=latest_available_datetime-timedelta(days=30)
    #                                         )
            
    #         return self.nc_file_paths_list 
        
    #     else:
    #         print(f"{nc_file_path} does not exist. Probably first data point of the month.")
    #         return self.lookup_netcdf_files(institution=institution,
    #                                 site_id=site_id,
    #                                 latest_available_datetime=latest_available_datetime-timedelta(days=30)
    #                                     )       

    # def netcdf_loader(self, nc_file_path:str):
    #     return xr.open_dataset(nc_file_path)

    # def _check_nc_files_exist(self, nc_file_paths_to_process: list) -> list:
        
    #     # Check for all files (best/expected scenario)
    #     if all([os.path.exists(f) for f in nc_file_paths_to_process]):
    #         return True
        
    #     # Check what files are missing
    #     else:
    #         missing_files = []
    #         for file in nc_file_paths_to_process:
    #             if not os.path.exists(file):
    #                 print("File exists")
    #                 missing_files.append(file)

    #         return missing_files