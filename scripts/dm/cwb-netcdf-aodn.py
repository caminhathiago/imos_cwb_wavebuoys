import os
import json
import sys
from datetime import datetime

import numpy as np
from netCDF4 import Dataset
import pandas as pd
from dotenv import load_dotenv
import glob

from wavebuoy_nrt.ftp.ftp import ncPusher
from wavebuoy_nrt.utils import args_pushing, IMOSLogging
# from wavebuoy_nrt.netcdf.validation import ncValidator
# from wavebuoy_nrt.alerts.email import Email
# from wavebuoy_nrt.wavebuoy import WaveBuoy

load_dotenv()

def check_time_monotoniciy(dataset, logger) -> None:

    import numpy as np

    errors = []

    time_variables = [var for var in list(dataset.variables) if "TIME" in var]

    test_vars_map = {
    "ZDIS": ("LONGITUDE", "LATITUDE"),
    "WSSH": ("WSSH", "WPPE"),
    "ENERGY": ("ENERGY", "A1"),
    }

    # Find which key is present in the dataset
    test_vars = next(
        (vars_ for key, vars_ in test_vars_map.items()
         if key in dataset.variables),
        ()
    )

    if not test_vars:
        raise KeyError(f"None of {tuple(test_vars_map)} found in dataset variables")

    max_reported = 20

    for time_var in time_variables:

        time_var_obj = dataset.variables[time_var]
        time_data = time_var_obj[:].data
        time_dims = time_var_obj.dimensions

        # only report variables that share this time variable's dimension
        # (e.g. LATITUDE lives on TIME_LOCATION, not on the displacements TIME)
        test_data = [(test_var, dataset.variables[test_var][:].data)
                     for test_var in test_vars
                     if dataset.variables[test_var].dimensions == time_dims]
        if time_var == "TIME_TEMP" and "TEMP" in dataset.variables:
            test_data = [("TEMP", dataset.variables["TEMP"][:].data)]

        diff = np.diff(time_data)
        if np.all(diff > 0):
            logger.info(f"{time_var} monotonic increasing (whole) - PASS")

        else:
            bad_idx = np.where(diff <= 0)[0]
            n_dups = int(np.sum(diff == 0))
            n_back = int(np.sum(diff < 0))
            logger.info(f"{time_var} monotonic increasing (whole) - FAIL "
                        f"({n_dups} duplicate timestamps, {n_back} backward steps)")

            try:
                from netCDF4 import num2date
                units = time_var_obj.units
                calendar = getattr(time_var_obj, "calendar", "standard")
                to_str = lambda v: str(num2date(v, units, calendar))
            except Exception:
                to_str = lambda v: str(v)

            for i in bad_idx[:max_reported]:
                for j in (i, i + 1):
                    info_text = f"{j} - {to_str(time_data[j])}"
                    for name, values in test_data:
                        info_text += f" - {name}: {values[j]}"
                    logger.info(info_text)
                logger.info("---")

            if len(bad_idx) > max_reported:
                logger.info(f"... {len(bad_idx) - max_reported} more non-increasing steps not shown")

            errors.append(time_var)

    if errors:    
        raise ValueError(f"{errors} variables are not monotonically increasing")

def main():

    vargs = args_pushing()
    
    imos_logging = IMOSLogging() 
    log_file = os.path.join(vargs.incoming_path, "logs", f"{datetime.now().strftime('%Y%m%dT%H%M%S')}_aodn_ftp_push.log")
    LOGGER = imos_logging.logging_start(logger_name=f"aodn_ftp_push_logger", logging_filepath=log_file)

    LOGGER.info(f"Uploader script started".upper())

    
    buoys_to_proc = pd.read_csv(os.path.join(vargs.incoming_path, "delayed_mode_buoys_to_process.csv"))

    BASE_PATH = vargs.incoming_path

    for row, dep in buoys_to_proc.iterrows():

        
        if dep['aodn_ready'] != 1:
            continue

        log_file_dep = os.path.join(vargs.incoming_path, f"{dep['region']}waves", dep["datapath"], "processed_py", "logs", f"{datetime.now().strftime('%Y%m%dT%H%M%S')}_aodn_ftp_push.log")
        DEP_LOGGER = imos_logging.logging_start(logger_name=f"aodn_ftp_push_logger_dep", logging_filepath=log_file_dep)

        dep_handler = DEP_LOGGER.handlers[0]
        LOGGER.addHandler(dep_handler)  

        LOGGER.info(f"DEP_ID: {dep['dep_id']} - processing started")

        LOGGER.info(f"="*250)
        LOGGER.info(f"DEP_ID: {dep['dep_id']} - {dep['datapath']}")

        try:
            
            # GRABBING FILE PATHS --------------------------
            patterns = [
                "*DM_WAVE-PARAMETERS*",
                "*DM_WAVE-SPECTRA*",
                "*DM_WAVE-RAW*",
            ]

            files_to_push = []

            files_path = os.path.join(BASE_PATH, f"{dep["region"]}waves", dep["datapath"], "processed_py")

            for p in patterns:
                files_to_push.extend(
                    glob.glob(os.path.join(files_path, p))
                )

            files_to_push = list(set(files_to_push))

            # STABLISHING CONNECTION ------------------------

            ncp = ncPusher(host=os.getenv("FTP_HOST"),
                        user=os.getenv("FTP_USER"),
                        password=os.getenv("FTP_PASSWORD"))
            LOGGER.info("successfully connected with FTP server")

            working_dir = "wave"
            ncp.change_dir(working_dir)
            LOGGER.info(f"FTP working dir changed to '/{working_dir}'")

            ncp._secure_data_connection()

            for file in files_to_push:
                LOGGER.info(f"-"*15)
                LOGGER.info(f"DEP_ID: {dep['dep_id']} - {os.path.basename(file)}")

                try: 
                    
                    with Dataset(file) as ds:
                        LOGGER.info("valid netcdf format")
                        
                        # Check WATCH_CIRCLE_flag dtypes -------
                        if not "RAW-DISPLACEMENTS" in file:

                            flag_values = np.asarray(ds["WATCH_CIRCLE_flag"].flag_values)
                            
                            if flag_values.dtype != np.int8:
                                raise TypeError(f"WATCH_CIRCLE_flag flag_values attribute is of type {type(ds["WATCH_CIRCLE_flag"].flag_values[0])}, expected numpy.int8")

                            if ds["WATCH_CIRCLE_flag"].dtype != np.int8:
                                raise TypeError(f"WATCH_CIRCLE_flag data is of type {ds["WATCH_CIRCLE_flag"].dtype}, expected numpy.int8")

                            LOGGER.info("WATCH_CIRCLE_flag CF compliant (flag_values and data of dtype np.int8)")
                        
                        # Check TIME/TIME_LOCATION monotonicity -------
                        check_time_monotoniciy(ds, LOGGER)

                    ncp.push_file_to_ftp_dm(file=file)
                    LOGGER.info(f"file pushed")
                
                except Exception as e:
                    error_message = f"Error pushing file: {file}"
                    LOGGER.error(error_message)
                    LOGGER.error(str(e), exc_info=True)
                    continue

            # ncp.quit()             

        except Exception as e:
            LOGGER.error(str(e), exc_info=True)
            logger_file_path = imos_logging.get_log_file_path(LOGGER)
            print(logger_file_path)
            imos_logging.logging_stop(logger=LOGGER)
            error_logger_file_path = imos_logging.rename_push_log_if_error(file_path=logger_file_path, add_runtime=True)

        finally:
            LOGGER.removeHandler(dep_handler)
            dep_handler.close()
            imos_logging.logging_stop(logger=DEP_LOGGER)
            continue

if __name__ == "__main__":
    main()