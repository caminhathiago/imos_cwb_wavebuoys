import os
from datetime import datetime, timedelta, UTC

import pandas as pd
from dotenv import load_dotenv

from wavebuoy_nrt.qc.qcTests import WaveBuoyQC
from wavebuoy_nrt.wavebuoy import WaveBuoy
from wavebuoy_nrt.omc.api import omcApi
from wavebuoy_nrt.omc.process import *
from wavebuoy_nrt.netcdf.writer import (
    ncWriter,
    ncAttrsComposer,
    ncAttrsExtractor,
    ncProcessor,
    ncMetaDataLoader,
)
from wavebuoy_nrt.netcdf.validation import ncValidator

from wavebuoy_nrt.utils import args_processing, IMOSLogging, generalTesting, csvOutput
from wavebuoy_nrt.alerts.email import Email

load_dotenv()


def setup_loggers(type:str="general"):
    
    if type == "general":
        
        general_log_file = os.path.join(
                vargs.incoming_path,
                "logs",
                f"general_{os.path.basename(__file__).removesuffix(".py")}.log",
            )  # f"{runtime}_general_process.log"
        return IMOSLogging().logging_start(
            logger_name="general_logger", logging_filepath=general_log_file, console=True
        )
    
    elif type == "site":
        
        site_log_file = os.path.join(
            vargs.incoming_path,
            "sites",
            site.name.replace("_", ""),
            "logs",
            f"{site.name.upper()}_{os.path.basename(__file__).removesuffix(".py")}.log",
        )  # f"{runtime}_[CURRENT_SITE]_process.log

        return IMOSLogging().logging_start(
            logger_name="site_logger", logging_filepath=site_log_file, console=True
        )
        
def load_metadata():

    meta_data_loader = ncMetaDataLoader(buoys_metadata=wb.buoys_metadata)
    deployment_metadata = meta_data_loader.load_latest_deployment_metadata(
        site_name=site.name
    )
    regional_metadata = meta_data_loader.load_regional_metadata()

    return deployment_metadata, regional_metadata

def extract_new_data(site_serial):

    SITE_LOGGER.info("EXTRACTION STEP ====================================")

    SITE_LOGGER.info("Establishing connection to OMC API")

    api = omcApi(
            client_id=os.getenv("ARDC_OMC_CLIENT_ID"),
            client_secret=os.getenv("ARDC_OMC_CLIENT_SECRET"),
        )

    raw_data = api.get_wave_data(site_serial, from_utc="-P1D")

    return raw_data

def archive_raw_data(raw_data):

    SITE_LOGGER.info("RAW DATA ARCHIVING STEP ====================================")

    # raw API output (all parameters, original column names) merged into monthly csvs
    csvOutput.update_monthly_csv(
        data=raw_data,
        file_path=vargs.incoming_path,
        site_name=site.name,
        file_name_suffix="_omc_raw.csv",
        time_col="time",
        subfolder="raw",
    )

def extract_time_window(raw_data):
    times = pd.to_datetime(raw_data['time'], utc=True)
    return times.min(), times.max()

def load_previous_data(new_data):

    nc_files_available = wb.get_available_nc_files(
        site_id=site.name,
        files_path=vargs.incoming_path,
        deployment_metadata=deployment_metadata,
        parameters_type="bulk",
    )

    window_start_time, latest_available_time = extract_time_window(new_data)

    SITE_LOGGER.info(f"window_start_time: {window_start_time}")
    SITE_LOGGER.info(f"latest_available_time: {latest_available_time}")

    # window_start_time = wb.generate_window_start_time(
    #     latest_available_datetime=latest_available_time,
    #     window=int(vargs.window),
    #     window_unit=vargs.window_unit,
    # )
    
    SITE_LOGGER.info(
        f"window start taken as earliest time in newly extracted data: {window_start_time}"
    )

    if nc_files_available:
        SITE_LOGGER.info(f"available nc files: {nc_files_available}")


        nc_files_needed = wb.lookup_netcdf_files_needed(
                            deployment_metadata=deployment_metadata,
                            regional_metadata=regional_metadata,
                            site_id=site.name,
                            latest_available_datetime=latest_available_time,
                            window=int(vargs.window),
                            window_unit=vargs.window_unit,
                            incoming_path=vargs.incoming_path,
                            data_type="bulk",
                        )

        SITE_LOGGER.info(
            f"nc files needed based on defined window: {nc_files_needed}"
        )

        latest_nc_file_available = wb.get_latest_nc_file_available(
            deployment_metadata=deployment_metadata,
            site_id=site.name,
            files_path=vargs.incoming_path,
            parameters_type="bulk",
        )
        
        SITE_LOGGER.info(
            f"latest_nc_file_available: {latest_nc_file_available}"
        )

        latest_processed_time = wb.get_latest_processed_time(
            nc_file_path=latest_nc_file_available
        )
        SITE_LOGGER.info(f"latest processed time: {latest_processed_time}")

        if latest_processed_time >= latest_available_time:
                     
            return {
                "new_data_available": False,
                "new_data": new_data,
                "latest_available_time": latest_available_time,
                "latest_processed_time": latest_processed_time,
                "waves_previous": None,
                "window_start_time": window_start_time,
            }

        availability_check, nc_file_paths = wb.check_nc_files_needed_available(
            nc_files_needed=nc_files_needed,
            nc_files_available=nc_files_available,
        )

        if availability_check:
            SITE_LOGGER.info("any or all needed nc files are available.")
            earliest_nc_file_available = wb.get_earliest_nc_file_available(
                deployment_metadata=deployment_metadata,
                site_id=site.name,
                files_path=vargs.incoming_path,
            )
            earliest_available_time = wb.get_earliest_processed_time(
                nc_file_path=earliest_nc_file_available
            )

            if (window_start_time < earliest_available_time) and len(
                nc_file_paths
            ) > 1:
                SITE_LOGGER.info(
                    "desired window start time is older than earliest available time, extract new data and overwrite all available nc files."
                )
                nc_to_load = None
            else:
                nc_to_load = nc_file_paths
        else:
            SITE_LOGGER.info("no needed nc files are available.")

            if vargs.backfill:
                SITE_LOGGER.info(
                    f"backfilling using latest nc file available as backfill argument is set to {vargs.backfill}"
                )

                nc_to_load = latest_nc_file_available
            else:
                SITE_LOGGER.info(
                    f"no Backfilling as backfill argument is set to {vargs.backfill}. Only creating new nc files with newly extracted data."
                )

                nc_to_load = None

        # load_datasets only handles lists and returns a single DataFrame (not a tuple) when
        # given nothing, so normalise the input and only call it when there is something to load.
        if isinstance(nc_to_load, str):
            nc_to_load = [nc_to_load]

        if nc_to_load:
            waves_previous, _ = wb.load_datasets(
                nc_file_paths=nc_to_load,
                flag_previous_new=vargs.flag_previous_new,
                parameters_type="bulk",
            )
        else:
            waves_previous = pd.DataFrame()
        
        if not waves_previous.empty:
            window_start_time = latest_processed_time
            SITE_LOGGER.info(
                f"considering window start time as lastest processed time ({window_start_time}) as previous nc files are being loaded."
            )

        return {
            "new_data_available": True,
            "new_data": new_data,
            "latest_available_time": latest_available_time,
            "latest_processed_time": latest_processed_time,
            "waves_previous": waves_previous,
            "window_start_time": window_start_time,
        }

    else:
        SITE_LOGGER.info(
            "no previous nc files available. Extract new data and create new nc files."
        )    

        return {
            "new_data_available": True,
            "new_data": new_data,
            "latest_available_time": latest_available_time,
            "latest_processed_time": None,
            "waves_previous": None,
            "window_start_time": window_start_time,
        }

def process_data(data_payload):
    SITE_LOGGER.info("PROCESSING STEP ====================================")

    previous_data = data_payload["waves_previous"]
    if previous_data is not None and not previous_data.empty:
        previous_data = convert_to_datetime(data=previous_data)
        if vargs.flag_previous_new:
            previous_data["flag_previous_new"] = "prev"
    else:
        previous_data = None

    new_data = convert_to_datetime(data=data_payload["new_data"])

    new_data = conform_columns_names_aodn(data=new_data, parameters_type="bulk")

    if vargs.flag_previous_new:
        new_data["flag_previous_new"] = "new"

    waves = combine_previous_new(
        previous_data=previous_data,
        new_data=new_data,
    )
    
    waves = drop_duplicates(data=waves, subset="TIME")
    
    waves = create_timeseries_aodn_column(data=waves)
    waves = drop_unwanted_parameters(data=waves, parameters_type="bulk")

    # if not 'LATITUDE' in waves.columns or not 'LONGITUDE' in waves.columns:
    waves = create_latlon_column(data=waves, site_buoys_metadata=site)

    waves = create_processing_source_column(data=waves, source="omc")

    csvOutput.save_csv(
                    data=waves,
                    site_name=site.name,
                    file_path=vargs.incoming_path,
                    file_name_preffix="_waves.csv",
                )
    
    return waves
    
def qualify(data):
    
    SITE_LOGGER.info("QUALIFICATION STEP ====================================")
    
    qc = WaveBuoyQC(config_id=6) # qc_config_id=6 corresponds to the OMC wavebuoy QC configuration in the qc_config.csv
    
    waves = qc.create_global_qc_columns(data=data, parameter_type="waves")
    
    qc.load_data(data=waves)
    parameters_to_qc = qc.get_parameters_to_qc(
        data=waves, qc_config=qc.qc_config
    )
    
    waves_qualified, waves_subflags = qc.qualify(
                    data=waves,
                    parameter_type="waves",
                    parameters=parameters_to_qc,
                    window='all',
                    gross_range_test=True,
                    rate_of_change_test=True,
                )
    
    # No watch circle test for OMC buoys (positions are fixed to DeployLat/DeployLon).
    # The netcdf writer still requires a "watch_circle" global attribute, so take it from search_rad.
    if "search_rad" not in site.index or pd.isna(site["search_rad"]):
        raise ValueError(
            f"search_rad not set in buoys metadata for {site.name}; required for the watch_circle attribute"
        )
    deployment_metadata.loc["watch_circle", "metadata_wave_buoy"] = int(site["search_rad"])
    SITE_LOGGER.info(f"watch_circle attribute set from search_rad: {int(site['search_rad'])}")

    return waves_qualified

def generate_netcdf(data):
    SITE_LOGGER.info("NC FILE PROCESSING STEP ====================================")
    
    nc_writer = ncWriter(buoy_type="omc")
    
    nc_attrs_composer = ncAttrsComposer(
        buoys_metadata=wb.buoys_metadata,
        deployment_metadata=deployment_metadata,
        regional_metadata=regional_metadata,
    )
    
    SITE_LOGGER.info("composing netcdf")
    ds = ncProcessor.compose_dataset(waves=data)

    SITE_LOGGER.info("converting variables dtypes")
    ds = ncProcessor.convert_dtypes(dataset=ds, parameters_type="bulk")
    
    SITE_LOGGER.info("assigning general attributes")
    ds = nc_attrs_composer.assign_general_attributes(
        dataset=ds,
        site_name=site.name,
        drifter=False
    )
    
    SITE_LOGGER.info("creating time series variable in dataset")
    ds = ncProcessor.create_timeseries_variable(dataset=ds)
    
    SITE_LOGGER.info("extracting monthly periods from dataset")
    periods = ncProcessor.extract_monthly_periods_dataset(dataset=ds)
    
    SITE_LOGGER.info("splitting dataset by monthly periods")
    ds_objects = ncProcessor.split_dataset_monthly(
        dataset=ds, periods=periods
    )

    SITE_LOGGER.info("recomputing data-derived attributes (time coverage, geospatial bounds) per monthly dataset")
    ds_objects = nc_attrs_composer.assign_data_attributes_dataset_objects(dataset_objects=ds_objects)

    SITE_LOGGER.info("processing time dimension of dataset objects to conform to CF conventions")
    ds_objects = ncProcessor.process_time_to_CF_convention(dataset_objects=ds_objects)

    SITE_LOGGER.info("assigning variables attributes to datasets")
    ds_objects = nc_attrs_composer.assign_variables_attributes_dataset_objects(
        dataset_objects=ds_objects
    )
    
    nc_file_names_embedded = nc_writer.compose_file_names(
        site_id=site.name,
        periods=periods,
        deployment_metadata=deployment_metadata,
        regional_metadata=regional_metadata,
        parameters_type="bulk",
    )
    
    reports_path = ncValidator().generate_reports_path(
        site.name, vargs.incoming_path
    )
    
    if not nc_file_names_embedded:
        raise ValueError("no nc file names were composed; nothing to validate or save")

    validation_logs = []
    for nc_file_name, ds_object in zip(nc_file_names_embedded, ds_objects):
        validation_log = ncValidator().create_validation_log_contents(
            nc_file_name
        )
        validation_logs.append(validation_log)
        ncValidator().validate_regional_metadata(
            nc_file_name, ds_object, regional_metadata, validation_log
        )
        # ncValidator().validate_spot_id(
        #     site.name,
        #     ds_object,
        #     deployment_metadata,
        #     wb.buoys_metadata,
        #     validation_log,
        # )
        # ncValidator().validate_site_name(site.name, ds_object, deployment_metadata, validation_log)
        ncValidator().save_validation_log(
            reports_path, nc_file_name, validation_log
        )

    # check_any_fail returns True when ALL checks in a log passed
    failed_logs = [log for log in validation_logs if not ncValidator.check_any_fail(log)]

    if not failed_logs:
        # Saving netcdf file
        nc_writer.save_nc_file(
            site_id=site.name,
            output_path=vargs.incoming_path,
            file_names=nc_file_names_embedded,
            dataset_objects=ds_objects,
        )
        SITE_LOGGER.info(
            f"embedded nc files saved to the output path as {nc_file_names_embedded}"
        )
    else:
        raise ValueError(f"{[log['contents'] for log in failed_logs]}")

    print("finished (REMOVE WHEN DONE DEVELOPING)")


if __name__ == "__main__":

    # Args handling
    vargs = args_processing()

    # Start general logging
    imos_logging = IMOSLogging()
    GENERAL_LOGGER = setup_loggers(type="general")

    wb = WaveBuoy(buoy_type="omc")

    if vargs.site_to_process:
        wb.buoys_metadata = wb.buoys_metadata.loc[
            wb.buoys_metadata.index.isin(vargs.site_to_process)
        ].copy()

    sites_error_logs = []

    sites_processed = 0

    for _, site in wb.buoys_metadata.iterrows():

        sites_processed += 1
        SITE_LOGGER = None
        site_error_log_path = None

        GENERAL_LOGGER.info(f"=========== {site.name.upper()} processing ===========")

        try:

            SITE_LOGGER = setup_loggers(type="site")

            SITE_LOGGER.info(f"{site.name.upper()} processing start")

            SITE_LOGGER.info("LOADING STEP ====================================")

            deployment_metadata, regional_metadata = load_metadata()

            new_data = extract_new_data(site.serial)

            if new_data is None:
                SITE_LOGGER.info("No new data fetched. Aborting processing for this site")
                GENERAL_LOGGER.info(f"{site.name.upper()}: no new data fetched, nothing to process")
                continue

            archive_raw_data(new_data)

            data_payload = load_previous_data(new_data)

            if data_payload["new_data_available"] is False:
                SITE_LOGGER.info("No new data available. Aborting processing for this site")
                GENERAL_LOGGER.info(f"{site.name.upper()}: no new data available, nothing to process")
                continue


            waves_processed = process_data(data_payload)

            waves_qualified = qualify(data=waves_processed)

            generate_netcdf(waves_qualified)

            SITE_LOGGER.info("Processing finished for this site.")
            GENERAL_LOGGER.info(
                f"=========== {site.name.upper()} successfully processed. ==========="
            )

        except Exception as e:
            error_message = IMOSLogging().unexpected_error_message.format(
                site_name=site.name.upper()
            )
            GENERAL_LOGGER.error(str(e), exc_info=True)

            if SITE_LOGGER is not None and SITE_LOGGER.handlers:
                SITE_LOGGER.error(str(e), exc_info=True)
                site_error_log_path = imos_logging.get_log_file_path(SITE_LOGGER)
            else:
                # site logger could not be set up; attach the general log to the alert instead
                sites_error_logs.append(imos_logging.get_log_file_path(GENERAL_LOGGER))

        finally:
            # Single place where the site logger is closed (runs on success, early `continue` and error)
            if SITE_LOGGER is not None:
                imos_logging.logging_stop(logger=SITE_LOGGER)

            # Rename only after the handler is closed, otherwise Windows keeps the file locked
            if site_error_log_path is not None:
                error_logger_file_path = imos_logging.rename_log_file_if_error(
                    site_name=site.name,
                    file_path=site_error_log_path,
                    script_name=os.path.basename(__file__).removesuffix(".py"),
                    add_runtime=False,
                )
                sites_error_logs.append(error_logger_file_path)

    if sites_error_logs:
        if vargs.email_alert:
            
            e = Email(
                script_name=os.path.basename(__file__),
                email=os.getenv("EMAIL_TO"),
                log_file_path=sites_error_logs,
            )
            
            e.send()

    GENERAL_LOGGER.info(
        f"=========== Run finished: {sites_processed} site(s) processed, "
        f"{len(sites_error_logs)} with errors. ==========="
    )
    imos_logging.logging_stop(logger=GENERAL_LOGGER)



































