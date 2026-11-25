#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

import pandas as pd
from dotenv import load_dotenv

from wavebuoy_nrt.wavebuoy import WaveBuoy
from wavebuoy_nrt.sofar.api import SofarAPI
from wavebuoy_nrt.qc.qcTests import WaveBuoyQC
from wavebuoy_nrt.netcdf.writer import (
    ncWriter,
    ncAttrsComposer,
    ncProcessor,
    ncMetaDataLoader,
)
from wavebuoy_nrt.netcdf.validation import ncValidator
from wavebuoy_nrt.utils import args_processing, IMOSLogging, csvOutput
from wavebuoy_nrt.alerts.email import Email

load_dotenv()

PARAMETERS_TYPE = "bulk"
SCRIPT_NAME = os.path.basename(__file__).removesuffix(".py")


def setup_loggers(type: str = "general"):

    if type == "general":

        general_log_file = os.path.join(
            vargs.incoming_path,
            "logs",
            f"general_{SCRIPT_NAME}.log",
        )
        return IMOSLogging().logging_start(
            logger_name="general_logger", logging_filepath=general_log_file, console=True
        )

    elif type == "site":

        site_log_file = os.path.join(
            vargs.incoming_path,
            "sites",
            site.name.replace("_", ""),
            "logs",
            f"{site.name.upper()}_{SCRIPT_NAME}.log",
        )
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


def get_latest_available_time():

    latest_available_time = sofar_api.get_latest_available_time(
        spot_id=site.serial,
        token=site.sofar_token,
        data_type=PARAMETERS_TYPE,
        processing_sources="embedded",
    )

    if latest_available_time:
        SITE_LOGGER.info(f"grabbed latest_available_time: {latest_available_time}")

    return latest_available_time


def load_previous_data(latest_available_time):

    window_start_time = wb.generate_window_start_time(
        latest_available_datetime=latest_available_time,
        window=int(vargs.window),
        window_unit=vargs.window_unit,
    )
    SITE_LOGGER.info(
        f"window start generated as {latest_available_time} minus {vargs.window} {vargs.window_unit}: {window_start_time}"
    )

    data_payload = {
        "new_data_available": True,
        "latest_available_time": latest_available_time,
        "latest_processed_time": None,
        "window_start_time": window_start_time,
        "waves_previous": pd.DataFrame(),
        "temp_previous": pd.DataFrame(),
    }

    nc_files_available = wb.get_available_nc_files(
        site_id=site.name,
        files_path=vargs.incoming_path,
        deployment_metadata=deployment_metadata,
        parameters_type=PARAMETERS_TYPE,
    )

    if not nc_files_available:
        SITE_LOGGER.info(
            "no previous nc files available. Extract new data and create new nc files."
        )
        return data_payload

    SITE_LOGGER.info(f"available nc files: {nc_files_available}")

    nc_files_needed = wb.lookup_netcdf_files_needed(
        deployment_metadata=deployment_metadata,
        regional_metadata=regional_metadata,
        site_id=site.name,
        latest_available_datetime=latest_available_time,
        window=int(vargs.window),
        window_unit=vargs.window_unit,
        incoming_path=vargs.incoming_path,
        data_type=PARAMETERS_TYPE,
    )
    SITE_LOGGER.info(f"nc files needed based on defined window: {nc_files_needed}")

    latest_nc_file_available = wb.get_latest_nc_file_available(
        deployment_metadata=deployment_metadata,
        site_id=site.name,
        files_path=vargs.incoming_path,
        parameters_type=PARAMETERS_TYPE,
    )
    SITE_LOGGER.info(f"latest_nc_file_available: {latest_nc_file_available}")

    latest_processed_time = wb.get_latest_processed_time(
        nc_file_path=latest_nc_file_available
    )
    SITE_LOGGER.info(f"latest processed time: {latest_processed_time}")
    data_payload["latest_processed_time"] = latest_processed_time

    if latest_processed_time >= latest_available_time:
        data_payload["new_data_available"] = False
        return data_payload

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
            parameters_type=PARAMETERS_TYPE,
        )
        earliest_available_time = wb.get_earliest_processed_time(
            nc_file_path=earliest_nc_file_available
        )

        if (window_start_time < earliest_available_time) and len(nc_file_paths) > 1:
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
                f"no backfilling as backfill argument is set to {vargs.backfill}. Only creating new nc files with newly extracted data."
            )
            nc_to_load = None

    waves_previous, temp_previous = wb.load_datasets(
        nc_file_paths=nc_to_load,
        flag_previous_new=vargs.flag_previous_new,
        parameters_type=PARAMETERS_TYPE,
    )

    if not waves_previous.empty:
        data_payload["window_start_time"] = latest_processed_time
        SITE_LOGGER.info(
            f"considering window start time as latest processed time ({latest_processed_time}) as previous nc files are being loaded."
        )

    data_payload["waves_previous"] = waves_previous
    data_payload["temp_previous"] = temp_previous

    return data_payload


def extract_new_data(data_payload):

    SITE_LOGGER.info("EXTRACTION STEP ====================================")

    new_raw_data = sofar_api.fetch_wave_data(
        spot_id=site.serial,
        token=site.sofar_token,
        start_date=data_payload["window_start_time"],
        end_date=data_payload["latest_available_time"],
        processing_sources="embedded",
    )

    if not sofar_api.check_new_data(raw_data=new_raw_data, dataset_type="waves"):
        return None

    return new_raw_data


def process_waves(raw_data, data_payload):

    SITE_LOGGER.info("PRE-PROCESSING STEP ====================================")

    waves = wb.convert_wave_data_to_dataframe(raw_data=raw_data, parameters_type="waves")
    waves = wb.convert_to_datetime(data=waves)
    waves = wb.create_timeseries_aodn_column(data=waves)
    waves = wb.conform_columns_names_aodn(data=waves)
    waves = wb.sort_datetimes(data=waves)
    SITE_LOGGER.info("waves data converted to DataFrame and pre-processed")

    if vargs.flag_previous_new:
        waves["flag_previous_new"] = "new"

    waves_previous = data_payload["waves_previous"]
    if not waves_previous.empty:
        if vargs.flag_previous_new:
            waves_previous["processing_source"] = "prev"
        waves = wb.concat_previous_new(
            previous_data=waves_previous,
            new_data=waves,
            drop_duplicates=True,
        )
        SITE_LOGGER.info("concatenated new waves data with previous since available")

    csvOutput.save_csv(
        data=waves,
        site_name=site.name,
        file_path=vargs.incoming_path,
        file_name_preffix="_waves.csv",
    )

    return waves


def process_temp(raw_data, data_payload, waves):

    temp = None

    if raw_data.get("surfaceTemp"):
        temp = wb.convert_wave_data_to_dataframe(
            raw_data=raw_data, parameters_type="surfaceTemp"
        )
        temp = wb.convert_to_datetime(data=temp, parameter_type="temp")
        SITE_LOGGER.info("temp data converted to DataFrame")

    elif site.version in ("smart_mooring", "half_smart_mooring"):
        SITE_LOGGER.info(
            f"no sst available from spotter, grab smart mooring data since it is available (i.e. buoy version: {site.version})"
        )

        new_sensor_data_raw = sofar_api.get_sensor_data(
            spot_id=site.serial,
            token=site.sofar_token,
            start_date=data_payload["window_start_time"],
            end_date=data_payload["latest_available_time"],
        )
        SITE_LOGGER.info("raw smart mooring data extracted from Sofar API")

        temp = wb.convert_smart_mooring_to_dataframe(raw_data=new_sensor_data_raw)
        temp = wb.convert_to_datetime(data=temp, parameter_type="temp")
        temp = wb.get_temp_from_smart_mooring(data=temp, sensor_type="temperature")
        temp = wb.process_smart_mooring_columns(data=temp)
        SITE_LOGGER.info("smart mooring data processed")

    temp_previous = data_payload["temp_previous"]
    if not temp_previous.empty and vargs.flag_previous_new:
        temp_previous["processing_source"] = "prev"

    if temp is not None:
        temp = wb.create_timeseries_aodn_column(data=temp)
        temp = wb.conform_columns_names_aodn(data=temp)
        temp = wb.sort_datetimes(data=temp)
        temp = wb.drop_lat_lon(data=temp)
        temp = wb.filter_timerange(data=temp, waves=waves)

        if not temp_previous.empty:
            temp = wb.concat_previous_new(
                previous_data=temp_previous, new_data=temp, data_type="temp"
            )
            SITE_LOGGER.info("concatenated new temp data with previous since available")

    elif not temp_previous.empty:
        # No new temp in this run, but the nc files being rewritten already hold temp:
        # carry it over so it is not dropped from the output.
        SITE_LOGGER.info(
            "no new temp data extracted; keeping previously processed temp data so it is not lost when nc files are rewritten"
        )
        temp = temp_previous

    if temp is not None:
        csvOutput.save_csv(
            data=temp,
            site_name=site.name,
            file_path=vargs.incoming_path,
            file_name_preffix="_temp_data.csv",
        )

    return temp


def qualify_waves(waves):

    SITE_LOGGER.info("QUALIFICATION STEP ====================================")

    qc = WaveBuoyQC(config_id=1)

    waves = qc.create_global_qc_columns(data=waves, parameter_type="waves")

    qc.load_data(data=waves)
    parameters_to_qc = qc.get_parameters_to_qc(data=waves, qc_config=qc.qc_config)

    waves_qualified, waves_subflags = qc.qualify(
        data=waves,
        parameter_type="waves",
        parameters=parameters_to_qc,
        window=int(vargs.window),
        gross_range_test=True,
        rate_of_change_test=True,
    )
    SITE_LOGGER.info("waves qualification successful")

    csvOutput.save_csv(
        data=waves_subflags,
        site_name=site.name,
        file_path=vargs.incoming_path,
        file_name_preffix="_waves_qc_subflags.csv",
    )
    csvOutput.save_csv(
        data=waves_qualified,
        site_name=site.name,
        file_path=vargs.incoming_path,
        file_name_preffix="_waves_qc.csv",
    )

    return waves_qualified


def qualify_temp(temp):

    if temp is None:
        return None

    qc = WaveBuoyQC(config_id=1)

    temp = qc.create_global_qc_columns(data=temp, parameter_type="temp")

    qc.load_data(data=temp)
    parameters_to_qc = qc.get_parameters_to_qc(data=temp, qc_config=qc.qc_config)

    temp_qualified, temp_subflags = qc.qualify(
        data=temp,
        parameter_type="temp",
        parameters=parameters_to_qc,
        window=int(vargs.window),
        gross_range_test=True,
        rate_of_change_test=True,
    )
    SITE_LOGGER.info("temp qualification successful")

    csvOutput.save_csv(
        data=temp_subflags,
        site_name=site.name,
        file_path=vargs.incoming_path,
        file_name_preffix="_temp_qc_subflags.csv",
    )
    csvOutput.save_csv(
        data=temp_qualified,
        site_name=site.name,
        file_path=vargs.incoming_path,
        file_name_preffix="_temp_qc.csv",
    )

    return temp_qualified


def apply_watch_circle(waves_qualified):

    if drifter:
        SITE_LOGGER.info(
            "drifter: skipping watch circle test (no WATCH_CIRCLE_flag or watch_circle attributes in the output)"
        )
        return waves_qualified

    qc = WaveBuoyQC(config_id=1)

    # qualify() concatenates two reset-index frames, so normalise the index before row-wise flagging
    waves_qualified, watch_circle = qc.watch_circle_test(
        data=waves_qualified.reset_index(drop=True),
        deployment_depth=site.DeployDepth,
        deployment_latitude=site.DeployLat,
        deployment_longitude=site.DeployLon,
    )

    if watch_circle is None:
        raise ValueError(
            f"DeployDepth is {site.DeployDepth} for {site.name}, but the site is not a drifter; "
            "cannot compute the watch circle. Check the buoys metadata."
        )

    deployment_metadata.loc["watch_circle", "metadata_wave_buoy"] = watch_circle
    SITE_LOGGER.info(f"watch circle test applied (watch_circle = {watch_circle} m)")

    return waves_qualified


def validate_and_save(nc_writer, nc_file_names, ds_objects):

    if not nc_file_names:
        raise ValueError("no nc file names were composed; nothing to validate or save")

    reports_path = ncValidator.generate_reports_path(site.name, vargs.incoming_path)

    validation_logs = []
    for nc_file_name, ds_object in zip(nc_file_names, ds_objects):
        validation_log = ncValidator.create_validation_log_contents(nc_file_name)
        ncValidator.validate_regional_metadata(
            nc_file_name, ds_object, regional_metadata, validation_log
        )
        ncValidator.validate_spot_id(
            site.name,
            ds_object,
            deployment_metadata,
            wb.buoys_metadata,
            validation_log,
        )
        ncValidator.save_validation_log(reports_path, nc_file_name, validation_log)
        validation_logs.append(validation_log)

    failed_logs = [log for log in validation_logs if not ncValidator.all_passed(log)]
    if failed_logs:
        raise ValueError(f"{[log['contents'] for log in failed_logs]}")

    nc_writer.save_nc_file(
        site_id=site.name,
        output_path=vargs.incoming_path,
        file_names=nc_file_names,
        dataset_objects=ds_objects,
        parameters_type=PARAMETERS_TYPE,
    )
    SITE_LOGGER.info(f"embedded nc files saved to the output path as {nc_file_names}")


def generate_netcdf(waves, temp):

    SITE_LOGGER.info("NC FILE PROCESSING STEP ====================================")

    nc_writer = ncWriter(buoy_type="sofar")
    nc_attrs_composer = ncAttrsComposer(
        buoys_metadata=wb.buoys_metadata,
        deployment_metadata=deployment_metadata,
        regional_metadata=regional_metadata,
        parameters_type=PARAMETERS_TYPE,
    )

    ds = ncProcessor.compose_dataset(waves=waves, temp=temp)
    SITE_LOGGER.info("embedded dataset composed")

    ds = ncProcessor.convert_dtypes(dataset=ds, parameters_type=PARAMETERS_TYPE)
    SITE_LOGGER.info("variables dtypes converted and now conforming to template")

    ds = nc_attrs_composer.assign_general_attributes(
        dataset=ds, site_name=site_name, drifter=drifter
    )
    SITE_LOGGER.info("general attributes assigned to embedded dataset")

    ds = ncProcessor.create_timeseries_variable(dataset=ds)
    SITE_LOGGER.info("time series variable created in embedded dataset")

            periods_embedded = ncProcessor.extract_monthly_periods_dataset(dataset=ds)
            ds_objects = ncProcessor.split_dataset_monthly(
                dataset=ds, periods=periods_embedded
            )
            SITE_LOGGER.info(
                f"combined dataset split monthly for periods {periods_embedded}"
            )

            ds_objects = nc_attrs_composer.assign_data_attributes_dataset_objects(
                dataset_objects=ds_objects
            )
            SITE_LOGGER.info(
                "data-derived attributes (time coverage, geospatial bounds) recomputed per monthly dataset"
            )

    ds_objects = ncProcessor.process_time_to_CF_convention(dataset_objects=ds_objects)
    SITE_LOGGER.info("dataset objects time dimension processed to conform to CF conventions")

    ds_objects = nc_attrs_composer.assign_variables_attributes_dataset_objects(
        dataset_objects=ds_objects
    )
    SITE_LOGGER.info("variables attributes assigned to datasets")

    nc_file_names = nc_writer.compose_file_names(
        site_id=site_name,
        periods=periods,
        deployment_metadata=deployment_metadata,
        regional_metadata=regional_metadata,
        parameters_type=PARAMETERS_TYPE,
    )

    validate_and_save(nc_writer, nc_file_names, ds_objects)


if __name__ == "__main__":

    # Args handling
    vargs = args_processing()

    # Start general logging
    imos_logging = IMOSLogging()
    GENERAL_LOGGER = setup_loggers(type="general")

    wb = WaveBuoy(buoy_type="sofar")
    sofar_api = SofarAPI(buoys_metadata=wb.buoys_metadata)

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

            # drifters get a converted name for the nc files/attributes and no watch circle
            site_name, drifter = ncProcessor.convert_drifter_name(site_name=site.name)

            latest_available_time = get_latest_available_time()
            if not latest_available_time:
                SITE_LOGGER.warning(
                    "Skipping to next site: no latest available time from the Sofar API (spotter under a gap?)."
                )
                GENERAL_LOGGER.info(f"{site.name.upper()}: no latest available time, skipped")
                continue

            data_payload = load_previous_data(latest_available_time)

            if not data_payload["new_data_available"]:
                SITE_LOGGER.info("No new data available. Aborting processing for this site")
                GENERAL_LOGGER.info(f"{site.name.upper()}: no new data available, nothing to process")
                continue

            new_raw_data = extract_new_data(data_payload)

            if new_raw_data is None:
                SITE_LOGGER.info("No data for the desired period. Aborting processing for this site")
                GENERAL_LOGGER.info(f"{site.name.upper()}: no data for the desired period, nothing to process")
                continue

            waves = process_waves(new_raw_data, data_payload)
            temp = process_temp(new_raw_data, data_payload, waves)

            waves_qualified = qualify_waves(waves)
            temp_qualified = qualify_temp(temp)

            waves_qualified = apply_watch_circle(waves_qualified)

            generate_netcdf(waves_qualified, temp_qualified)

            SITE_LOGGER.info("Processing finished for this site.")
            GENERAL_LOGGER.info(
                f"=========== {site.name.upper()} successfully processed. ==========="
            )

        except Exception as e:
            GENERAL_LOGGER.error(
                IMOSLogging.unexpected_error_message.format(site_name=site.name.upper())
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
                    script_name=SCRIPT_NAME,
                    add_runtime=False,
                )
                sites_error_logs.append(error_logger_file_path)

    if sites_error_logs and vargs.email_alert:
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
