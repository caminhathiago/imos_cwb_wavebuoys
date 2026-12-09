import os
import csv
from dataclasses import dataclass
from datetime import datetime
import json

from multiprocessing import cpu_count
import time
import polars as pl
import pandas as pd
from dask.distributed import Client
import dask
import numpy as np
from dotenv import load_dotenv
from geopy.distance import geodesic

from wavebuoy_dm.spectra import Spectra
from wavebuoy_dm.processing.concat import csvConcat
from wavebuoy_dm.processing.process import csvProcess
from wavebuoy_dm.netcdf.process import ncSpectra, ncDisp, ncBulk, Process
from wavebuoy_dm.netcdf.writer import ncWriter, ncAttrsComposer
from wavebuoy_dm.wavebuoy import WaveBuoy
from wavebuoy_dm.utils import IMOSLogging, args_aodn_processing, Plots
from wavebuoy_dm.qc.qc import WaveBuoyQC #, WaveBuoySpectralQC


@dataclass
class MetadataArgs:
    site_name: str
    deployment_metadata: pd.DataFrame
    buoys_metadata: pd.DataFrame
    regional_metadata: pd.DataFrame
    site_buoys_to_process: pd.DataFrame
    deploy_start: datetime
    deploy_end: datetime
    raw_data_path: str
    output_path: str

def process_paths(site_buoys_to_process, processed_py_foldername:str=None):

    region = site_buoys_to_process.loc["region"] + "waves"
    dm_deployment_folder = site_buoys_to_process.loc["datapath"]
    dm_deployment_path = os.path.join(os.getenv('DM_DATA_PATH'), region, dm_deployment_folder)

    if not processed_py_foldername:
        processed_py_foldername = "processed_py"

    output_path = os.path.join(dm_deployment_path, processed_py_foldername)
    if not os.path.exists(output_path):
        os.mkdir(output_path)
    
    return dm_deployment_path, output_path

def load_metadata(site_buoys_to_process:pd.DataFrame, dm_deployment_path) -> list[pd.DataFrame]:

    raw_data_path = dm_deployment_path
    if os.path.basename(dm_deployment_path) != "log":                         
        raw_data_path = os.path.join(raw_data_path, 'log')
    
    if not os.path.exists(dm_deployment_path):
        raise FileNotFoundError(f"path {raw_data_path} does not exist. Check if deployment path exists, and if SD card data is in the folder log.")

    deploy_start, deploy_end, spot_id = WaveBuoy().extract_deploy_dates_spotid_from_path(site_buoys_to_process.datapath)

    site_name, region = WaveBuoy().extract_region_site_name(path=raw_data_path)
    
    # buoys_metadata = WaveBuoy()._get_buoys_metadata(buoy_type='sofar', buoys_metadata_file_name="buoys_metadata.csv")
    buoys_metadata = None
    
    deployment_metadata = WaveBuoy().load_deployment_metadata(site_name=site_name, region=region, file_path=site_buoys_to_process['metadata_sheet_path'])
    deployment_metadata.loc["instrument_burst_duration", "metadata_wave_buoy"] = site_buoys_to_process.instrument_burst_duration
    deployment_metadata.loc["instrument_burst_interval", "metadata_wave_buoy"] = site_buoys_to_process.instrument_burst_interval
    
    regional_metadata = WaveBuoy().load_regional_metadata()

    return {
            "site_name": site_name,
            "region": region,
            "buoys_metadata": buoys_metadata,
            "deployment_metadata": deployment_metadata,
            "regional_metadata": regional_metadata,
            "deploy_start": deploy_start,
            "deploy_end": deploy_end,
            "spot_id": spot_id,
            "raw_data_path": raw_data_path,
        }

def process_from_SD(raw_data_path,
                    deployment_metadata:pd.DataFrame,
                    suffixes_to_concat=["FLT","LOC","SST","BARO", "SENS_AGG"],
                    instrument:str="Sofar Spotter V3",
                    process_zero_files:bool=False,
                    disp_manual_injection:str=None) -> list[pl.DataFrame]:
    
    cc = csvConcat(files_path=raw_data_path, suffixes_to_concat=suffixes_to_concat) 
    
    if not isinstance(instrument, str):
        raise ValueError("Instrument model not provided in buoys_to_process_csv. Check if the column 'instrument' in buoys_to_process csv is correctly filled with the instrument model name as a string (e.g. 'Sofar Spotter V3' or 'Smart Mooring').")

    if "12345" in instrument:#if "Sofar Spotter V" in instrument:

        DEP_LOGGER.info(f"Lazy concatenating csv files for suffixes_to_concat")
        lazy_concat_results, ignored_files, error_messages = cc.lazy_concat_files(process_0000=process_zero_files)
        
        DEP_LOGGER.info(f"{len(ignored_files)} files ignored. Storing count to deployment metadata.")
        GENERAL_LOGGER.warning(f"IGNORED FILES: {len(ignored_files)}")
        
        if error_messages:
            
            DEP_LOGGER.warning(f"Error messages for files that failed schema validation: {json.dumps(error_messages, indent=4)}")
            
            all_error_messages = []
            for key, _ in error_messages.items():
                all_error_messages.extend(error_messages[key])
            
            GENERAL_LOGGER.warning(f"FILES FAILED: ({len(all_error_messages)})")

        cp = csvProcess()
        DEP_LOGGER.info("Lazy processing cocatenated csv files")
        lazy_processed_results = cp.process_concat_results(lazy_concat_results)

        DEP_LOGGER.info("Collecting processed csv files")
        collected_results = cp.collect_results(lazy_processed_results)

    
    elif "Smart Mooring" in instrument or "Sofar Spotter V" in instrument:
        
        DEP_LOGGER.info(f"Concatenating csv files for suffixes_to_concat")
        collected_results = cc.concat_files(instrument)

        cp = csvProcess()
        DEP_LOGGER.info("Processing cocatenated csv files")

        collected_results = cp.process_concat_results_df(collected_results, logger=DEP_LOGGER)
        
        if disp_manual_injection:
            DEP_LOGGER.warning(f"Manually injecting displacements from {disp_manual_injection}")
            collected_results = cp.inject_sofar_parser_displacements(collected_results, disp_manual_injection)
        
        collected_results = cp.process_sens_agg_results(collected_results)

    else:
        raise ValueError(f"Instrument model {instrument} not recognised. Check if the name in buoys_to_process csv is correct and matches one of the expected models.")

    if isinstance(collected_results.get("surface_temp"), pl.DataFrame) and not collected_results["surface_temp"].is_empty():
            collected_results["surface_temp"] = collected_results["surface_temp"].rename(
                {"temperature": "TEMP", "datetime": "TIME_TEMP"}
            )

    if isinstance(collected_results.get("barometer"), pl.DataFrame) and not collected_results["barometer"].is_empty():
        collected_results["barometer"] = collected_results["barometer"].rename(
            {"baro_pressure": "ATM_PRESSURE", "datetime": "TIME_ATM_PRESSURE"}
        )

    # if "Sofar Spotter V2" in instrument:
    #    collected_results["surface_temp"] = []

    return collected_results

def filter_dates(results, timezone, deploy_start, deploy_end, time_crop_start, time_crop_end) -> list[pl.DataFrame]:

    cp = csvProcess()
    
    for key, dataframe in results.items():
        
        if key != 'gps' and isinstance(dataframe, pl.DataFrame):
            
            DEP_LOGGER.info(f"Filtering {key} data with passed deployment datetimes: {deploy_start} - {deploy_end}")
            result = cp.filter_deployment_dates(dataframe=dataframe, timezone=timezone, deploy_start=deploy_start, deploy_end=deploy_end,
                                            time_crop_start=time_crop_start, time_crop_end=time_crop_end)
            results[key] = result 
    
    time_minutes = 2
    DEP_LOGGER.info(f"Buffering gps times by {time_minutes} minutes")
    results['gps'] = cp.buffer_gps_times(disp=results['displacements'], gps=results['gps'], time_minutes=time_minutes)
    
    if results['gps'].is_empty():
        raise ValueError(f"Buffering GPS based on displacements didn't work as resulting gps dataset is empty.")

    return results

def smart_mooring_data_to_csv(output_path:str, results:dict) -> None:

    for key in results.keys():
        
        if key.startswith("sm_"):
            
            file_path = os.path.join(output_path, f"{key}.csv")

            results[key].write_csv(file_path)

def align_gps(spectra_bulk_df, gps) -> pl.DataFrame:

    cp = csvProcess()

    DEP_LOGGER.info(f"Interpolating gps to match spectra_bulk data")
    spectra_bulk_df = cp.interpolate_lat_lon(spectra_bulk_df, gps)

    return spectra_bulk_df

def load_positions_from_SD(raw_data_path:str, instrument:str, timezone:str,
                           deploy_start:datetime, deploy_end:datetime,
                           time_crop_start:int, time_crop_end:int) -> pl.DataFrame:
    """Load only the GPS (LOC) files and return positions within the deployment
    dates as TIME, LATITUDE, LONGITUDE. Used by --position-assessment."""

    cc = csvConcat(files_path=raw_data_path, suffixes_to_concat=["LOC"])
    DEP_LOGGER.info(f"Concatenating LOC files only ({len(cc.files_suffixes['LOC'])} files)")
    concat_results = cc.concat_files(instrument)

    cp = csvProcess()
    gps = cp.process_concat_results_df(concat_results, logger=DEP_LOGGER).get("gps")
    if not isinstance(gps, pl.DataFrame) or gps.is_empty():
        raise ValueError("No valid GPS records found in LOC files.")

    DEP_LOGGER.info(f"Filtering gps data with passed deployment datetimes: {deploy_start} - {deploy_end}")
    gps = cp.filter_deployment_dates(dataframe=gps, timezone=timezone, deploy_start=deploy_start, deploy_end=deploy_end,
                                     time_crop_start=time_crop_start, time_crop_end=time_crop_end)
    if gps.is_empty():
        raise ValueError("No GPS records left after filtering by deployment dates.")

    DEP_LOGGER.info(f"{gps.height} GPS positions between {gps['datetime'].min()} and {gps['datetime'].max()}")
    return gps.select(
        pl.col("datetime").alias("TIME"),
        pl.col("latitude").alias("LATITUDE"),
        pl.col("longitude").alias("LONGITUDE"),
    )

WATCH_CIRCLE_SUMMARY_FIELDS = [
    "dep_id", "region", "name", "datapath", "mode", "status",
    "n_positions", "first_time", "last_time",
    "center_source", "center_lat", "center_lon", "deploy_lat", "deploy_lon", "center_to_deploy_m",
    "first_watch_circle_m", "first_out_of_radius_pct", "stretch_reprocessed",
    "watch_circle_m", "out_of_radius_pct", "out_of_radius_tolerance", "within_tolerance",
    "runtime_min", "error",
]

def append_watch_circle_summary(file_path:str, row:dict) -> None:
    """Append one deployment's row to the run's watch circle summary csv."""
    write_header = not os.path.exists(file_path)
    with open(file_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=WATCH_CIRCLE_SUMMARY_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)

def qc_watch_circle(spectra_bulk_df, site_buoys_to_process:pd.DataFrame, output_path:str, deployment_metadata:pd.DataFrame,
                    extract_drifting:bool = True, summary:dict = None):

    s = site_buoys_to_process
    
    cp = csvProcess()

    DEP_LOGGER.info(f"Calculating mooring setting")
    mainline, catenary, watch_circle = cp.calculate_watch_circle(s)

    DEP_LOGGER.info(f"Mainline = {mainline} | Catenary = {catenary} | Watch Circle = {round(watch_circle,2)}")

    if vargs.enable_median_center:
        DEP_LOGGER.info(f"Calculating median center of deployment")
        center_lat, center_lon = cp.calculate_median_center(spectra_bulk_df)
        DEP_LOGGER.info(f"Median center = ({center_lat}, {center_lon})")
    else:
        center_lat, center_lon = s.DeployLat, s.DeployLon

    DEP_LOGGER.info(f"Qualifying with respect to watch circle")
    spectra_bulk_df, out_of_radius_pct = cp.qc_watch_circle(
        spectra_bulk_df,
        deploy_lat=center_lat,
        deploy_lon=center_lon,
        watch_circle=watch_circle,
        watch_circle_fail=s.watch_circle_fail
    )

    DEP_LOGGER.info(f"Saving watch circle qc results after reprocessing")
    spectra_bulk_csv_path = cp.save_qc_watch_circle_csv(spectra_bulk_df, output_path)

    if extract_drifting:
        DEP_LOGGER.info(f"Extracting drifting periods")
        cp.extract_drifting_periods(spectra_bulk_df, output_path)

    first_watch_circle, first_out_of_radius_pct = watch_circle, out_of_radius_pct

    if out_of_radius_pct >= s.out_of_radius_tolerance:
        
        DEP_LOGGER.info(f"First watch circle QC not satisfactory, {out_of_radius_pct}% out of radius (> tolerance = {s.out_of_radius_tolerance})")
        DEP_LOGGER.info(f"Reaplying strech factor over calculated mooring setting")
        
        mainline, catenary, watch_circle = cp.calculate_watch_circle(s, reprocess=True)

        DEP_LOGGER.info(f"Requalifying with respect to watch circle (={watch_circle})")
        spectra_bulk_df, out_of_radius_pct = cp.qc_watch_circle(
                                                    spectra_bulk_df,
                                                    deploy_lat=center_lat,
                                                    deploy_lon=center_lon,
                                                    watch_circle=watch_circle,
                                                    watch_circle_fail=s.watch_circle_fail
                                                )

        DEP_LOGGER.info(f"Saving watch circle qc results after reprocessing")
        spectra_bulk_csv_path = cp.save_qc_watch_circle_csv(spectra_bulk_df, output_path)
        
        if extract_drifting:
            DEP_LOGGER.info(f"Extracting drifting periods after reprocessing")
            cp.extract_drifting_periods(spectra_bulk_df, output_path, reprocess=True)

        if out_of_radius_pct < s.out_of_radius_tolerance:
            DEP_LOGGER.info(f"Requalification successful, {out_of_radius_pct}% out of radius (< tolerance = {s.out_of_radius_tolerance})")
        else:
            DEP_LOGGER.warning(f"Requalification still not satisfactory, {out_of_radius_pct}% out of radius (>= tolerance = {s.out_of_radius_tolerance})")
        

    p = Plots(site_name=site_buoys_to_process.loc['name'],
                  deployment_folder=site_buoys_to_process.loc["datapath"],
                  output_path=output_path)
    p.map_positions_shapefiles(data=spectra_bulk_df.to_pandas(),
                               deployment_center=(center_lat, center_lon),
                               watch_circle=watch_circle,
                               map_coverage=(800,40,10,5,1,.3),
                               figsize=(15,5))

    if out_of_radius_pct >= s.out_of_radius_tolerance: 
        DEP_LOGGER.warning(f"{out_of_radius_pct}% out of radius (watchcircle = {round(watch_circle,2)}), greater then tolerance ({s.out_of_radius_tolerance}%). CSV with qc_flag_watch saved as {spectra_bulk_csv_path}")

    GENERAL_LOGGER.warning(f"WATCH CIRCLE: {round(watch_circle,2)}")
    GENERAL_LOGGER.warning(f"OUT OF RADIUS: {round(out_of_radius_pct,2)}")

    if summary is not None:
        summary.update(
            n_positions=spectra_bulk_df.height,
            first_time=spectra_bulk_df["TIME"].min(),
            last_time=spectra_bulk_df["TIME"].max(),
            center_source="median" if vargs.enable_median_center else "DeployLat/DeployLon",
            center_lat=round(float(center_lat), 6),
            center_lon=round(float(center_lon), 6),
            deploy_lat=s.DeployLat,
            deploy_lon=s.DeployLon,
            center_to_deploy_m=round(geodesic((center_lat, center_lon), (s.DeployLat, s.DeployLon)).meters, 1),
            first_watch_circle_m=round(first_watch_circle, 2),
            first_out_of_radius_pct=first_out_of_radius_pct,
            stretch_reprocessed=first_out_of_radius_pct >= s.out_of_radius_tolerance,
            watch_circle_m=round(watch_circle, 2),
            out_of_radius_pct=out_of_radius_pct,
            out_of_radius_tolerance=s.out_of_radius_tolerance,
            within_tolerance=out_of_radius_pct < s.out_of_radius_tolerance,
        )

    DEP_LOGGER.info(f"Storing watch_circle in deployment metadata")
    deployment_metadata.loc["watch_circle", "metadata_wave_buoy"] = round(watch_circle,0)

    spectra_bulk_df = cp.rename_qc_watch_circle_column(spectra_bulk_df)

    return spectra_bulk_df, deployment_metadata

def filter_watch_circle(disp, gps, site_buoys_to_process) -> list[pl.DataFrame]:
    
    """
    1. calculate distance between metadata centroid and mean centroid, create one column for each
    2. calculate watch circle from metadata: sqrt( buoy_info.mainline_length^2 - buoy_info.DeployDepth^2) + buoy_info.catenary_length;
    3. create watch_circle_multiplier variable = 1.25
    4. 
    
    """

    


    cp = csvProcess()
    deploy_lat, deploy_lon = site_buoys_to_process.loc['DeployLat'], site_buoys_to_process.loc['DeployLon']
    watch_circle = site_buoys_to_process.loc['watch_circle_manual']

    gps_renamed = gps.rename({'latitude':'LATITUDE', 'longitude':'LONGITUDE'})
    gps_filtered, percentage_cropped = cp.filter_watch_circle_geodesic(dataframe=gps_renamed, deploy_lat=deploy_lat, deploy_lon=deploy_lon, max_distance=watch_circle,
                                                   percentage_threshold=.97)
    DEP_LOGGER.info(f"watch circle crop = {round(percentage_cropped*100,2)}% of data")
    gps = gps_filtered.rename({'LATITUDE':'latitude', 'LONGITUDE':'longitude'})
    
    disp = cp.filter_deployment_dates(dataframe=disp, 
                                      deploy_start=gps['datetime'][0], 
                                      deploy_end=gps['datetime'][-1], hours_crop=3)

    return disp, gps

def calculate_spectra_from_displacements(disp: pl.DataFrame,
                                         enable_dask:bool,
                                         calculate_waves_partition:bool,
                                         deploy_depth:float,
                                         qc:bool):  

    s = Spectra()
    
    DEP_LOGGER.info(f"Setting spectra calculation parameters")
    info = {
        "hab": None,
        "fmaxSS": 1/8,
        "fmaxSea": 1/2,
        "bad_data_thresh": 2/3,
        "hs0_thresh": 3,
        "t0_thresh": 5,
        'h': deploy_depth,
        'QC': qc,
        'steepnes_thresh': 1/7,
        # 'fmin': 1/10
    }
    
    fs = 2.5
    min_samples = s.calculate_min_samples(fs=fs, spec_window=30)
    nfft = s.calculate_nfft(fs=fs, spec_window=30)
    merge = s.define_merging(nfft=nfft)
    nover = 0.5

    # if enable_dask:
    #     DEP_LOGGER.info(f"Processing dask chunks for spectra calculation")
    #     disp_chunks_30m = s.generate_time_chunks(disp, time_chunk='30m')
    #     disp_chunks_30m = s.filter_insufficient_samples(disp_chunks_30m, min_samples)
        
    #     DEP_LOGGER.info(f"Splitting dask chunks by the number of workers (= {num_workers})")
    #     disp_dask_chunks = s.generate_dask_chunks(disp_chunks_30m, num_workers)

    #     DEP_LOGGER.info(f"Creating dask tasks")
    #     disp_tasks = [dask.delayed(s.process_dask_chunk)
    #             (dask_chunk, nfft, nover, fs, merge, 'xyz', info) 
    #             for dask_chunk in disp_dask_chunks]

    #     DEP_LOGGER.info(f"Computing dask tasks")
    #     spectra_bulk_results = dask.compute(*disp_tasks)

    #     DEP_LOGGER.info(f"Concatenating dask computed results")
    #     spectra_bulk_df = pl.concat(spectra_bulk_results)

    #     return spectra_bulk_df
    
    # else:
    #     DEP_LOGGER.info(f"Calculating spectra with whole displacements data")
    #     return s.spectra_from_dataframe(disp, nfft, nover, fs, merge, 'xyz', min_samples, info)
    if enable_dask:
        DEP_LOGGER.info("Processing Dask chunks for spectra calculation")

        disp_chunks_30m = s.generate_time_chunks(disp, time_chunk='30m')
        disp_chunks_30m = s.filter_insufficient_samples(disp_chunks_30m, min_samples)

        DEP_LOGGER.info(f"Splitting Dask chunks by the number of workers (= {num_workers})")
        disp_dask_chunks = s.generate_dask_chunks(disp_chunks_30m, num_workers)

        DEP_LOGGER.info("Initializing Dask client")
        client = Client(n_workers=num_workers)

        DEP_LOGGER.info("Scattering chunks to workers")
        scattered_chunks = client.scatter(disp_dask_chunks)

        DEP_LOGGER.info("Submitting Dask tasks")
        futures = [
            client.submit(
                s.process_dask_chunk,
                chunk,
                nfft,
                nover,
                fs,
                merge,
                'xyz',
                info,
                calculate_waves_partition
            )
            for chunk in scattered_chunks
        ]

        DEP_LOGGER.info("Gathering computed results from workers")
        spectra_bulk_results = client.gather(futures)
        spectra_bulk_results = [df for df in spectra_bulk_results if not df.is_empty()]  # chunks fully rejected by displacement QC

        DEP_LOGGER.info("Concatenating Dask computed results")
        spectra_bulk_df = pl.concat(spectra_bulk_results)

        client.close()
            
        return spectra_bulk_df

    else:
        DEP_LOGGER.info("Calculating spectra with whole displacements data")
        return s.spectra_from_dataframe(
            disp,
            nfft,
            nover,
            fs,
            merge,
            'xyz',
            min_samples,
            info,
            calculate_waves_partition
        )

def split_bulk_partitioned(output_path, spectra_bulk_df:pl.DataFrame) -> pl.DataFrame:

    partitioned_variables = [
                    'hsSea', 
                    'Tm1Sea', 
                    'Tm2Sea', 
                    'mdir1Sea', 
                    'mdir2Sea', 
                    'sea_T_limits', 
                    'hsSwell', 
                    'Tm1Swell', 
                    'Tm2Swell', 
                    'mdir1Swell', 
                    'mdir2Swell', 
                    'swell_T_limits'
                ]

    spectra_variables = ['FREQUENCY', 'A1', 'B1', 'A2', 'B2', 'ENERGY']

    waves_bulk_partitioned = spectra_bulk_df.drop(spectra_variables)

    for partition in ("sea", "swell"):
        waves_bulk_partitioned = waves_bulk_partitioned.with_columns(
            pl.col(f"{partition}_T_limits").arr.get(0).alias(f"{partition}_T_min"),
            pl.col(f"{partition}_T_limits").arr.get(1).alias(f"{partition}_T_max"),
        ).drop(f"{partition}_T_limits")

    file_path = os.path.join(output_path, "waves_bulk_partitioned.csv")
    waves_bulk_partitioned.write_csv(file_path)

    return spectra_bulk_df.drop(partitioned_variables)

def generate_spectra_NC_file(spectra_bulk_df,
                            gps,
                            site_name,
                            deployment_metadata,
                            buoys_metadata,
                            regional_metadata,
                            site_buoys_to_process,
                            deploy_start,
                            deploy_end,
                            raw_data_path,
                            output_path,
                            qc:bool=True
                            ) -> None:
    
    
    # Process Spectra -------------------------------    spectra = Spectra().select_parameters(spectra_bulk_df, dataset_type="spectra")    
    
    # QC -------------------------------

    # if qc:
        
    #     sqc = WaveBuoySpectralQC(config_id=1)

    #     spectra = qc.create_global_qc_columns(data=spectra)


    # else:
    #     spectra_qc = None


    # Generate Spectra NC File ------------------------
    DEP_LOGGER.info(f"Composing dataset")
    spectra_ds = ncSpectra().compose_dataset(spectra_bulk_df)
    
    DEP_LOGGER.info(f"Loading attributes")
    nc_atts_comp = ncAttrsComposer(buoys_metadata=buoys_metadata,
                                    deployment_metadata=deployment_metadata,
                                   regional_metadata=regional_metadata,
                                   parameters_type="spectral")
    
    DEP_LOGGER.info(f"Assigning general attributes")
    spectra_ds = nc_atts_comp.assign_general_attributes(dataset=spectra_ds, site_name=site_name)
    # DEP_LOGGER.info("general attributes assigned to embedded dataset")
    
    DEP_LOGGER.info(f"Creating timeseries variable")
    spectra_ds = ncSpectra().create_timeseries_variable(dataset=spectra_ds)
    # DEP_LOGGER.info("time series variable created")

    DEP_LOGGER.info(f"Extracting time periods")
    start_end_dates = ncWriter().extract_start_end_dates_list(dataset_objects=(spectra_ds,))

    DEP_LOGGER.info(f"Converting time to CF conventions")
    spectra_ds = ncSpectra().convert_time_to_CF_convention(spectra_ds)
     # DEP_LOGGER.info("dataset objects time dimension processed to conform to CF conventions")

    DEP_LOGGER.info(f"Assigning variables attributes")
    spectra_ds = nc_atts_comp.assign_variables_attributes(dataset=spectra_ds)
    # DEP_LOGGER.info("variables attributes assigned to datasets")
    
    DEP_LOGGER.info(f"Composing file names")
    nc_file_names = ncWriter().compose_file_names(
                                site_id=site_name,
                                periods=start_end_dates,
                                deployment_metadata=deployment_metadata,
                                parameters_type="spectral")
    
    DEP_LOGGER.info(f"Saving datasets as {nc_file_names}")
    ncWriter().save_nc_file(output_path=output_path,
                            file_names=nc_file_names,
                            dataset_objects=(spectra_ds,)
                        )
    
    DEP_LOGGER.info(f"WAVE-SPECTRA netCDFs successfully generated")

    return spectra_ds
    
def generate_bulk_NC_file(spectra_bulk_df,
                        gps,
                        temp,
                        site_name,
                        deployment_metadata,
                        buoys_metadata,
                        regional_metadata,
                        site_buoys_to_process,
                        deploy_start,
                        deploy_end,
                        raw_data_path,
                        output_path,
                        generate_plots:bool = True,
                        report_qc:bool = True) -> None:

    bulk = Spectra().select_parameters(spectra_bulk_df, dataset_type="bulk")  

    DEP_LOGGER.info(f"Starting Bulk parameters qualification")
    
    DEP_LOGGER.info(f"Converting to pandas dataframe")
    bulk_df = bulk.to_pandas()

    DEP_LOGGER.info(f"Loading QC (config_id = {site_buoys_to_process.qc_config})")
    qc = WaveBuoyQC(config_id=site_buoys_to_process.qc_config)
            
    DEP_LOGGER.info(f"Creating global qc column")
    bulk_df = qc.create_global_qc_columns(data=bulk_df)
    
    qc.data = bulk_df
    DEP_LOGGER.info(f"Extracting parameters to QC")
    parameters_to_qc = qc.get_parameters_to_qc(data=bulk_df, qc_config=qc.qc_config)           
    
    DEP_LOGGER.info(f"Performing qualification")
    bulk_qualified = qc.qualify(data=bulk_df,
                                parameters=parameters_to_qc,
                                parameter_type="waves",
                                gross_range_test=True,
                                rate_of_change_test=True,
                                flat_line_test=True,
                                mean_std_test=True,
                                spike_test=True)
   
    DEP_LOGGER.info(f"Saving QC results as csvs")
    bulk_df.to_csv(os.path.join(output_path, "bulk_qc_subflags.csv"), index=False)
    bulk_qualified.to_csv(os.path.join(output_path, "bulk_qc.csv"), index=False)
    DEP_LOGGER.info("Bulk parameters qualification successfull")
    
    if isinstance(temp, pl.DataFrame) and not temp.is_empty():
        DEP_LOGGER.info(f"Starting temperature qualification")

        DEP_LOGGER.info(f"Converting to pandas dataframe")
        temp_df = temp.to_pandas()

                     
        DEP_LOGGER.info(f"Creating global qc column")
        temp_df = qc.create_global_qc_columns(data=temp_df)
        
        qc.data = temp_df
        DEP_LOGGER.info(f"Extracting parameters to QC")
        parameters_to_qc_temp = qc.get_parameters_to_qc(data=temp_df, qc_config=qc.qc_config)
        
        DEP_LOGGER.info(f"Performing qualification")
        temp_qualified = qc.qualify(data=temp_df,
                                    parameters=parameters_to_qc_temp,
                                    parameter_type="temp",
                                    gross_range_test=True,
                                    rate_of_change_test=True,
                                    flat_line_test=True,
                                    mean_std_test=True,
                                    spike_test=True)
        
        DEP_LOGGER.info(f"Saving QC results as csvs")
        temp_qualified.to_csv(os.path.join(output_path, "temp_qc.csv"), index=False)
        temp_df.to_csv(os.path.join(output_path, "temp_qc_subflags.csv"), index=False)
        
        DEP_LOGGER.info("Temp qualification successfull")

    else:
        DEP_LOGGER.info(f"No temp data")
        temp_qualified = None
        temp_df = None
        

    DEP_LOGGER.info(f"Composing dataset")
    bulk_ds = ncBulk().compose_dataset(waves=bulk_qualified, temp=temp_qualified)
    
    DEP_LOGGER.info(f"Converting data types")
    bulk_ds = Process.convert_dtypes(dataset=bulk_ds, parameters_type="bulk")
    DEP_LOGGER.info("variables dtypes converted and now conforming to template")

    DEP_LOGGER.info(f"Loading attributes")
    nc_atts_comp = ncAttrsComposer(buoys_metadata=buoys_metadata,
                                    deployment_metadata=deployment_metadata,
                                   regional_metadata=regional_metadata,
                                   parameters_type="bulk")
    
    DEP_LOGGER.info(f"Assigning general attributes")
    bulk_ds = nc_atts_comp.assign_general_attributes(dataset=bulk_ds, site_name=site_name)
    
    DEP_LOGGER.info(f"Creating timeseries variable")
    bulk_ds = ncBulk().create_timeseries_variable(dataset=bulk_ds)

    DEP_LOGGER.info(f"Extracting time periods")
    start_end_dates = ncWriter().extract_start_end_dates_list(dataset_objects=(bulk_ds,))

    DEP_LOGGER.info(f"Converting time to CF conventions")
    bulk_ds = ncBulk().convert_time_to_CF_convention(bulk_ds)

    DEP_LOGGER.info(f"Assigning variables attributes")
    bulk_ds = nc_atts_comp.assign_variables_attributes(dataset=bulk_ds)

    DEP_LOGGER.info(f"Composing file names")
    nc_file_names = ncWriter().compose_file_names(
                                site_id=site_name,
                                periods=start_end_dates,
                                deployment_metadata=deployment_metadata,
                                parameters_type="bulk")
    
    DEP_LOGGER.info(f"Saving datasets as {nc_file_names}")
    ncWriter().save_nc_file(output_path=output_path,
                            file_names=nc_file_names,
                            dataset_objects=(bulk_ds,),
                            parameters_type="bulk"
                        )

    DEP_LOGGER.info(f"WAVE-PARAMETERS netCDFs successfully generated")

    if generate_plots:
        p = Plots(site_name=site_name,
                  deployment_folder=site_buoys_to_process.loc["datapath"],
                  output_path=output_path)

        DEP_LOGGER.info(f"Generating subflags plots for each variable")
        p.qc_subflags_each_variable(dataset=bulk_ds,
                                    waves_subflags=bulk_df, 
                                    temp_subflags=temp_df,
                                            )

    if report_qc:
        DEP_LOGGER.info(f"Generating QC report for wave parameters")
        qc.report_qc([bulk_df, temp_df], parameters_to_qc, output_path)

def generate_raw_displacements_NC_files(disp,
                                        gps,
                                        site_name,
                                        deployment_metadata,
                                        buoys_metadata,
                                        regional_metadata,
                                        site_buoys_to_process,
                                        deploy_start,
                                        deploy_end,
                                        raw_data_path,
                                        output_path
                                        ) -> None:

    # cp = csvProcess()
    # disp = cp.filter_deployment_dates(dataframe=disp, deploy_start=deploy_start, deploy_end=deploy_end)

    # filter watchcircle
    DEP_LOGGER.info(f"Composing dataset")
    disp_ds = ncDisp().compose_dataset(data=disp, data_gps=gps)

    DEP_LOGGER.info(f"Loading attributes")
    nc_atts_comp = ncAttrsComposer(buoys_metadata=buoys_metadata,
                                    deployment_metadata=deployment_metadata,
                                   regional_metadata=regional_metadata,
                                   parameters_type="displacements") 

    DEP_LOGGER.info(f"Assigning general attributes")
    disp_ds = nc_atts_comp.assign_general_attributes(dataset=disp_ds, site_name=site_name)
    
    DEP_LOGGER.info(f"Creating timeseries variable")
    disp_ds = ncSpectra().create_timeseries_variable(dataset=disp_ds)
    # # DEP_LOGGER.info("time series variable created")

    DEP_LOGGER.info(f"Extracting fortnightly periods")
    fortnight_periods = ncDisp().extract_fortnightly_periods_dataset(dataset=disp_ds)

    DEP_LOGGER.info(f"Splitting global dataset into fortnightly datasets")
    disp_ds_objects, fortnight_periods = ncDisp().split_dataset_fortnightly(dataset=disp_ds, periods=fortnight_periods)
    
    DEP_LOGGER.info(f"Converting time to CF conventions")
    disp_ds_objects = ncSpectra().convert_time_to_CF_convention_ds_list(disp_ds_objects)
   
    DEP_LOGGER.info(f"Assigning variables attributes")
    disp_ds_objects = nc_atts_comp.assign_variables_attributes_dataset_objects(dataset_objects=disp_ds_objects)

    DEP_LOGGER.info(f"Composing file names")
    nc_file_names = ncWriter().compose_file_names(
                                site_id=site_name,
                                periods=fortnight_periods,
                                deployment_metadata=deployment_metadata,
                                parameters_type="displacements")
    
    DEP_LOGGER.info(f"Saving datasets as {nc_file_names}")
    ncWriter().save_nc_file(output_path=output_path,
                            file_names=nc_file_names,
                            dataset_objects=disp_ds_objects,
                            parameters_type='displacements'
                        )

# def log_reports_buoys_to_process(all_buoys_to_process:pd.DataFrame, site_buoys_to_process:pd.Series, deployment_medatada:pd.DataFrame) -> None:
    
#     # match = all_buoys_to_process["dep_id"] == site_buoys_to_process["dep_id"]

#     # all_buoys_to_process.loc[match, "out_of_radius"] = deployment_medatada.loc["out_of_radius_pct", "metadata_wave_buoy"]
#     # all_buoys_to_process.loc[match, "ignored_files"] = deployment_medatada.loc["ignored_files", "metadata_wave_buoy"]
#     # all_buoys_to_process.loc[match, "files_fail"] = deployment_medatada.loc["files_fail", "metadata_wave_buoy"]


if __name__ == "__main__":
    
    load_dotenv()
    vargs = args_aodn_processing()

    num_workers = max(cpu_count()//2, 1)
  
    imos_logging = IMOSLogging()
    
    run_stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    GENERAL_LOGGER = IMOSLogging().logging_start(logger_name=f"{run_stamp}_{vargs.region}_general_logger.log",
                                                logging_filepath=os.getenv("GENERAL_LOGGER_PATH"))

    summary_dir = os.getenv("GENERAL_LOGGER_PATH") or os.getenv("DM_DATA_PATH")
    summary_mode = "position_assessment" if vargs.position_assessment else "full"
    watch_circle_summary_path = os.path.join(summary_dir, f"{run_stamp}_{vargs.region}_{summary_mode}_watch_circle_summary.csv")
    GENERAL_LOGGER.info(f"Watch circle summary will be written to {watch_circle_summary_path}")

    all_buoys_to_process, buoys_to_process, region_path = WaveBuoy().load_buoys_to_process()
    # all_buoys_to_process.to_csv(os.path.join(region_path, "delayed_mode_buoys_to_process_backup.csv"), index=False)

    log_dep_ids = buoys_to_process[['dep_id', 'name', 'datapath']].to_dict(orient='records')
    GENERAL_LOGGER.info(f"Deployments being processed: {json.dumps(log_dep_ids, indent=6)}")

    for idx, site in buoys_to_process.iterrows():
        
        start_exec_time = time.time()
        DEP_LOGGER = None  # not yet created for this deployment
        summary = {"dep_id": site.dep_id, "region": site.region, "name": site.loc["name"],
                   "datapath": site.datapath, "mode": summary_mode, "status": "error"}

        try:

            dm_deployment_path, output_path = process_paths(site, vargs.output_path)

            DEP_LOGGER = imos_logging.logging_start(logging_filepath=output_path,
                                                    logger_name="DM_processing.log")
            
            GENERAL_LOGGER.info("="*10 + f" {os.path.basename(dm_deployment_path)} " + "="*50)
            GENERAL_LOGGER.info(f"Deployment file path: {dm_deployment_path}")
            
            DEP_LOGGER.info(f"DM Processing started - {site.dep_id} ".upper())
            DEP_LOGGER.info(f"Deployment file path: {dm_deployment_path}")

            DEP_LOGGER.info(f"Metadata loading ".upper() + "="*50)
            metadata = load_metadata(site, dm_deployment_path)
            
            metadata_args = MetadataArgs(
                                site_name=metadata['site_name'],
                                deployment_metadata=metadata['deployment_metadata'],
                                buoys_metadata=metadata['buoys_metadata'],
                                regional_metadata=metadata['regional_metadata'],
                                site_buoys_to_process=site,
                                deploy_start=metadata['deploy_start'],
                                deploy_end=metadata['deploy_end'],
                                raw_data_path=metadata['raw_data_path'],
                                output_path=output_path
                            )

            if vargs.position_assessment:
                DEP_LOGGER.info(f"Position assessment (GPS only) ".upper() + "="*50)
                pa_output_path = os.path.join(output_path, "position_assessment")
                os.makedirs(pa_output_path, exist_ok=True)

                positions = load_positions_from_SD(metadata['raw_data_path'],
                                                   instrument=site.instrument,
                                                   timezone=site.timezone,
                                                   deploy_start=metadata_args.deploy_start,
                                                   deploy_end=metadata_args.deploy_end,
                                                   time_crop_start=site.time_crop_start,
                                                   time_crop_end=site.time_crop_end)

                _, metadata['deployment_metadata'] = qc_watch_circle(positions, site, pa_output_path,
                                                                     metadata['deployment_metadata'],
                                                                     extract_drifting=False, summary=summary)
                summary["status"] = "ok"

                GENERAL_LOGGER.info(f"Position assessment finished in {round((time.time() - start_exec_time)/60, 2)} min")
                DEP_LOGGER.info(f"Position assessment finished, outputs in {pa_output_path}. Skipping to next deployment.")
                imos_logging.logging_stop(logger=DEP_LOGGER)
                continue

            DEP_LOGGER.info(f"SD card data processing ".upper() + "="*50)
            results = process_from_SD(metadata['raw_data_path'],
                                      metadata['deployment_metadata'],
                                      instrument=site.instrument,
                                      process_zero_files=vargs.process_zero_files,
                                      disp_manual_injection=vargs.disp_manual_injection)
            
            results = filter_dates(results, 
                                    metadata_args.site_buoys_to_process.timezone, 
                                    metadata_args.deploy_start,
                                    metadata_args.deploy_end,
                                    metadata_args.site_buoys_to_process.time_crop_start,
                                    metadata_args.site_buoys_to_process.time_crop_end)
            
            if "smart" in site.instrument.lower():
                DEP_LOGGER.info("Saving smart mooring data nodes as separate csvs")
                smart_mooring_data_to_csv(output_path, results)

            DEP_LOGGER.info(f"Spectra Calculation ".upper() + "="*50)
            spectra_bulk_df = calculate_spectra_from_displacements(results['displacements'],
                                                                   vargs.enable_dask,
                                                                   vargs.calculate_waves_partition,
                                                                   site.DeployDepth,
                                                                   vargs.displacements_qc)

            DEP_LOGGER.info(f"Spectra results processing ".upper() + "="*50)
            spectra_bulk_df = align_gps(spectra_bulk_df, results['gps'])

            if vargs.calculate_waves_partition:
                DEP_LOGGER.info(f"Saving partitioned data bulk waves with partitioned data to a csv file.")
                spectra_bulk_df = split_bulk_partitioned(output_path, spectra_bulk_df)

            DEP_LOGGER.info(f"Spectra results watch circle qualification ".upper() + "="*50)
            spectra_bulk_df, metadata['deployment_metadata'] = qc_watch_circle(spectra_bulk_df, site, output_path, metadata['deployment_metadata'],
                                                                               summary=summary)

            # log_reports_buoys_to_process(all_buoys_to_process, metadata_args.site_buoys_to_process, metadata_args.deployment_metadata)

            DEP_LOGGER.info(f"WAVE-SPECTRA AODN compliant file generation step ".upper() + "="*50)
            spectra_qc = generate_spectra_NC_file(spectra_bulk_df, results['gps'], **vars(metadata_args))

            DEP_LOGGER.info(f"WAVE-PARAMETERS AODN compliant file generation step ".upper() + "="*50)
            generate_bulk_NC_file(spectra_bulk_df, results['gps'], results['surface_temp'], **vars(metadata_args))

            DEP_LOGGER.info(f"RAW-DISPLACEMENTS AODN compliant file generation step ".upper() + "="*50)
            generate_raw_displacements_NC_files(results['displacements'], results['gps'], **vars(metadata_args))

            summary["status"] = "ok"
            GENERAL_LOGGER.info(f"Processsing finished in {round((time.time() - start_exec_time)/60, 2)} min")
            DEP_LOGGER.info(f"Processsing finished in {round((time.time() - start_exec_time)/60, 2)} min")
            imos_logging.logging_stop(logger=DEP_LOGGER)

            # GENERAL_LOGGER.info(f"buoys to process saved as delayed_mode_buoys_to_process.csv")
            # all_buoys_to_process.to_csv(os.path.join(region_path, "delayed_mode_buoys_to_process_reports.csv"), index=False)

        except Exception as e:
            summary["error"] = str(e)[:300]
            GENERAL_LOGGER.error(str(e), exc_info=True)
            if DEP_LOGGER is None:  # failed before the deployment log was created
                continue
            DEP_LOGGER.error(str(e), exc_info=True)

            DEP_LOGGER_file_path = imos_logging.get_log_file_path(logger=DEP_LOGGER)
            imos_logging.logging_stop(logger=DEP_LOGGER)
            error_DEP_LOGGER_file_path = imos_logging.rename_log_file_if_error(site_name=site.loc['name'],
                                                                        file_path=DEP_LOGGER_file_path,
                                                                        script_name=os.path.basename(__file__).removesuffix(".py"),
                                                                        add_runtime=False)
            continue

        finally:
            summary["runtime_min"] = round((time.time() - start_exec_time)/60, 2)
            try:
                append_watch_circle_summary(watch_circle_summary_path, summary)
            except Exception as e:
                GENERAL_LOGGER.error(f"Could not write watch circle summary row for dep_id {site.dep_id}: {e}")

    GENERAL_LOGGER.info(f"Watch circle summary saved as {watch_circle_summary_path}")
    GENERAL_LOGGER.info("Processing finished.")
    imos_logging.logging_stop(logger=GENERAL_LOGGER)
