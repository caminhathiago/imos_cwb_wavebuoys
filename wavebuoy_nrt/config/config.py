
NC_FILE_NAME_TEMPLATE = "{operating_institution}_{monthly_datetime}_{site_id}_RT_WAVE-PARAMETERS_monthly.nc"
NC_SPECTRAL_FILE_NAME_TEMPLATE = "{operating_institution}_{monthly_datetime}_{site_id}_RT_WAVE-SPECTRA_monthly.nc"

AODN_COLUMNS_TEMPLATE = {
    # Spotters
    "timestamp": 'TIME',
    "longitude": 'LONGITUDE',
    "latitude": 'LATITUDE',
    "meanDirection": 'SSWMD',
    "meanDirectionalSpread": 'WMDS',
    "peakDirection": 'WPDI',
    "peakDirectionalSpread": 'WPDS',
    "meanPeriod": 'WPFM',
    "peakPeriod": 'WPPE',
    "significantWaveHeight": 'WSSH',
    "degrees": 'TEMP', # Spotter TEMP
    "value": 'TEMP', # SM surface temperature

    # OMC wavebuoys
    'hs': "WSSH",
    'tp': 'WPPE',
    'tm': 'WPFM',
    'mean_direction': 'SSWMD',
    'peak_direction': 'WPDI',
    'hs_sea': '',
    'tp_sea': '',
    'tm_sea': '',
    'mean_sea_direction': '',
    'peak_sea_direction': '',
    'hs_swell': '',
    'tp_swell': '',
    'tm_swell': '',
    'mean_swell_direction': '',
    'peak_swell_direction': '',
    'hmax': 'WMXH'
    
}

AODN_SPECTRAL_COLUMNS_TEMPLATE = {
    "timestamp": 'TIME',
    "longitude": 'LONGITUDE',
    "latitude": 'LATITUDE',
    "frequency": 'FREQUENCY',
    "a1": 'A1',
    "b1": 'B1',
    "a2": 'A2',
    "b2": 'B2',
    "varianceDensity": 'ENERGY',
    "direction": 'DIRECTION',
    "directionalSpread": 'DIRSPREAD',
    "df": "DIFFREQUENCY"
}