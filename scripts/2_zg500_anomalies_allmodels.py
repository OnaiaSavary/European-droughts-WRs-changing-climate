"""
CMIP6 weather regimes, present period (1990-2020).
Usage: python 2_zg500_anomalies_allmodels.py <MODEL>
Inputs:  zg500/<MODEL>/present/{membres.txt, zg500_<member>.nc}
         WR/{regimes_1991_2020.nc, eofs_1991_2020.nc, centroids.csv}
Outputs: WR/<MODEL>/present/ (CMOD, clusters, composites)

FUTURE (SSP2-4.5): PERIOD = "SSP245", YEAR_START = 2069, YEAR_END = 2099
The 1991-2020 reference EOFs and centroids are unchanged.
"""
import warnings
warnings.filterwarnings('ignore')
import xarray as xr
import numpy as np
import pandas as pd
import xclim
from eofs.xarray import Eof
from scipy.interpolate import splrep, BSpline
import os
import re
import shutil
import sys
import cftime
import os
import numpy as np
import subprocess
from scipy.spatial.distance import cdist
from collections import Counter

# Set sequences lasting <= jours_min days to 0 (unclassified)
def declassification(cluster,jours_min):
    result = []
    count = 1
    for i in range(1, len(cluster)):
        if cluster[i] == cluster[i - 1]:
            count += 1
        else:
            if count <= jours_min:
                result.extend([0] * count)
            else:
                result.extend([cluster[i - 1]] * count)
            count = 1
    if count <= jours_min:
        result.extend([0] * count)
    else:
        result.extend([cluster[-1]] * count)
    return result

# Renumber clusters by decreasing frequency (unused here)
def renumeroter_clusters(a,b) :
    L1 = dict(Counter(val for val in a if val != 0))
    L2 = dict(sorted(L1.items(), key=lambda x: (-x[1], x[0])))
    dico_corr = {}
    for i in range(0,len(list(L2))) :
        dico_corr[list(L2)[i]] = sorted(np.unique([k for k in a if k!=0]))[i]
    L_fin_a = a.copy()
    L_fin_b = b.copy()
    for i in range(0,len(a)):
        if a[i]!=0 :
            L_fin_a[i] = dico_corr[a[i]]
        if b[i]!=0 :
            L_fin_b[i] = dico_corr[b[i]]
        else :
            L_fin_a[i] = 0
            L_fin_b[i] = 0
    return L_fin_b

def remove_duplicate_times(ds):
    # Dates as strings (CFTime compatible)
    times_str = ds.time.dt.strftime("%Y-%m-%d").values
    # Keep the first occurrence of each date
    _, unique_indices = np.unique(times_str, return_index=True)
    # Restore time order
    unique_indices = np.sort(unique_indices)
    return ds.isel(time=unique_indices)

sous_modeles = [sys.argv[1]]
dest_dir = "/path/to/project/netcdf/zg500/"
dest_dir_WR = "/path/to/project/netcdf/WR/"

# Processed period (future: "SSP245", 2069, 2099)
PERIOD = "present"
YEAR_START, YEAR_END = 1990, 2020

print('Loading reference regimes')

REGIMES = xr.open_dataset('/path/to/project/netcdf/WR/regimes_1991_2020.nc')
REGIMES = REGIMES.rename({'longitude':'lon','latitude':'lat'}).sortby('lat')
REGIMES = REGIMES.coarsen(lon=2, lat=2, boundary='trim').mean()

EOF_1991_2020 = xr.open_dataset('/path/to/project/netcdf/WR/eofs_1991_2020.nc')
EOF_1991_2020 = EOF_1991_2020.rename({'longitude':'lon','latitude':'lat'}).sortby('lat')
EOF_1991_2020 = EOF_1991_2020.interp(lat = REGIMES.lat.values,lon = REGIMES.lon.values,kwargs={"fill_value": "extrapolate"})

# Step flags: 0 = run, 1 = skip
# Step 1: anomalies, regime attribution, composites
pretraitement1 = 0
if pretraitement1 == 0:
    for sous_modele in sous_modeles:
        print(sous_modele)
        if os.path.exists(os.path.join(dest_dir, f"{sous_modele}", PERIOD, "membres.txt")):
            directory = os.path.join(dest_dir, f"{sous_modele}", PERIOD)
            directory_WR = os.path.join(dest_dir_WR, f"{sous_modele}", PERIOD)
            os.makedirs(directory_WR, exist_ok=True)
            MEMBRE = []
            print(directory)
            with open(os.path.join(directory, "membres.txt"), "r", encoding="utf-8") as fichier:
                for ligne in fichier:
                    MEMBRE.append(ligne[:-1])
            for mbr in MEMBRE :
                print('Member '+mbr)
                zg500 = xr.open_dataset(os.path.join(directory, 'zg500_'+mbr+'.nc'))
                print('--> Interpolation')
                zg500 = zg500.sel({'plev':'5e+04'}, method = 'nearest').squeeze().drop_vars(['plev'])
                # Convert non-standard calendars
                if isinstance(zg500.time.values[0], cftime.DatetimeNoLeap):
                    print("CFTime calendar detected: converting to pandas.DatetimeIndex...")
                    time_str = [f"{t.year:04d}-{t.month:02d}-{t.day:02d} {t.hour:02d}:{t.minute:02d}:{t.second:02d}" for t in zg500.time.values]
                    time_datetime = pd.DatetimeIndex(time_str)
                    zg500 = zg500.assign_coords(time=time_datetime)
                    print("Conversion done.")
                elif isinstance(zg500.time.values[0], cftime.Datetime360Day):
                    print("360-day calendar detected: converting to pandas.DatetimeIndex...")
                    zg500 = zg500.convert_calendar("proleptic_gregorian", align_on="year")
                    print("Conversion done.")
                else:
                    print("Time already in standard format.")
                # Set time to midnight
                zg500 = zg500.assign_coords(time = zg500.time.dt.floor("D"))
                zg500 = zg500.sel(time = zg500['time'].dt.year >= YEAR_START, drop=True)
                zg500 = zg500.sel(time = zg500['time'].dt.year <= YEAR_END, drop=True)
                zg500 = remove_duplicate_times(zg500)
                zg500 = zg500.interp(lat = REGIMES.lat.values,lon = REGIMES.lon.values,kwargs={"fill_value": "extrapolate"})
                # Linear trend
                zg500_mean = zg500.mean(dim=['lon', 'lat'])
                long = len(zg500_mean.time.values)
                x = np.arange(0,long)
                y = zg500_mean.zg.values
                # Slope of the spatial mean over the period
                coeff = np.polyfit(x, y, 1)
                zg500_detrend = zg500.copy()
                trend = coeff[0]*x
                # Remove the linear trend
                print('--> Removing linear trend')
                for lon_ind in range (0,len(zg500.lon.values)) :
                    for lat_ind in range (0,len(zg500.lat.values)) :
                        zg500_detrend['zg'][:,lat_ind,lon_ind] = zg500['zg'][:,lat_ind,lon_ind] - trend
                # Daily climatology
                print('--> Climatology')
                zg500_detrend = zg500_detrend.assign_coords(day=zg500_detrend['time.day'], month=zg500_detrend['time.month'])
                zg500_detrend.to_netcdf(os.path.join(directory, 'zg500_detrend_'+mbr+'.nc'), encoding = {"time": {"dtype": "double"}})
                zg500_detrend = zg500_detrend.assign_coords(day=zg500_detrend['time.day'], month=zg500_detrend['time.month'])
                climatology = zg500_detrend.groupby('time.dayofyear')
                climatology = climatology.mean(dim='time')
                # Spline smoothing of the climatology
                climatology_spline = climatology.copy()
                for lon_ind in range (0,len(zg500_detrend.lon.values)) :
                    for lat_ind in range (0,len(zg500_detrend.lat.values)) :
                        # Spline smoothing of the climatology
                        d = climatology.isel({'lat':lat_ind, 'lon':lon_ind}, drop = True)
                        x = np.arange(0,len(d.dayofyear.values)*3)
                        y = np.tile(d['zg'].values,3)
                        y[len(y)-1] = y[0]
                        tck_s = splrep(x, y, s=len(x)*10)
                        climatology_spline['zg'][:,lat_ind,lon_ind] = BSpline(*tck_s)(x)[len(d.dayofyear.values):len(d.dayofyear.values)*2]
                # Anomalies
                print('--> Anomalies')
                zg500_anomalies = zg500_detrend.drop_vars('time_bnds').groupby("time.dayofyear") - climatology_spline
                zg500_anomalies = zg500_anomalies.drop_vars(['dayofyear','month','day'])
                zg500_anomalies.to_netcdf(os.path.join(directory, 'zg500_anomalies_'+mbr+'.nc'), encoding = {"time": {"dtype": "double"}})
                # 5-day running mean
                print('--> Filtering')
                zg500_filtered = zg500_anomalies.rolling(time=5, center=True).mean()
                zg500_filtered.to_netcdf(os.path.join(directory, 'zg500_filtered_anomalies_'+mbr+'.nc'), encoding = {"time": {"dtype": "double"}})
                # Normalisation factor: spatial mean of the 31-day running standard deviation
                print('--> Normalisation factor')
                zg500_std = zg500_anomalies.rolling(time=31, center=True).std().mean(dim = ('lon','lat'))
                zg500_std.to_netcdf(os.path.join(directory, 'zg500_std_anomalies_'+mbr+'.nc'), encoding = {"time": {"dtype": "double"}})
                # Normalisation
                print('--> Normalisation')
                zg500_normalized = zg500_filtered['zg'][:]/zg500_std.zg
                zg500_normalized.to_netcdf(os.path.join(directory, 'zg500_normalized_anomalies_'+mbr+'.nc'), encoding = {"time": {"dtype": "double"}})
                # Normalisation
                zg500_na = zg500_normalized
                # Trim edges (NaN from running windows)
                zg500_notnan = zg500_na.isel(time=slice(16, -16), drop=True)
                zg500 = zg500_notnan.sortby('lat')
                # Regime attribution
                print('--> Regime attribution')
                # Flatten (time, lat, lon) -> (time, points)
                zg500_notnan_flat = zg500.stack(space=("lat", "lon"))  # (time, points)
                zg500_notnan_flat_np = zg500_notnan_flat.values
                # Projection onto the reference EOFs
                EOF_1991_2020sel = EOF_1991_2020.eofs
                EOF_1991_2020sel = EOF_1991_2020sel.stack(space=("lat", "lon"))  # (mode, points)
                EOF_1991_2020_np = EOF_1991_2020sel.values
                pcs_new = np.dot(zg500_notnan_flat_np, EOF_1991_2020_np.T)  # (time, mode)
                pcs_new = pcs_new/pcs_new.std(axis = 0)
                pcs_da = xr.DataArray(pcs_new, dims=("time", "mode"), coords={"time": zg500_notnan.time, "mode": EOF_1991_2020sel.mode})
                # 7 regimes; EOF modes 0 to 13
                n_clust = 7
                n_composante = 13
                PC_1991_2020 = []
                for mod in range(0,n_composante+1):
                    PC_1991_2020.append(pcs_da.sel({'mode':mod}))
                pcs_T_1991_2020 = np.array(PC_1991_2020).transpose()
                centroids = pd.read_csv('/path/to/project/netcdf/WR/centroids.csv').values
                # Assign each day to the nearest centroid (Euclidean distance)
                distance = cdist(centroids, pcs_T_1991_2020).T
                print(distance)
                DA_correlation = [np.argmin(distance[i])+1 for i in range(0, len(distance))]
                cluster_mod_1991_2020_bis = np.array(declassification(DA_correlation,jours_min=3))
                distance = cdist(centroids, pcs_T_1991_2020).T
                # Days at distance >= 4.5 from all centroids are unclassified (0)
                cluster_mod_1991_2020_bis[[i for i in range(0,len(distance)) if (distance[i]>=4.5).all()]] = 0
                cluster_mod_1991_2020 = cluster_mod_1991_2020_bis
                print('--> Saving')
                pd.DataFrame(cluster_mod_1991_2020).to_csv(os.path.join(directory_WR,f'clusters_{YEAR_START}_{YEAR_END}_{mbr}.csv'), index=False)
                CMOD = xr.zeros_like(pcs_da.isel({'mode':0}, drop = True))
                CMOD.values = cluster_mod_1991_2020
                CMOD.to_netcdf(os.path.join(directory_WR,f'CMOD_{YEAR_START}_{YEAR_END}_{mbr}.nc'))
                print('--> Regime composite maps')
                zg500_filtered_na = zg500_filtered.isel(time=slice(16, -16), drop=True)
                try :
                    zg500_filtered_na = zg500_filtered_na.drop_vars(['lat_bnds','lon_bnds'])
                except :
                    zg500_filtered_na = zg500_filtered_na
                R = []
                n_clust = 7
                for reg in range(n_clust + 1):
                    reg_mean = zg500_filtered_na.isel(time=(cluster_mod_1991_2020 == reg)).mean(dim="time")
                    R.append(reg_mean)
                REGIMES_bueller = xr.concat(R, dim="regime")
                REGIMES_bueller.to_netcdf(os.path.join(directory_WR,f'WR_Bueller_{YEAR_START}_{YEAR_END}_{mbr}.nc'))
                zg500.close()
                zg500_normalized.close()
                zg500_std.close()
                zg500_filtered.close()
                zg500_anomalies.close()
                zg500_detrend.close()
                print()

# Step 2: seasonal and annual Z500 climatology
traitement_bis = 0

if traitement_bis == 0:
    print('Loading reference regimes')
    REGIMES = xr.open_dataset('/path/to/project/netcdf/WR/regimes_1991_2020.nc')
    REGIMES = REGIMES.rename({'longitude':'lon','latitude':'lat'}).sortby('lat')
    REGIMES = REGIMES.coarsen(lon=2, lat=2, boundary='trim').mean()
    EOF_1991_2020 = xr.open_dataset('/path/to/project/netcdf/WR/eofs_1991_2020.nc')
    EOF_1991_2020 = EOF_1991_2020.rename({'longitude':'lon','latitude':'lat'}).sortby('lat')
    EOF_1991_2020 = EOF_1991_2020.interp(lat = REGIMES.lat.values,lon = REGIMES.lon.values,kwargs={"fill_value": "extrapolate"})
    for sous_modele in sous_modeles:
        print(sous_modele)
        if os.path.exists(os.path.join(dest_dir, f"{sous_modele}", PERIOD, "membres.txt")):
            directory = os.path.join(dest_dir, f"{sous_modele}", PERIOD)
            directory_WR = os.path.join(dest_dir_WR, f"{sous_modele}", PERIOD)
            os.makedirs(directory_WR, exist_ok=True)
            MEMBRE = []
            print(directory)
            with open(os.path.join(directory, "membres.txt"), "r", encoding="utf-8") as fichier:
                for ligne in fichier:
                    MEMBRE.append(ligne[:-1])
            for mbr in MEMBRE :
                print('Member '+mbr)
                zg500 = xr.open_dataset(os.path.join(directory, 'zg500_'+mbr+'.nc'))
                print('--> Interpolation')
                zg500 = zg500.sel({'plev':'5e+04'}, method = 'nearest').squeeze().drop_vars(['plev'])
                # Convert non-standard calendars
                if isinstance(zg500.time.values[0], cftime.DatetimeNoLeap):
                    print("CFTime calendar detected: converting to pandas.DatetimeIndex...")
                    time_str = [f"{t.year:04d}-{t.month:02d}-{t.day:02d} {t.hour:02d}:{t.minute:02d}:{t.second:02d}" for t in zg500.time.values]
                    time_datetime = pd.DatetimeIndex(time_str)
                    zg500 = zg500.assign_coords(time=time_datetime)
                    print("Conversion done.")
                elif isinstance(zg500.time.values[0], cftime.Datetime360Day):
                    print("360-day calendar detected: converting to pandas.DatetimeIndex...")
                    zg500 = zg500.convert_calendar("proleptic_gregorian", align_on="year")
                    print("Conversion done.")
                else:
                    print("Time already in standard format.")
                # Set time to midnight
                zg500 = zg500.assign_coords(time = zg500.time.dt.floor("D"))
                zg500 = zg500.sel(time = zg500['time'].dt.year >= YEAR_START, drop=True)
                zg500 = zg500.sel(time = zg500['time'].dt.year <= YEAR_END, drop=True)
                zg500 = remove_duplicate_times(zg500)
                zg500 = zg500.interp(lat = REGIMES.lat.values,lon = REGIMES.lon.values,kwargs={"fill_value": "extrapolate"})
                zg500 = zg500["zg"]
                clim_season = (zg500.groupby("time.season").mean("time"))
                clim_season = clim_season.rename(season="periode")
                clim_annual = zg500.mean("time")
                clim_annual = clim_annual.expand_dims(periode=["all"])
                zg500_anom = xr.concat([clim_season, clim_annual], dim="periode")
                zg500_anom = zg500_anom.sel(periode=["DJF", "MAM", "JJA", "SON", "all"])
                zg500_anom = xr.Dataset(data_vars=dict(zg500_anom=zg500_anom), coords=dict(lon=zg500.lon, lat=zg500.lat, periode=zg500_anom.periode))
                zg500_anom.to_netcdf(os.path.join(directory, f"zg500_clim_{mbr}.nc"))
