"""
Daily SPI-3 (90 days), droughts and associated weather regimes, present period.
Usage: python 3_SPI_modele_one.py <MODEL>
Inputs:  pr/<MODEL>/present/{membres.txt, pr_land_<member>.nc},
         mask_clust_mod1_1991_2020.nc (6 regions), CMOD files from script 2
Outputs: pr/<MODEL>/present/

FUTURE (SSP2-4.5): PERIOD = "SSP245", CMOD_PERIOD = "2069_2099"
SPI is then calibrated on the future period itself.
"""
import sys
import os
import numpy as np
import pandas as pd
import xarray as xr
import gc
import warnings
from standard_precip import spi
import cftime
from standard_precip.utils import plot_index
from tqdm import tqdm

warnings.filterwarnings('ignore')
# Remove duplicate dates (unused here)
def remove_duplicate_times(ds):
    # Dates as strings (CFTime compatible)
    times_str = ds.time.dt.strftime("%Y-%m-%d").values
    # Keep the first occurrence of each date
    _, unique_indices = np.unique(times_str, return_index=True)
    # Restore time order
    unique_indices = np.sort(unique_indices)
    return ds.isel(time=unique_indices)

# Drought: SPI < seuil for >= duree_min days; events separated
# by fewer than ecart_min_sech days are merged
def carac_sech3(seuil, SPI, duree_min, ecart_min_sech):
    condition = SPI.pr.values < seuil
    indices = np.where(condition)[0]
    evenements = []
    if len(indices) > 0:
        debut = indices[0]
        for i in range(1, len(indices)):
            if indices[i] - indices[i - 1] > 1:
                fin = indices[i - 1]
                evenements.append((debut, fin))
                debut = indices[i]
        evenements.append((debut, indices[-1]))
    evenements = [(debut, fin) for debut, fin in evenements if (fin - debut + 1) >= duree_min]
    evenements_fusionnes = []
    for debut, fin in evenements:
        if not evenements_fusionnes:
            evenements_fusionnes.append((debut, fin))
        else:
            dernier_debut, dernier_fin = evenements_fusionnes[-1]
            if debut - dernier_fin - 1 < ecart_min_sech:
                evenements_fusionnes[-1] = (dernier_debut, fin)
            else:
                evenements_fusionnes.append((debut, fin))
    if evenements_fusionnes:
        jours_evenements = np.concatenate([np.arange(debut, fin + 1) for debut, fin in evenements_fusionnes])
    else:
        jours_evenements = np.array([], dtype=int)
    return evenements_fusionnes, jours_evenements

# Processed period (future: "SSP245" and "2069_2099")
PERIOD = "present"
CMOD_PERIOD = "1990_2020"

sous_modele = sys.argv[1]
dest_dir = "/path/to/project/netcdf/pr/"
membre_path = os.path.join(dest_dir, sous_modele)
membres_txt = os.path.join(membre_path, PERIOD, 'membres.txt')
directory_WR = "/path/to/project/netcdf/WR/"

if not os.path.exists(membres_txt):
    print(f"File not found: {membres_txt}")
    sys.exit(1)

list_mbr = pd.read_csv(membres_txt, header=None)[0].to_list()
mask_cluster = xr.open_dataset('/path/to/project/netcdf/mask_clust_mod1_1991_2020.nc')

# Step flags: 0 = run, 1 = skip
# 1. Seasonal and annual precipitation climatology
clim_calculated = 0
if clim_calculated == 0:
    for mbr in list_mbr:
        if os.path.exists(os.path.join(membre_path, PERIOD, f"pr_land_{mbr}.nc")):
            print(f"=== Model {sous_modele} - Member {mbr}  ===")
            pr = xr.open_dataset(os.path.join(membre_path, PERIOD, f"pr_land_{mbr}.nc"))
            pr = pr["pr"]
            clim_season = (pr.groupby("time.season").mean("time"))
            clim_season = clim_season.rename(season="periode")
            clim_annual = pr.mean("time")
            clim_annual = clim_annual.expand_dims(periode=["all"])
            pr_anom = xr.concat([clim_season, clim_annual], dim="periode")
            pr_anom = pr_anom.sel(periode=["DJF", "MAM", "JJA", "SON", "all"])
            pr_anom = xr.Dataset(data_vars=dict(pr_anom=pr_anom), coords=dict(lon=pr.lon, lat=pr.lat, periode=pr_anom.periode))
            pr_anom.to_netcdf(os.path.join(membre_path, PERIOD, f"pr_anom_{mbr}.nc"))

# 2. Gridpoint SPI (gamma, L-moments) and dry-day flag (<= -0.84)
SPI_calculated = 0
if SPI_calculated == 0:
    for mbr in list_mbr:
        if os.path.exists(os.path.join(membre_path, PERIOD, f'pr_land_{mbr}.nc')):
            print(f"=== Model {sous_modele} - Member {mbr}  ===")
            pr = xr.open_dataset(os.path.join(membre_path, PERIOD, f'pr_land_{mbr}.nc'))
            SPI_calc = xr.full_like(pr, np.nan, dtype=np.double)
            spi_rain = spi.SPI()
            for lon_ind in tqdm(range(len(pr.lon))):
                for lat_ind in range(len(pr.lat)):
                    da = pr['pr'].isel(lon=lon_ind, lat=lat_ind)
                    if not np.isnan(da.mean(skipna=True)):
                        df = pd.DataFrame({'time': pr.time.values, 'pr': da.values})
                        try:
                            df_spi = spi_rain.calculate(df, 'time', 'pr', freq="D", scale=90, fit_type="lmom", dist_type="gam")
                            SPI_calc['pr'][:, lat_ind, lon_ind] = df_spi.pr_scale_90_calculated_index.values
                        except Exception as e:
                            print(f"SPI error at gridpoint ({lat_ind},{lon_ind}) : {e}")
            out_path = os.path.join(membre_path, PERIOD, f'SPI_{mbr}.nc')
            SPI_calc.to_netcdf(out_path, encoding={"time": {"dtype": "double"}})
            print(f"Saved: {out_path}")
            print("Exporting dry-day flag dataset")
            mask1 = (SPI_calc <= -0.84).astype(int)
            dataset = xr.full_like(SPI_calc, fill_value=1, dtype=float)
            dataset = dataset.where(mask1, 0).where(~np.isnan(SPI_calc))
            out_path2 = os.path.join(membre_path, PERIOD, f'secheresse_daily_bool_{mbr}.nc')
            dataset.to_netcdf(out_path2, encoding={"time": {"dtype": "double"}})
            print("Exported")
            del pr, dataset,SPI_calc
            gc.collect()

# 3. SPI variance, per gridpoint and per region
SPI_var_computed = 0
if SPI_var_computed == 0 :
    for mbr in list_mbr:
        if os.path.exists(os.path.join(membre_path, PERIOD, f'SPI_{mbr}.nc')):
            print(f"=== Model {sous_modele} - Member {mbr}  ===")
            print(os.path.join(membre_path, PERIOD, f'SPI_{mbr}.nc'))
            SPI_calc = xr.open_dataset(os.path.join(membre_path, PERIOD, f'SPI_{mbr}.nc')).pr
            SPI_season = (SPI_calc.groupby("time.season").var("time"))
            SPI_season = SPI_season.rename(season="periode")
            SPI_annual = SPI_calc.var("time")
            SPI_annual = SPI_annual.expand_dims(periode=["all"])
            SPI_anom = xr.concat([SPI_season, SPI_annual], dim="periode")
            SPI_anom = SPI_anom.sel(periode=["DJF", "MAM", "JJA", "SON", "all"])
            SPI_anom = xr.Dataset(data_vars=dict(SPI_anom=SPI_anom), coords=dict(lon=SPI_calc.lon, lat=SPI_calc.lat, periode=SPI_anom.periode))
            SPI_anom.to_netcdf(os.path.join(membre_path, PERIOD, f"var_SPI_{mbr}.nc"))
            L = []
            for i in range(1,7):
                A = SPI_calc.where(mask_cluster.clusters == i, drop = True)
                A_season = A.groupby("time.season").var(dim = 'time').mean(dim = ('lon','lat'))
                A_season = A_season.rename(season="periode")
                A_annual = A.var(dim = 'time').mean(dim = ('lon','lat'))
                A_annual = A_annual.expand_dims(periode=["all"])
                A_anom = xr.concat([A_season, A_annual], dim="periode")
                A_anom = A_anom.sel(periode=["DJF", "MAM", "JJA", "SON", "all"])
                A_anom = xr.Dataset(data_vars=dict(A_anom=A_anom), coords=dict(periode=A_anom.periode))
                L.append(A_anom)
            VAR_fin = xr.concat(L, dim = 'region')
            VAR_fin.to_netcdf(os.path.join(membre_path, PERIOD, f"var_SPI_moyspat_{mbr}.nc"))

# 4. Drought detection on the regional SPI (cos(lat) weighted)
sech_carac_computed = 0
if sech_carac_computed == 0 :
    for mbr in list_mbr:
        if os.path.exists(os.path.join(membre_path, PERIOD, f'SPI_{mbr}.nc')):
            print(f"=== Model {sous_modele} - Member {mbr}  ===")
            print(os.path.join(membre_path, PERIOD, f'SPI_{mbr}.nc'))
            SPI_calc = xr.open_dataset(os.path.join(membre_path, PERIOD, f'SPI_{mbr}.nc'))
            for region in range(1, 7):
                SPI_r = SPI_calc.where(mask_cluster.clusters == region, drop=True)
                weights = np.cos(np.deg2rad(SPI_r.lat))
                weights.name = "weights"
                SPI_m = SPI_r.weighted(weights).mean(dim=('lat', 'lon'), skipna=True)
                try:
                    SPI_m['time'] = SPI_m.indexes['time'].to_datetimeindex()
                except Exception:
                    pass
                IND_SECH, sech_array = carac_sech3(-0.84, SPI_m, duree_min=11, ecart_min_sech=90)
                pd.DataFrame(IND_SECH).to_csv(os.path.join(membre_path, PERIOD, f'IND_SECH_{mbr}_reg{region}.csv'), index=False)
                pd.DataFrame(sech_array).to_csv(os.path.join(membre_path, PERIOD, f'sech_array_{mbr}_reg{region}.csv'), index=False)
            del SPI_calc, SPI_m, SPI_r, IND_SECH, sech_array
            gc.collect()

# Relative frequency of classes 0 (unclassified) to 7
def freq_WR(cmod):
    wr = cmod.values
    counts = np.bincount(wr.astype(int), minlength=8)
    freqs = counts / counts.sum()
    return freqs

# 5. Regime frequency anomaly (%) over the 91 days
# preceding the SPI minimum of each drought
anom_computed = 0

if anom_computed == 0:
    for mbr in list_mbr:
        print(f"=== Model {sous_modele} - Member {mbr} ===")
        file_cmod = os.path.join(directory_WR,sous_modele, PERIOD,f'CMOD_{CMOD_PERIOD}_{mbr}.nc')
        print(file_cmod)
        if not os.path.exists(file_cmod):
            continue
        # Load regime time series
        CMOD = xr.open_dataset(file_cmod).rename({'__xarray_dataarray_variable__':'WR'})["WR"]
        CMOD = CMOD.assign_coords(time=CMOD.time.dt.floor("D"))
        # Load SPI
        spi_file = os.path.join(membre_path, PERIOD,f'SPI_{mbr}.nc')
        print(spi_file)
        if not os.path.exists(spi_file):
            continue
        SPI = xr.open_dataset(spi_file)
        SPI = SPI.assign_coords(time=SPI.time.dt.floor("D"))
        print('all open')
        # Climatological frequency
        freq_climato = freq_WR(CMOD)
        LISTE_FREQ = []
        for region in tqdm(range(1,7)):
            SPI_r = SPI.where(mask_cluster.clusters == region, drop=True)
            weights = np.cos(np.deg2rad(SPI_r.lat))
            weights.name = "weights"
            SPI_m = SPI_r.weighted(weights).mean(dim=('lat','lon'), skipna=True)
            # Drought indices
            IND_SECH, sech_array = carac_sech3(-0.84, SPI_m, duree_min=11, ecart_min_sech=90)
            A = []
            for secheresse in range(len(IND_SECH)):
                SPI_sech = SPI_m.isel(time=slice(IND_SECH[secheresse][0],IND_SECH[secheresse][1]))
                date = SPI_sech.time[np.argmin(SPI_sech.pr.values)].values
                cmod = CMOD.sel(time=slice(date - pd.Timedelta(days=91), date))
                A.append(cmod)
            WR_concat = xr.concat(A, dim="time")
            anom = (freq_WR(WR_concat) - freq_climato) * 100
            LISTE_FREQ.append(anom)
        pd.DataFrame(LISTE_FREQ).to_csv(os.path.join(membre_path, PERIOD, f'anom_freq_{mbr}.csv'), index=False)

# 6. Intensity (mean SPI) and duration of each drought
other_computed = 0
if other_computed == 0:
    for mbr in list_mbr:
        print(f"=== Model {sous_modele} - Member {mbr}  ===")
        if os.path.exists(os.path.join(membre_path, PERIOD, f'SPI_{mbr}.nc')):
            SPI = xr.open_dataset(os.path.join(membre_path, PERIOD, f'SPI_{mbr}.nc'))
            INTENS_SPI_ALLREG = []
            TAILLE_sech_ALLREG = []
            for region in tqdm(range(1,7)):
                SPI_r = SPI.where(mask_cluster.clusters == region, drop = True)
                weights = np.cos(np.deg2rad(SPI_r.lat))
                weights.name = "weights"
                SPI_m = SPI_r.weighted(weights).mean(dim = ('lat','lon'),skipna = True)
                IND_SECH = pd.read_csv(os.path.join(membre_path, PERIOD, f'IND_SECH_{mbr}_reg{region}.csv')).values
                INTENS_SPI = []
                TAILLE_sech = []
                for secheresse in range(0,len(IND_SECH)):
                    SPI_sech = SPI_m.isel(time = slice(IND_SECH[secheresse][0],IND_SECH[secheresse][1]))
                    INTENS_SPI.append(SPI_sech.mean(dim = 'time').pr.values)
                    TAILLE_sech.append(len(SPI_sech.time.values))
                INTENS_SPI_ALLREG.append(INTENS_SPI)
                TAILLE_sech_ALLREG.append(TAILLE_sech)
            pd.DataFrame(INTENS_SPI_ALLREG).to_csv(os.path.join(membre_path, PERIOD, f'intensite_SPI3_{mbr}.csv'), index=False)
            pd.DataFrame(TAILLE_sech_ALLREG).to_csv(os.path.join(membre_path, PERIOD, f'taille_secheresse_{mbr}.csv'), index=False)
