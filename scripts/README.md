# Weather regimes and droughts (SPI-3) in CMIP6

Replace `/path/to/project` with your own directory.

Run order:
1. `python 2_launch_all_zgpres.py` (weather regimes)
2. `python 3_launch_all.py` (SPI and droughts)

Required files not produced here: 1991-2020 reference EOFs, regimes and centroids,
region mask, extracted `zg500` and `pr` data, `membres.txt`.

Future period: see the header of scripts 2 and 3.

Dependencies: numpy, pandas, xarray, netCDF4, scipy, tqdm, cftime, xclim, eofs, standard_precip.
