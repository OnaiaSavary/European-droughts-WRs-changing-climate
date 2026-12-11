Directory corresponding to the article “European droughts, North-Atlantic year-round weather regimes, and their relationship in a changing climate” by Savary et al. (in review).

The “scripts” folder contains the scripts used to obtain the main results from CMIP6 simulations, for the present (1990–2020) and future (SSP2-4.5, 2069–2099) periods. The scripts are provided for the present period; the changes required for the future period are described in their comments. Additional data required to run them (reference EOFs, weather regimes and centroids, region mask, etc.) will be made available later in a Zenodo repository.

* `2_zg500_anomalies_allmodels.py` code for computing normalised Z500 anomalies and attributing each day to the reference all-season weather regimes, following the procedure described by Grams et al. (https://doi.org/10.1038/nclimate3338) and adapted to our study
* `3_SPI_modele_one.py` code for calculating the Standardised Precipitation Index with a 3-month integration period from the pr_land datasets, identifying droughts and computing the associated weather regime frequency anomalies
* `2_launch_all_zgpres.py` and `3_launch_all.py` codes for submitting one job per climate model on a SLURM cluster
* `2_job_zg500.slurm` and `3_SPI_job.slurm` SLURM job templates used by the launch codes

Before running, replace `/path/to/project` with your own directory.
