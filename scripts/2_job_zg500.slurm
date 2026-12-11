#!/bin/bash
# Template: %MODELE% is replaced by the Python launcher.
# Set partition, e-mail and paths; scripts/logs must exist.
# Future: change job name and logs, and run the script configured for SSP245.
#SBATCH --time=6:00:00
#SBATCH --job-name="ZGPRES-%MODELE%"
#SBATCH --mail-user=votre.email@example.com
#SBATCH --mail-type=END,FAIL
#SBATCH --partition=<partition>
#SBATCH --mem=10gb

#SBATCH --output=/path/to/project/scripts/logs/ZGPRES_%MODELE%.out
#SBATCH --error=/path/to/project/scripts/logs/ZGPRES_%MODELE%.err

cd /path/to/project/scripts

python3 2_zg500_anomalies_allmodels.py %MODELE%
