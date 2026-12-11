#!/bin/bash
# Template: %MODELE% is replaced by the Python launcher.
# Set partition, e-mail and paths; scripts/logs must exist.
# Future: change job name and logs, and run the script configured for SSP245.
#SBATCH --partition=<partition>
#SBATCH --time=72:00:00
#SBATCH --job-name="SPI-%MODELE%"
#SBATCH --mail-user=votre.email@example.com
#SBATCH --mail-type=END,FAIL
#SBATCH --mem=10gb

#SBATCH --output=/path/to/project/scripts/logs/SPI_%MODELE%.out
#SBATCH --error=/path/to/project/scripts/logs/SPI_%MODELE%.err

cd /path/to/project/scripts

# Prerequisite (not included): precipitation extraction
#python3 extract_pr_modele.py %MODELE%
python3 3_SPI_modele_one.py %MODELE%
