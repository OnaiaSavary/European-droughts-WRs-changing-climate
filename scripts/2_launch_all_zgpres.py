# Submit one SLURM job per model found in netcdf/zg500/
# Future: use a SLURM template calling the script with the future settings
import os
import subprocess

template_path = "/path/to/project/scripts/2_job_zg500.slurm"
job_dir = "/path/to/project/scripts/jobs"
os.makedirs(job_dir, exist_ok=True)

model_dir = "/path/to/project/netcdf/zg500/"
sous_modeles = sorted(os.listdir(model_dir))

for model in sous_modeles:
    slurm_file = os.path.join(job_dir, f"job_{model}.slurm")
    with open(template_path, "r") as f:
        # %MODELE% is replaced by the model name in the template
        content = f.read().replace("%MODELE%", model)
    with open(slurm_file, "w") as f:
        f.write(content)
    subprocess.run(["sbatch", slurm_file])
