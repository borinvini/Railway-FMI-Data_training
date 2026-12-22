---
name: roihu-stations-run
description: Guide the user step by step through the multi-station numeric grid on CSC Roihu - all stations of hpc/stations.sh (HKI PSL TPE SK YV OL ROI) at once, 13 scenarios x {xgboost, lightgbm, random_forest, ridge_baseline} per station (7 x 52 = 364 tasks), from local preprocessing to the results archive "AI Results/NUMERIC/<N> - <ST>". Use when the user says "run all stations on Roihu", "the numeric grid", or calls /roihu-stations-run.
argument-hint: [--stations HKI,OL]  (default: all)
---

# Roihu multi-station run: `/roihu-stations-run`

Every station gets its own tree on Roihu, `/scratch/project_2019266/railway-fmi/stations/<ST>/` (its `data/output/101-…` and its `run_sNN_<model>` roots), so the stations run side by side and nothing from one station can be filed under another. The single-station layout and the `roihu-station-run` skill keep working.

## Rules
- **The user runs every ssh / scp / rsync / fetch command** in their own Git Bash, from the repo folder. Claude's shell cannot reach Roihu, and on the university machine it cannot even start Git Bash (Access is denied).
- **Claude runs the laptop-only Python itself**: `scripts/preprocess_stations.py`, `scripts/check_station.py`, `hpc/grid_summary.py`, `git status`.
- Give **one copy-paste block per step**, say in one line what the output should look like, and **wait for the pasted output**. Never assume a command ran. Stop at the first failed check and say why.
- Mark every **DELETE** in bold, name the exact folders, and wait for an explicit "yes".
- The interpreter is the `venv_rail_fmi_training` env. On the university machine that is `C:\Users\vpozzobo24\AppData\Local\miniconda3\envs\venv_rail_fmi_training\python.exe`; on the other machine, `C:\Users\vinic\miniconda3\envs\venv_rail_fmi_training\python.exe`.
- Project facts: account `project_2019266`, ssh alias `roihu`, user `vpozzobo`, code `/projappl/project_2019266/railway-fmi-code`.

## Step 1: preprocess every station (Claude, local, about 10 min per station)
First check the config.
- In `git diff config/const_preprocessing.py`, `TRAIN_DELAY_MINUTES` must equal the committed value: the labels are baked in at this step.
- `DEFAULT_TARGET_FEATURE` must be the committed `'differenceInMinutes'`.

Then run in the background:
```
<python> -u -X utf8 scripts/preprocess_stations.py --stations all --skip-existing
```
- Each station runs in its own subprocess with `--pipeline preprocessing --station ST`, so no config file is edited.
- Each station's console log goes to `data/stations/<ST>/preprocess_<ST>.log`.
- The station check (96 files, own share ≥ 0.95) runs after each station.
- Each station is copied into `…\AI Results\NUMERIC\<N> - <ST>\` (100-, 101-, 9-, 12-, log).
- Expected at the end: `STATIONS: 7/7 done`, one `✓` line per station.
- A full archive folder is refused before preprocessing starts. Ask the user before passing `--overwrite`.

## Step 2: ssh agent
```
bash hpc/roihu-auth.sh; . ~/.ssh/agent.env; ssh-add -l; ssh roihu "echo ok; hostname"
```
Expected: the passphrase asked once, a `… id_csc` key line, then `ok` and `roihu-cpu-login1`.

## Step 3: the code and the catalogue on Roihu (read-only, plus `git pull`)
First, locally: `git status -sb` must show nothing ahead of `origin/main`. The commits that add `hpc/stations.sh`, `submit-stations.sh` and `ridge_baseline` in `models.sh` must be pushed. Then the user runs:
```
ssh roihu "squeue -u vpozzobo -h | wc -l; cd /projappl/project_2019266/railway-fmi-code && git pull --ff-only && git log -1 --oneline && sha256sum config/scenarios.txt | cut -c1-16 && grep -E '^(DEFAULT_TARGET_FEATURE|TRAIN_DELAY_MINUTES)' config/const_preprocessing.py && grep -E '^EXECUTE_' config/const.py && for f in hpc/*.sh; do bash -n \$f || echo BAD \$f; done; echo SYNTAX-DONE"
```
Expected output:
- the queue count (0, or only unrelated jobs);
- the pulled commit, equal to the laptop's `git log -1 --oneline`;
- the scenarios sha, equal to the laptop's `sha256sum config/scenarios.txt | cut -c1-16`. If it differs, run `bash hpc/push-features.sh config/scenarios.txt`;
- `DEFAULT_TARGET_FEATURE = 'differenceInMinutes'` and `EXECUTE_TRAINING_PIPELINE = True`;
- no `BAD` line, then `SYNTAX-DONE`. This bash syntax check of the shell scripts is the one Claude cannot run on the university machine.

## Step 4: stage all stations
```
bash hpc/stage_data.sh --stations all
```
Expected: one line per station, `<ST>: local 96 files <hash> | Roihu 96 files <hash> | MATCH`, then `All stations staged`. A `DIFFER` stops here: re-run the command. More than 96 files on Roihu means stale files from an earlier stage. Ask before **deleting** `stations/<ST>/data/output/101-preprocessed_training_ready` there.

## Step 5: submit (dry-run first)
```
ssh roihu "cd /projappl/project_2019266/railway-fmi-code && hpc/submit-stations.sh --models xgboost,lightgbm,random_forest,ridge_baseline --dry-run"
```
Expected per station:
- `station: <ST> (96 preprocessed files in …/stations/<ST>/…)`;
- `13 scenarios x 4 models (xgboost,lightgbm,random_forest,ridge_baseline) = 52 tasks`;
- an `sbatch --array=0-2,6-9,13-16,…,83-86,90 --job-name=railway-<ST> hpc/train_scenarios.sh` line. With 7 models the ids are `(scenario-1)*7 + {0,1,2,6}`.

At the end, a table with `(dry run)` for all 7 stations. After the user agrees, run the same line without `--dry-run` and ask for the printed `station job` table. A station that fails to submit stops the loop; the stations after it are not queued.

The cost is 364 tasks of 40 cores each. Walltime is billed on actual use under the 24 h header. The cluster uses the committed `RANDOM_SEARCH_ITERATIONS` (50); name it before submitting.

## Step 6: first sanity check (about 5 minutes later)
```
ssh roihu "cd /projappl/project_2019266/railway-fmi-code; for j in <JOBIDS>; do echo == \$j; sacct -j \$j -X --format=State -n | sort | uniq -c; grep -hE 'Station:|Features:|Using target|Train:' slurm-scenarios-\${j}_0.out | head -4; done"
```
Expected per station:
- no FAILED tasks;
- `Station: <ST>`, `Using target feature: 'differenceInMinutes'`, and `Train:` with a row count of that station's size. OL has about 118k rows over all years.

A wrong station, target or a tiny row count means `scancel <JOBID>` for that station, then back to Step 1.

## Step 7: progress (when asked)
```
ssh roihu "squeue -u vpozzobo -h -o '%j %T' | sort | uniq -c; for j in <JOBIDS>; do echo \$j \$(sacct -j \$j -X --format=State -n | sort | uniq -c | tr '\n' ' '); done"
```
A station is done when it shows `52 COMPLETED`. To re-run one failed cell, run `RAILWAY_STATION=<ST> sbatch --array=<id> --job-name=railway-<ST> hpc/train_scenarios.sh` in the code folder. The task id is `(scenario-1)*7 + {xgboost 0, lightgbm 1, random_forest 2, ridge_baseline 6}`.

## Step 8: fetch and archive (when every station is done)
```
PYTHON="<python in Git Bash form>" bash hpc/fetch-stations.sh
```
For each station it does:
- `fetch-results.sh --scenarios --station ST` into `results/<ST>/`;
- the OneDrive-lock sort retries;
- `grid_summary.csv`;
- a copy into `…/NUMERIC/<N> - <ST>/results`.

Expected last lines: `<ST>: 13 scenario folders, 52 result JSON, 0 unsorted -> …/results` for all 7. It refuses to start if an archive `results` folder is not empty.

Then Claude reads each station's table (`<python> -X utf8 hpc/grid_summary.py results/<ST>`), honestly:
- `mae_skill` > 0 means the model beats always predicting the train median;
- ridge is the reference;
- R² near 0 is expected (see CLAUDE.md "Numeric target");
- differences below about 0.01 in `mae_skill` are untested (one seed, one hold-out year).

## Step 9: clean up and remember
Optional, only after a "yes": **DELETE** the `run_s*_*` roots on Roihu once the archive is verified: `ssh roihu "rm -rf /scratch/project_2019266/railway-fmi/stations/*/run_s[0-9][0-9]_*"`. Scratch also deletes files untouched for 180 days. Write a project memory note with:
- the job ids per station;
- rows per station;
- the headline hold-out MAE and `mae_skill` per station (best model vs ridge);
- the cost in BU, if the user has it.
