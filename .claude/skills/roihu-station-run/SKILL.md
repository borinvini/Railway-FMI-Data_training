---
name: roihu-station-run
description: Guide the user step by step to switch the CSC Roihu scenario grid (13 scenarios x 4 models = 52 jobs) to a new target station - checks the preprocessed data belongs to the station, deletes the previous station's data on Roihu, stages the new data, submits, monitors and fetches. Use when the user says "run station X on Roihu", "change the station", or calls /roihu-station-run.
argument-hint: <STATION_CODE e.g. ROI>
---

# Roihu station run: `/roihu-station-run <STATION>`

Switches the Roihu grid from one target station to another, with the same approach used for OL and ROI:
**13 scenarios of `config/scenarios.txt` x 4 models (xgboost, lightgbm, random_forest, logistic_regression) = 52 tasks**, array `0-3,6-9,...,72-75`.

## Rules (the user chose these; follow them)
- **The user runs every Roihu / ssh / scp / rsync / fetch command** in their own Git Bash, from the repo folder (`cd "/d/OneDrive - University of Oulu and Oamk/Railway-FMI-Data_training-CSC"`). Claude's shell cannot reach Roihu (the key needs a passphrase).
- **Claude runs the laptop-only checks itself**: `check_station.py`, `git status`, `tasklist`, the results-folder check, the sort workaround, `grid_table.py`.
- Give **one copy-paste block per step**. Merge a step's read-only checks into one command. Say in one line what the output should look like. **Wait for the pasted output** before the next step. Never assume a command ran.
- Plain, short language. Mark every **DELETE** in bold and name the exact folders. Never delete without an explicit "yes" from the user in this conversation.
- Stop at the first failed check and say why. Do not skip a step to save time.
- Interpreter: `C:\Users\vinic\miniconda3\envs\venv_rail_fmi_training\python.exe -X utf8 -I` (`/c/Users/vinic/miniconda3/envs/venv_rail_fmi_training/python.exe` in Git Bash), run from the repo root.
- Project facts: project `project_2019266`, ssh alias `roihu`, user `vpozzobo`, code `/projappl/project_2019266/railway-fmi-code`, data `/scratch/project_2019266/railway-fmi`.

## Step 0: the station
The argument is required; ask if missing. Normalise to upper case. Read `config/route_helsinki_rovaniemi.csv` and warn (but allow) if the station is not one of the 14 with `share_of_runs_with_stop_pct` >= 50 (HKI, PSL, TKL, RI, HL, TPE, SK, KOK, YV, OL, KEM, TRV, MUL, ROI).
Warn once that HKI (every train starts there) and ROI (every train ends there) have only departures or only arrivals, so the label means a departure delay for HKI and an arrival delay for ROI.

## Step 1: the preprocessed data belongs to the station (always first)
Claude runs:
```
<python> -X utf8 -I .claude/skills/roihu-station-run/check_station.py <STATION>
```
The 101 files have no station column; the script joins 3 sampled months to the raw `data/input` files on (trainNumber, departureDate, differenceInMinutes) and reads `stationShortCode`. PASS needs: 96 files (2018_01..2025_12) and the station matching >= 0.95 in all three months with a gap of >= 0.3 over the runner-up.
Also check: no python preprocessing still running (`tasklist | grep -i python`), and `git status -s` - the local edits to `config/const.py` (EXECUTE flags) and `config/const_preprocessing.py` (TARGET_STATION_CODE) must **never be committed or pushed** (commit c77c574 did, and array 727792 trained nothing).
**If FAIL: stop.** Tell the user which station the files do belong to (the script prints the best match) and give the re-preprocess recipe: set `TARGET_STATION_CODE = '<STATION>'` in `config/const_preprocessing.py`, `EXECUTE_PREPROCESSING_DATA_PIPELINE = True` and `EXECUTE_TRAINING_PIPELINE = False` in `config/const.py`, run `main.py` over **all 96 months** (never a subset), then call this skill again.

## Step 2: local results folder
`ls results`. It must be empty. If it holds a previous station's results, ask the user to move them (`mv results results_<PREV> && mkdir results`) or Claude does the move after a "yes". A move, never a delete. Otherwise the fetch would overwrite them.

## Step 3: ssh without typing the passphrase every time
Claude first checks the certificate: `ssh-keygen -L -f ~/.ssh/id_csc-cert.pub | grep Valid` (24 h validity; if expired, `roihu-auth.sh` opens a MyCSC browser login and asks for the 6-digit code).
The trap: `hpc/roihu-auth.sh` runs as a child process, so the user's window must load the agent afterwards. One block:
```
bash hpc/roihu-auth.sh; . ~/.ssh/agent.env; ssh-add -l; ssh roihu "echo ok; hostname"
```
Expected: the passphrase asked **once**, a key line `256 SHA256:... id_csc`, then `ok` and `roihu-cpu-login1`. The agent dies at every reboot, so repeat this once after each restart; open a new Git Bash window, or run `. ~/.ssh/agent.env`, in windows that were open before. If `ssh-add -l` says `Connection refused`, the agent is dead: run `bash hpc/roihu-auth.sh` again.

## Step 4: look at Roihu (read-only)
```
ssh roihu "echo QUEUE; squeue -u vpozzobo -h | wc -l; echo SCRATCH; cd /scratch/project_2019266/railway-fmi && ls | head -5; ls -d run_s*_* 2>/dev/null | wc -l; ls data/output; ls data/output/101-preprocessed_training_ready 2>/dev/null | wc -l; du -sh . | tail -1; echo CODE; cd /projappl/project_2019266/railway-fmi-code && git log -1 --oneline && git status -sb | head -3; sha256sum config/scenarios.txt | cut -c1-16"
```
Compare with the laptop: `git log -1 --oneline` and `sha256sum config/scenarios.txt | cut -c1-16`.
- **Queue must be 0.** If tasks are queued or running, stop: never delete under a running grid.
- Code commit should equal the laptop's `origin/main`; if behind, add `git pull` on Roihu. Do not push local edits.
- Scenarios sha should equal the laptop's (`1f17e00becd514b9` for the 13-scenario catalogue). If different: `bash hpc/push-features.sh config/scenarios.txt`.
- Report what is there: number of `run_s*` roots, number of 101 files, size.

## Step 5: DELETE the previous station's data on Roihu
Say exactly what goes: **all `run_sNN_<model>` folders in `/scratch/project_2019266/railway-fmi/` and the folder `data/output/101-preprocessed_training_ready`.** Not touched: `data/output/log`, the code in `/projappl`, anything on the laptop. Why: the scripts use fixed paths, so a failed new task would leave old results that the fetch labels as the new station.
**Before asking for the "yes", Claude checks that the previous station's results are saved in the archive** `D:\OneDrive - University of Oulu and Oamk\Railway-FMI-Data-CSV-Files-v2\AI Results` (Git Bash: `/d/OneDrive - University of Oulu and Oamk/Railway-FMI-Data-CSV-Files-v2/AI Results`). The data on Roihu carries no station label, so find the previous station from the last memory note (`roihu-*-grid-*.md`) or ask the user. The archive keeps one folder per station, named `<N> - <STATION>` (e.g. `9 - ROI`, `7 - OL`, `6 - YV`), with the grid in `results/`. Claude runs, with `<PREV>` filled in:
```
cd "/d/OneDrive - University of Oulu and Oamk/Railway-FMI-Data-CSV-Files-v2/AI Results/"*" - <PREV>/results" && echo "scenario folders: $(ls | grep -cE '^[0-9]+ - ')"; echo "metrics json: $(find . -name '*.json' ! -name 'imputation_medians.json' ! -name 'weather_columns_to_drop.json' | wc -l)"; ls grid_summary.csv
```
PASS needs 13 scenario folders, 52 metrics json (13 x 4) and `grid_summary.csv`. Also check that `<N> - <PREV>/101-preprocessed_training_ready` exists (the input backup). **If it fails, or the folder holds nothing (the other numbered folders may be empty placeholders), do not ask for the "yes"**: tell the user the results are not saved, and offer to fetch them first (`bash hpc/fetch-results.sh --scenarios`, then Step 10 for that station and copy to the archive). If the data on Roihu belongs to the station we are about to run (a re-run), say so; no archive is needed.
After an explicit "yes":
```
ssh roihu "cd /scratch/project_2019266/railway-fmi && rm -rf run_s[0-9][0-9]_* data/output/101-preprocessed_training_ready && echo ---- && ls && echo ---- && ls data/output && echo ---- && du -sh . | tail -1"
```
Expected: `data` alone at the top, `log` alone under `data/output`, a few KB or MB in total.

## Step 6: stage the new station
```
bash hpc/stage_data.sh
```
No `--raw` (only `fcll_net` needs it). Expected last lines: `Preprocessed: 96 files (expected 96)`. Without `rsync` it falls back to `scp` (slower, ~10-30 MB, fine).
Then prove the bytes match (both lines must print the same hash):
```
(cd data/output/101-preprocessed_training_ready && md5sum *.parquet | cut -d' ' -f1 | md5sum | cut -c1-32); ssh roihu "cd /scratch/project_2019266/railway-fmi/data/output/101-preprocessed_training_ready && md5sum *.parquet | cut -d' ' -f1 | md5sum | cut -c1-32; du -sh ."
```
Hash only the checksum column (`cut -d' ' -f1`): Git Bash's `md5sum` prints `hash *name` (binary marker) and the cluster prints `hash  name`, so hashing the whole listing always differs even for identical files. `du` should show about 18M (right after the copy it can still read 80K; the cluster filesystem reports size late).

## Step 7: submit the grid
Dry-run first:
```
ssh roihu "cd /projappl/project_2019266/railway-fmi-code && hpc/submit-scenarios.sh --models xgboost,lightgbm,random_forest,logistic_regression --time=08:00:00 --dry-run"
```
Expected: `13 scenarios x 4 models (xgboost,lightgbm,random_forest,logistic_regression) = 52 tasks`, the catalogue sha, and `sbatch --array=0-3,6-9,12-15,...,72-75 --time=08:00:00 hpc/train_scenarios.sh`. Anything else: stop. Always use this wrapper, never a bare `sbatch` (run 581402 lost scenarios 9-13).
After the user agrees, the same line without `--dry-run`. Ask for the job id it prints (`Submitted batch job <id>`).

## Step 8: first sanity check (about 5 minutes later)
```
ssh roihu "sacct -j <JOBID> -X --format=State -n | sort | uniq -c; grep -hE 'Features:|Train:|scale_pos_weight' /projappl/project_2019266/railway-fmi-code/slurm-scenarios-<JOBID>_0.out | head -5"
```
Expected: tasks RUNNING/COMPLETED, none FAILED; `Features: config/scenarios.txt scenario 1/13, sha256 <catalogue sha>`; `Train: (<rows>, 7)`; `scale_pos_weight` = train negatives / positives for this station. A tiny `Train:` row count or a scale_pos_weight very different from the station's base rate means the wrong data was staged: cancel (`scancel <JOBID>`, mark it) and return to Step 1.

## Step 9: progress (whenever the user asks)
```
ssh roihu "squeue -u vpozzobo -o '%i %M %T'; echo ---; sacct -j <JOBID> -X --format=State -n | sort | uniq -c"
```
`%M` is min:sec (not hours). Task id = (scenario-1)*6 + model index (xgboost 0, lightgbm 1, random_forest 2, logistic_regression 3); Random Forest is the slowest. Done when `52 COMPLETED`, and check `sacct -j <JOBID> -X --format=ExitCode -n | sort | uniq -c` shows `52 0:0`. Re-run one failed cell: `sbatch --array=<id> --time=<longer> hpc/train_scenarios.sh` in the code folder.

## Step 10: fetch and table
User runs `bash hpc/fetch-results.sh --scenarios`. Expect rsync lines, then "Sorting into per-scenario folders". If it ends with `PermissionError: [WinError 5] Access is denied: 'results\\run_sNN_...\\data\\output'` (OneDrive/Windows lock in `hpc/sort_results.py`), Claude finishes the sort itself:
```
for i in $(seq 1 80); do find results -mindepth 1 -depth -type d -empty -path 'results/run_s??_*' -delete 2>/dev/null; [ "$(ls -d results/run_s??_* 2>/dev/null | wc -l)" -eq 0 ] && break; <python> -X utf8 hpc/sort_results.py results config/scenarios.txt >/dev/null 2>&1; done
```
Then check `results/` holds 13 scenario folders, each with 4 model folders and 4 JSON, no `run_*` left. Claude runs:
```
<python> -X utf8 -I .claude/skills/roihu-station-run/grid_table.py results
```
Read the table honestly: AUC and PR-AUC lift are the comparison; F1 only against `f1_always_positive`; flag differences below about 0.005 as untested (one seed, 50 candidates, one hold-out year); compare with the earlier station only with each station's own base rate. Then save the station in the archive `D:\OneDrive - University of Oulu and Oamk\Railway-FMI-Data-CSV-Files-v2\AI Results\<N> - <STATION>\` (the numbered folder for the station; create it if missing, never overwrite a non-empty `results` there without asking): copy `results` into it as `results/`, and `data/output/101-preprocessed_training_ready` as `101-preprocessed_training_ready/`. Verify the copy has 13 scenario folders, 52 metrics json and `grid_summary.csv`. Step 5 of the next station checks exactly this. Then move the results aside so the next station starts clean: `mv results results_<STATION> && mkdir results`.

## Step 11: remember
Update the project memory `roihu-oulu-scenario-grid-2452116.md` (or add a station file): station, job id, row count and base rate, headline AUCs, cost in BU.
