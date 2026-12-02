# E4 main PTQ

The 24-run grid uses the frozen E3 settings and exact E2 checkpoints. No training or hyperparameter selection occurs in E4.

- `protocol.json`: preregistered configuration, input hashes and complete run grid.
- `state.json`: live controller PID, active worker, phase, example count and completed outcomes.
- `summary.md` and `records/e4_summary.csv`: results accumulated as runs finish.
- `records/attempts.jsonl` and `records/failure_log.csv`: execution attempts and failures.
- `logs/`: background controller output and errors.
- `runs/<run_id>/`: conversion records, worker log, progress checkpoints and final paired validation/test predictions.

The controller runs one below-normal-priority worker at a time, with one CPU thread, a 4 GiB process-memory cap and a 3 GiB free-system-memory reserve. It waits below 7 GiB available RAM and stops if the reserve is breached.

From the repository root, use the pinned `quantenv` environment:

```powershell
python e4_main_ptq.py --status
python e4_main_ptq.py
```

The second command starts or resumes the grid when its controller is stopped. An exclusive lock prevents two controllers from owning the output directory. Completed outcomes and prediction files are verified before reuse; failed outcomes require `--retry-failed` to retry. The test configuration remains fixed throughout recovery.

The current background controller was restarted with `--retry-failed` after a Windows temporary-directory setup error. E4's launcher now uses inherited ACLs only inside `runtime_tmp/`; `execution_environment.json` records the correction. Initial failed attempts remain logged. While retries are queued, the live state's `FAIL` count includes old outcomes until each replacement run finishes; it is not a count of new failures after the correction. If this controller is stopped before those retries finish, resume with `python e4_main_ptq.py --retry-failed`.

Completion of all 24 outcomes creates `completion_manifest.json`. A failed or degraded outcome remains part of the experiment and does not trigger a different quantization scheme.
