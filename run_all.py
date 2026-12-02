#!/usr/bin/env python3
"""
Run the full analysis in order.

    export PPMI_DATA_DIR=/path/to/your/ppmi/csv/files     # default: data/raw
    python run_all.py --list                 # show the steps
    python run_all.py                        # run everything (several hours on 2 cores)
    python run_all.py --only 1 9             # run selected sections

Every script writes into output/ (git-ignored). Logs go to output/logs/.
Sections depend on earlier ones only where noted; section 1 must run first.
"""
import argparse, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(ROOT, "analysis")
PY = [sys.executable, "-u"]
STEPS = [
    (1, "Incremental-value audit (ridge Cox), all patients and incident users", [PY + ["pipeline.py"]], "~20 min"),
    (2, "Multi-model arm (ridge Cox, RSF, gradient boosting, Cox-loss MLP)",
        [PY + ["multi_model.py", "0", "2", "ml_part0.csv"], PY + ["multi_model.py", "1", "2", "ml_part1.csv"], PY + ["multi_model_summary.py"]], "~60 min"),
    (3, "Synthetic recovery of planted linear / non-linear signal",
        [PY + ["synthetic_recovery.py", "0", "2", "syn0.csv"], PY + ["synthetic_recovery.py", "1", "2", "syn1.csv"], PY + ["synthetic_recovery_summary.py"]], "~80 min"),
    (4, "Outcome definitions (any / moderate+ / sustained / examiner / both)",
        [PY + ["outcome_definitions.py"], PY + ["outcome_definitions_sensitivity.py"]], "~15 min"),
    (5, "Landmark analysis (treatment and clinical course after baseline)", [PY + ["landmark.py"]], "~6 min"),
    (6, "Positive control and noise ceiling", [PY + ["positive_control.py"], PY + ["noise_ceiling.py"]], "~10 min"),
    (7, "Modality-alone (uninformative vs redundant)", [PY + ["modality_alone.py"]], "~6 min"),
    (8, "Dyskinesia onset as an endpoint (transient vs confirmed)", [PY + ["onset_endpoint.py"]], "~5 min"),
    (9, "Latent-state measurement models and validation",
        [PY + ["hmm_two_state.py"], PY + ["hmm_two_state_examiner_check.py"], PY + ["hmm_three_state.py"],
         PY + ["hmm_three_state_bootstrap_ceiling.py", "boot"], PY + ["hmm_three_state_bootstrap_ceiling.py", "ceiling"],
         PY + ["hmm_dose_cut.py"], PY + ["hmm_by_sex.py"],
         PY + ["hmm_onset_covariates.py", "A,B,C"], PY + ["hmm_onset_covariates.py", "D,E,F"],
         PY + ["hmm_onset_covariates_full_adjustment.py", "G,H"],
         PY + ["hui_walter.py"], PY + ["msm_export.py"], PY + ["msm_validation_python.py"],
         ["Rscript", "msm_validation_fit.R"], ["Rscript", "msm_validation_at_python_estimates.R"]], "~3 h"),
    (10, "Pattern mining (association rules, sequences, AOI, BUC)",
        [PY + ["patterns_items.py"], PY + ["patterns_rules.py"], PY + ["patterns_audit.py"], PY + ["patterns_audit_reporting_and_saa.py"],
         PY + ["patterns_sequences.py"], PY + ["aoi.py"], PY + ["buc.py"], PY + ["buc_permutation.py"]], "~30 min"),
    (11, "Enrichment for a dyskinesia-prevention trial", [PY + ["enrichment.py"]], "~6 min"),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--list", action="store_true"); ap.add_argument("--only", type=int, nargs="*")
    ap.add_argument("--data", default=os.environ.get("PPMI_DATA_DIR", os.path.join(ROOT, "data", "raw")))
    a = ap.parse_args()
    if a.list:
        for n, name, cmds, t in STEPS: print("%2d  %-72s %s" % (n, name, t))
        sys.exit()
    out = os.path.join(ROOT, "output"); os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    env = dict(os.environ, PPMI_DATA_DIR=os.path.abspath(a.data))
    for n, name, cmds, t in STEPS:
        if a.only and n not in a.only: continue
        print("\n[%d] %s (%s)" % (n, name, t), flush=True)
        for cmd in cmds:
            script = [c for c in cmd if c.endswith((".py", ".R"))][0]
            cmd = [c if not c.endswith((".py", ".R")) else os.path.join(A, c) for c in cmd]
            log = os.path.join(out, "logs", "%02d_%s_%s.log" % (n, os.path.splitext(script)[0], "_".join(x for x in cmd[cmd.index(os.path.join(A, script)) + 1:] if "/" not in x)[:30]))
            t0 = time.time()
            with open(log, "w") as fh:
                rc = subprocess.call(cmd, cwd=out, env=env, stdout=fh, stderr=subprocess.STDOUT)
            print("    %-48s %s  (%.0f s)  log: %s" % (script, "ok" if rc == 0 else "FAILED rc=%d" % rc, time.time() - t0, os.path.relpath(log, ROOT)), flush=True)
            if rc != 0: sys.exit(rc)
