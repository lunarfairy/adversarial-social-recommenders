#!/bin/bash
# Full pipeline ().  QUICK=1 for a smoke test.  OSF csv files must be in ./osf
set -e
export NCPU=${NCPU:-150}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")"
Q=""; if [ -n "$QUICK" ]; then Q="--quick"; fi
echo "== empirical $(date)" > log_sims.txt
python3 empirical.py $Q > log_empirical.txt 2>&1
# sequential human test with a fixed number of combined rounds (revision fix; seeds 5000+group)
python3 rerun_seq_human.py out >> log_empirical.txt 2>&1
python3 counterexample.py >> log_empirical.txt 2>&1
for st in calib boot cem tmcem evaluate extra stealth frontier frontier2 power pair delta tipping; do
  echo "== $st $(date)" >> log_sims.txt
  python3 sims.py $st $Q >> log_sims.txt 2>&1
done
python3 make_pool_sample.py >> log_sims.txt 2>&1
python3 analysis.py out >> log_sims.txt 2>&1
tar czf results.tgz out/*.json out/*.csv out/pool_sample.npz numbers.json covert_damage.csv human_audit_groups.csv counterexample.json log_empirical.txt log_sims.txt
echo ALLDONE
