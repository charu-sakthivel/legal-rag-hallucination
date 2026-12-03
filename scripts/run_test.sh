#!/bin/sh
# Single test run (step 4). Run once, under caffeinate, from the project root:
#   caffeinate -i sh scripts/run_test.sh > results/step4_test.log 2>&1
set -e
PY=.venv/bin/python
$PY scripts/step2_run.py test                       # generate 608 test answers (resumable)
$PY scripts/step2_rescore.py results/step2_test.jsonl  # add primary + pre-fixed categories
$PY scripts/step2_analyze.py test                   # answer-quality rates with CIs
$PY scripts/step4_test_detector.py                  # apply frozen detector C
echo "TEST RUN COMPLETE"
