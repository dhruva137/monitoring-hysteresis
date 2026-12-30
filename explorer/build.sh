#!/bin/sh
# Puts the explorer and the files it reads into dist/, ready for any static host.
# At the root of a site, "../data/" and "data/" are the same address, so the page needs no changes.
set -e
cd "$(dirname "$0")/.."
rm -rf dist
mkdir -p dist/data dist/results dist/report
cp explorer/index.html explorer/app.js explorer/style.css dist/
cp data/tasks.json dist/data/
cp results/stage1.json results/removal.json results/second_alarm.json dist/results/
cp report/Monitoring_Hysteresis_report.pdf dist/report/
for run in 1.7b-run1 1.7b-run2 4b-run1; do
  for path in stage1/$run/never stage1/$run/penalised stage2/$run/removed stage2/$run/kept; do
    mkdir -p "dist/data/$path"
    cp "data/$path/training.jsonl.gz" "dist/data/$path/"
  done
done
