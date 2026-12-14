# TIGER on RecIF

Run from the OpenOneRec checkout on zgc-v100-test-clone-1. Use the pinned
[submodule](UPSTREAM.md) and the dedicated tiger environment.

```bash
bash scripts/setup_phase2_1.sh
export PATH=/root/miniconda3/envs/tiger/bin:$PATH OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
python phase2_1/tests/parity.py
python phase2_1/run_beauty.py --smoke
(cd phase2_1 && python -c 'from recif.sid_mapping import build; build()')
for mode in video_only ad_only mixed; do python phase2_1/train.py "$mode" --smoke; done
python phase2_1/evaluate.py mixed --smoke
tmux new-session -d -s project2-phase2-1-tiger 'bash scripts/run_phase2_1_all.sh --resume'
```

The launcher locks TIGER_ROOT and resumes an interrupted run with the same configuration.
Use an empty TIGER_ROOT for a new experiment. Check status.json and logs/master.log.
Beauty resumes at epoch boundaries. RecIF saves every 1,000 steps and evaluates every
2,000 steps on all validation requests using the frozen first positive for SID NDCG@20.
Mixed averages domain scores equally. Evaluation resumes at domain/track boundaries.
All smoke artifacts are separate from measured results. Latencies are wall-clock batch
milliseconds including input preparation and GPU synchronization. QPS counts requests.
