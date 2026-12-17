# Sourced under both queue locks.
: "${REV:?use wait_phase41_then_run.sh}"
run_stage() {
    stage=$1
    shift
    state running 0
    echo "$(date -Is) $stage"
    python -u "$@" 2>&1 | tee -a "$root/logs/$stage.log"
}
run_stage tests -m unittest discover -s phase4_2/tests
for m in A1 A2 A4; do run_stage "smoke_$m" phase4_2/train.py "$m" --smoke; done
run_stage A0_replay phase4_2/evaluate.py A0
for m in A1 A2; do run_stage "train_$m" phase4_2/train.py "$m"; done
for g in A3 A4; do
    if [[ "$g" = A4 ]]; then run_stage train_A4 phase4_2/train.py A4; fi
    for d in video ad; do run_stage "eval_${g}_$d" phase4_2/evaluate.py "$g" "$d"; done
done
run_stage summary phase4_2/report.py
