import datetime, fcntl, json, os, subprocess, sys, time, traceback
from pathlib import Path

GPU = "GPU-cac038e1-7f07-7f58-675c-c86f4add96a3"
PRIOR = Path("/root/lixuanlin/project3/KuaiSearch")
ROOT = Path("/root/lixuanlin/project2/Phase3")


def say(*msg):
    print(datetime.datetime.now().isoformat(timespec="seconds"), *msg, flush=True)


def command(*args):
    return subprocess.check_output(args, text=True, timeout=30).strip()


def predecessor():
    path = PRIOR / "runs/phase5/full-v2/status.json"
    stage = json.loads(path.read_text())["stage"]
    with (PRIOR / ".state/phase5.lock").open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            busy = True
        else:
            busy = False
    active = (
        subprocess.run(
            ["tmux", "has-session", "-t", "=project3-phase5-v2"], capture_output=True
        ).returncode
        == 0
    )
    return stage, busy, active


def idle():
    def query(field):
        return command("nvidia-smi", "-i", GPU, field, "--format=csv,noheader,nounits")

    return (
        not query("--query-compute-apps=pid")
        and int(query("--query-gpu=memory.free")) > 30000
    )


def wait(check=predecessor, available=idle, sleep=time.sleep):
    count = 0
    while True:
        stage, busy, active = check()
        say("predecessor", stage, "lock", busy, "tmux", active)
        if stage == "failed":
            raise RuntimeError("Project3 failed")
        if stage != "complete" and not busy and not active:
            raise RuntimeError("Project3 stopped without completion")
        if stage == "complete" and not busy and not active and available():
            count += 1
            if count == 2:
                return
            sleep(30)
        else:
            count = 0
            sleep(300)


def main():
    state = ROOT / ".state"
    revision = command("git", "rev-parse", "HEAD")

    def mark(status):
        say(status, revision)
        tmp = state / "status.tmp"
        tmp.write_text(json.dumps(dict(stage=status, commit=revision)))
        tmp.replace(state / "status.json")

    try:
        if (state / "COMPLETE").exists() and (
            state / "COMPLETE"
        ).read_text() == revision:
            return
        mark("WAITING")
        wait()
        if command("git", "rev-parse", "HEAD") != revision or command(
            "git", "status", "--porcelain", "--", "phase3"
        ):
            raise RuntimeError("Phase 3 checkout changed while waiting")
        mark("RUNNING")
        subprocess.run(
            [sys.executable, "-u", "phase3/train.py"],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=GPU),
            check=True,
            pass_fds=(9,),
        )
        (state / "COMPLETE").write_text(revision)
        mark("COMPLETE")
    except BaseException:
        mark("FAILED")
        with (ROOT / "reports/phase3_failures.md").open("a") as f:
            traceback.print_exc(file=f)
        raise


if __name__ == "__main__":
    main()
