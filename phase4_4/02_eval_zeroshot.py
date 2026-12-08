import subprocess
import sys


def main():
    cmd = [
        "torchrun",
        "--nproc_per_node=2",
        "phase4_4/06_infer_and_eval.py",
        "--exp_name", "M0_zeroshot",
        "--out_json", "/root/lixuanlin/project2/Phase4-4/outputs/M0_zeroshot_eval.json",
    ] + sys.argv[1:]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
