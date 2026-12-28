"""Repeat the analyses of the paper from the stored records and compare the outcome with the saved results.

From this folder:  python reproduce.py [--out FOLDER]
No model is run. The unchanged scripts of the study work on a copy inside FOLDER (default: rerun/), which must not exist
yet. The saved results are read and never changed. The exit code is 0 only if everything agrees.
"""
import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "track2-head-stability"
RECORDS = {  # SHA-256 as printed in Table 16 of the paper; the order is the one in which analyse.py read the files
    "20261226T063329015547Z_full_pythia-160m.jsonl": "1855fd5acecfae058ff8c8f3284b4d30f5951de43790caf5178b6f9ec5aee91b",
    "20261226T063343565502Z_full_gpt2.jsonl": "b06bbc227c3474dfa0969e6ba3d1f33bee70b30504bd221fd1485e95736bd8ad",
    "20261226T080949165015Z_full_pythia-160m.jsonl": "dbd6e4673a4ca485c1211bb74ef60716ed7bcaeaec8e68282c6ec079b2d5b2d1",
    "20261226T103403080005Z_full_gpt2.jsonl": "de4d9bdba9589e06938e042277e6a7db2ef2956388f3c8ec2ff5570b0e1cf4db",
    "20261226T162444507488Z_full_gpt2.jsonl": "91af656876c082a472b4e3d284521c833388ba37fd2031fd2cb123651d0096cc",
    "20261226T162456369172Z_full_pythia-160m.jsonl": "951633b946588c1c0dcdd7b933c033ef745fa12eb10a8eaa9dac23953b953b61",
}
MAIN, SECOND = list(RECORDS)[:4], list(RECORDS)[4:]
PLAN = "54c5a4c225d1d2f0a5c23b3b33cfbdbe54a1a4f614f9624c7962303ab61ae2b3"
ROUNDING = 1e-9  # another processor or library version can change the last digits of a number, but not more than this


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_hashes():
    """The plan, the frozen code and the records must be the files of the study."""
    plan = (STUDY / "plan.md").read_text("utf-8")
    expected = {"plan.md": PLAN, **{f"raw/{name}": value for name, value in RECORDS.items()},
                **{f"code/{name}": value for name, value in re.findall(r"^\| (\w+\.py) \| ([0-9a-f]{64}) \|", plan, re.M)}}
    changed = [name for name, value in expected.items() if sha256(STUDY / name) != value]
    if changed or json.loads((STUDY / "plan.frozen.json").read_text("utf-8"))["sha256"] != PLAN:
        sys.exit(f"not the files of the study, their SHA-256 differs: {', '.join(changed) or 'plan.frozen.json'}")
    print(f"SHA-256 correct: the plan, {len(expected) - len(RECORDS) - 1} frozen code files, {len(RECORDS)} record files")


def run(work, *jobs):
    """Run Python scripts at the same time. Each job is (file for its printed text, allowed exit codes, script, arguments)."""
    started = []
    for log, allowed, script, *arguments in jobs:
        with open(log, "w", encoding="utf-8") as f:
            command = [sys.executable, "-B", "-X", "utf8", str(script), *map(str, arguments)]
            started.append((log, allowed, subprocess.Popen(command, cwd=work, stdout=f, stderr=subprocess.STDOUT)))
    failed = [str(log) for log, allowed, process in started if process.wait() not in allowed]
    if failed:
        sys.exit(f"stopped with an error, see the end of {', '.join(failed)}")


def differences(saved, new, at=""):
    """(place, size of the difference or None) for every value that is not exactly equal, and the number of values."""
    if isinstance(saved, dict) and isinstance(new, dict):
        # The hash of a results file depends on the line endings of the system. The hashes of the records are compared.
        pairs = [(saved.get(k), new.get(k), f"{at} / {k}") for k in {**saved, **new} if not k.startswith("results/")]
    elif isinstance(saved, list) and isinstance(new, list) and len(saved) == len(new):
        pairs = [(a, b, f"{at} [{i}]") for i, (a, b) in enumerate(zip(saved, new))]
    elif saved == new and type(saved) is type(new):
        return [], 1
    else:
        return [(at, abs(saved - new) if type(saved) is type(new) is float else None)], 1
    found = [differences(*pair) for pair in pairs]
    return [d for part, _ in found for d in part], sum(n for _, n in found)


def same_json(name, saved, new):
    found, count = differences(*(json.loads(path.read_text("utf-8")) for path in (saved, new)))
    large = [place for place, size in found if size is None or size > ROUNDING]
    note = "equal" if not found else f"{len(found)} differ, {len(large)} of them by more than {ROUNDING:g}"
    print(f"{name}: {count} values compared, {note}", *(f"   different: {place}" for place in large), sep="\n")
    return not large


def same_text(name, saved, new):
    """Compare the lines. Hashes are left out, for the reason given in differences()."""
    a, b = (re.sub(r"\b[0-9a-f]{64}\b", "", path.read_text("utf-8")).splitlines() for path in (saved, new))
    if path_is_check := name == "verify_main.txt":  # its table shows rounding errors, so only the verdict is compared
        a, b = ([line for line in lines if re.search(r"compared|DIFFERS|^  \S", line)] for lines in (a, b))
        a, b = ([re.split(r"\s{2,}", line.strip())[0] for line in lines] for lines in (a, b))
    wrong = [i + 1 for i in range(max(len(a), len(b))) if a[i:i + 1] != b[i:i + 1]]
    print(f"{name}: " + ("verdict equal" if path_is_check else f"{len(a)} lines, equal") if not wrong
          else f"{name}: DIFFERENT, first in line {wrong[0]}")
    return not wrong


def same_figures(saved, new):
    """The PNG files are compared. The PDF files hold the same pictures; their time stamps were removed from the saved ones."""
    names = sorted(path.name for path in saved.glob("fig_*.png"))
    other = [name for name in names if (saved / name).read_bytes() != (new / name).read_bytes()]
    print(f"figures: {len(names) - len(other)} of {len(names)} PNG files equal"
          + (f". Look at these, another version of matplotlib writes other bytes: {', '.join(other)}" if other else ""))
    return not other


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "rerun", help="new folder for everything this run writes")
    out = p.parse_args().out.resolve()
    if out.exists():
        p.error(f"{out} exists, delete it or give another --out")
    check_hashes()

    begin = time.time()
    work = out / STUDY.name  # explore_main.py and explore_full_mean.py write beside their own code, so they run in a copy
    results, saved, logs = work / "results", STUDY / "results", out / "printed"
    for folder in (work / "raw", results, logs):
        folder.mkdir(parents=True)
    shutil.copytree(STUDY / "code", work / "code", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("plan.md", "plan.frozen.json", *(f"raw/{name}" for name in RECORDS)):
        shutil.copyfile(STUDY / name, work / name)
    main_files, second_files = ([f"raw/{name}" for name in names] for names in (MAIN, SECOND))
    print("running the analyses ...", flush=True)
    run(work, (logs / "analyse_main.txt", (0,), "code/analyse.py", *main_files, "--out", results / "full_main.json"),
        (logs / "analyse_second.txt", (0,), "code/analyse.py", *second_files, "--out", results / "full_mean.json"))
    # verify_main.py ends with 1, here as in the study: it defines one of the overlap values in another way.
    run(work, (results / "verify_main.txt", (0, 1), "code/verify_main.py", *main_files, "--against", "results/full_main.json"),
        (logs / "explore_main.txt", (0,), "code/explore_main.py"))
    run(work, (logs / "explore_second.txt", (0,), "code/explore_full_mean.py"),
        (logs / "report.txt", (0,), "code/report.py", "results/full_main.json", "--out", "results/report_full_main"))
    run(work, (logs / "tables.txt", (0,), ROOT / "make_tables.py", results, out / "paper_tables.md"))
    print(f"finished in {time.time() - begin:.0f} seconds with Python {platform.python_version()}\n")

    good = [same_json(name, saved / name, results / name)
            for name in ("full_main.json", "full_mean.json", "explore_main.json", "explore_full_mean.json")]
    good += [same_text(name, saved / name, results / name)
             for name in ("explore_main.md", "explore_full_mean.md", "report_full_main/tables.md", "verify_main.txt")]
    good.append(same_text("paper_tables.md", ROOT / "paper_tables.md", out / "paper_tables.md"))
    drawn = same_figures(saved / "report_full_main", results / "report_full_main")
    print("\nRESULT:", "every number agrees with the saved results" if all(good) else "there are DIFFERENCES, listed above")
    print(f"The new files are in {out}")
    sys.exit(not (all(good) and drawn))


if __name__ == "__main__":
    main()
