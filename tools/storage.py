"""Pin downloads and back up only completed files. Never copy the working tree."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from hashlib import sha256
from pathlib import Path

HOME = Path(os.environ.get("SC_HOME", "/marimo/marco"))
ROOT = Path(__file__).resolve().parents[1]
RUN_ID = os.environ.get("SC_RUN_ID", "e0-e4-01")
if RUN_ID not in (
    "e0-e4-01",
    "fields-paired-02",
    "anchor-quality-01",
    "anchor-repair-01",
):
    raise ValueError("Unknown SPair experiment")
RUN = HOME / "runs" / "spair" / RUN_ID
LOG = HOME / "logs" / "spair" / (RUN_ID + ".log")
REMOTE = "kltnbackup:KLTNRUNS/marco"
RR = REMOTE + "/runs/spair/" + RUN_ID
RD = REMOTE + "/data/spair/v1"
DATA = HOME / "data" / "spair" / "v1"
FILES = DATA / "files"
DINO = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DIY = "19f6b25ebb1ad4e1c44a113ab80e306cad8c3ffa"
ASSETS = {
    "spair.tar.gz": (
        "https://cvlab.postech.ac.kr/research/SPair-71k/data/SPair-71k.tar.gz",
        "d145eebe4d7d02ff0b9e2746dd3d72cfcb872df0dcfd6f3227576eb594408809",
    ),
    "spair-u.zip": (
        "https://groups.inf.ed.ac.uk/hbilen-data/data/JamaisVuData/SPair-U.zip",
        "4a0c737a18857005a44d46289c0ccb4e773149e6c6d634f073762b6d989992e3",
    ),
    "marco_spair.pth": (
        "https://drive.usercontent.google.com/download?id=1_of8iQjenTttF5Jld69LNf9M0vnM2Xbx&export=download&confirm=t",
        "830b8eb56a1bb99b6abc09e04b3382481b28ff5239e7a42e482dad069d9917c2",
    ),
    "dinov2.zip": (
        f"https://codeload.github.com/facebookresearch/dinov2/zip/{DINO}",
        "04276715cddb29d45d05bff3a6fc132224dc27749b279ac98ad2ce4620e20d48",
    ),
    "diy.zip": (
        f"https://codeload.github.com/odunkel/DIY-SC-torchhub/zip/{DIY}",
        "6116150831cccbd48b33f5b7575435bf403c9bd5329d76587ac82fc865e2f87d",
    ),
    "dinov2_vitl14_reg4.pth": (
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
        "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51",
    ),
    "dinov2_vitb14.pth": (
        "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
        "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
    ),
}


if RUN_ID in ("fields-paired-02", "anchor-quality-01", "anchor-repair-01"):
    # Training starts from DINO only. Exclude every correspondence checkpoint.
    ASSETS = {
        k: v
        for k, v in ASSETS.items()
        if k in ("spair.tar.gz", "spair-u.zip", "dinov2.zip", "dinov2_vitl14_reg4.pth")
    }


def digest(path):
    with path.open("rb") as f:
        return __import__("hashlib").file_digest(f, sha256).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(data, allow_nan=False, sort_keys=True, indent=2) + "\n")
    temp.replace(path)


def git_sha():
    return subprocess.check_output(
        ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
    ).strip()


def rc(*args):
    subprocess.run(
        [
            "rclone",
            *args,
            "--retries",
            "3",
            "--low-level-retries",
            "6",
            "--log-level",
            "ERROR",
        ],
        check=True,
    )


def upload(src, dest, extra=()):
    rc("copy", src, dest, "--checksum", "--exclude", "*.part", *extra)
    rc("check", src, dest, "--one-way", "--exclude", "*.part", *extra)


def restore():
    rc("mkdir", RR)
    RUN.mkdir(parents=True, exist_ok=True)
    rc("copy", RR, RUN, "--checksum")
    rc("check", RR, RUN, "--one-way")
    check_run()


def check_run():
    meta = RUN / "config.json"
    if meta.exists() and json.loads(meta.read_text())["git"] != git_sha():
        raise RuntimeError(
            "Run ID already belongs to a different commit. Use its pinned SHA."
        )
    marker = RUN / "DONE.json"
    if marker.exists():
        data = json.loads(marker.read_text())
        if not meta.exists() or not data["files"].get("summary.json"):
            raise RuntimeError("Missing run manifest or summary.")
        for name, h in data["files"].items():
            if digest(RUN / name) != h:
                raise RuntimeError(f"Bad completed run file: {name}")
        # A previous session might have ended during the final transfer.
        upload(RUN, RR)


def snapshot(final=False):
    if LOG.is_file():
        shutil.copyfile(LOG, RUN / "run.log")
    upload(RUN, RR, ("--exclude", "DONE.json"))
    if final:
        write(
            RUN / "DONE.json",
            {
                "git": git_sha(),
                "files": {
                    str(p.relative_to(RUN)): digest(p)
                    for p in RUN.rglob("*")
                    if p.is_file() and p.name != "DONE.json" and p.suffix != ".part"
                },
            },
        )
        upload(RUN, RR)
        print("Verified results:", RR + "/summary.json")


def extract():
    # Only called after SHA verification. The output is private to this project.
    train = RUN_ID in ("fields-paired-02", "anchor-quality-01", "anchor-repair-01")
    ready = DATA / ("extracted-train.json" if train else "extracted.json")
    if ready.exists() and json.loads(ready.read_text()) == {
        k: v[1] for k, v in ASSETS.items()
    }:
        return
    print("Extracting SPair splits and pinned source packages", RUN_ID)
    with tarfile.open(FILES / "spair.tar.gz", "r|gz") as archive:
        for m in archive:
            if not m.isfile() or (not train and "/PairAnnotation/trn/" in m.name):
                continue
            if not m.name.startswith("SPair-71k/") or ".." in Path(m.name).parts:
                raise ValueError(m.name)
            dest = DATA / m.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(m) as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    for name in ["spair-u.zip", "dinov2.zip", "diy.zip"]:
        if name not in ASSETS:
            continue
        with zipfile.ZipFile(FILES / name) as z:
            for entry in z.namelist():
                if entry.endswith("/") or not (
                    entry.endswith((".py", "/0300_dino_spair/best.pth"))
                    or "PairAnnotation/test/" in entry
                ):
                    continue
                z.extract(entry, DATA)
    for folder, count in [
        ("SPair-71k/PairAnnotation/test", 12234),
        ("SPair-71k/PairAnnotation/val", 5384),
        ("datasets/SPair-U/PairAnnotation/test", 8254),
    ]:
        if len(list((DATA / folder).glob("*.json"))) != count:
            raise RuntimeError(folder)
    if (
        train
        and len(list((DATA / "SPair-71k/PairAnnotation/trn").glob("*.json"))) != 53340
    ):
        raise RuntimeError("Incomplete SPair training annotations")
    write(ready, {k: v[1] for k, v in ASSETS.items()})


def prepare():
    FILES.mkdir(parents=True, exist_ok=True)
    rc("mkdir", RD)
    available = set(
        subprocess.check_output(
            ["rclone", "lsf", RD, "--files-only"], text=True
        ).splitlines()
    )
    for name, (url, h) in ASSETS.items():
        dst = FILES / name
        if not dst.exists() or digest(dst) != h:
            if name in available:
                print("Restoring", name, "from Drive")
                rc("copyto", RD + "/" + name, dst, "--checksum")
            if not dst.exists() or digest(dst) != h:
                print("Fetching", name, "from official source")
                temp = FILES / (name + ".part")
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "3",
                        "--connect-timeout",
                        "30",
                        "-o",
                        temp,
                        url,
                    ],
                    check=True,
                )
                if digest(temp) != h:
                    raise RuntimeError(f"Invalid download: {name}")
                temp.replace(dst)
        print("SHA-256 OK", name)
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        for name in ASSETS:
            os.link(FILES / name, Path(tmp) / name)
        upload(tmp, RD)
    print("Drive data verified", RD)
    extract()


if __name__ == "__main__":
    {"restore": restore, "prepare": prepare}[sys.argv[1]]()
