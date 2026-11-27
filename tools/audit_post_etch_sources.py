"""Trace cached post-etch images back to TGAP.zip and stage missing raw wafer folders."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from tempfile import SpooledTemporaryFile
from zipfile import ZipFile

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import DATA_ROOT, PREPARED_FULL, WAFERS
from file_io import file_sha256, read_csv, write_csv
from metadata import parse_condition
from pairs import read_msr


MEMBER = re.compile(r"TGAP/([^/]*_W([1-9])(?:P1)?)\.zip$")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def payload_files(archive, run):
    result = {}
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if (member.is_dir() or not path.parts or path.parts[0] != run
                or any(p == "__MACOSX" or p == ".DS_Store" or p.startswith("._") for p in path.parts)):
            continue
        if len(path.parts) < 2 or any(p in {"..", "."} or ":" in p or "\\" in p for p in path.parts):
            raise ValueError(f"Unsafe archive member {member.filename}")
        if stat.S_ISLNK(member.external_attr >> 16) or path.as_posix() in result:
            raise ValueError(f"Unexpected symlink or duplicate {member.filename}")
        result[path.as_posix()] = member
    return result


def ensure_file(path, source, write):
    if not path.exists() and write:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with partial.open("xb") as stream:
            stream.write(source)
        partial.replace(path)
    if not path.is_file() or path.read_bytes() != source:
        raise ValueError(f"Missing or different archive payload {path}")


def audit_wafer(outer, nested_name, wafer, run, rows, args, files_out):
    source_msr = outer.read(f"TGAP/MSR file/{run}.msr")
    disk_msr = args.mar20 / f"{run}.msr"
    ensure_file(disk_msr, source_msr, write=False)
    hitachi = read_msr(disk_msr)
    header = source_msr.splitlines()[:16]
    recipe = next(line.decode().split()[1] for line in header if line.startswith(b"/recipe_name"))
    lot = next(line.decode().split()[1].strip('"') for line in header if line.startswith(b"/lot_id"))
    count_msr = len(re.findall(rb"(?m)^\s*\$result\s", source_msr))
    local_zip = args.mar20 / f"{run}.zip"
    local_dir = args.mar20 / wafer
    staging = wafer != "W1" and not local_dir.exists()
    extracted = args.stage / wafer if staging else local_dir if wafer != "W1" else None
    archive_hash = hashlib.sha256()
    found, timestamps, chips = {}, [], Counter()
    with SpooledTemporaryFile(max_size=8 * 1024**2) as nested:
        with outer.open(nested_name) as payload:
            while block := payload.read(4 * 1024**2):
                archive_hash.update(block)
                nested.write(block)
        nested.seek(0)
        sha = archive_hash.hexdigest()
        if local_zip.is_file() and file_sha256(local_zip) != sha:
            raise ValueError(f"Local archive differs from original member {local_zip}")
        with ZipFile(nested) as archive:
            payloads = payload_files(archive, run)
            for name, member in sorted(payloads.items()):
                is_image = name.endswith("-02MS.tif")
                if extracted is None and not is_image:
                    continue
                raw = archive.read(member)
                if extracted is not None:
                    ensure_file(extracted / Path(name), raw, write=staging)
                    files_out.append(dict(wafer=wafer, relative_file=name, bytes=len(raw), sha256=digest(raw)))
                if not is_image:
                    continue
                image = Path(name).stem
                rec = rows.pop(image)
                condition = archive.read(f"{name}_cnd/cond.txt").decode(errors="replace")
                meta = parse_condition(condition, "post", image)
                stamp, = re.findall(r"(?m)^Date_&_Time\s+(.+)$", condition)
                timestamps.append(datetime.strptime(stamp.strip(), "%a %b %d %H:%M:%S %Y"))
                chips[meta["chip"]] += 1
                if meta["chip"] != rec["chip"] or not math.isclose(meta["nm_per_px"], float(rec["nm_per_px"])):
                    raise ValueError(f"Manifest condition mismatch {wafer}/{image}")
                array = tifffile.imread(BytesIO(raw))
                with np.load(args.prepared / rec["file"], allow_pickle=False) as sample:
                    if not np.array_equal(array, sample["image"]):
                        raise ValueError(f"Cached pixels differ from source {wafer}/{image}")
                found[image] = meta
    if rows:
        raise ValueError(f"Unmatched prepared post images on {wafer}")

    pairs_path = args.prepared / "pairs" / f"{wafer}.csv"
    pairs = [r for r in read_csv(pairs_path) if r["pair_status"] == "matched"]
    for row in pairs:
        image = row["post_image"]
        actual = found[image]
        if row["chip"] != actual["chip"]:
            raise ValueError(f"Pair references the wrong chip {wafer}/{image}")
        for key, value in (("chip_x_um", "cx"), ("chip_y_um", "cy"), ("wafer_x_um", "wafer_x_um"),
                           ("wafer_y_um", "wafer_y_um"), ("nm_per_px", "nm_per_px")):
            if not math.isclose(float(row[f"post_{key}"]), float(actual[value])):
                raise ValueError(f"Pair coordinate or calibration mismatch {wafer}/{image}: {key}")
        ref = hitachi.get(image, {})
        for key in ("hitachi_width", "hitachi_gap"):
            if str(ref.get(key, "")) != row[key]:
                raise ValueError(f"Hitachi reference mismatch {wafer}/{image}: {key}")
    return dict(wafer=wafer, recipe=recipe, lot_id=lot, nested_zip=nested_name,
                nested_zip_sha256=sha, hitachi_msr=str(disk_msr), hitachi_msr_sha256=digest(source_msr),
                msr_result_records=count_msr, post_chips=len(chips), archived_tiff_pixel_matches=len(found),
                matched_sites_verified=len(pairs), tiff_start=min(timestamps).isoformat(sep=" "),
                tiff_end=max(timestamps).isoformat(sep=" "),
                tiff_span_seconds=int((max(timestamps) - min(timestamps)).total_seconds()),
                audited_image_directory=str(extracted) if extracted else "", staged=staging)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DATA_ROOT / "TGAP.zip")
    parser.add_argument("--prepared", type=Path, default=PREPARED_FULL)
    for name in ("experiment", "mar20", "stage", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    for key, value in vars(args).items():
        setattr(args, key, value.resolve())
    manifest = args.prepared / "samples.csv"
    provenance = json.loads((args.experiment / "provenance.json").read_text(encoding="utf-8"))
    if file_sha256(manifest) != provenance["manifest_sha256"]:
        raise ValueError("Prepared manifest differs from the one recorded for inference.")
    by_wafer = defaultdict(dict)
    for row in read_csv(manifest):
        if row["kind"] == "post":
            by_wafer[row["wafer"]][row["image"]] = row
    evidence, files = [], []
    with ZipFile(args.archive) as outer:
        sources = {f"W{m[2]}": (n, m[1]) for n in outer.namelist() if (m := MEMBER.fullmatch(n))}
        for wafer in WAFERS:
            if file_sha256(args.prepared / "pairs" / f"{wafer}.csv") != provenance["pairs_sha256"][wafer]:
                raise ValueError(f"Pair inventory differs from the one recorded for {wafer} inference.")
            nested_name, run = sources[wafer]
            evidence.append(audit_wafer(outer, nested_name, wafer, run, by_wafer[wafer], args, files))
            print(wafer, evidence[-1]["archived_tiff_pixel_matches"], "source TIFFs match cached pixels,",
                  evidence[-1]["matched_sites_verified"], "pair sites verified", flush=True)
    write_csv(args.out / "post_etch_source_audit.csv", evidence)
    write_csv(args.out / "post_etch_raw_file_checksums.csv", files)


if __name__ == "__main__":
    main()
