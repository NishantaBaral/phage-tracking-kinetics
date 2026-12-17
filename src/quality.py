"""Check submission identifiers, dimensions, values and every track/frame pair."""
from pathlib import Path
import hashlib
import zipfile
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RATES = ["kon", "koff", "kdig", "D_anchor"]
KEYS = ["track_id", "frame"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_table(path, key="movie"):
    return pd.read_csv(path).set_index(key, verify_integrity=True)


def catalog(data):
    conditions = load_table(data / "conditions.csv", "condition_id")
    pieces = []
    for split in ("data", "test", "examples_bonds", "examples_kinetics"):
        rows = load_table(data / split / "movies.csv", "movie_id")
        require(rows.index.str.fullmatch("[A-Za-z0-9_-]+").all(), f"Invalid ID in {split}")
        if split != "test":
            rows = rows.join(conditions.drop(columns="dt_s"), on="condition_id")
            require(rows.max_multivalency.isin([6, 18]).all(), f"Condition missing in {split}")
        rows["duration_minutes"] = rows.dt_s * rows.n_frames / 60
        rows["split"] = split
        rows["track_file"] = [f"{data.name}/{split}/tracks/{m}.parquet" for m in rows.index]
        if split in ("data", "test"):
            template = load_table(data / f"submission_template_{split}.csv", "movie_id")
            require(len(rows) == 75 and set(rows.index) == set(template.index)
                    and list(template.columns) == RATES, f"Unexpected template or movie IDs in {split}")
        pieces.append(rows)
    return pd.concat(pieces, verify_integrity=True)


def check_inputs(data, cat):
    total = 0
    for movie, row in cat.iterrows():
        file = pq.ParquetFile(data.parent / row.track_file)
        cols = set(KEYS + ["movie_id","t_s","x_um","y_um"])
        if row.split == "examples_bonds":
            cols.add("bonds")
        require(cols.issubset(file.schema.names) and file.metadata.num_rows > 0, f"Bad track file for {movie}")
        if row.split in ("data", "test"):
            total += file.metadata.num_rows
    require(set(load_table(data / "examples_kinetics/kinetics.csv", "movie_id").index)
            == set(cat.index[cat.split.eq("examples_kinetics")]), "Kinetics examples mismatch")
    return total


def check_counts(path, source, sites):
    predictions = pd.read_csv(path)
    require(list(predictions) == KEYS + ["bonds"] and all(t.kind in "iu" for t in predictions.dtypes),
            f"Expected integer track_id, frame and bonds in {path}")
    require(sites in (6, 18) and predictions.bonds.between(1, sites).all(), f"Invalid bond count in {path}")
    raw = pd.read_parquet(source, columns=KEYS)
    require(len(predictions) == len(raw) > 0, f"Row count mismatch in {path}")
    def sorted_pairs(df):
        values = df[KEYS].to_numpy(dtype="int64")
        return values[np.lexsort((values[:, 1], values[:, 0]))]
    a, b = sorted_pairs(predictions), sorted_pairs(raw)
    require(np.array_equal(a,b) and not (a[1:] == a[:-1]).all(axis=1).any(),
            f"Missing, duplicated or mismatched positions in {path}")
    return len(raw)


def verify(data, work):
    sub = work / "submission"
    cat = catalog(data)
    files, positions = [], 0
    for split in ("data", "test"):
        path = sub / f"params_{split}.csv"
        params = load_table(path, "movie_id")
        template = load_table(data / f"submission_template_{split}.csv", "movie_id")
        require(list(params.columns) == RATES and params.index.equals(template.index), f"ID/schema error in {path}")
        require(np.isfinite(params.values).all() and (params.values >= 0).all() and
                (params.D_anchor > 0).all(), f"Invalid rate in {path}")
        files.append(path)
        if split == "test":
            sites = load_table(work / "phase2_test_fits.csv").sites
            require(set(sites.index) == set(params.index) and sites.isin([6,18]).all(), "Invalid test fit list")
        else:
            sites = cat.max_multivalency
        for m in params.index:
            bond = sub / "bonds" / f"{m}.csv"
            positions += check_counts(bond, data.parent / cat.at[m,"track_file"], int(sites[m]))
            files.append(bond)
    return files, positions


def pack(data, work, destination):
    files, n = verify(data, work)
    destination.parent.mkdir(exist_ok=True, parents=True)
    tmp = destination.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for f in sorted(files):
            # Select explicit files instead of including private logs and OS metadata.
            entry = zipfile.ZipInfo(f.relative_to(work).as_posix(), date_time=(1980,1,1,0,0,0))
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, f.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    with zipfile.ZipFile(tmp) as archive:
        require(len(archive.namelist()) == 152 and archive.testzip() is None, "Archive verification failed")
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(destination)
    destination.with_suffix(".zip.sha256").write_text(f"{digest}  {destination.name}\n")
    print(f"{destination.name} contains {len(files)} CSV files and {n:,} positions. SHA-256 {digest}")
