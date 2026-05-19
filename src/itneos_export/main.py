import os
import re
import sys
import shutil
import zipfile
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
AWS_PROFILE_NAME = os.getenv("AWS_PROFILE", "its-prod")
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
import pandas as pd
# =========================
# CONFIG
# =========================
BUCKET = "its-prod-extraction"
REGION = "eu-west-3"

DAY_CONST = "03"          # jour constant du dossier S3
CSV_EXT = ".csv"
EXPECTED_FILES = 12       # strict: doit être 12

# Local
DOWNLOAD_DIR = Path(os.getenv("S3_OUT_DIR", "./input_csvs"))   # dossier où on télécharge
OUTPUT_DIR = Path("./output_csvs")                             # dossier temporaire transformé

# AWS
AWS_PROFILE = AWS_PROFILE_NAME  # optionnel
OVERWRITE = os.getenv("S3_OVERWRITE", "false").lower() in ("1", "true", "yes")


# =========================
# LOGS
# =========================
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.info


# =========================
# DATE & PREFIX
# =========================
@dataclass(frozen=True)
class MonthRef:
    biz_year: int
    biz_month: int  # 1..12

    @staticmethod
    def previous_month(d: date) -> "MonthRef":
        # mois métier = mois précédent
        if d.month == 1:
            return MonthRef(d.year - 1, 12)
        return MonthRef(d.year, d.month - 1)

    @property
    def deposit_year_month(self) -> tuple[int, int]:
        # mois dépôt = mois métier + 1 (donc mois courant si biz = mois précédent)
        if self.biz_month == 12:
            return (self.biz_year + 1, 1)
        # pour récupérer une date spécifique, modifier les valeurs ici
        return (self.biz_year, self.biz_month + 1)

    @property
    def s3_prefix(self) -> str:
        # nomenclature confirmée : extraction/YYYY-MM-03/
        dy, dm = self.deposit_year_month
        return f"extraction/{dy}-{dm:02d}-{DAY_CONST}/"

    @property
    def archive_name(self) -> str:
        # archive basée sur le mois métier
        return f"itneos_ventes_mensuelles_production_csv_{self.biz_year}_{self.biz_month:02d}.zip"


# =========================
# S3 DOWNLOAD
# =========================
def list_csv_keys(s3_client, prefix: str) -> list[str]:
    paginator = s3_client.get_paginator("list_objects_v2")
    pages = paginator.paginate(Bucket=BUCKET, Prefix=prefix)

    keys: list[str] = []
    for page in pages:
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.lower().endswith(CSV_EXT):
                keys.append(key)
    return sorted(keys)

def download_csvs(prefix: str, out_dir: Path, overwrite: bool) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)

    session = boto3.Session(profile_name=AWS_PROFILE) if AWS_PROFILE else boto3.Session()
    s3 = session.client(
        "s3",
        config=Config(
            region_name=REGION,
            retries={"max_attempts": 10, "mode": "standard"},
            connect_timeout=10,
            read_timeout=60,
        ),
    )

    keys = list_csv_keys(s3, prefix)
    log("S3 prefix: %s", prefix)
    log("Found %d CSV object(s) in S3", len(keys))

    if EXPECTED_FILES is not None and len(keys) != EXPECTED_FILES:
        raise RuntimeError(
            f"S3 folder must contain exactly {EXPECTED_FILES} CSV files, found {len(keys)} (prefix={prefix})."
        )

    downloaded: list[Path] = []
    for key in keys:
        local_path = out_dir / Path(key).name  # on aplatit : input_csvs/<filename.csv>
        if local_path.exists() and not overwrite:
            log("SKIP exists: %s", local_path)
            downloaded.append(local_path)
            continue

        log("DOWNLOADING s3://%s/%s -> %s", BUCKET, key, local_path)
        s3.download_file(BUCKET, key, str(local_path))
        downloaded.append(local_path)

    return downloaded


# =========================
# CSV TRANSFORM
# =========================
def try_split_cell(df: pd.DataFrame, row_index: int, first_col: str) -> pd.DataFrame:
    if row_index < len(df) and first_col in df.columns:
        cell_value = str(df.at[row_index, first_col])
        if "," in cell_value:
            new_cols = cell_value.split(",")
            # Crée/alimente colonnes split
            for i, val in enumerate(new_cols):
                col_name = f"{first_col}_split_{i}"
                df.at[row_index, col_name] = val

            # S'assure que les colonnes existent sur toutes les lignes
            for i in range(len(new_cols)):
                col_name = f"{first_col}_split_{i}"
                if col_name not in df.columns:
                    df[col_name] = ""

            # Supprime la colonne initiale
            df = df.drop(columns=[first_col])
    return df

def transform_csvs(input_dir: Path, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("*.csv"))
    if EXPECTED_FILES is not None and len(csv_files) != EXPECTED_FILES:
        raise RuntimeError(
            f"Local folder must contain exactly {EXPECTED_FILES} CSV files, found {len(csv_files)} (dir={input_dir})."
        )

    out_files: list[Path] = []
    for idx, csv_file in enumerate(csv_files, start=1):
        out_path = output_dir / csv_file.name
        log("Processing %d/%d: %s", idx, len(csv_files), csv_file.name)

        df = pd.read_csv(csv_file, delimiter=",")
        first_col = df.columns[0]

        df = try_split_cell(df, 0, first_col)
        # Si la colonne existe encore, tente ligne 1
        if first_col in df.columns:
            df = try_split_cell(df, 1, first_col)

        df.to_csv(out_path, index=False, sep=";")
        out_files.append(out_path)

    log("Transformed %d file(s) into %s", len(out_files), output_dir)
    return out_files


# =========================
# ZIP + CLEANUP
# =========================
def make_zip(zip_name: str, files: list[Path]) -> Path:
    zip_path = Path(zip_name)
    log("Creating archive: %s", zip_path)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files:
            z.write(f, arcname=f.name)
            log("Added: %s", f.name)

    return zip_path

def cleanup_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
        log("Deleted temp dir: %s", path)


# =========================
# MAIN PIPELINE
# =========================
def main() -> int:
    mr = MonthRef.previous_month(date.today())
    prefix = mr.s3_prefix

    log("Biz month (previous month): %04d-%02d", mr.biz_year, mr.biz_month)
    log("Deposit folder (current month, day=%s): %s", DAY_CONST, prefix)

    # 1) Download S3 -> input_csvs/
    downloaded = download_csvs(prefix, DOWNLOAD_DIR, overwrite=OVERWRITE)

    # Vérif stricte locale
    if EXPECTED_FILES is not None and len(downloaded) != EXPECTED_FILES:
        raise RuntimeError(f"Downloaded {len(downloaded)} files, expected {EXPECTED_FILES}.")

    # 2) Transform -> output_csvs/
    out_files = transform_csvs(DOWNLOAD_DIR, OUTPUT_DIR)

    # 3) Zip
    zip_path = make_zip(mr.archive_name, out_files)
    log("SUCCESS: %s", zip_path.resolve())

    # 4) Cleanup temp output dir (tu peux aussi nettoyer input si tu veux)
    cleanup_dir(OUTPUT_DIR)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ClientError as e:
        logging.error("AWS error: %s", e)
        raise SystemExit(2)
    except Exception as e:
        logging.exception("Fatal: %s", e)
        raise SystemExit(1)
