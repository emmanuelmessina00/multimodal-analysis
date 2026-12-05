import argparse
import csv
import os
import re
from typing import Dict, List, Set, Tuple

import fitparse
import pytz

UTC = pytz.UTC
LOCAL_TZ = pytz.timezone("Europe/Rome")
CST = LOCAL_TZ  # Alias mantenuto per compatibilita' con cardiac_extractor.py

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CARDIAC_DIR = os.path.join(PROJECT_ROOT, "data", "cardiac")

RENAME_MAP = {
    "serial_number": "Serial number",
}

TECH_BLACKLIST = {
    "native_mesg_num",
    "native_field_num",
    "field_definition_number",
    "developer_data_index",
    "developer_id",
    "message_index",
    "fit_base_type_id",
    "fit_base_unit_id",
}


def is_unknown_field(name: str) -> bool:
    return bool(re.match(r"^unknown_\d+$", name))


def normalize_timestamp(ts):
    if ts is None:
        return None
    if ts.tzinfo is None:
        ts = UTC.localize(ts)
    return LOCAL_TZ.normalize(ts.astimezone(LOCAL_TZ))


def list_fit_files(folder: str = DEFAULT_CARDIAC_DIR) -> List[str]:
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Cartella non trovata: {folder}")
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(".fit")
    )


def collect_fields_for_message(fitfile, message_name: str) -> Set[str]:
    out: Set[str] = set()
    for m in fitfile.messages:
        if m.name != message_name or not hasattr(m, "fields"):
            continue
        for f in m.fields:
            name = RENAME_MAP.get(f.name, f.name)
            if not is_unknown_field(name) and name not in TECH_BLACKLIST:
                out.add(name)
    return out


def print_fields(fields: List[str], title: str):
    print(f"\n{title}")
    for i, name in enumerate(fields, start=1):
        print(f"{i:3d}) {name}")


def parse_selection(raw: str, n: int) -> List[int]:
    raw = raw.strip().lower()
    if raw == "all":
        return list(range(1, n + 1))
    if raw in {"none", ""}:
        return []

    selected: Set[int] = set()
    for p in (part.strip() for part in raw.split(",") if part.strip()):
        if "-" in p:
            a_str, b_str = p.split("-", 1)
            for k in range(int(a_str), int(b_str) + 1):
                if 1 <= k <= n:
                    selected.add(k)
        else:
            k = int(p)
            if 1 <= k <= n:
                selected.add(k)
    return sorted(selected)


def prompt_choose(fields_sorted: List[str], title: str, allow_none: bool = True) -> List[str]:
    print_fields(fields_sorted, title)
    hint = "all" if not allow_none else "all / none"
    raw = input(f"\nSelect fields ({hint}) (e.g., 1,2,5-9): ")
    idx = parse_selection(raw, len(fields_sorted))
    return [fields_sorted[i - 1] for i in idx]


def prompt_write_metadata_mode() -> str:
    print("\nHow do you want to write SESSION/FILE_ID fields into the CSV?")
    print("  1) First row only (recommended)")
    print("  2) Repeat on every row")
    raw = input("Choice (1/2) [1]: ").strip()
    return raw if raw in {"1", "2"} else "1"


def extract_message_data(m) -> Dict[str, object]:
    row: Dict[str, object] = {}
    for f in getattr(m, "fields", []):
        key = RENAME_MAP.get(f.name, f.name)
        val = f.value
        if key == "timestamp":
            val = normalize_timestamp(val)
        row[key] = val
    return row


def write_fit_to_csv(
    fitfile,
    output_file: str,
    record_fields: List[str] | None = None,
    meta_fields: List[str] | None = None,
    meta_sources: Tuple[str, ...] = ("session", "file_id"),
    meta_mode: str = "1",
) -> int:
    if record_fields is None:
        rec_set = collect_fields_for_message(fitfile, "record")
        rec_set.discard("timestamp")
        record_fields = ["timestamp"] + sorted(rec_set)

    meta_fields = [k for k in (meta_fields or []) if k not in record_fields]

    meta_values: Dict[str, object] = {}
    if meta_fields:
        for m in fitfile.messages:
            if m.name not in meta_sources or not hasattr(m, "fields"):
                continue
            for k, v in extract_message_data(m).items():
                if k in meta_fields and v is not None:
                    meta_values[k] = v

    header = record_fields + meta_fields
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

    rows_written = 0
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)

        first = True
        for m in fitfile.messages:
            if m.name != "record" or not hasattr(m, "fields"):
                continue

            d = extract_message_data(m)
            record_row: List[str] = []
            has_any = False
            for k in record_fields:
                v = d.get(k, None)
                if k != "timestamp" and v is not None and str(v) != "":
                    has_any = True
                record_row.append("" if v is None else str(v))

            if not has_any:
                continue

            meta_row: List[str] = []
            for k in meta_fields:
                v = meta_values.get(k, "")
                if meta_mode == "1":
                    meta_row.append("" if (not first) else ("" if v is None else str(v)))
                else:
                    meta_row.append("" if v is None else str(v))

            writer.writerow(record_row + meta_row)
            first = False
            rows_written += 1

    return rows_written


def convert_fit_file(
    fit_path: str,
    csv_path: str | None = None,
    overwrite: bool = False,
    record_fields: List[str] | None = None,
    meta_fields: List[str] | None = None,
    meta_mode: str = "1",
) -> str:
    if not os.path.exists(fit_path):
        raise FileNotFoundError(f"File FIT non trovato: {fit_path}")

    target_csv = csv_path or (os.path.splitext(fit_path)[0] + ".csv")
    if os.path.exists(target_csv) and not overwrite:
        return target_csv

    fitfile = fitparse.FitFile(fit_path, data_processor=fitparse.StandardUnitsDataProcessor())
    n = write_fit_to_csv(
        fitfile=fitfile,
        output_file=target_csv,
        record_fields=record_fields,
        meta_fields=meta_fields,
        meta_mode=meta_mode,
    )
    print(f"[fit2csv] {os.path.basename(fit_path)} -> {target_csv} ({n} righe)")
    return target_csv


def main(folder: str = DEFAULT_CARDIAC_DIR, interactive: bool = False, overwrite: bool = False):
    fit_files = list_fit_files(folder)
    if not fit_files:
        print(f"Nessun file .fit trovato in: {folder}")
        return

    record_fields: List[str] | None = None
    meta_fields: List[str] = []
    meta_mode = "1"

    if interactive:
        fit0 = fitparse.FitFile(fit_files[0], data_processor=fitparse.StandardUnitsDataProcessor())
        record_set = collect_fields_for_message(fit0, "record")
        record_set.discard("timestamp")
        record_fields_sorted = sorted(record_set)
        if not record_fields_sorted:
            print("Nessun campo 'record' trovato nel file FIT di esempio.")
            return
        record_fields = ["timestamp"] + prompt_choose(
            record_fields_sorted,
            title="Available RECORD fields (time series, ~1Hz):",
            allow_none=False,
        )
        meta_set = collect_fields_for_message(fit0, "session").union(
            collect_fields_for_message(fit0, "file_id")
        )
        meta_fields = prompt_choose(
            sorted(meta_set),
            title="Available SESSION/FILE_ID fields (session metadata):",
            allow_none=True,
        )
        meta_mode = prompt_write_metadata_mode()

    for fit_path in fit_files:
        csv_path = os.path.splitext(fit_path)[0] + ".csv"
        convert_fit_file(
            fit_path=fit_path,
            csv_path=csv_path,
            overwrite=overwrite,
            record_fields=record_fields,
            meta_fields=meta_fields,
            meta_mode=meta_mode,
        )

    print("Conversione completata.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Converte file Garmin .fit in .csv.")
    parser.add_argument("--folder", default=DEFAULT_CARDIAC_DIR, help="Cartella contenente i file .fit.")
    parser.add_argument("--interactive", action="store_true", help="Selezione interattiva dei campi da terminale.")
    parser.add_argument("--overwrite", action="store_true", help="Sovrascrive eventuali .csv gia' esistenti.")
    args = parser.parse_args()
    main(folder=args.folder, interactive=args.interactive, overwrite=args.overwrite)