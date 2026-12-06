import os
import shutil
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

from utils.video_utils import build_aligned_windows, natural_sort_key
from models.visual.visual_extractor import VisualEmotionExtractor

import cv2
import wandb
from models.visual.visual_extractor import EMOTION_CLASSES

#Aggiunta
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse
import urllib.request
from utils.fit2csv import convert_fit_file


def _is_url(path_or_url: str) -> bool:
    return path_or_url.startswith(("http://", "https://"))


def _dropbox_direct_url(url: str) -> str:
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    query["dl"] = ["1"]
    new_query = urlencode(query, doseq=True)
    return urlunparse(parsed._replace(query=new_query))


def _filename_from_url(url: str, fallback: str) -> str:
    name = os.path.basename(urlparse(url).path)
    return name if name else fallback


def download_if_url(path_or_url: str, dest_dir: str, fallback_name: str) -> str:
    if not _is_url(path_or_url):
        return path_or_url
    os.makedirs(dest_dir, exist_ok=True)
    fname = _filename_from_url(path_or_url, fallback_name)
    dest_path = os.path.join(dest_dir, fname)
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        return dest_path
    direct_url = _dropbox_direct_url(path_or_url)
    print(f"[Dropbox] Download {fname} -> {dest_path}")
    urllib.request.urlretrieve(direct_url, dest_path)
    return dest_path


def prepare_session_inputs(sess: dict, cache_root: str = "data/dropbox_cache") -> tuple[list[str], str]:
    """
    Scarica (se URL) video e file cardiaci della sessione in cartelle dedicate
    per sessione/giocatore, converte eventuali .fit in .csv e restituisce
    (lista_video_locali, cartella_cardiaca_locale).
    """
    session_id = sess["session_id"]
    match_id = sess.get("match_id", "default_match")
    participant_id = sess.get("participant_id", session_id)

    base_dir = os.path.join(cache_root, match_id, participant_id)
    vid_dir = os.path.join(base_dir, "video")
    card_dir = os.path.join(base_dir, "cardiac")

    raw_videos = sess.get("video_paths", [])
    local_videos = [
        download_if_url(v, vid_dir, f"video_{idx}.mp4")
        for idx, v in enumerate(raw_videos)
    ]

    raw_cardiac = sess.get("cardiac_paths")
    if raw_cardiac is None and "cardiac_path" in sess:
        raw_cardiac = [sess["cardiac_path"]]
    if not raw_cardiac:
        raise ValueError(f"Nessun dato cardiaco specificato per la sessione '{session_id}'")

    os.makedirs(card_dir, exist_ok=True)
    for idx, c_item in enumerate(raw_cardiac):
        local_c = download_if_url(c_item, card_dir, f"cardiac_{idx}")
        if os.path.isdir(local_c):
            for f in sorted(os.listdir(local_c)):
                src = os.path.join(local_c, f)
                if f.lower().endswith(".fit"):
                    target_csv = os.path.join(card_dir, os.path.splitext(f)[0] + ".csv")
                    convert_fit_file(src, target_csv)
                elif f.lower().endswith(".csv"):
                    target_csv = os.path.join(card_dir, f)
                    if os.path.abspath(src) != os.path.abspath(target_csv) and not os.path.exists(target_csv):
                        shutil.copy2(src, target_csv)
        elif local_c.lower().endswith(".fit"):
            target_csv = os.path.join(card_dir, os.path.splitext(os.path.basename(local_c))[0] + ".csv")
            convert_fit_file(local_c, target_csv)
        elif local_c.lower().endswith(".csv"):
            target_csv = os.path.join(card_dir, os.path.basename(local_c))
            if os.path.abspath(local_c) != os.path.abspath(target_csv) and not os.path.exists(target_csv):
                shutil.copy2(local_c, target_csv)

    return local_videos, card_dir

#Nuova aggiunta prendendo spunto dal paper di Shu
def add_neutral_baseline(
    df: pd.DataFrame,
    neutral_thresh: float = 0.70,
    min_face_det: float = 0.50,
) -> pd.DataFrame:
    df = df.copy()
    is_neutral = (
        (df["p_neutral"] > neutral_thresh)
        & (df["face_detection_rate"] >= min_face_det)
    )
    min_windows = max(5, int(0.15 * len(df)))

    for col in ["mu_hr", "rmssd", "pnn50", "pnn20", "sd1"]:
        baseline = (
            df.loc[is_neutral, col].median()
            if is_neutral.sum() >= min_windows
            else df[col].median()
        )
        df[f"delta_{col}"] = df[col] - baseline

    return df

def build_multimodal_dataset(
        video_paths: list[str],
        stop_video_index: int,
        stop_time_in_segment: float,
        cardiac_path: str,
        window_sec: int = 20,
        min_hr_coverage: float = 0.8,
        weights_path: str = os.path.join(PROJECT_ROOT, "checkpoints", "best.pt"),
        extractor: VisualEmotionExtractor | None = None,
) -> pd.DataFrame:
    """
    1. Allinea video e battito e genera le finestre da `window_sec`.
    2. Estrae le probabilità di emozione solo su quelle finestre.
    3. Unisce i due rami sul `window_id`.
    """
    windows = build_aligned_windows(
        video_paths=video_paths,
        stop_video_index=stop_video_index,
        stop_time_in_segment=stop_time_in_segment,
        cardiac_path=cardiac_path,
        window_sec=window_sec,
        min_hr_coverage=min_hr_coverage,
    )
    if windows.empty:
        raise ValueError("Nessuna finestra valida dopo l'allineamento: niente da estrarre dal video.")

    # Se non e' stato passato da fuori, lo crea localmente e se lo chiude a fine funzione
    owns_extractor = extractor is None
    if owns_extractor:
        extractor = VisualEmotionExtractor(weights_path=weights_path)

    try:
        df_visual = extractor.extract_windows(video_paths, windows)
    finally:
        if owns_extractor:
            extractor.close()

    df_merged = (
        windows
        .merge(df_visual, on='window_id', how='inner', validate='one_to_one')
        .sort_values('ts_start')
        .reset_index(drop=True)
    )

    return add_neutral_baseline(df_merged)


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Costruisce il dataset multimodale da file JSON.")
    parser.add_argument("--config", required=True, help="Percorso al file JSON con le sessioni.")
    parser.add_argument("--out", default=os.path.join("data", "processed", "aligned_data.csv"), help="CSV di output.")
    parser.add_argument("--cache-dir", default=os.path.join("data", "dropbox_cache"), help="Cartella cache file scaricati.")
    parser.add_argument("--weights", default=os.path.join(PROJECT_ROOT, "checkpoints", "best.pt"), help="Pesi YOLO.")
    parser.add_argument("--no-wandb", action="store_true", help="Disabilita il logging su Weights & Biases.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    default_window_sec = cfg.get("window_sec", 20)
    default_min_hr_cov = cfg.get("min_hr_coverage", 0.8)
    sessions = cfg.get("sessions", [])
    if not sessions:
        raise ValueError(f"Nessuna sessione trovata in {args.config}")

    all_dfs = []
    session_videos_map = {}

    # Carica YOLO e MediaPipe una volta sola per tutto il batch
    extractor = VisualEmotionExtractor(weights_path=args.weights)
    try:
        for sess in sessions:
            session_id = sess["session_id"]
            participant_id = sess.get("participant_id", session_id)
            match_id = sess.get("match_id", "default_match")

            videos, card_dir = prepare_session_inputs(sess, cache_root=args.cache_dir)
            session_videos_map[session_id] = videos

            stop_vid_idx = sess.get("stop_video_index", len(videos) - 1)
            stop_time = sess["stop_time_in_segment"]
            w_sec = sess.get("window_sec", default_window_sec)
            min_hr_cov = sess.get("min_hr_coverage", default_min_hr_cov)

            print(f"[{session_id}] {len(videos)} segmenti video | stop_idx={stop_vid_idx} @ {stop_time}s")

            df_sess = build_multimodal_dataset(
                video_paths=videos,
                stop_video_index=stop_vid_idx,
                stop_time_in_segment=stop_time,
                cardiac_path=card_dir,
                window_sec=w_sec,
                min_hr_coverage=min_hr_cov,
                weights_path=args.weights,
                extractor=extractor,
            )
            df_sess["session_id"] = session_id
            df_sess["participant_id"] = participant_id
            df_sess["match_id"] = match_id
            all_dfs.append(df_sess)
    finally:
        # Chiude MediaPipe anche se una sessione dovesse sollevare un'eccezione
        extractor.close()

    df_multimodal = pd.concat(all_dfs, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df_multimodal.to_csv(args.out, index=False)
    print(f"Salvate {len(df_multimodal)} finestre totali in {args.out}")

    if not args.no_wandb:
        wandb.init(project="multimodal-analysis", name=f"batch-{os.path.basename(args.config)}")

        class_labels = dict(enumerate(EMOTION_CLASSES))
        label_to_id = {name: i for i, name in class_labels.items()}

        table = wandb.Table(columns=[
            "session_id", "participant_id", "window_id", "frame", "label", "conf",
            "mu_hr", "rmssd", "pnn50", "pnn20", "hr_range", "sdnn", "sd1", "sd2", "sd1_sd2",
            "hr_coverage",
            "p_neutral", "max_p_happy", "max_p_surprise", "max_p_sad",
            "ear_mean", "mar_max", "brow_raise_mean", "head_motion_std",
            "bs_smile_mean", "bs_jaw_open_max",
        ])

        for sess in sessions:
            s_id = sess["session_id"]
            sub_df = df_multimodal[df_multimodal["session_id"] == s_id]
            caps = [cv2.VideoCapture(v) for v in session_videos_map[s_id]]

            for _, row in sub_df.iterrows():
                img = None
                v_idx, f_idx = int(row["keyframe_video_idx"]), int(row["keyframe_local_idx"])
                if 0 <= v_idx < len(caps) and f_idx >= 0:
                    caps[v_idx].set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok, frame = caps[v_idx].read()
                    if ok:
                        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        boxes = {
                            "predictions": {
                                "box_data": [{
                                    "position": {
                                        "minX": float(row["bbox_x1"]),
                                        "minY": float(row["bbox_y1"]),
                                        "maxX": float(row["bbox_x2"]),
                                        "maxY": float(row["bbox_y2"]),
                                    },
                                    "domain": "pixel",
                                    "class_id": label_to_id.get(row["keyframe_label"], 4),
                                    "box_caption": f"{row['keyframe_label']} ({row['keyframe_conf']:.2f})",
                                }],
                                "class_labels": class_labels,
                            }
                        }
                        img = wandb.Image(frame_rgb, boxes=boxes)

                table.add_data(
                    row["session_id"], row["participant_id"], int(row["window_id"]), img,
                    row["keyframe_label"], float(row["keyframe_conf"]),
                    float(row["mu_hr"]), float(row["rmssd"]), float(row["pnn50"]), float(row["pnn20"]),
                    float(row["hr_range"]), float(row["sdnn"]), float(row["sd1"]), float(row["sd2"]),
                    float(row["sd1_sd2"]),
                    float(row["hr_coverage"]),
                    float(row["p_neutral"]), float(row["max_p_happy"]), float(row["max_p_surprise"]),
                    float(row["max_p_sad"]),
                    float(row["ear_mean"]), float(row["mar_max"]), float(row["brow_raise_mean"]),
                    float(row["head_motion_std"]),
                    float(row["bs_smile_mean"]), float(row["bs_jaw_open_max"]),
                )

            for cap in caps:
                cap.release()

        wandb.log({"multimodal_table": table})
        wandb.finish()