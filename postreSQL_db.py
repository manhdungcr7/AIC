#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import json
import glob
import csv
from datetime import datetime
import psycopg2
from psycopg2.extras import execute_values
import numpy as np
from tqdm import tqdm

# ========== CONFIG ==========
DATA_ROOT = r"D:\data"
DB_NAME = "kis_db"
DB_USER = "postgres"
DB_HOST = "localhost"
DB_PORT = 5432

MEDIA_INFO_DIR = os.path.join(DATA_ROOT, "media-info-aic25-b1", "media-info")
MAP_KEYFRAMES_DIR = os.path.join(DATA_ROOT, "map-keyframes-aic25-b1", "map-keyframes")
KEYFRAMES_ROOT_GLOB = os.path.join(DATA_ROOT, "Keyframes_*", "keyframes")
OBJECTS_ROOT = os.path.join(DATA_ROOT, "objects-aic25-b1", "objects")
CLIP_FEATURES_DIR = os.path.join(DATA_ROOT, "clip-features-32-aic25-b1", "clip-features-32")
VIDEOS_GLOB = os.path.join(DATA_ROOT, "Videos_*", "video", "*.mp4")

# ========== DB helpers ==========
def get_conn():
    return psycopg2.connect(dbname=DB_NAME, user=DB_USER, host=DB_HOST, port=DB_PORT)

def normalize_date(d):
    if not d:
        return None
    if isinstance(d, datetime):
        return d.date()
    s = str(d).strip()
    if s == "":
        return None
    fmts = ["%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%y", "%Y/%m/%d"]
    for fmt in fmts:
        try:
            return datetime.strptime(s, fmt).date()
        except:
            continue
    try:
        if len(s) == 8 and s.isdigit():
            return datetime.strptime(s, "%d%m%Y").date()
    except:
        pass
    return None

# ========== Main import steps ==========
def truncate_tables(conn):
    with conn.cursor() as cur:
        cur.execute("""
            TRUNCATE TABLE clip_features, objects, keyframes, videos
            RESTART IDENTITY CASCADE;
        """)
        conn.commit()
    print("✔ Truncated tables (clip_features, objects, keyframes, videos)")

def import_videos(conn):
    files = sorted(glob.glob(VIDEOS_GLOB))
    if not files:
        print("⚠ No video files found under pattern:", VIDEOS_GLOB)
        return
    with conn.cursor() as cur:
        for vpath in tqdm(files, desc="Videos"):
            fname = os.path.basename(vpath)
            video_code = fname.replace(".mp4", "")
            video_set = video_code.split("_")[0] if "_" in video_code else None

            meta_path = os.path.join(MEDIA_INFO_DIR, f"{video_code}.json")
            title = description = author = channel_id = channel_url = None
            publish_date = None
            keywords = None
            length = None
            thumbnail_url = None
            watch_url = None

            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as mf:
                        meta = json.load(mf)
                        title = meta.get("title")
                        description = meta.get("description")
                        author = meta.get("author")
                        channel_id = meta.get("channel_id")
                        channel_url = meta.get("channel_url")
                        publish_date = normalize_date(meta.get("publish_date"))
                        keywords = meta.get("keywords") if isinstance(meta.get("keywords"), list) else None
                        length = meta.get("length")
                        thumbnail_url = meta.get("thumbnail_url")
                        watch_url = meta.get("watch_url")
                except Exception as e:
                    print(f"[WARN] read meta {meta_path}: {e}")

            cur.execute("""
                INSERT INTO videos (
                    video_code, video_set, file_path, title, description, author,
                    channel_id, channel_url, publish_date, keywords, length,
                    thumbnail_url, watch_url
                )
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                RETURNING id
            """, (
                video_code, video_set, vpath, title, description, author,
                channel_id, channel_url, publish_date, keywords, length,
                thumbnail_url, watch_url
            ))
            _res = cur.fetchone()
            conn.commit()
    print("✔ Imported videos")

def import_keyframes(conn):
    csvs = sorted(glob.glob(os.path.join(MAP_KEYFRAMES_DIR, "*.csv")))
    if not csvs:
        print("⚠ No map-keyframes CSV files found in", MAP_KEYFRAMES_DIR)
        return

    keyframes_dirs = [d for d in glob.glob(os.path.join(DATA_ROOT, "Keyframes_*")) if os.path.isdir(d)]
    set_to_dir = {}
    for kd in keyframes_dirs:
        base = os.path.basename(kd)
        if base.startswith("Keyframes_"):
            set_name = base.replace("Keyframes_", "")
            set_to_dir[set_name] = kd

    with conn.cursor() as cur:
        for csvf in tqdm(csvs, desc="Keyframe maps"):
            video_code = os.path.splitext(os.path.basename(csvf))[0]
            video_set = video_code.split("_")[0] if "_" in video_code else None
            keyframes_base_dir = set_to_dir.get(video_set)
            if keyframes_base_dir:
                keyframe_subdir = os.path.join(keyframes_base_dir, "keyframes", video_code)
            else:
                keyframe_subdir = os.path.join(DATA_ROOT, f"Keyframes_{video_set}", "keyframes", video_code)

            cur.execute("SELECT id FROM videos WHERE video_code = %s", (video_code,))
            vid = cur.fetchone()
            if not vid:
                print(f"[WARN] video not found for keyframe CSV {video_code}, skipping")
                continue
            video_id = vid[0]

            try:
                with open(csvf, newline='', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    rows = []
                    for r in reader:
                        try:
                            n = int(r.get("n"))
                        except:
                            continue
                        pts_time = float(r.get("pts_time")) if r.get("pts_time") else None
                        fps = float(r.get("fps")) if r.get("fps") else None
                        frame_idx = int(r.get("frame_idx")) + 1 if r.get("frame_idx") not in (None, "") else None
                        frame_file = os.path.join(keyframe_subdir, f"{n:03d}.jpg")
                        rows.append((video_id, n, pts_time, fps, frame_idx, frame_file))
                    if rows:
                        execute_values(cur,
                                       """
                                       INSERT INTO keyframes (video_id, keyframe_index, pts_time, fps, frame_idx, file_path)
                                       VALUES %s
                                       """, rows, page_size=500)
                        conn.commit()
            except Exception as e:
                print(f"[ERROR] reading CSV {csvf}: {e}")
    print("✔ Imported keyframes")

def import_objects(conn):
    if not os.path.isdir(OBJECTS_ROOT):
        print("⚠ Objects root not found:", OBJECTS_ROOT)
        return

    with conn.cursor() as cur:
        cur.execute("SELECT v.video_code, k.id, k.keyframe_index FROM keyframes k JOIN videos v ON k.video_id=v.id")
        rows = cur.fetchall()
        mapping = {}
        for video_code, kf_id, kf_index in rows:
            mapping.setdefault(video_code, {})[kf_index] = kf_id

    for video_folder in tqdm(sorted(os.listdir(OBJECTS_ROOT)), desc="Objects folders"):
        vf = os.path.join(OBJECTS_ROOT, video_folder)
        if not os.path.isdir(vf):
            continue
        video_code = video_folder
        kf_map = mapping.get(video_code, {})
        json_files = sorted([f for f in os.listdir(vf) if f.endswith(".json")])
        if not json_files:
            continue

        with conn.cursor() as cur:
            rows_to_insert = []
            for jf in json_files:
                base = os.path.splitext(jf)[0]
                try:
                    kf_index = int(base.lstrip("0") or "0")
                except:
                    try:
                        kf_index = int(base)
                    except:
                        continue
                kf_id = kf_map.get(kf_index)
                if not kf_id:
                    continue
                path = os.path.join(vf, jf)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        obj = json.load(f)
                except Exception as e:
                    print(f"[WARN] cannot read {path}: {e}")
                    continue

                # ===== FIX: convert types =====
                scores = obj.get("detection_scores", [])
                scores = [float(s) for s in scores] if scores else []

                labels = obj.get("detection_class_labels", [])
                labels = [int(s) for s in labels] if labels else []

                names = obj.get("detection_class_names", [])
                entities = obj.get("detection_class_entities", [])
                boxes = obj.get("detection_boxes", [])

                rows_to_insert.append((kf_id, scores, names, entities, boxes, labels))

                if len(rows_to_insert) >= 500:
                    execute_values(cur,
                                   """
                                   INSERT INTO objects (keyframe_id, detection_scores, detection_class_names,
                                                        detection_class_entities, detection_boxes, detection_class_labels)
                                   VALUES %s
                                   """, rows_to_insert, page_size=200)
                    conn.commit()
                    rows_to_insert = []
            if rows_to_insert:
                execute_values(cur,
                               """
                               INSERT INTO objects (keyframe_id, detection_scores, detection_class_names,
                                                    detection_class_entities, detection_boxes, detection_class_labels)
                               VALUES %s
                               """, rows_to_insert, page_size=200)
                conn.commit()
    print("✔ Imported objects")

def import_clip_features(conn):
    if not os.path.isdir(CLIP_FEATURES_DIR):
        print("⚠ CLIP features dir not found:", CLIP_FEATURES_DIR)
        return

    npy_files = sorted([f for f in os.listdir(CLIP_FEATURES_DIR) if f.endswith(".npy")])
    if not npy_files:
        print("⚠ No .npy files found in", CLIP_FEATURES_DIR)
        return

    with conn.cursor() as cur:
        for npy in tqdm(npy_files, desc="Clip features"):
            path = os.path.join(CLIP_FEATURES_DIR, npy)
            video_code = os.path.splitext(npy)[0]
            # ===== FIX ambiguous column =====
            cur.execute("""
                SELECT k.id
                FROM keyframes k
                JOIN videos v ON k.video_id=v.id
                WHERE v.video_code=%s
                ORDER BY k.keyframe_index ASC
            """, (video_code,))
            kf_rows = cur.fetchall()
            if not kf_rows:
                continue
            pairs = []
            for i, (kf_id,) in enumerate(kf_rows):
                vector_index = i + 1
                pairs.append((kf_id, vector_index))
                if len(pairs) >= 500:
                    execute_values(cur,
                                   "INSERT INTO clip_features (keyframe_id, vector_index) VALUES %s",
                                   pairs, page_size=200)
                    conn.commit()
                    pairs = []
            if pairs:
                execute_values(cur,
                               "INSERT INTO clip_features (keyframe_id, vector_index) VALUES %s",
                               pairs, page_size=200)
                conn.commit()
    print("✔ Imported clip_features (vector_index only)")

def main():
    print("Starting import pipeline...")
    conn = get_conn()
    try:
        truncate_tables(conn)
        import_videos(conn)
        import_keyframes(conn)
        import_objects(conn)
        import_clip_features(conn)
    finally:
        conn.close()
    print("ALL DONE ✅")

if __name__ == "__main__":
    main()
