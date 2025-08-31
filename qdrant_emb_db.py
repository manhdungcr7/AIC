import os
import json
import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams

# ==== Config ====
base_data = r"D:\data"
clip_features_folder = os.path.join(base_data, "clip-features-32-aic25-b1", "clip-features-32")
map_csv_folder = os.path.join(base_data, "map-keyframes-aic25-b1", "map-keyframes")
objects_root = os.path.join(base_data, "objects-aic25-b1", "objects")

collection_name_new = "keyframe_clip32_enhanced"
embedding_dim = 512

# ==== Qdrant Client ====
client = QdrantClient(url="http://localhost:6333")

# Xóa collection cũ nếu có
if client.collection_exists(collection_name_new):
    client.delete_collection(collection_name_new)
    print(f"🗑️ Đã xóa collection cũ {collection_name_new}")

# Tạo collection mới
client.create_collection(
    collection_name=collection_name_new,
    vectors_config=VectorParams(size=embedding_dim, distance="Cosine")
)
print(f"✅ Đã tạo collection {collection_name_new}")

# ==== Main loop ====
npy_files = sorted([f for f in os.listdir(clip_features_folder) if f.endswith(".npy")])
point_id = 0  # global id counter

for npy_file in npy_files:
    video_id = os.path.splitext(npy_file)[0]  # e.g. L21_V001
    npy_path = os.path.join(clip_features_folder, npy_file)

    # Load embeddings
    embeddings = np.load(npy_path)

    # Load mapping CSV
    csv_path = os.path.join(map_csv_folder, f"{video_id}.csv")
    if not os.path.exists(csv_path):
        print(f"[WARN] Không tìm thấy mapping CSV cho {video_id}, bỏ qua video này.")
        continue
    df_map = pd.read_csv(csv_path)

    # Load object JSONs
    obj_folder = os.path.join(objects_root, video_id)
    obj_files = {}
    if os.path.isdir(obj_folder):
        for f in os.listdir(obj_folder):
            if f.endswith(".json"):
                idx = int(os.path.splitext(f)[0].lstrip("0") or "0")
                obj_files[idx] = os.path.join(obj_folder, f)

    points = []
    for i, emb in enumerate(embeddings):
        if i >= len(df_map):
            print(f"[WARN] {video_id}: Số keyframe trong .npy ({len(embeddings)}) > CSV ({len(df_map)})")
            break

        frame_info = df_map.iloc[i].to_dict()
        csv_keyframe_number = int(frame_info.get("n", i + 1))  # CSV keyframe number
        keyframe_file_number = i + 1  # Số thứ tự file
        pts_time = float(frame_info.get("pts_time", 0.0))
        
        # Use sequential file number for actual keyframe path
        frame_path = os.path.join(base_data, f"Keyframes_{video_id.split('_')[0]}", "keyframes", video_id, f"{keyframe_file_number:03d}.jpg")

        # Load objects nếu có (use sequential file number)
        objects = []
        scores = []
        obj_json_path = obj_files.get(keyframe_file_number)
        if obj_json_path and os.path.exists(obj_json_path):
            try:
                with open(obj_json_path, "r", encoding="utf-8") as f:
                    obj_data = json.load(f)
                    objects = obj_data.get("detection_class_entities", [])
                    scores = [float(s) for s in obj_data.get("detection_scores", [])]
            except Exception as e:
                print(f"[WARN] {obj_json_path} read error: {e}")

        payload = {
            "video_id": video_id,
            "kf_index": keyframe_file_number,  # Use sequential file number for consistency
            "csv_keyframe_number": csv_keyframe_number,  # Keep CSV number for reference
            "frame_uid": f"{video_id}_{keyframe_file_number}",
            "pts_time": pts_time,
            "objects": objects,
            "scores": scores,
            "frame_path": frame_path
        }

        points.append({
            "id": point_id,
            "vector": emb.tolist(),
            "payload": payload
        })
        point_id += 1

    if points:
        client.upsert(collection_name=collection_name_new, points=points)
        print(f"✅ Upsert xong video {video_id}, {len(points)} keyframes")

print("🎉 Hoàn tất import collection nâng cấp với object và pts_time!")
