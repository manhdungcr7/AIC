# Test script
from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")
info = client.get_collection("keyframe_clip32_enhanced")
print(f"Total points: {info.points_count}")

# Sample một số points để xem video_id
sample = client.scroll("keyframe_clip32_enhanced", limit=20)
video_ids = set()
for point in sample[0]:
    video_id = point.payload.get('video_id', 'Unknown')
    video_ids.add(video_id.split('_')[0])

print(f"Video sets found: {sorted(video_ids)}")