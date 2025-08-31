import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, Range, MatchValue
from typing import List, Dict, Any, Optional
from config import QDRANT_URL, QDRANT_API_KEY, QDRANT_COLLECTION_NAME

class QdrantUtils:
    """Utilities để làm việc với Qdrant vector database"""
    
    def __init__(self):
        self.client = self._connect_qdrant()
        self.collection_name = QDRANT_COLLECTION_NAME
        
    def _connect_qdrant(self) -> QdrantClient:
        """Tạo kết nối tới Qdrant"""
        try:
            if QDRANT_API_KEY:
                client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
            else:
                client = QdrantClient(url=QDRANT_URL)
            
            # Test connection
            collections = client.get_collections()
            print(f"✅ Kết nối Qdrant thành công. Tìm thấy {len(collections.collections)} collections.")
            return client
            
        except Exception as e:
            print(f"❌ Lỗi kết nối Qdrant: {e}")
            raise
    
    def search_frames(self, 
                     vector: np.ndarray,
                     top_k: int = 10,
                     video_filter: Optional[str] = None,
                     frame_idx_min: Optional[int] = None,
                     score_threshold: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Tìm kiếm khung hình tương tự nhất
        
        Args:
            vector: Embedding vector để search
            top_k: Số lượng kết quả trả về
            video_filter: Filter theo video_id cụ thể
            frame_idx_min: Filter khung hình có index >= frame_idx_min
            score_threshold: Ngưỡng điểm tối thiểu
            
        Returns:
            List of dicts chứa thông tin khung hình tìm được
        """
        
        # Xây dựng filter conditions
        filter_conditions = []
        
        if video_filter:
            filter_conditions.append(
                FieldCondition(key="video_id", match=MatchValue(value=video_filter))
            )
            
        if frame_idx_min is not None:
            filter_conditions.append(
                FieldCondition(key="kf_index", range=Range(gte=frame_idx_min))
            )
        
        # Tạo filter object
        query_filter = None
        if filter_conditions:
            query_filter = Filter(must=filter_conditions)
        
        try:
            # Chuyển đổi vector thành list
            if isinstance(vector, np.ndarray):
                vector_list = vector.tolist()
            else:
                vector_list = vector
            
            # Thực hiện search
            search_results = self.client.search(
                collection_name=self.collection_name,
                query_vector=vector_list,
                query_filter=query_filter,
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True
            )
            
            print(f"✅ Qdrant trả về {len(search_results)} kết quả")
            
            # Format results
            results = []
            for result in search_results:
                payload = result.payload if hasattr(result, 'payload') else {}
                score = result.score if hasattr(result, 'score') else 0.0
                
                results.append({
                    "video_id": payload.get("video_id"),
                    "frame_idx": payload.get("kf_index"),
                    "frame_uid": payload.get("frame_uid"),
                    "pts_time": payload.get("pts_time"),
                    "objects": payload.get("objects", []),
                    "scores": payload.get("scores", []),
                    "frame_path": payload.get("frame_path"),
                    "clip_score": score
                })
            
            return results
            
        except Exception as e:
            print(f"❌ Lỗi search Qdrant: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def get_frame_by_id(self, point_id: int) -> Optional[Dict[str, Any]]:
        """Lấy thông tin khung hình theo point_id"""
        try:
            result = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[point_id],
                with_payload=True
            )
            
            if result and len(result) > 0:
                payload = result[0].payload if hasattr(result[0], 'payload') else {}
                return {
                    "video_id": payload.get("video_id"),
                    "frame_idx": payload.get("kf_index"),
                    "frame_uid": payload.get("frame_uid"),
                    "pts_time": payload.get("pts_time"),
                    "objects": payload.get("objects", []),
                    "scores": payload.get("scores", []),
                    "frame_path": payload.get("frame_path")
                }
            return None
            
        except Exception as e:
            print(f"❌ Lỗi get frame by id: {e}")
            return None
    
    def get_collection_info(self) -> Dict[str, Any]:
        """Lấy thông tin collection"""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "name": self.collection_name,
                "points_count": info.points_count,
                "vectors_count": info.vectors_count if hasattr(info, 'vectors_count') else info.points_count,
                "status": info.status
            }
        except Exception as e:
            print(f"❌ Lỗi get collection info: {e}")
            return {}


# Global instance để tái sử dụng connection
_qdrant_utils = None

def get_qdrant_utils() -> QdrantUtils:
    """Singleton pattern để tái sử dụng connection"""
    global _qdrant_utils
    if _qdrant_utils is None:
        _qdrant_utils = QdrantUtils()
    return _qdrant_utils

def search_frames(vector: np.ndarray, top_k: int = 10, **kwargs) -> List[Dict[str, Any]]:
    """Convenience function để search frames"""
    return get_qdrant_utils().search_frames(vector, top_k, **kwargs)
