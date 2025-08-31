import psycopg2
from psycopg2.extras import RealDictCursor
from typing import List, Dict, Any, Optional, Tuple
from config import POSTGRES_CONFIG

class PostgresUtils:
    """Utilities để làm việc với PostgreSQL database"""
    
    def __init__(self):
        self.config = POSTGRES_CONFIG
        
    def get_connection(self):
        """Tạo connection tới PostgreSQL"""
        try:
            conn = psycopg2.connect(**self.config)
            return conn
        except Exception as e:
            print(f"❌ Lỗi kết nối PostgreSQL: {e}")
            raise
    
    def get_frame_info(self, video_id: str, frame_idx: int) -> Optional[Dict[str, Any]]:
        """
        Lấy thông tin chi tiết của một keyframe từ PostgreSQL
        
        Args:
            video_id: ID của video (ví dụ: L21_V001)
            frame_idx: Index của keyframe
            
        Returns:
            Dict chứa thông tin frame hoặc None nếu không tìm thấy
        """
        query = """
            SELECT 
                k.id as keyframe_id,
                k.keyframe_index,
                k.pts_time,
                k.fps,
                k.frame_idx,
                k.file_path as frame_path,
                v.id as video_db_id,
                v.video_code,
                v.video_set,
                v.file_path as video_path,
                v.title,
                v.author,
                v.length
            FROM keyframes k
            JOIN videos v ON k.video_id = v.id
            WHERE v.video_code = %s AND k.keyframe_index = %s
        """
        
        try:
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(query, (video_id, frame_idx))
                    result = cur.fetchone()
                    return dict(result) if result else None
                    
        except Exception as e:
            print(f"❌ Lỗi get frame info: {e}")
            return None
    
    def get_frames_info_batch(self, frame_pairs: List[Tuple[str, int]]) -> List[Dict[str, Any]]:
        """
        Lấy thông tin nhiều frames cùng lúc
        
        Args:
            frame_pairs: List of (video_id, frame_idx) tuples
            
        Returns:
            List of frame info dicts
        """
        if not frame_pairs:
            return []
            
        # Tạo placeholders cho IN clause
        placeholders = ','.join(['(%s,%s)'] * len(frame_pairs))
        
        query = f"""
            SELECT 
                k.id as keyframe_id,
                k.keyframe_index,
                k.pts_time,
                k.fps,
                k.frame_idx,
                k.file_path as frame_path,
                v.id as video_db_id,
                v.video_code,
                v.video_set,
                v.file_path as video_path,
                v.title,
                v.author,
                v.length
            FROM keyframes k
            JOIN videos v ON k.video_id = v.id
            WHERE (v.video_code, k.keyframe_index) IN ({placeholders})
        """
        
        # Flatten frame_pairs for query
        query_params = [item for pair in frame_pairs for item in pair]
        
        try:
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(query, query_params)
                    results = cur.fetchall()
                    return [dict(row) for row in results]
                    
        except Exception as e:
            print(f"❌ Lỗi get frames info batch: {e}")
            return []
    
    def get_objects_for_frame(self, video_id: str, frame_idx: int) -> List[Dict[str, Any]]:
        """Lấy thông tin objects cho một frame"""
        query = """
            SELECT 
                o.detection_scores,
                o.detection_class_names,
                o.detection_class_entities,
                o.detection_boxes,
                o.detection_class_labels
            FROM objects o
            JOIN keyframes k ON o.keyframe_id = k.id
            JOIN videos v ON k.video_id = v.id
            WHERE v.video_code = %s AND k.keyframe_index = %s
        """
        
        try:
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(query, (video_id, frame_idx))
                    results = cur.fetchall()
                    return [dict(row) for row in results]
                    
        except Exception as e:
            print(f"❌ Lỗi get objects for frame: {e}")
            return []
    
    def search_frames_by_objects(self, object_names: List[str], top_k: int = 50) -> List[Dict[str, Any]]:
        """Tìm frames có chứa objects cụ thể"""
        if not object_names:
            return []
            
        # Tạo query với ANY để tìm frames có chứa bất kỳ object nào
        query = """
            SELECT DISTINCT
                v.video_code,
                k.keyframe_index,
                k.pts_time,
                k.file_path as frame_path
            FROM objects o
            JOIN keyframes k ON o.keyframe_id = k.id
            JOIN videos v ON k.video_id = v.id
            WHERE o.detection_class_entities && %s
            ORDER BY k.pts_time
            LIMIT %s
        """
        
        try:
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(query, (object_names, top_k))
                    results = cur.fetchall()
                    return [dict(row) for row in results]
                    
        except Exception as e:
            print(f"❌ Lỗi search frames by objects: {e}")
            return []
    
    def get_video_info(self, video_id: str) -> Optional[Dict[str, Any]]:
        """Lấy thông tin video"""
        query = """
            SELECT 
                id, video_code, video_set, file_path,
                title, description, author, channel_id,
                channel_url, publish_date, keywords,
                length, thumbnail_url, watch_url
            FROM videos
            WHERE video_code = %s
        """
        
        try:
            with self.get_connection() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(query, (video_id,))
                    result = cur.fetchone()
                    return dict(result) if result else None
                    
        except Exception as e:
            print(f"❌ Lỗi get video info: {e}")
            return None


# Global instance
_postgres_utils = None

def get_postgres_utils() -> PostgresUtils:
    """Singleton pattern"""
    global _postgres_utils
    if _postgres_utils is None:
        _postgres_utils = PostgresUtils()
    return _postgres_utils

def get_frame_info(video_id: str, frame_idx: int) -> Optional[Dict[str, Any]]:
    """Convenience function"""
    return get_postgres_utils().get_frame_info(video_id, frame_idx)
