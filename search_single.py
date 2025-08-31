import sys
from typing import List, Dict, Any, Optional
from embedder import embed_text
from qdrant_utils import get_qdrant_utils
from postgres_utils import get_postgres_utils
from object_reranking import ObjectReranker
from config import DEFAULT_TOP_K, CLIP_SCORE_WEIGHT, OBJECT_SCORE_WEIGHT

class SingleMomentSearch:
    """Xử lý truy vấn tìm kiếm một khoảnh khắc đơn"""
    
    def __init__(self):
        self.qdrant = get_qdrant_utils()
        self.postgres = get_postgres_utils()
        self.reranker = ObjectReranker()
        
    def search_single_moment(self, 
                           query_text: str, 
                           top_k: int = DEFAULT_TOP_K,
                           use_reranking: bool = True,
                           score_threshold: float = 0.5) -> List[Dict[str, Any]]:
        """
        Tìm kiếm một khoảnh khắc dựa trên mô tả văn bản
        
        Args:
            query_text: Câu mô tả khoảnh khắc cần tìm
            top_k: Số lượng kết quả trả về
            use_reranking: Có sử dụng object re-ranking không
            score_threshold: Ngưỡng điểm tối thiểu
            
        Returns:
            List of frames với thông tin chi tiết
        """
        
        print(f"🔍 Tìm kiếm: '{query_text}'")
        print(f"📊 Tham số: top_k={top_k}, reranking={use_reranking}, threshold={score_threshold}")
        
        # Step 1: Embed câu truy vấn
        try:
            query_vector = embed_text(query_text)
            print(f"✅ Đã tạo embedding vector, shape: {query_vector.shape}")
        except Exception as e:
            print(f"❌ Lỗi tạo embedding: {e}")
            return []
        
        # Step 2: Tìm kiếm Qdrant với số lượng cao hơn để có đủ cho re-ranking
        search_k = top_k * 3 if use_reranking else top_k
        
        try:
            qdrant_results = self.qdrant.search_frames(
                vector=query_vector,
                top_k=search_k,
                score_threshold=score_threshold
            )
            print(f"✅ Qdrant trả về {len(qdrant_results)} kết quả")
        except Exception as e:
            print(f"❌ Lỗi search Qdrant: {e}")
            return []
        
        if not qdrant_results:
            print("ℹ️ Không tìm thấy kết quả nào")
            return []
        
        # Step 3: Object re-ranking (nếu enabled)
        if use_reranking:
            try:
                final_results = self.reranker.rerank_with_objects(query_text, qdrant_results, top_k)
                print(f"🔄 Object re-ranking hoàn tất. Kết quả cuối: {len(final_results)}")
            except Exception as e:
                print(f"⚠️ Lỗi object re-ranking, sử dụng kết quả Qdrant: {e}")
                final_results = qdrant_results[:top_k]
        else:
            final_results = qdrant_results[:top_k]
        
        # Step 4: Bổ sung thông tin từ PostgreSQL
        enriched_results = []
        frame_pairs = [(r["video_id"], r["frame_idx"]) for r in final_results]
        
        try:
            postgres_info = self.postgres.get_frames_info_batch(frame_pairs)
            postgres_map = {(info["video_code"], info["keyframe_index"]): info for info in postgres_info}
            
            for result in final_results:
                video_id = result["video_id"]
                frame_idx = result["frame_idx"]
                
                # Merge với thông tin từ PostgreSQL
                pg_info = postgres_map.get((video_id, frame_idx), {})
                
                enriched_result = {
                    **result,
                    **pg_info,
                    "query_text": query_text,
                    "search_method": "single_moment"
                }
                
                enriched_results.append(enriched_result)
                
        except Exception as e:
            print(f"⚠️ Lỗi enrich từ PostgreSQL: {e}")
            # Fallback to original results
            for result in final_results:
                result["query_text"] = query_text
                result["search_method"] = "single_moment"
                enriched_results.append(result)
        
        print(f"🎉 Hoàn tất tìm kiếm. Trả về {len(enriched_results)} kết quả.")
        return enriched_results
    
    def format_results_for_display(self, results: List[Dict[str, Any]]) -> str:
        """Format kết quả để hiển thị"""
        if not results:
            return "Không tìm thấy kết quả nào."
        
        output = [f"🔍 Kết quả tìm kiếm '{results[0]['query_text']}' (top {len(results)}):\n"]
        
        for i, result in enumerate(results, 1):
            video_id = result.get("video_id", "N/A")
            frame_idx = result.get("frame_idx", "N/A")
            pts_time = result.get("pts_time", 0.0)
            clip_score = result.get("clip_score", 0.0)
            combined_score = result.get("combined_score", clip_score)
            
            time_str = f"{pts_time:.1f}s" if pts_time else "N/A"
            
            output.append(f"{i}. {video_id} - Frame {frame_idx} ({time_str})")
            output.append(f"   Score: {combined_score:.3f} (CLIP: {clip_score:.3f})")
            
            if result.get("objects"):
                objects_str = ", ".join(result["objects"][:3])
                if len(result["objects"]) > 3:
                    objects_str += f" (+{len(result['objects'])-3} more)"
                output.append(f"   Objects: {objects_str}")
            
            output.append("")
        
        return "\n".join(output)


def search_single_moment(query_text: str, top_k: int = DEFAULT_TOP_K, **kwargs) -> List[Dict[str, Any]]:
    """Convenience function cho việc tìm kiếm đơn"""
    searcher = SingleMomentSearch()
    return searcher.search_single_moment(query_text, top_k, **kwargs)
