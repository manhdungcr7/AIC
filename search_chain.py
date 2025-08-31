import os
import sys
import traceback
from typing import List, Dict, Any, Optional, Tuple
from embedder import embed_text, embed_texts
from qdrant_utils import get_qdrant_utils
from postgres_utils import get_postgres_utils
from object_reranking import ObjectReranker
from config import DEFAULT_TOP_K, DEFAULT_BEAM_WIDTH, MAX_SEQUENCE_LENGTH

class SequenceMomentSearch:
    """Xử lý truy vấn tìm kiếm chuỗi nhiều khoảnh khắc tuần tự"""
    
    def __init__(self):
        self.qdrant = get_qdrant_utils()
        self.postgres = get_postgres_utils()
        self.reranker = ObjectReranker()
        
    def search_sequence_moments(self, 
                               query_texts: List[str],
                               top_k_chains: int = DEFAULT_TOP_K,
                               beam_width: int = DEFAULT_BEAM_WIDTH,
                               use_reranking: bool = True,
                               score_threshold: float = 0.0) -> List[List[Dict[str, Any]]]:
        """
        Tìm kiếm chuỗi khoảnh khắc tuần tự
        
        Args:
            query_texts: List các câu mô tả theo thứ tự thời gian
            top_k_chains: Số chuỗi kết quả trả về
            beam_width: Số chuỗi giữ lại trong beam search
            use_reranking: Có sử dụng object re-ranking không
            score_threshold: Ngưỡng điểm tối thiểu
            
        Returns:
            List of sequences, mỗi sequence là list các frames
        """
        
        if not query_texts:
            print("❌ Không có câu truy vấn nào")
            return []
            
        if len(query_texts) > MAX_SEQUENCE_LENGTH:
            print(f"❌ Quá nhiều câu truy vấn (tối đa {MAX_SEQUENCE_LENGTH})")
            return []
        
        print(f"🔍 Tìm kiếm chuỗi {len(query_texts)} khoảnh khắc:")
        for i, text in enumerate(query_texts, 1):
            print(f"  {i}. '{text}'")
        print(f"📊 Tham số: top_k={top_k_chains}, beam_width={beam_width}")
        
        # Step 1: Embed tất cả câu truy vấn
        try:
            query_vectors = embed_texts(query_texts)
            print(f"✅ Đã tạo {len(query_vectors)} embedding vectors")
        except Exception as e:
            print(f"❌ Lỗi tạo embedding: {e}")
            return []
        
        # Step 2: Tìm khung đầu tiên
        try:
            first_results = self.qdrant.search_frames(
                vector=query_vectors[0],
                top_k=beam_width * 2,  # Lấy nhiều hơn để có đủ sau re-ranking
                score_threshold=score_threshold
            )
            print(f"✅ Tìm được {len(first_results)} khung đầu tiên")
        except Exception as e:
            print(f"❌ Lỗi tìm khung đầu tiên: {e}")
            return []
        
        if not first_results:
            print("❌ Không tìm thấy khung đầu tiên phù hợp")
            return []
        
        # Object re-ranking cho khung đầu tiên
        if use_reranking:
            try:
                first_results = self.reranker.rerank_with_objects(
                    query_texts[0], first_results, beam_width
                )
                print(f"✅ Re-ranking khung đầu tiên, giữ lại {len(first_results)}")
            except Exception as e:
                print(f"⚠️ Lỗi object re-ranking khung đầu tiên: {e}")
                first_results = first_results[:beam_width]
        else:
            first_results = first_results[:beam_width]
        
        # Initialize candidate chains với khung đầu tiên
        candidate_chains = []
        for result in first_results:
            # Lấy điểm từ combined_score nếu có object re-ranking, nếu không dùng score gốc
            frame_score = result.get("combined_score", result.get("score", 0.0))
            candidate_chains.append({
                "frames": [result],
                "total_score": frame_score,
                "last_time": result.get("pts_time", 0.0),
                "video_id": result.get("video_id", "")
            })
        
        print(f"🔄 Bắt đầu beam search với {len(candidate_chains)} chuỗi ban đầu")
        
        # Step 3: Beam search cho các khung tiếp theo
        for step in range(1, len(query_texts)):
            print(f"🔍 Tìm khung {step + 1}: '{query_texts[step]}'")
            
            new_chains = []
            
            for chain in candidate_chains:
                # Constraint: cùng video và thời gian sau
                video_filter = chain["video_id"]
                time_min = chain["last_time"]
                
                try:
                    # Tìm khung tiếp theo
                    next_results = self.qdrant.search_frames(
                        vector=query_vectors[step],
                        top_k=beam_width,
                        video_filter=video_filter,
                        score_threshold=score_threshold
                    )
                    
                    # Lọc theo thời gian
                    next_results = [r for r in next_results if r.get("pts_time", 0.0) > time_min]
                    
                    if use_reranking and next_results:
                        next_results = self.reranker.rerank_with_objects(
                            query_texts[step], next_results, beam_width
                        )
                    
                    # Tạo chuỗi mới cho mỗi khung tiếp theo
                    for next_frame in next_results:
                        new_frames = chain["frames"] + [next_frame]
                        
                        # Tính score cho chuỗi mới
                        new_score = self._calculate_chain_score(
                            new_frames, 
                            chain["last_time"], 
                            next_frame.get("pts_time", 0.0)
                        )
                        
                        new_chains.append({
                            "frames": new_frames,
                            "total_score": new_score,
                            "last_time": next_frame.get("pts_time", 0.0),
                            "video_id": next_frame.get("video_id", "")
                        })
                        
                except Exception as e:
                    print(f"⚠️ Lỗi tìm khung {step + 1} cho chuỗi: {e}")
                    continue
            
            if not new_chains:
                print(f"❌ Không tìm thấy khung {step + 1} cho bất kỳ chuỗi nào")
                break
            
            # Giữ lại top beam_width chuỗi tốt nhất
            new_chains.sort(key=lambda x: x["total_score"], reverse=True)
            candidate_chains = new_chains[:beam_width]
            
            print(f"✅ Tìm được {len(candidate_chains)} chuỗi cho bước {step + 1}")
        
        # Step 4: Chọn top_k_chains chuỗi tốt nhất
        if not candidate_chains:
            print("❌ Không tìm thấy chuỗi hoàn chỉnh nào")
            return []
        
        # Sort theo score và lấy top k
        candidate_chains.sort(key=lambda x: x["total_score"], reverse=True)
        top_chains = candidate_chains[:top_k_chains]
        
        # Convert sang format output
        result_sequences = []
        for chain in top_chains:
            sequence = self._enrich_sequence_info(chain, query_texts)
            result_sequences.append(sequence)
        
        print(f"🎉 Hoàn tất tìm kiếm chuỗi. Tìm thấy {len(result_sequences)} chuỗi.")
        return result_sequences
    
    def _calculate_chain_score(self, frames: List[Dict], prev_time: float, curr_time: float) -> float:
        """Tính điểm cho chuỗi frames"""
        if not frames:
            return 0.0
            
        # Tính điểm trung bình, ưu tiên combined_score nếu có
        avg_score = 0.0
        for frame in frames:
            frame_score = frame.get("combined_score", frame.get("score", 0.0))
            avg_score += frame_score
        avg_score /= len(frames)
        
        # Penalty cho khoảng cách thời gian quá xa
        time_diff = curr_time - prev_time
        time_penalty = min(0.1, time_diff / 300.0)  # Max penalty 10% cho >5 phút
        
        final_score = avg_score * (1 - time_penalty)
        return final_score
    
    def _enrich_sequence_info(self, chain: Dict, query_texts: List[str]) -> List[Dict[str, Any]]:
        """Bổ sung thông tin chi tiết cho sequence"""
        frames = chain["frames"]
        enriched_frames = []
        
        for i, frame in enumerate(frames):
            frame_copy = frame.copy()
            frame_copy["sequence_step"] = i + 1
            frame_copy["query_text"] = query_texts[i] if i < len(query_texts) else ""
            frame_copy["sequence_score"] = chain["total_score"]
            enriched_frames.append(frame_copy)
            
        return enriched_frames
    
    def format_sequences_for_display(self, sequences: List[List[Dict[str, Any]]]) -> str:
        """Format sequences để hiển thị"""
        if not sequences:
            return "Không tìm thấy chuỗi nào."
        
        output = [f"🔍 Tìm thấy {len(sequences)} chuỗi:\n"]
        
        for seq_idx, sequence in enumerate(sequences, 1):
            output.append(f"🎬 Chuỗi {seq_idx} (điểm: {sequence[0].get('sequence_score', 0):.3f}):")
            
            for step, frame in enumerate(sequence, 1):
                video_id = frame.get("video_id", "Unknown")
                frame_idx = frame.get("frame_idx", 0)
                pts_time = frame.get("pts_time", 0.0)
                query = frame.get("query_text", "")
                
                time_str = f"{int(pts_time//60)}:{int(pts_time%60):02d}"
                output.append(f"   {step}. {video_id}[{frame_idx}] tại {time_str} - '{query}'")
            
            output.append("")  # Empty line between sequences
        
        return "\n".join(output)


def search_sequence_moments(query_texts: List[str], top_k_chains: int = DEFAULT_TOP_K, **kwargs) -> List[List[Dict[str, Any]]]:
    """Convenience function cho tìm kiếm chuỗi"""
    searcher = SequenceMomentSearch()
    return searcher.search_sequence_moments(query_texts, top_k_chains, **kwargs)
