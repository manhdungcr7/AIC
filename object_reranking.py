from typing import List, Dict, Any, Optional
import json
import os
from embedder import TextPreprocessor
from config import OBJECT_SCORE_WEIGHT, CLIP_SCORE_WEIGHT

class ObjectReranker:
    """Re-ranking kết quả dựa trên object matching"""
    
    def __init__(self):
        self.text_processor = TextPreprocessor()
        
    def extract_objects_from_query(self, query_text: str) -> List[str]:
        """
        Trích xuất các object names từ câu truy vấn
        
        Args:
            query_text: Câu mô tả
            
        Returns:
            List các object names có thể có trong câu
        """
        # Normalize text
        normalized_query = self.text_processor.normalize_text(query_text)
        
        # Load object mapping để tìm objects
        object_mapping = self.text_processor.object_mapping
        if not object_mapping or not isinstance(object_mapping, dict):
            print("⚠️ Object mapping không khả dụng, sử dụng từ khóa cơ bản")
            return self._extract_basic_objects(normalized_query)
        
        found_objects = []
        
        # Tìm exact match với object names (tiếng Việt)
        for vi_name, en_name in object_mapping.items():
            if vi_name in normalized_query:
                found_objects.append(en_name)
        
        # Translate query và tìm trong tiếng Anh
        translated_query = self.text_processor.translate_objects(normalized_query)
        
        # Tìm objects trong translated query
        all_en_objects = list(object_mapping.values())
        for en_obj in all_en_objects:
            if en_obj.lower() in translated_query.lower():
                found_objects.append(en_obj)
        
        # Tìm partial matches cho một số từ khóa phổ biến
        common_objects = self._get_common_object_mappings()
        for keyword, objects in common_objects.items():
            if keyword in normalized_query:
                found_objects.extend(objects)
        
        return list(set(found_objects))  # Remove duplicates
    
    def _extract_basic_objects(self, query_text: str) -> List[str]:
        """Fallback extraction khi không có object mapping"""
        found_objects = []
        common_objects = self._get_common_object_mappings()
        
        for keyword, objects in common_objects.items():
            if keyword in query_text:
                found_objects.extend(objects)
                
        return found_objects
    
    def _get_common_object_mappings(self) -> Dict[str, List[str]]:
        """Mapping một số từ khóa phổ biến với objects"""
        return {
            "người": ["Person", "Human face", "Man"],
            "đàn ông": ["Person", "Human face", "Man"],
            "phụ nữ": ["Person", "Human face", "Woman"],
            "xe": ["Car", "Vehicle", "Truck"],
            "ô tô": ["Car", "Vehicle"],
            "xe máy": ["Motorcycle"],
            "nhà": ["Building", "House"],
            "cây": ["Tree"],
            "mèo": ["Cat"],
            "chó": ["Dog"],
            "biển": ["Sign", "Billboard"],
            "quảng cáo": ["Billboard", "Sign"],
            "lễ hội": ["Event", "Festival"],
            "phỏng vấn": ["Microphone", "Person", "Human face"],
            "microphone": ["Microphone"],
            "mic": ["Microphone"]
        }
    
    def calculate_object_score(self, query_objects: List[str], frame_objects: List[str], frame_scores: List[float]) -> float:
        """Tính điểm object matching"""
        if not query_objects or not frame_objects:
            return 0.0
        
        matched_objects = []
        total_score = 0.0
        
        for i, obj in enumerate(frame_objects):
            # Tìm match với query objects (case insensitive)
            for query_obj in query_objects:
                if query_obj.lower() in obj.lower() or obj.lower() in query_obj.lower():
                    matched_objects.append(obj)
                    # Sử dụng score tương ứng nếu có
                    if i < len(frame_scores):
                        total_score += frame_scores[i]
                    else:
                        total_score += 0.5  # Default score
                    break
        
        # Normalize score by number of matched objects
        if matched_objects:
            return total_score / len(matched_objects)
        
        return 0.0
    
    def rerank_with_objects(self, 
                           query_text: str, 
                           qdrant_results: List[Dict[str, Any]], 
                           top_k: int) -> List[Dict[str, Any]]:
        """
        Re-rank kết quả Qdrant dựa trên object matching
        
        Args:
            query_text: Câu truy vấn gốc
            qdrant_results: Kết quả từ Qdrant search
            top_k: Số lượng kết quả cuối cần trả về
            
        Returns:
            List kết quả đã được re-rank
        """
        
        if not qdrant_results:
            return []
        
        print(f"🔄 Object re-ranking cho {len(qdrant_results)} kết quả...")
        
        # Extract objects từ query
        query_objects = self.extract_objects_from_query(query_text)
        print(f"📝 Tìm thấy objects trong query: {query_objects}")
        
        # Tính điểm cho từng kết quả
        scored_results = []
        
        for result in qdrant_results:
            # Lấy thông tin objects từ payload
            frame_objects = result.get("objects", [])
            frame_scores = result.get("scores", [])
            
            # Tính object matching score
            object_score = self.calculate_object_score(query_objects, frame_objects, frame_scores)
            
            # Kết hợp CLIP score và object score
            clip_score = result.get("score", 0.0)
            combined_score = (CLIP_SCORE_WEIGHT * clip_score + 
                            OBJECT_SCORE_WEIGHT * object_score)
            
            result_copy = result.copy()
            result_copy["object_score"] = object_score
            result_copy["combined_score"] = combined_score
            result_copy["query_objects"] = query_objects
            
            scored_results.append(result_copy)
        
        # Sort theo combined score
        scored_results.sort(key=lambda x: x["combined_score"], reverse=True)
        
        print(f"✅ Object re-ranking hoàn tất")
        return scored_results[:top_k]
    
    def analyze_object_coverage(self, query_text: str, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Phân tích độ phủ object trong kết quả"""
        query_objects = self.extract_objects_from_query(query_text)
        
        if not query_objects:
            return {"query_objects": [], "coverage": 0.0, "matched_frames": 0}
        
        matched_frames = 0
        total_matches = 0
        
        for result in results:
            frame_objects = result.get("objects", [])
            
            frame_matches = 0
            for query_obj in query_objects:
                for frame_obj in frame_objects:
                    if query_obj.lower() in frame_obj.lower():
                        frame_matches += 1
                        break
            
            if frame_matches > 0:
                matched_frames += 1
                total_matches += frame_matches
        
        coverage = matched_frames / len(results) if results else 0.0
        
        return {
            "query_objects": query_objects,
            "coverage": coverage,
            "matched_frames": matched_frames,
            "total_frames": len(results),
            "avg_matches_per_frame": total_matches / len(results) if results else 0.0
        }
