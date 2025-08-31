import os
import json
import re
import numpy as np
import torch
import clip
from typing import List, Dict, Optional
from config import EMBEDDING_MODEL

class TextPreprocessor:
    """Xử lý tiền xử lý văn bản cho embedding"""
    
    def __init__(self):
        # Load từ điển object mapping
        self.object_mapping = self._load_object_mapping()
        
    def _load_object_mapping(self) -> Dict[str, str]:
        """Load từ điển dịch object từ tiếng Việt sang tiếng Anh"""
        try:
            with open("objects_vi.json", "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # Chuyển từ format [{"vi": "name"}] sang {"vi_name": "en_name"}
            if isinstance(data, list):
                mapping = {}
                for item in data:
                    if isinstance(item, dict) and "vi" in item:
                        vi_name = item["vi"]
                        # Tạm thời map vi -> vi (có thể cải thiện sau với dict tiếng Anh)
                        mapping[vi_name.lower()] = vi_name
                print(f"✅ Loaded {len(mapping)} object mappings")
                return mapping
            else:
                print("⚠️ objects_vi.json không đúng format, trả về dict rỗng")
                return {}
                
        except FileNotFoundError:
            print("⚠️ Không tìm thấy objects_vi.json")
            return {}
        except Exception as e:
            print(f"⚠️ Lỗi load object mapping: {e}")
            return {}
    
    def normalize_text(self, text: str) -> str:
        """Chuẩn hóa văn bản cơ bản"""
        if not text:
            return ""
            
        # Lowercase
        text = text.lower().strip()
        
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters nhưng giữ lại dấu câu cơ bản
        text = re.sub(r'[^\w\s\.,!?-]', ' ', text)
        
        return text.strip()
    
    def translate_objects(self, text: str) -> str:
        """Dịch tên object từ tiếng Việt sang tiếng Anh"""
        if not self.object_mapping or not isinstance(self.object_mapping, dict):
            return text
            
        words = text.split()
        translated_words = []
        
        for word in words:
            # Tìm trong mapping (case insensitive)
            translated = self.object_mapping.get(word.lower(), word)
            translated_words.append(translated)
        
        return " ".join(translated_words)
    
    def preprocess(self, text: str) -> str:
        """Pipeline xử lý văn bản hoàn chỉnh"""
        # Normalize
        text = self.normalize_text(text)
        
        # Translate objects if Vietnamese
        text = self.translate_objects(text)
        
        return text


class CLIPEmbedder:
    """Tạo embedding từ văn bản sử dụng CLIP model"""
    
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🔧 Loading CLIP model {model_name} on {self.device}")
        
        try:
            self.model, self.preprocess_img = clip.load(model_name, device=self.device)
            self.preprocessor = TextPreprocessor()
            print(f"✅ CLIP model {model_name} loaded successfully")
        except Exception as e:
            print(f"❌ Lỗi load CLIP model: {e}")
            raise
        
    def get_text_embedding(self, text: str) -> np.ndarray:
        """Tạo embedding vector từ văn bản"""
        # Preprocess text
        processed_text = self.preprocessor.preprocess(text)
        
        # Tokenize
        text_tokens = clip.tokenize([processed_text]).to(self.device)
        
        # Generate embedding
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
        return text_features.cpu().numpy()[0]
    
    def get_batch_embeddings(self, texts: List[str]) -> np.ndarray:
        """Tạo embedding cho nhiều văn bản cùng lúc"""
        processed_texts = [self.preprocessor.preprocess(text) for text in texts]
        
        # Tokenize batch
        text_tokens = clip.tokenize(processed_texts).to(self.device)
        
        # Generate embeddings
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
        return text_features.cpu().numpy()


# Global embedder instance
_embedder = None

def get_embedder() -> CLIPEmbedder:
    """Singleton pattern để tái sử dụng model"""
    global _embedder
    if _embedder is None:
        _embedder = CLIPEmbedder()
    return _embedder

def embed_text(text: str) -> np.ndarray:
    """Convenience function để embed 1 văn bản"""
    return get_embedder().get_text_embedding(text)

def embed_texts(texts: List[str]) -> np.ndarray:
    """Convenience function để embed nhiều văn bản"""
    return get_embedder().get_batch_embeddings(texts)
