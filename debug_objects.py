#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script debug để kiểm tra cấu trúc object data trong Qdrant
"""

import sys
import json
import traceback

def debug_qdrant_objects():
    """Debug cấu trúc object data trong Qdrant"""
    print("🐛 Debug Object Data Structure in Qdrant")
    print("=" * 50)
    
    try:
        from qdrant_utils import get_qdrant_utils
        
        qdrant = get_qdrant_utils()
        client = qdrant.client
        
        # Lấy sample points
        result = client.scroll(
            collection_name=qdrant.collection_name,
            limit=5,
            with_payload=True
        )
        
        points = result[0]
        
        print(f"📊 Lấy được {len(points)} sample points")
        
        for i, point in enumerate(points):
            print(f"\n--- Point {i+1} ---")
            print(f"ID: {point.id}")
            
            payload = point.payload
            print(f"Payload keys: {list(payload.keys())}")
            
            # Check objects structure
            if 'objects' in payload:
                objects = payload['objects']
                print(f"Objects type: {type(objects)}")
                print(f"Objects content: {objects}")
                
                if isinstance(objects, list):
                    print(f"Objects list length: {len(objects)}")
                    if objects:
                        print(f"First object type: {type(objects[0])}")
                        print(f"First object: {objects[0]}")
                elif isinstance(objects, dict):
                    print(f"Objects dict keys: {list(objects.keys())}")
                else:
                    print(f"Objects unexpected type: {type(objects)}")
            
            # Check scores structure  
            if 'scores' in payload:
                scores = payload['scores']
                print(f"Scores type: {type(scores)}")
                print(f"Scores content: {scores}")
            
            # Chỉ hiển thị chi tiết 2 points đầu
            if i >= 1:
                break
                
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        traceback.print_exc()

def debug_object_reranking():
    """Debug object re-ranking logic"""
    print("\n🐛 Debug Object Re-ranking Logic")
    print("=" * 50)
    
    try:
        from object_reranking import ObjectReranker
        
        reranker = ObjectReranker()
        
        # Test extract objects từ query
        test_query = "Một người đàn ông đang trả lời phỏng vấn trong một lễ hội"
        objects = reranker.extract_objects_from_query(test_query)
        
        print(f"Query: '{test_query}'")
        print(f"Extracted objects: {objects}")
        
        # Test với mock Qdrant results
        mock_results = [
            {
                "video_id": "L25_V045",
                "frame_idx": 27751,
                "score": 0.345,
                "objects": ["Person", "Man", "Microphone"],  # List format
                "scores": [0.9, 0.8, 0.7]
            },
            {
                "video_id": "L25_V045", 
                "frame_idx": 28351,
                "score": 0.344,
                "objects": {"detection_class_entities": ["Person", "Man"]},  # Dict format
                "scores": {"detection_scores": [0.9, 0.8]}
            }
        ]
        
        print(f"\n📊 Testing với mock data:")
        for i, result in enumerate(mock_results):
            print(f"\nResult {i+1}:")
            print(f"  Objects type: {type(result['objects'])}")
            print(f"  Objects: {result['objects']}")
            
            try:
                # Test object score calculation
                obj_score = reranker.calculate_object_score(
                    query_objects=objects,
                    frame_objects=result['objects'] if isinstance(result['objects'], list) else result['objects'].get('detection_class_entities', []),
                    frame_scores=result['scores'] if isinstance(result['scores'], list) else result['scores'].get('detection_scores', [])
                )
                print(f"  Object score: {obj_score}")
            except Exception as e:
                print(f"  ❌ Object score error: {e}")
                
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        traceback.print_exc()

def main():
    debug_qdrant_objects()
    debug_object_reranking()

if __name__ == "__main__":
    main()