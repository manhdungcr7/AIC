#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script test để debug search pipeline
"""

import sys
import os

def test_qdrant_connection():
    """Test kết nối và collection info"""
    print("🧪 Testing Qdrant connection...")
    
    try:
        from qdrant_utils import get_qdrant_utils
        qdrant = get_qdrant_utils()
        
        # Lấy collection info
        info = qdrant.get_collection_info()
        print(f"   Collection: {info.get('name')}")
        print(f"   Points: {info.get('points_count')}")
        print(f"   Status: {info.get('status')}")
        
        if info.get('points_count', 0) == 0:
            print("   ⚠️ Collection trống! Cần import dữ liệu.")
            return False
        
        print("   ✅ Qdrant OK")
        return True
        
    except Exception as e:
        print(f"   ❌ Qdrant lỗi: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_embedding():
    """Test embedding"""
    print("\n🧪 Testing embedding...")
    
    try:
        from embedder import embed_text
        
        test_text = "một người đàn ông"
        vector = embed_text(test_text)
        
        print(f"   Text: '{test_text}'")
        print(f"   Vector shape: {vector.shape}")
        print(f"   Vector range: [{vector.min():.3f}, {vector.max():.3f}]")
        print("   ✅ Embedding OK")
        return True
        
    except Exception as e:
        print(f"   ❌ Embedding lỗi: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_simple_search():
    """Test search với threshold thấp"""
    print("\n🧪 Testing simple search...")
    
    try:
        from qdrant_utils import get_qdrant_utils
        from embedder import embed_text
        
        # Test với threshold rất thấp
        test_text = "person"
        vector = embed_text(test_text)
        
        qdrant = get_qdrant_utils()
        results = qdrant.search_frames(
            vector=vector,
            top_k=5,
            score_threshold=0.0  # Threshold = 0 để lấy tất cả
        )
        
        print(f"   Query: '{test_text}'")
        print(f"   Results: {len(results)}")
        
        if results:
            for i, result in enumerate(results[:3]):
                video_id = result.get('video_id', 'N/A')
                frame_idx = result.get('frame_idx', 'N/A')
                score = result.get('clip_score', 0.0)
                print(f"   {i+1}. {video_id} - Frame {frame_idx} - Score: {score:.3f}")
            print("   ✅ Search OK")
            return True
        else:
            print("   ⚠️ Vẫn không có kết quả")
            return False
            
    except Exception as e:
        print(f"   ❌ Search lỗi: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_collection_sample():
    """Test lấy sample từ collection"""
    print("\n🧪 Testing collection sample...")
    
    try:
        from qdrant_utils import get_qdrant_utils
        
        qdrant = get_qdrant_utils()
        
        # Thử scroll để lấy một vài points
        client = qdrant.client
        result = client.scroll(
            collection_name=qdrant.collection_name,
            limit=3,
            with_payload=True
        )
        
        points = result[0]  # points list
        
        print(f"   Sample points: {len(points)}")
        
        if points:
            for i, point in enumerate(points):
                payload = point.payload if hasattr(point, 'payload') else {}
                video_id = payload.get('video_id', 'N/A')
                frame_idx = payload.get('kf_index', 'N/A')
                objects_count = len(payload.get('objects', []))
                
                print(f"   {i+1}. ID: {point.id}")
                print(f"       Video: {video_id}")
                print(f"       Frame: {frame_idx}")
                print(f"       Objects: {objects_count}")
            print("   ✅ Collection có dữ liệu")
            return True
        else:
            print("   ❌ Collection trống")
            return False
            
    except Exception as e:
        print(f"   ❌ Collection sample lỗi: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all debug tests"""
    print("🐛 Debug Search Pipeline")
    print("=" * 40)
    
    tests = [
        test_qdrant_connection,
        test_collection_sample,
        test_embedding,
        test_simple_search
    ]
    
    passed = 0
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"   💥 Test crashed: {e}")
    
    print(f"\n📊 Results: {passed}/{len(tests)} tests passed")
    
    if passed < len(tests):
        print("\n🔧 Suggestions:")
        print("1. Kiểm tra Qdrant service đang chạy")
        print("2. Kiểm tra collection 'keyframe_clip32_enhanced' có dữ liệu")
        print("3. Thử giảm score_threshold xuống 0.0")
        print("4. Kiểm tra import dữ liệu từ qdrant_emb_db.py")

if __name__ == "__main__":
    main()