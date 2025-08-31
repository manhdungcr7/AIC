#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script test để kiểm tra pipeline tìm kiếm
"""

import sys
import os

def test_imports():
    """Test import các modules"""
    print("🧪 Testing imports...")
    
    try:
        import config
        print("✅ config.py - OK")
    except Exception as e:
        print(f"❌ config.py - {e}")
        return False
    
    try:
        from embedder import TextPreprocessor, embed_text
        print("✅ embedder.py - OK")
    except Exception as e:
        print(f"❌ embedder.py - {e}")
        return False
    
    try:
        from qdrant_utils import get_qdrant_utils
        print("✅ qdrant_utils.py - OK")
    except Exception as e:
        print(f"❌ qdrant_utils.py - {e}")
        return False
    
    try:
        from postgres_utils import get_postgres_utils
        print("✅ postgres_utils.py - OK")
    except Exception as e:
        print(f"❌ postgres_utils.py - {e}")
        return False
    
    try:
        from object_reranking import ObjectReranker
        print("✅ object_reranking.py - OK")
    except Exception as e:
        print(f"❌ object_reranking.py - {e}")
        return False
    
    try:
        from search_single import search_single_moment
        print("✅ search_single.py - OK")
    except Exception as e:
        print(f"❌ search_single.py - {e}")
        return False
    
    try:
        from search_chain import search_sequence_moments
        print("✅ search_chain.py - OK")
    except Exception as e:
        print(f"❌ search_chain.py - {e}")
        return False
    
    return True

def test_connections():
    """Test kết nối database"""
    print("\n🧪 Testing database connections...")
    
    # Test Qdrant
    try:
        from qdrant_utils import get_qdrant_utils
        qdrant = get_qdrant_utils()
        info = qdrant.get_collection_info()
        if info:
            print(f"✅ Qdrant connection - OK ({info.get('points_count', 0)} points)")
        else:
            print("⚠️ Qdrant connection - Connected but no collection info")
    except Exception as e:
        print(f"❌ Qdrant connection - {e}")
        return False
    
    # Test PostgreSQL
    try:
        from postgres_utils import get_postgres_utils
        postgres = get_postgres_utils()
        conn = postgres.get_connection()
        conn.close()
        print("✅ PostgreSQL connection - OK")
    except Exception as e:
        print(f"❌ PostgreSQL connection - {e}")
        return False
    
    return True

def test_embedding():
    """Test embedding functionality"""
    print("\n🧪 Testing embedding...")
    
    try:
        from embedder import embed_text
        
        test_text = "một người đàn ông đang lái xe"
        vector = embed_text(test_text)
        
        if vector is not None and len(vector) == 512:
            print(f"✅ Text embedding - OK (shape: {vector.shape})")
            return True
        else:
            print(f"❌ Text embedding - Invalid vector shape: {vector.shape if vector is not None else None}")
            return False
            
    except Exception as e:
        print(f"❌ Text embedding - {e}")
        return False

def test_object_processing():
    """Test object processing"""
    print("\n🧪 Testing object processing...")
    
    try:
        from object_reranking import ObjectReranker
        
        reranker = ObjectReranker()
        test_query = "một người đàn ông đang lái xe ô tô"
        objects = reranker.extract_objects_from_query(test_query)
        
        print(f"✅ Object extraction - OK (found: {objects})")
        return True
        
    except Exception as e:
        print(f"❌ Object processing - {e}")
        return False

def test_simple_search():
    """Test tìm kiếm đơn giản"""
    print("\n🧪 Testing simple search...")
    
    try:
        from search_single import search_single_moment
        
        # Test với query đơn giản
        results = search_single_moment(
            "person", 
            top_k=3, 
            use_reranking=False,
            score_threshold=0.3
        )
        
        if results:
            print(f"✅ Simple search - OK ({len(results)} results)")
            print(f"   Top result: {results[0]['video_id']} frame {results[0]['frame_idx']}")
            return True
        else:
            print("⚠️ Simple search - No results found")
            return False
            
    except Exception as e:
        print(f"❌ Simple search - {e}")
        return False

def run_all_tests():
    """Chạy tất cả tests"""
    print("🎯 Pipeline Test Suite")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_connections, 
        test_embedding,
        test_object_processing,
        test_simple_search
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} passed")
    
    if passed == total:
        print("🎉 All tests passed! Pipeline is ready to use.")
        return True
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        return False

def main():
    """Main function"""
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        # Quick test chỉ imports và connections
        print("🚀 Quick test mode")
        success = test_imports() and test_connections()
    else:
        # Full test suite
        success = run_all_tests()
    
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
