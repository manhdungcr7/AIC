#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script chính để chạy pipeline tìm kiếm khung hình và chuỗi khoảnh khắc
"""

import sys
import argparse
import json
from typing import List, Dict, Any

# Import các modules
try:
    from search_single import search_single_moment, SingleMomentSearch
    from search_chain import search_sequence_moments, SequenceMomentSearch
    from config import DEFAULT_TOP_K, DEFAULT_BEAM_WIDTH, DEFAULT_SCORE_THRESHOLD
except ImportError as e:
    print(f"❌ Lỗi import module: {e}")
    print("Đảm bảo bạn đã cài đặt đầy đủ dependencies và các file module tồn tại.")
    sys.exit(1)

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Pipeline tìm kiếm khung hình và chuỗi khoảnh khắc",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ sử dụng:
  # Tìm một khoảnh khắc
  python main.py single "một người đàn ông đang lái xe"
  
  # Tìm chuỗi khoảnh khắc
  python main.py sequence "một người mở cửa xe" "người đó ngồi vào xe" "xe bắt đầu khởi động"
  
  # Tùy chỉnh số kết quả
  python main.py single "con mèo đang ngủ" --top-k 5
  
  # Tắt object re-ranking
  python main.py single "cây xanh trong công viên" --no-reranking
        """
    )
    
    parser.add_argument(
        "mode",
        choices=["single", "sequence"],
        nargs="?",  # Optional cho interactive mode
        help="Chế độ tìm kiếm: 'single' cho một khoảnh khắc, 'sequence' cho chuỗi"
    )
    
    parser.add_argument(
        "queries",
        nargs="*",  # Allow 0 or more for interactive mode
        help="Câu mô tả (một câu cho 'single', nhiều câu cho 'sequence')"
    )
    
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Số lượng kết quả trả về (mặc định: {DEFAULT_TOP_K})"
    )
    
    parser.add_argument(
        "--beam-width",
        type=int,
        default=DEFAULT_BEAM_WIDTH,
        help=f"Beam width cho sequence search (mặc định: {DEFAULT_BEAM_WIDTH})"
    )
    
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_SCORE_THRESHOLD,  # Sử dụng config mới
        help=f"Ngưỡng điểm tối thiểu (mặc định: {DEFAULT_SCORE_THRESHOLD})"
    )
    
    parser.add_argument(
        "--no-reranking",
        action="store_true",
        help="Tắt object re-ranking"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        help="File để lưu kết quả JSON (tùy chọn)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Hiển thị thông tin chi tiết"
    )
    
    return parser.parse_args()

def run_single_search(queries: List[str], args) -> List[Dict[str, Any]]:
    """Chạy tìm kiếm một khoảnh khắc"""
    if len(queries) != 1:
        print("❌ Chế độ 'single' cần đúng 1 câu mô tả")
        return []
    
    query_text = queries[0]
    print(f"🔍 Tìm kiếm một khoảnh khắc: '{query_text}'")
    
    try:
        searcher = SingleMomentSearch()
        results = searcher.search_single_moment(
            query_text=query_text,
            top_k=args.top_k,
            use_reranking=not args.no_reranking,
            score_threshold=args.threshold
        )
        
        return results
        
    except Exception as e:
        print(f"❌ Lỗi trong quá trình tìm kiếm: {e}")
        import traceback
        if args.verbose:
            traceback.print_exc()
        return []

def run_sequence_search(queries: List[str], args) -> List[List[Dict[str, Any]]]:
    """Chạy tìm kiếm chuỗi khoảnh khắc"""
    if len(queries) < 2:
        print("❌ Chế độ 'sequence' cần ít nhất 2 câu mô tả")
        return []
    
    print(f"🔍 Tìm kiếm chuỗi {len(queries)} khoảnh khắc:")
    for i, query in enumerate(queries, 1):
        print(f"   {i}. '{query}'")
    
    try:
        searcher = SequenceMomentSearch()
        sequences = searcher.search_sequence_moments(
            query_texts=queries,
            top_k_chains=args.top_k,
            beam_width=args.beam_width,
            use_reranking=not args.no_reranking,
            score_threshold=args.threshold
        )
        
        return sequences
        
    except Exception as e:
        print(f"❌ Lỗi trong quá trình tìm kiếm chuỗi: {e}")
        import traceback
        if args.verbose:
            traceback.print_exc()
        return []

def save_results(results, output_file: str, mode: str):
    """Lưu kết quả ra file JSON"""
    try:
        output_data = {
            "mode": mode,
            "results": results,
            "count": len(results)
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        
        print(f"💾 Đã lưu kết quả vào {output_file}")
        
    except Exception as e:
        print(f"❌ Lỗi lưu file: {e}")

def display_results(results, mode: str):
    """Hiển thị kết quả"""
    if mode == "single":
        if not results:
            print("📊 Chi tiết kết quả:")
            print("Không tìm thấy kết quả nào.")
            return
        
        print(f"📊 Chi tiết kết quả: Tìm thấy {len(results)} kết quả")
        print("-" * 50)
        
        for i, result in enumerate(results, 1):
            video_id = result.get('video_id', 'N/A')
            frame_idx = result.get('frame_idx', 'N/A')
            pts_time = result.get('pts_time', 0.0)
            clip_score = result.get('clip_score', 0.0)
            
            time_str = f"{pts_time:.1f}s" if pts_time else "N/A"
            
            print(f"{i:2d}. Video: {video_id}")
            print(f"    Frame: {frame_idx} tại thời điểm {time_str}")
            print(f"    Điểm: {clip_score:.3f}")
            
            # Hiển thị objects nếu có
            objects = result.get('objects', [])
            if objects:
                objects_str = ", ".join(objects[:3])
                if len(objects) > 3:
                    objects_str += f" (+{len(objects)-3} more)"
                print(f"    Objects: {objects_str}")
            
            print()
    
    elif mode == "sequence":
        if not results:
            print("📊 Chi tiết kết quả:")
            print("Không tìm thấy chuỗi nào.")
            return
        
        print(f"📊 Chi tiết kết quả: Tìm thấy {len(results)} chuỗi")
        print("-" * 50)
        
        for seq_idx, sequence in enumerate(results, 1):
            print(f"Chuỗi {seq_idx}:")
            for frame_idx, frame in enumerate(sequence, 1):
                video_id = frame.get('video_id', 'N/A')
                frame_num = frame.get('frame_idx', 'N/A')
                pts_time = frame.get('pts_time', 0.0)
                
                time_str = f"{pts_time:.1f}s" if pts_time else "N/A"
                print(f"  {frame_idx}. {video_id} - Frame {frame_num} ({time_str})")
            print()

def interactive_mode():
    """Chế độ tương tác"""
    print("🎬 Pipeline Tìm Kiếm Khung Hình Video")
    print("=" * 53)
    print("🎯 Chế độ tương tác - Pipeline tìm kiếm khung hình")
    print("Nhập 'quit' hoặc 'exit' để thoát")
    print("Nhập 'help' để xem hướng dẫn")
    print()
    
    while True:
        try:
            # Nhập chế độ
            mode = input("Chế độ (single/sequence): ").strip().lower()
            
            if mode in ['quit', 'exit']:
                print("👋 Tạm biệt!")
                break
            
            if mode == 'help':
                print("""
📖 Hướng dẫn sử dụng:
- single: Tìm một khoảnh khắc dựa trên một câu mô tả
- sequence: Tìm chuỗi khoảnh khắc dựa trên nhiều câu mô tả tuần tự
- quit/exit: Thoát khỏi chương trình

Ví dụ:
- "một người đàn ông đang lái xe"
- "biển báo màu vàng cảnh báo"
- "người phỏng vấn trong lễ hội"
                """)
                continue
            
            if mode not in ['single', 'sequence']:
                print("❌ Chế độ không hợp lệ. Chọn 'single' hoặc 'sequence'")
                continue
            
            # Nhập queries
            if mode == 'single':
                query = input("Nhập câu mô tả: ").strip()
                if not query:
                    print("❌ Câu mô tả không được để trống")
                    continue
                queries = [query]
            else:
                print("Nhập các câu mô tả tuần tự (nhập dòng trống để kết thúc):")
                queries = []
                i = 1
                while True:
                    query = input(f"Câu {i}: ").strip()
                    if not query:
                        break
                    queries.append(query)
                    i += 1
                
                if len(queries) < 2:
                    print("❌ Cần ít nhất 2 câu mô tả cho sequence")
                    continue
            
            # Nhập số kết quả
            try:
                top_k_str = input(f"Số kết quả (mặc định {DEFAULT_TOP_K}): ").strip()
                top_k = int(top_k_str) if top_k_str else DEFAULT_TOP_K
            except ValueError:
                top_k = DEFAULT_TOP_K
            
            print("\n" + "=" * 50)
            
            # Tạo args object
            class Args:
                def __init__(self):
                    self.top_k = top_k
                    self.threshold = DEFAULT_SCORE_THRESHOLD  # Sử dụng threshold thấp
                    self.no_reranking = False
                    self.beam_width = DEFAULT_BEAM_WIDTH
                    self.verbose = False
                    self.output = None
            
            args = Args()
            
            # Thực hiện tìm kiếm
            if mode == 'single':
                results = run_single_search(queries, args)
                display_results(results, 'single')
            else:
                results = run_sequence_search(queries, args)
                display_results(results, 'sequence')
            
            print("=" * 50)
            print()
            
        except KeyboardInterrupt:
            print("\n👋 Tạm biệt!")
            break
        except Exception as e:
            print(f"❌ Lỗi: {e}")
            continue

def main():
    """Main function"""
    args = parse_arguments()
    
    # Nếu không có arguments, chạy interactive mode
    if not args.mode:
        interactive_mode()
        return
    
    # Chạy với arguments
    if args.mode == 'single':
        results = run_single_search(args.queries, args)
        display_results(results, 'single')
        
        if args.output:
            save_results(results, args.output, 'single')
    
    elif args.mode == 'sequence':
        results = run_sequence_search(args.queries, args)
        display_results(results, 'sequence')
        
        if args.output:
            save_results(results, args.output, 'sequence')

if __name__ == "__main__":
    main()
