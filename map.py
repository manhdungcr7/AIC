#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Script để map giữa keyframe number và frame index thực tế trong video
"""

import os
import pandas as pd
from typing import Optional, Dict, Any

# ==== Config ====
DATA_ROOT = r"D:\data"
MAP_CSV_FOLDER = os.path.join(DATA_ROOT, "map-keyframes-aic25-b1", "map-keyframes")

class KeyframeMapper:
    """Class để map giữa keyframe và frame index"""
    
    def __init__(self):
        self.cache = {}  # Cache để tránh load CSV nhiều lần
    
    def load_video_mapping(self, video_id: str) -> Optional[pd.DataFrame]:
        """Load mapping CSV cho video"""
        if video_id in self.cache:
            return self.cache[video_id]
        
        csv_path = os.path.join(MAP_CSV_FOLDER, f"{video_id}.csv")
        if not os.path.exists(csv_path):
            print(f"❌ Không tìm thấy file mapping: {csv_path}")
            return None
        
        try:
            df = pd.read_csv(csv_path)
            self.cache[video_id] = df
            return df
        except Exception as e:
            print(f"❌ Lỗi đọc file {csv_path}: {e}")
            return None
    
    def keyframe_to_frame_index(self, video_id: str, keyframe_number: int) -> Optional[int]:
        """
        Map từ keyframe number sang frame index thực tế
        
        Args:
            video_id: ID video (e.g., "L21_V001")
            keyframe_number: Số thứ tự keyframe (1, 2, 3, ...)
            
        Returns:
            Frame index thực tế trong video (0-based), hoặc None nếu không tìm thấy
        """
        df = self.load_video_mapping(video_id)
        if df is None:
            return None
        
        # Tìm dòng có n = keyframe_number
        matches = df[df['n'] == keyframe_number]
        if matches.empty:
            print(f"❌ Không tìm thấy keyframe {keyframe_number} trong video {video_id}")
            return None
        
        frame_idx = matches.iloc[0]['frame_idx']
        return int(frame_idx)
    
    def frame_index_to_keyframe(self, video_id: str, frame_index: int) -> Optional[int]:
        """
        Map từ frame index thực tế sang keyframe number gần nhất
        
        Args:
            video_id: ID video
            frame_index: Frame index thực tế (0-based)
            
        Returns:
            Keyframe number gần nhất, hoặc None nếu không tìm thấy
        """
        df = self.load_video_mapping(video_id)
        if df is None:
            return None
        
        # Tìm frame_idx gần nhất
        closest_idx = (df['frame_idx'] - frame_index).abs().idxmin()
        keyframe_number = df.iloc[closest_idx]['n']
        return int(keyframe_number)
    
    def get_keyframe_info(self, video_id: str, keyframe_number: int) -> Optional[Dict[str, Any]]:
        """
        Lấy thông tin đầy đủ về keyframe
        
        Args:
            video_id: ID video
            keyframe_number: Số thứ tự keyframe
            
        Returns:
            Dict chứa thông tin keyframe hoặc None
        """
        df = self.load_video_mapping(video_id)
        if df is None:
            return None
        
        matches = df[df['n'] == keyframe_number]
        if matches.empty:
            return None
        
        row = matches.iloc[0]
        return {
            'keyframe_number': int(row['n']),
            'frame_index': int(row['frame_idx']),
            'frame_index_1based': int(row['frame_idx']) + 1,  # Frame thực tế nếu video bắt đầu từ 1
            'pts_time': float(row['pts_time']),
            'fps': float(row['fps']),
            'keyframe_file': f"{keyframe_number:03d}.jpg",
            'video_time_str': self._seconds_to_time_str(float(row['pts_time']))
        }
    
    def get_video_info(self, video_id: str) -> Optional[Dict[str, Any]]:
        """Lấy thông tin tổng quan về video"""
        df = self.load_video_mapping(video_id)
        if df is None:
            return None
        
        return {
            'video_id': video_id,
            'total_keyframes': len(df),
            'total_duration': float(df['pts_time'].max()),
            'fps': float(df['fps'].iloc[0]),
            'duration_str': self._seconds_to_time_str(float(df['pts_time'].max())),
            'keyframe_range': f"{int(df['n'].min())}-{int(df['n'].max())}",
            'frame_index_range': f"{int(df['frame_idx'].min())}-{int(df['frame_idx'].max())}"
        }
    
    def _seconds_to_time_str(self, seconds: float) -> str:
        """Convert seconds to MM:SS format"""
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins:02d}:{secs:02d}"
    
    def list_keyframes(self, video_id: str, start: int = 1, limit: int = 10) -> Optional[pd.DataFrame]:
        """Liệt kê các keyframe của video"""
        df = self.load_video_mapping(video_id)
        if df is None:
            return None
        
        # Filter và format
        filtered = df[df['n'] >= start].head(limit).copy()
        filtered['frame_index_1based'] = filtered['frame_idx'] + 1
        filtered['time_str'] = filtered['pts_time'].apply(self._seconds_to_time_str)
        filtered['keyframe_file'] = filtered['n'].apply(lambda x: f"{x:03d}.jpg")
        
        return filtered[['n', 'pts_time', 'time_str', 'frame_idx', 'frame_index_1based', 'keyframe_file']]

# Global mapper instance
_mapper = None

def get_mapper() -> KeyframeMapper:
    """Singleton pattern"""
    global _mapper
    if _mapper is None:
        _mapper = KeyframeMapper()
    return _mapper

def map_keyframe_to_frame(video_id: str, keyframe_number: int) -> Optional[int]:
    """Convenience function: keyframe number -> frame index"""
    return get_mapper().keyframe_to_frame_index(video_id, keyframe_number)

def map_frame_to_keyframe(video_id: str, frame_index: int) -> Optional[int]:
    """Convenience function: frame index -> keyframe number"""
    return get_mapper().frame_index_to_keyframe(video_id, frame_index)

def get_keyframe_info(video_id: str, keyframe_number: int) -> Optional[Dict[str, Any]]:
    """Convenience function: get full keyframe info"""
    return get_mapper().get_keyframe_info(video_id, keyframe_number)

# ==== CLI Interface ====
def main():
    """Command line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Keyframe to Frame Index Mapper")
    parser.add_argument("video_id", help="Video ID (e.g., L21_V001)")
    parser.add_argument("command", choices=["info", "list", "map"], help="Command to execute")
    parser.add_argument("--keyframe", "-k", type=int, help="Keyframe number for mapping")
    parser.add_argument("--frame", "-f", type=int, help="Frame index for reverse mapping")
    parser.add_argument("--start", type=int, default=1, help="Start keyframe for list")
    parser.add_argument("--limit", type=int, default=10, help="Limit for list")
    
    args = parser.parse_args()
    
    mapper = get_mapper()
    
    if args.command == "info":
        # Hiển thị info video
        info = mapper.get_video_info(args.video_id)
        if info:
            print(f"📹 Video Info: {args.video_id}")
            print(f"   Total keyframes: {info['total_keyframes']}")
            print(f"   Duration: {info['duration_str']} ({info['total_duration']:.1f}s)")
            print(f"   FPS: {info['fps']}")
            print(f"   Keyframe range: {info['keyframe_range']}")
            print(f"   Frame index range: {info['frame_index_range']}")
        else:
            print(f"❌ Không tìm thấy video {args.video_id}")
    
    elif args.command == "list":
        # Liệt kê keyframes
        df = mapper.list_keyframes(args.video_id, args.start, args.limit)
        if df is not None:
            print(f"📋 Keyframes for {args.video_id} (start={args.start}, limit={args.limit}):")
            print(df.to_string(index=False))
        else:
            print(f"❌ Không tìm thấy video {args.video_id}")
    
    elif args.command == "map":
        if args.keyframe:
            # Map keyframe -> frame
            frame_idx = mapper.keyframe_to_frame_index(args.video_id, args.keyframe)
            if frame_idx is not None:
                info = mapper.get_keyframe_info(args.video_id, args.keyframe)
                print(f"🔄 Mapping: {args.video_id} keyframe {args.keyframe}")
                print(f"   Frame index (0-based): {frame_idx}")
                print(f"   Frame index (1-based): {frame_idx + 1}")
                if info:
                    print(f"   Time: {info['video_time_str']} ({info['pts_time']:.1f}s)")
                    print(f"   Keyframe file: {info['keyframe_file']}")
            else:
                print(f"❌ Không tìm thấy keyframe {args.keyframe} trong video {args.video_id}")
        
        elif args.frame:
            # Map frame -> keyframe
            keyframe_num = mapper.frame_index_to_keyframe(args.video_id, args.frame)
            if keyframe_num is not None:
                info = mapper.get_keyframe_info(args.video_id, keyframe_num)
                print(f"🔄 Reverse mapping: {args.video_id} frame {args.frame}")
                print(f"   Closest keyframe: {keyframe_num}")
                if info:
                    print(f"   Exact frame index: {info['frame_index']}")
                    print(f"   Time: {info['video_time_str']} ({info['pts_time']:.1f}s)")
                    print(f"   Keyframe file: {info['keyframe_file']}")
            else:
                print(f"❌ Không tìm thấy frame {args.frame} trong video {args.video_id}")
        
        else:
            print("❌ Cần chỉ định --keyframe hoặc --frame để map")

if __name__ == "__main__":
    # Test examples nếu chạy trực tiếp
    if len(os.sys.argv) == 1:
        print("🧪 Testing mapper...")
        
        # Test với L21_V001
        video_id = "L21_V001"
        mapper = get_mapper()
        
        print(f"\n📹 Video info for {video_id}:")
        info = mapper.get_video_info(video_id)
        if info:
            for key, value in info.items():
                print(f"   {key}: {value}")
        
        print(f"\n🔄 Mapping examples:")
        test_keyframes = [1, 5, 10, 50, 100]
        for kf in test_keyframes:
            frame_idx = mapper.keyframe_to_frame_index(video_id, kf)
            if frame_idx is not None:
                info = mapper.get_keyframe_info(video_id, kf)
                print(f"   Keyframe {kf:3d} -> Frame {frame_idx:5d} (1-based: {frame_idx+1:5d}) at {info['video_time_str']}")
        
        print(f"\n📋 First 5 keyframes:")
        df = mapper.list_keyframes(video_id, 1, 5)
        if df is not None:
            print(df.to_string(index=False))
        
        print(f"\n💡 Usage examples:")
        print(f"   python map.py L21_V001 info")
        print(f"   python map.py L21_V001 list --start 1 --limit 10")
        print(f"   python map.py L21_V001 map --keyframe 5")
        print(f"   python map.py L21_V001 map --frame 531")
    else:
        main()