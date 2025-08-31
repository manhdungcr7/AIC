from flask import Flask, render_template, request, jsonify, send_file
import os
import sys
import traceback
import json
import pandas as pd
from typing import List, Dict, Any
import base64
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont

# Import pipeline modules
try:
    from search_single import search_single_moment
    from search_chain import search_sequence_moments
    from config import DATA_ROOT
except ImportError as e:
    print(f"❌ Lỗi import module: {e}")
    sys.exit(1)

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'

# Cấu hình paths
KEYFRAMES_ROOT = os.path.join(DATA_ROOT, "Keyframes_*")
VIDEOS_ROOT = os.path.join(DATA_ROOT, "Videos_*")

@app.route('/')
def index():
    """Trang chính"""
    return render_template('index.html')

@app.route('/api/search', methods=['POST'])
def api_search():
    """API endpoint cho tìm kiếm"""
    try:
        data = request.get_json()
        mode = data.get('mode', 'single')
        top_k = int(data.get('top_k', 10))
        
        if mode == 'single':
            query = data.get('query', '')
            if not query:
                return jsonify({'error': 'Thiếu câu truy vấn'}), 400
            
            # Thực hiện single search
            results = search_single_moment(
                query_text=query,
                top_k=top_k,
                use_reranking=True,
                score_threshold=0.0
            )
            
            # Format kết quả cho web
            formatted_results = format_single_results_for_web(results)
            
            return jsonify({
                'success': True,
                'mode': 'single',
                'query': query,
                'results': formatted_results,
                'total': len(formatted_results)
            })
            
        elif mode == 'sequence':
            queries = data.get('queries', [])
            if not queries or not all(q.strip() for q in queries):
                return jsonify({'error': 'Thiếu câu truy vấn cho sequence'}), 400
            
            # Thực hiện sequence search
            sequences = search_sequence_moments(
                query_texts=queries,
                top_k_chains=top_k,
                use_reranking=True,
                score_threshold=0.0
            )
            
            # Format kết quả cho web
            formatted_sequences = format_sequence_results_for_web(sequences, queries)
            
            return jsonify({
                'success': True,
                'mode': 'sequence',
                'queries': queries,
                'results': formatted_sequences,
                'total': len(formatted_sequences)
            })
        
        else:
            return jsonify({'error': 'Mode không hợp lệ'}), 400
            
    except Exception as e:
        print(f"❌ Lỗi API search: {e}")
        traceback.print_exc()
        return jsonify({'error': f'Lỗi server: {str(e)}'}), 500

def create_placeholder_image(text="No Image"):
    """Tạo placeholder image đơn giản"""
    # Tạo image 300x200 với background xám
    img = Image.new('RGB', (300, 200), color=(128, 128, 128))
    draw = ImageDraw.Draw(img)
    
    # Vẽ text ở giữa
    try:
        # Thử dùng font mặc định
        font = ImageFont.load_default()
    except:
        font = None
    
    # Tính toán vị trí text
    if font:
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
    else:
        text_width, text_height = 100, 20
    
    x = (300 - text_width) // 2
    y = (200 - text_height) // 2
    
    draw.text((x, y), text, fill=(255, 255, 255), font=font)
    
    # Lưu vào BytesIO
    img_io = BytesIO()
    img.save(img_io, 'JPEG', quality=85)
    img_io.seek(0)
    
    return img_io

@app.route('/api/keyframe/<video_id>/<int:keyframe_index>')
def get_keyframe_image(video_id, keyframe_index):
    """Lấy hình ảnh keyframe trực tiếp bằng keyframe index"""
    try:
        print(f"🔍 Request keyframe: {video_id}/{keyframe_index}")
        
        # Tạo đường dẫn keyframe trực tiếp
        # Theo structure_data.txt: "D:\data\Keyframes_L21\keyframes\L21_V001\001.jpg"
        video_set = video_id.split('_')[0]  # L25_V069 -> L25
        keyframe_path = os.path.join(
            DATA_ROOT, 
            f"Keyframes_{video_set}", 
            "keyframes", 
            video_id,
            f"{keyframe_index:03d}.jpg"
        )
        
        print(f"🔍 Tìm keyframe: {keyframe_path}")
        
        if os.path.exists(keyframe_path):
            print(f"✅ Tìm thấy keyframe: {keyframe_path}")
            return send_file(keyframe_path, mimetype='image/jpeg')
        else:
            print(f"❌ Không tìm thấy keyframe: {keyframe_path}")
            # Tạo placeholder image với thông tin chi tiết
            placeholder_text = f"{video_id}\nKeyframe {keyframe_index}\n(File Not Found)"
            placeholder_img = create_placeholder_image(placeholder_text)
            return send_file(placeholder_img, mimetype='image/jpeg')
            
    except Exception as e:
        print(f"❌ Lỗi get keyframe: {e}")
        traceback.print_exc()
        # Tạo placeholder với error message
        error_img = create_placeholder_image("Error Loading Image")
        return send_file(error_img, mimetype='image/jpeg')

@app.route('/api/video/<video_id>')
def get_video_info(video_id):
    """Lấy thông tin video để phát"""
    try:
        # Tìm đường dẫn video theo cấu trúc: D:\data\Videos_L21\video\L21_V001.mp4
        video_set = video_id.split('_')[0]  # L21_V001 -> L21
        video_path = os.path.join(
            DATA_ROOT,
            f"Videos_{video_set}",
            "video",
            f"{video_id}.mp4"
        )
        
        print(f"🔍 Tìm video: {video_path}")
        
        if os.path.exists(video_path):
            print(f"✅ Tìm thấy video: {video_path}")
            # Trả về đường dẫn relative để client có thể access
            relative_path = f"/static/videos/{video_set}/{video_id}.mp4"
            return jsonify({
                'success': True,
                'video_path': relative_path,
                'video_id': video_id
            })
        else:
            print(f"❌ Không tìm thấy video: {video_path}")
            return jsonify({
                'success': False,
                'error': f'Không tìm thấy video tại: {video_path}'
            }), 404
            
    except Exception as e:
        print(f"❌ Lỗi get video info: {e}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

def format_single_results_for_web(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Format kết quả single search cho web"""
    formatted = []
    
    for result in results:
        video_id = result.get('video_id', 'Unknown')
        
        # Ưu tiên lấy kf_index từ Qdrant payload, fallback về frame_idx
        kf_index = result.get('kf_index', result.get('frame_idx', 0))
        if isinstance(kf_index, float):
            kf_index = int(kf_index)
        
        score = result.get('combined_score', result.get('score', 0.0))
        pts_time = result.get('pts_time', 0.0)
        
        # Format thời gian
        time_str = f"{int(pts_time//60)}:{int(pts_time%60):02d}"
        
        print(f"📝 Format result: {video_id} kf_index={kf_index} score={score}")
        
        formatted.append({
            'video_id': video_id,
            'frame_idx': kf_index,  # Sử dụng kf_index như frame_idx để frontend nhất quán
            'kf_index': kf_index,   # Giữ lại kf_index riêng
            'score': round(score, 3),
            'pts_time': pts_time,
            'time_str': time_str,
            'display_name': f"{video_id} - {kf_index:03d}",
            'keyframe_url': f"/api/keyframe/{video_id}/{kf_index}"
        })
    
    return formatted

def format_sequence_results_for_web(sequences: List[List[Dict[str, Any]]], queries: List[str]) -> List[Dict[str, Any]]:
    """Format kết quả sequence search cho web"""
    formatted = []
    
    for seq_idx, sequence in enumerate(sequences):
        if not sequence:
            continue
            
        # Tính điểm trung bình cho sequence
        avg_score = sum(frame.get('combined_score', frame.get('score', 0.0)) for frame in sequence) / len(sequence)
        
        # Format từng frame trong sequence
        frames = []
        for step, frame in enumerate(sequence):
            video_id = frame.get('video_id', 'Unknown')
            
            # Ưu tiên lấy kf_index từ Qdrant payload
            kf_index = frame.get('kf_index', frame.get('frame_idx', 0))
            if isinstance(kf_index, float):
                kf_index = int(kf_index)
            
            pts_time = frame.get('pts_time', 0.0)
            query_text = queries[step] if step < len(queries) else ""
            
            time_str = f"{int(pts_time//60)}:{int(pts_time%60):02d}"
            
            frames.append({
                'video_id': video_id,
                'frame_idx': kf_index,
                'kf_index': kf_index,
                'pts_time': pts_time,
                'time_str': time_str,
                'query_text': query_text,
                'step': step + 1,
                'display_name': f"{video_id} - {kf_index:03d}",
                'keyframe_url': f"/api/keyframe/{video_id}/{kf_index}"
            })
        
        formatted.append({
            'sequence_id': seq_idx + 1,
            'score': round(avg_score, 3),
            'frames': frames,
            'video_id': frames[0]['video_id'] if frames else 'Unknown'
        })
    
    return formatted

# Static file serving cho videos (nếu cần)
@app.route('/static/videos/<video_set>/<video_file>')
def serve_video(video_set, video_file):
    """Serve video files"""
    try:
        # Đường dẫn chính xác theo cấu trúc: D:\data\Videos_L21\video\L21_V001.mp4
        video_path = os.path.join(DATA_ROOT, f"Videos_{video_set}", "video", video_file)
        
        print(f"🔍 Serve video: {video_path}")
        
        if os.path.exists(video_path):
            print(f"✅ Serving video: {video_path}")
            return send_file(video_path, mimetype='video/mp4')
        else:
            print(f"❌ Video not found: {video_path}")
            return f"Video not found: {video_path}", 404
    except Exception as e:
        print(f"❌ Lỗi serve video: {e}")
        traceback.print_exc()
        return f"Error serving video: {str(e)}", 500

if __name__ == '__main__':
    # Tạo thư mục static nếu chưa có
    os.makedirs('static', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    
    print("🚀 Starting web interface...")
    print("📱 Access at: http://localhost:5000")
    print(f"🗂️ Data root: {DATA_ROOT}")
    
    # Kiểm tra một số đường dẫn mẫu
    sample_keyframe = os.path.join(DATA_ROOT, "Keyframes_L25", "keyframes", "L25_V045", "001.jpg")
    sample_video = os.path.join(DATA_ROOT, "Videos_L25", "video", "L25_V045.mp4")
    sample_map = os.path.join(DATA_ROOT, "map-keyframes-aic25-b1", "map-keyframes", "L25_V045.csv")
    
    print(f"🔍 Sample keyframe path: {sample_keyframe}")
    print(f"🔍 Sample video path: {sample_video}")
    print(f"🔍 Sample map path: {sample_map}")
    print(f"🔍 Keyframe exists: {os.path.exists(sample_keyframe)}")
    print(f"🔍 Video exists: {os.path.exists(sample_video)}")
    print(f"🔍 Map exists: {os.path.exists(sample_map)}")
    
    app.run(debug=True, host='0.0.0.0', port=5000)