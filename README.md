# Pipeline Tìm Kiếm Khung Hình Video

Pipeline tìm kiếm khung hình và chuỗi khoảnh khắc trong video dựa trên mô tả văn bản, sử dụng CLIP embeddings và vector database Qdrant.

## Tính năng

- **Tìm kiếm một khoảnh khắc**: Tìm khung hình đơn lẻ phù hợp với mô tả
- **Tìm kiếm chuỗi khoảnh khắc**: Tìm chuỗi khung hình tuần tự theo thời gian
- **Object Re-ranking**: Cải thiện kết quả dựa trên object detection
- **Hỗ trợ tiếng Việt và tiếng Anh**: Tự động dịch object names
- **Beam Search**: Tối ưu hóa tìm kiếm chuỗi

## Cài đặt

### 1. Cài đặt Dependencies

```bash
# Kích hoạt virtual environment
cd d:\web_AIC
.\venv_qdrant\Scripts\activate

# Cài đặt packages
pip install -r requirements.txt

# Cài đặt CLIP nếu chưa có
pip install git+https://github.com/openai/CLIP.git
```

### 2. Cấu hình Database

Đảm bảo Qdrant và PostgreSQL đang chạy:

```bash
# Qdrant (Docker)
docker run -p 6333:6333 qdrant/qdrant

# PostgreSQL đã được setup trong kis_db
```

### 3. Kiểm tra dữ liệu

Đảm bảo đã import dữ liệu vào cả Qdrant và PostgreSQL:
- Collection `keyframe_clip32_enhanced` trong Qdrant
- Tables `videos`, `keyframes`, `objects`, `clip_features` trong PostgreSQL

## Sử dụng

### Command Line

#### Tìm một khoảnh khắc
```bash
python main.py single "một người đàn ông đang lái xe"
python main.py single "con mèo đang ngủ trên ghế sofa" --top-k 5
```

#### Tìm chuỗi khoảnh khắc
```bash
python main.py sequence "người mở cửa xe" "ngồi vào xe" "khởi động xe"
python main.py sequence "con chó chạy vào nhà" "nhảy lên ghế" "nằm xuống nghỉ" --top-k 3
```

#### Tùy chọn nâng cao
```bash
# Tắt object re-ranking
python main.py single "cây xanh trong công viên" --no-reranking

# Tùy chỉnh beam width cho sequence
python main.py sequence "query1" "query2" "query3" --beam-width 10

# Lưu kết quả ra file JSON
python main.py single "laptop trên bàn" --output results.json

# Hiển thị thông tin chi tiết
python main.py single "người đang nấu ăn" --verbose
```

### Chế độ tương tác

```bash
python main.py
```

Sau đó làm theo hướng dẫn để nhập queries.

### Sử dụng trong Python

```python
from search_single import search_single_moment
from search_chain import search_sequence_moments

# Tìm một khoảnh khắc
results = search_single_moment("một người đàn ông đang lái xe", top_k=5)

# Tìm chuỗi khoảnh khắc  
sequences = search_sequence_moments([
    "người mở cửa xe",
    "ngồi vào xe", 
    "khởi động xe"
], top_k_chains=3)
```

## Cấu trúc Module

```
d:\web_AIC\
├── config.py              # Cấu hình hệ thống
├── embedder.py             # Text preprocessing và CLIP embedding
├── qdrant_utils.py         # Utilities cho Qdrant
├── postgres_utils.py       # Utilities cho PostgreSQL
├── object_reranking.py     # Object-based re-ranking
├── search_single.py        # Tìm kiếm một khoảnh khắc
├── search_chain.py         # Tìm kiếm chuỗi khoảnh khắc
├── main.py                 # Script chính
├── objects_vi.json         # Từ điển object tiếng Việt-Anh
└── requirements.txt        # Dependencies
```

## Cấu hình

Chỉnh sửa `config.py` để thay đổi:

- URL và API key của Qdrant
- Thông tin kết nối PostgreSQL  
- Tham số tìm kiếm mặc định
- Trọng số cho CLIP và object scores

## Kết quả Output

### Tìm một khoảnh khắc
```json
[
  {
    "video_id": "L21_V001",
    "frame_idx": 123,
    "frame_path": "D:/data/Keyframes_L21/keyframes/L21_V001/123.jpg",
    "pts_time": 45.2,
    "similarity_score": 0.87,
    "objects": ["Car", "Person", "Road"],
    "video_title": "Sample Video",
    "search_method": "single_moment"
  }
]
```

### Tìm chuỗi khoảnh khắc
```json
[
  [
    {
      "video_id": "L21_V001", 
      "frame_idx": 100,
      "sequence_position": 1,
      "query_text": "người mở cửa xe",
      "sequence_total_score": 2.45
    },
    {
      "video_id": "L21_V001",
      "frame_idx": 150, 
      "sequence_position": 2,
      "query_text": "ngồi vào xe",
      "sequence_total_score": 2.45
    }
  ]
]
```

## Troubleshooting

### Lỗi import module
```bash
# Đảm bảo đang trong thư mục đúng
cd d:\web_AIC

# Kiểm tra Python path
python -c "import sys; print(sys.path)"
```

### Lỗi kết nối database
```bash
# Kiểm tra Qdrant
curl http://localhost:6333/collections

# Kiểm tra PostgreSQL  
psql -U postgres -d kis_db -c "\dt"
```

### Lỗi CLIP model
```bash
# Cài lại CLIP
pip uninstall clip-by-openai
pip install git+https://github.com/openai/CLIP.git
```

## Performance Tips

1. **Tăng top_k trong Qdrant search** trước khi re-ranking để có kết quả tốt hơn
2. **Sử dụng beam_width phù hợp** cho sequence search (5-10 thường tốt)
3. **Điều chỉnh score_threshold** để lọc kết quả chất lượng thấp
4. **Tắt re-ranking** nếu không cần object matching để tăng tốc

## Mở rộng

- Thêm support cho các model embedding khác
- Tích hợp temporal constraints cho sequence search  
- Thêm geographic/spatial filters
- Web API với FastAPI
- GUI với Streamlit
