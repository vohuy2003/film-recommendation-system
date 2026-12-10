# Film recommender (Graduation Research 2)

Hệ thống gợi ý phim trên bộ dữ liệu **Kion** (MTS): xử lý dữ liệu, huấn luyện và đánh giá nhiều mô hình
(ItemKNN, EASE, Mult-VAE, BPR-MF, LightGCN, LightGCL, eSASRec), phần rà soát Recall@K, demo Neo4j,
và (sắp tới) API FastAPI phục vụ web xem phim ở repo web xem phim (sẽ tạo sau).

## Cấu trúc

| Thư mục / file | Nội dung |
|---|---|
| `prototype-kion/` | Mã mô hình & đánh giá (`evaluate.py`, `ease.py`, `mult_vae.py`, `esasrec.py`, `lightgcn*.py`, `lightgcl.py`, `bpr_mf.py`, `itemknn.py`…), demo Neo4j/Streamlit, kết quả dạng JSON trong `results/` |
| `recall-investigation/` | Rà soát nguyên nhân Recall thấp, kết quả chẩn đoán |
| `data/kion-learning/` | README dữ liệu và script tạo mẫu (dữ liệu **không** nằm trong repo) |
| `roadmap-giai-doan-1/`, `*.tex`, `*.md` | Kế hoạch, khảo sát, báo cáo |

Checkpoint (`*.pt`), embedding/ma trận lớn (`*.npz`, `*.npy`) và dữ liệu không được đưa lên; chạy lại script để tạo.

## Tải dữ liệu Kion

1. Tải `data_en.zip` từ [irsafilo/KION_DATASET](https://github.com/irsafilo/KION_DATASET).
2. Đặt vào `data/kion-learning/data_en.zip` (giữ nguyên dạng zip; các script đọc thẳng từ zip).
3. (Tuỳ chọn) Tạo mẫu nhỏ cho demo Neo4j: `python data/kion-learning/prepare_sample.py`.

MovieLens 1M (dùng trong `recall-investigation/ml1m_diag.py`): tải tại <https://grouplens.org/datasets/movielens/1m/> và giải nén vào `data/ml-1m/`.

## Cài đặt

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r prototype-kion\requirements.txt          # demo + baseline
python -m pip install -r prototype-kion\requirements-rectools.txt # eSASRec (RecTools)
```

Mô hình nơ-ron (Mult-VAE, LightGCN, eSASRec…) nên dùng PyTorch có CUDA.

## Chạy

```powershell
python prototype-kion\evaluate.py              # baseline: phổ biến, thể loại, ItemKNN
python prototype-kion\benchmark_models.py      # so sánh các mô hình
```

Demo Neo4j: sao chép `.env.example` thành `.env` hoặc đặt biến môi trường `NEO4J_URI`, `NEO4J_USER`,
`NEO4J_DATABASE`, `NEO4J_PASSWORD`, rồi chạy `prototype-kion\run_demo.ps1`. Chi tiết trong `prototype-kion/README.md`.

## Giấy phép dữ liệu

Dữ liệu Kion và MovieLens thuộc tác giả gốc; xem điều khoản tại trang nguồn trước khi sử dụng.
