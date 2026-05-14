# Benchmark Runbook — Parallel FSM

Hướng dẫn chạy benchmark đầy đủ trên server. Toàn bộ dataset benchmark
*không* nằm trong git (do kích thước hoặc do quyết định trong validation
log "manual download"). Bạn tự chuẩn bị theo các bước dưới đây.

## 1. Cài đặt môi trường

```bash
git clone https://github.com/PhuocSang07/parallel-fsm-gspan-cgspan-tkg.git
cd parallel-fsm-gspan-cgspan-tkg
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .\.venv\Scripts\activate         # Windows PowerShell
pip install matplotlib pandas
```

Không có thêm dependency. Project dùng stdlib `multiprocessing`.

## 2. Chuẩn bị dataset

### 2.1. Dataset synthetic lớn (regenerate)

Các file `data/generated/large_g0100000_*`, `large_g0500000_*`,
`large_g1000000_*` (100k / 500k / 1M graphs) bị loại khỏi git vì quá lớn.
Tái tạo từ generator:

```bash
python -c "
from pathlib import Path
from src.synthetic.generate_graph_datasets import DatasetSpec, generate_dataset
from src.common.spmf_graph_io import write_spmf_graphs

out = Path('data/generated')
out.mkdir(parents=True, exist_ok=True)
for n in [100_000, 500_000, 1_000_000]:
    name = f'large_g{n:07d}_v10_e12_seed42'
    spec = DatasetSpec(name=name, graph_count=n, vertices_per_graph=10,
                       edges_per_graph=12, seed=42)
    write_spmf_graphs(out / f'{name}.txt', generate_dataset(spec))
    print(f'wrote {name}.txt')
"
```

Seed=42 và các tham số khác trùng với phiên bản trong git nên dataset
deterministic.

### 2.2. Dataset SPMF thật (manual download)

Truy cập:
<https://www.philippe-fournier-viger.com/spmf/index.php?link=datasets.php>

Tải về (tìm trong section "Graph dataset"):

| Dataset       | File trên SPMF                                 | Lưu vào                                       |
|---------------|-----------------------------------------------|-----------------------------------------------|
| Chemical_340  | `Chemical_340.txt` (gz hoặc plain text)       | `data/spmf/Chemical_340.txt`                  |
| Compound_422  | `Compound_422.txt`                            | `data/spmf/Compound_422.txt`                  |
| NCI-H23       | `NCI-H23.txt`                                 | `data/spmf/NCI-H23.txt`                       |

Định dạng SPMF gồm các dòng:

```
t # <graph_id>
v <vertex_id> <vertex_label>
v <vertex_id> <vertex_label>
...
e <src_id> <dst_id> <edge_label>
e <src_id> <dst_id> <edge_label>
...
```

Nếu file tải về có header text phụ (ví dụ `t # -1` cuối file để báo kết
thúc, hoặc dòng comment), `parse_spmf_graphs` trong `src/common/spmf_io.py`
chấp nhận khoảng trống và bỏ qua. Nếu format khác (ví dụ DIMACS `.gph`),
viết thêm adapter trước khi dùng.

Sanity check:

```bash
python -c "
from src.common.spmf_io import load_spmf_graphs
for name in ['Chemical_340', 'Compound_422', 'NCI-H23']:
    g = load_spmf_graphs(f'data/spmf/{name}.txt')
    print(name, '|', len(g), 'graphs |',
          sum(x.num_vertices() for x in g)/len(g), 'avg v |',
          sum(x.num_edges()    for x in g)/len(g), 'avg e')
"
```

Output dự kiến: số graph nằm trong tên (340, 422, …), avg vertices &
edges hợp lý cho chemical compound (vài chục).

## 3. Correctness gate (bắt buộc trước benchmark)

```bash
python -m src.experiments.verify_parallel_correctness          # full matrix
# hoặc
python -m src.experiments.verify_parallel_correctness --quick  # subset (vài phút)
```

Phải exit code 0 với tổng "0 failures". Nếu fail, **không** chạy benchmark
— báo lại để fix trước.

## 4. Chạy benchmark sweep

### 4.1. Cấu hình sweep

Mở `src/experiments/run_parallel_benchmarks.py`, sửa các constant ở đầu
file để phù hợp với mục tiêu báo cáo:

```python
DATASETS = [
    ("synth_100",    "data/generated/synth_g100_v10_e12_seed42.txt"),
    ("synth_300",    "data/generated/synth_g300_v10_e12_seed42.txt"),
    ("large_1k",     "data/generated/large_g01000_v10_e12_seed42.txt"),
    ("large_5k",     "data/generated/large_g05000_v10_e12_seed42.txt"),
    # Thêm khi đã regenerate hoặc download:
    # ("large_100k",  "data/generated/large_g0100000_v10_e12_seed42.txt"),
    # ("large_500k",  "data/generated/large_g0500000_v10_e12_seed42.txt"),
]
# SPMF được tự thêm vào DATASETS ở dòng `for spmf_name in (...)` — không cần sửa.

MINSUP_RATIOS    = [0.15, 0.20]          # thêm 0.05, 0.10 nếu muốn stress
WORKERS_SWEEP    = [1, 2, 4, 8, 16]      # tăng tới số core của server
MAX_EDGES        = 5                     # đào sâu hơn → đường cong rõ hơn
TKG_K            = 10
RUNS_PER_CONFIG  = 3                     # giữ 3 (median); 5 nếu muốn paper-grade
```

**Khuyến nghị cho server đa core:**

- Server 16 core: `WORKERS_SWEEP = [1, 2, 4, 8, 16]`.
- `MAX_EDGES = 5` để runtime sequential đủ lớn (>1 s) — dưới ngưỡng đó
  overhead `spawn` áp đảo, đường cong speedup không có ý nghĩa.
- Bắt đầu với dataset trung bình (5k–50k graphs), rồi mở rộng sang 100k+
  khi đã đảm bảo runtime hợp lý.

### 4.2. Chạy

```bash
python -m src.experiments.run_parallel_benchmarks
```

Script **resumable**: nếu bị ngắt, chạy lại sẽ skip các config đã có
trong `results/benchmarks/parallel_summary.csv`. Muốn chạy lại từ đầu thì
xóa hoặc rename file CSV đó.

Mỗi config in 1 dòng tiến trình. Tổng thời gian tùy cấu hình; với matrix
mặc định trên dataset nhỏ + 4 workers + 3 runs/config, khoảng 10–30 phút.
Mở rộng sang `large_100k` × 16 workers × max_edges=5 có thể vài giờ.

### 4.3. Output

- `results/benchmarks/parallel_summary.csv` — bảng số liệu raw.
- `results/figures/parallel_speedup_<dataset>.png` — speedup vs workers,
  một biểu đồ mỗi dataset, đường mỗi (algo × strategy).
- `results/figures/parallel_scalability_<algo>.png` — runtime vs |DB|,
  ba đường (seq, task @ 4 workers, data @ 4 workers).
- `results/figures/parallel_strategy_compare.png` — bar chart best
  speedup theo (algo × strategy).

## 5. Đọc kết quả & viết báo cáo

Mở `docs/parallel-fsm-report-appendix.md` — section 5 ("Results — Honest
Analysis Template") là khung phân tích. Điền số liệu từ CSV vào đó. Các
quan sát đã được lock trong validation log:

- gSpan task-parallel: speedup tốt nhất, gần-tuyến tính tới số physical core.
- gSpan data-parallel: chậm hơn task vì re-verification overhead.
- cgSpan parallel: trên DB nhỏ/dày *có thể chậm hơn* sequential cgSpan
  (mất CGHT pruning). Trên DB lớn nơi mining thống trị → parallel thắng.
- TKG parallel: speedup thấp nhất. Brute-force minsup_floor=1 mining
  nhiều candidate hơn sequential TKG có dynamic threshold. Đây là kết
  quả lý thuyết — viết minh bạch, không chữa cháy.
- `multiprocessing.Pool` + `spawn` overhead: ở scale nhỏ (sequential dưới
  100 ms) parallel chậm hơn sequential 10–100×. Hiển thị break-even
  point trên biểu đồ scalability.

## 6. Troubleshooting

| Triệu chứng | Nguyên nhân | Cách xử lý |
|------------|-------------|-----------|
| `RuntimeError: Worker DB not initialised` | Gọi `get_worker_db()` ngoài context Pool | Đặt entrypoint trong `if __name__ == "__main__":` (đã có sẵn trong các script) |
| Out of memory khi 1M graphs × 8 workers | `spawn` copy DB cho mỗi worker | Giảm `WORKERS_SWEEP` cho dataset lớn, hoặc giảm dataset |
| Parallel CHẬM hơn sequential vài lần ở dataset nhỏ | Spawn / pickle overhead chiếm hết | Đúng kỳ vọng — chạy dataset lớn hơn để vượt break-even |
| Correctness verify fail trên dataset SPMF mới | Format khác nhỏ (vertex label dạng số vs string) | Mở dataset, kiểm tra header; convert label sang string nếu cần |
| cgSpan parallel chậm hơn cgSpan seq | Đã document (mất CGHT pruning) | Báo cáo trung thực; trên DB lớn parallel sẽ thắng |

## 7. Quy trình rút gọn (TL;DR)

```bash
# 1. Setup
python -m venv .venv && source .venv/bin/activate
pip install matplotlib pandas

# 2. Dataset
# - Regenerate synthetic lớn (nếu cần) bằng snippet ở §2.1
# - Tải SPMF datasets thủ công vào data/spmf/

# 3. Correctness (bắt buộc)
python -m src.experiments.verify_parallel_correctness

# 4. Benchmark
python -m src.experiments.run_parallel_benchmarks

# 5. Báo cáo
# - CSV   : results/benchmarks/parallel_summary.csv
# - Charts: results/figures/parallel_*.png
# - Khung phân tích: docs/parallel-fsm-report-appendix.md §5
```
