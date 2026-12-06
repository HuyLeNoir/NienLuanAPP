# Kế Hoạch Triển Khai Multimodal Scoring & Evidence Filtering Cho RAG

## Goal Description
Hiện tại, [`rag_service.py`](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/backend/app/services/rag_service.py) đang đọc toàn bộ tín hiệu thô từ `metadata.json` (bao gồm cả các nhãn audio/visual lệch nhau, các concept vượt ngưỡng nhưng thuộc thể loại khác, và các object/trang phục nhận diện nhầm). Điều này khiến bước truy xuất VectorDB và câu trả lời của Gemini dễ bị **hallucination** bởi các concept/object không thực sự thuộc về video người dùng gửi.

Kế hoạch này bổ sung một tầng **Multimodal Scoring & Evidence Filtering** nằm giữa `ai_pipeline` và `rag_service` theo đúng kiến trúc đã đề xuất:
1. **Candidate Generation**:
   - `Audio classifier` sinh Top-K candidates và cung cấp `audio_score` cho từng class.
   - `Visual classifier` sinh Top-K candidates (chỉ dùng để mở rộng tập ứng viên, không đưa xác suất trực tiếp vào fusion).
   - **Candidate Union**: Hợp nhất tập class ứng viên từ Audio Top-K và Visual Top-K sau khi chuẩn hóa tên nhãn về tập chuẩn 6 class (`VISUAL_LABELS`).
2. **Scoring Matrix (6 classes × 14 concepts & Objects)**:
   - Thiết kế ma trận trọng số tương thích giữa 6 loại hình nghệ thuật với 14 visual concepts (`VC01`–`VC14`) và toàn bộ nhãn object/trang phục/đạo cụ (`OBJECT_DISPLAY_NAMES`).
3. **Visual Evidence Score & Weighted Fusion**:
   - Tính `visual_score` từ ma trận dựa trên **positive concepts** và **objects thực tế xuất hiện trong video**.
   - Kết hợp `final_score = 0.5 * audio_score + 0.5 * visual_score`.
4. **Final Ranking, Evidence Trace & `rag_metadata.json`**:
   - Chọn nhãn cuối cùng (`final_label`), lọc chỉ giữ lại các positive concepts và objects thực sự **support** cho `final_label` trong ma trận.
   - Lưu kết quả ra file riêng `backend/processed/<video_id>/rag_metadata.json` để làm đầu vào cho RAG, tách biệt hoàn toàn và không bị ghi đè bởi `metadata.json` raw ban đầu.

```mermaid
flowchart TD
    V["Input Video"] --> AC["Audio Classifier (Top-K + Scores)"]
    V --> VC["Visual Classifier (Top-K Candidates)"]
    V --> CO["Concept Classifier (Positive VC01..VC14)"]
    V --> OD["Object Detector (Clothing & Instruments)"]

    AC --> CU["Candidate Union (Canonical 6 Classes)"]
    VC --> CU

    CO --> VS["Visual Evidence Score (Matrix 6x14 + 6xObjects)"]
    OD --> VS

    AC --> FUS["Weighted Fusion (0.5 Audio + 0.5 Visual)"]
    CU --> FUS
    VS --> FUS

    FUS --> RANK["Final Label + Ranking"]
    RANK --> TRACE["Evidence Filter (Keep only supported Concepts & Objects)"]
    TRACE --> RAGMETA["Save rag_metadata.json"]
    RAGMETA --> RAG["CulturalRAGService (Grounded Prompt & Retrieval)"]
```

---

## User Review Required

> [!IMPORTANT]
> **1. Chuẩn hóa tên nhãn giữa Audio và Visual**:
> Qua kiểm tra `metadata.json` thực tế, model Audio có thể xuất ra nhãn lệch chính tả/biến thể so với `VISUAL_LABELS`, cụ thể:
> - `CongChienTayNguyen` (Audio) ↔ `CongChiengTayNguyen` (Canonical)
> - `HatXoanPhuTho` (Audio) ↔ `HatXoan` (Canonical)
> - `QuanHo` (alias) ↔ `QuanHoBacNinh` (Canonical)
> - Object có typo `ttrangphuc_nuhatxoan` ↔ `trangphuc_nuhatxoan`, và alias `ti_ba` ↔ `dan_ty_ba`, `dan_co` ↔ `dan_nhi`.
> Kế hoạch sẽ bổ sung bảng ánh xạ chuẩn hóa (`CANONICAL_LABEL_ALIASES`, `CANONICAL_OBJECT_ALIASES`) trong `shared_interface.py` để Candidate Union và Ma trận khớp chính xác 100%.

> [!IMPORTANT]
> **2. Cơ chế lưu `rag_metadata.json` tách biệt**:
> Thay vì ghi đè hoặc nhồi vào `metadata.json` raw, hệ thống sẽ lưu file `backend/processed/<video_id>/rag_metadata.json`.
> - `metadata.json` giữ nguyên raw output phục vụ frontend (`EvidenceGallery.tsx`) và debug.
> - `rag_metadata.json` là đầu vào chuẩn cho `rag_service.py` (nếu video cũ chưa có `rag_metadata.json`, `rag_service` sẽ tự tính và lưu bổ sung từ `metadata.json`).

---

## Quyết Định Đã Chốt
- **Candidate Union**: Lấy `top_k_audio = 2` và `top_k_visual = 2`, sau đó hợp nhất (union) tập candidate.
- **Lưu trữ tách biệt**: Lưu kết quả scoring & evidence đã lọc vào `backend/processed/<video_id>/rag_metadata.json`, tách biệt hoàn toàn với `metadata.json` raw ban đầu.
- **Chuyển RAG pipeline sang `rag_metadata.json`**: `chat.py` và `rag_service.py` ưu tiên đọc `rag_metadata.json` (tự động sinh từ `metadata.json` nếu video cũ chưa có file này) và dùng `rag_metadata` làm đầu vào chính cho truy xuất VectorDB lẫn prompt Gemini.
- **Visual Score**: Kết hợp `0.5 * concept_score + 0.5 * object_score` (tự động dùng nhánh còn lại nếu một trong hai nhánh không có tín hiệu).

---

## Proposed Changes

### 1. Shared Interfaces & Canonical Aliases
#### [MODIFY] [shared_interface.py](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/backend/app/schemas/shared_interface.py)
Khai báo đầy đủ TypedDict dùng chung giữa `ai_pipeline`, `scoring_service` và `rag_service`:
- Thêm `CANONICAL_LABEL_ALIASES: dict[str, str]` và hàm `normalize_art_label(label: str | None) -> str | None`.
- Thêm `CANONICAL_OBJECT_ALIASES: dict[str, str]` và hàm `normalize_object_label(label: str) -> str`.
- Thêm các TypedDict mới:
  - `CandidateScoreDetail(TypedDict)`: `label`, `display_name`, `from_audio`, `from_visual`, `audio_score`, `visual_score`, `concept_score`, `object_score`, `final_score`, `matched_concepts`, `matched_objects`.
  - `SupportedConceptEvidence(TypedDict)`: `concept_id`, `concept_name`, `weight`, `prob`, `target_art`.
  - `SupportedObjectEvidence(TypedDict)`: `label`, `display_name`, `count`, `weight`.
  - `RAGMetadata(TypedDict)`: `video_id`, `final_label`, `final_display`, `final_score`, `weights` (`audio`, `visual`), `candidate_union`, `rankings` (`list[CandidateScoreDetail]`), `supported_concepts` (`list[SupportedConceptEvidence]`), `supported_objects` (`list[SupportedObjectEvidence]`), `filtered_out_concepts` (`list[str]`), `filtered_out_objects` (`list[str]`), `generated_at`.

---

### 2. Scoring Matrix & Evidence Scoring Service
#### [NEW] [scoring_service.py](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/backend/app/services/scoring_service.py)

#### Thiết kế Ma trận cho điểm
Mức trọng số đề xuất trên thang `[0.0, 1.0]`:
- `1.0`: **Đặc trưng cốt lõi / nhận diện mạnh** (exclusive hoặc rất đặc trưng cho thể loại).
- `0.5`: **Đặc trưng phụ / có xuất hiện chung** với một số thể loại khác.
- `0.0`: **Không thuộc về / không liên quan**.

**A. Ma trận 6 Classes × 14 Concepts (`CONCEPT_SCORE_MATRIX`)** (dựa trên [`concept_vocab.json`](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/backend/weights/concept_vocab.json)):

| Concept ID | Mô tả ngắn | DonCaTaiTu | HatXoan | NhaNhacCungDinhHue | CongChiengTayNguyen | QuanHoBacNinh | CaTru |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `VC01` | Bối cảnh hoàng tộc Huế | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 |
| `VC02` | Bên ngoài Đền thờ, Sân Đình | 0.0 | **0.8** | 0.0 | 0.0 | **0.8** | 0.0 |
| `VC03` | Nhà gian / Kiến trúc Tây Nguyên | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 |
| `VC04` | Không gian âm nhạc nhỏ (sập gụ, bàn trà) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** |
| `VC05` | Sân khấu đờn ca tài tử | **1.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `VC06` | Dàn nhạc công cung đình | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 |
| `VC07` | Lễ hội cồng chiêng | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 |
| `VC08` | Cặp liền anh - liền chị | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 |
| `VC09` | Nhóm hát Ca Trù (3 người, thảm tre) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** |
| `VC10` | Nhóm nghệ sĩ Đờn ca tài tử (sân vườn) | **1.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `VC11` | Múa hát Xoan (nữ áo dài tối, khăn đen) | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 | 0.0 |
| `VC12` | Dàn vũ công cung đình (quạt/đèn lồng) | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 |
| `VC13` | Biểu diễn trên thuyền rồng | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 |
| `VC14` | Trong Đền thờ (trụ cột tròn lớn) | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 | 0.0 |

**B. Ma trận 6 Classes × Objects (Trang phục, Nhạc cụ, Đạo cụ) (`OBJECT_SCORE_MATRIX`)** (dựa trên [`objects_va_nghe_thuat.md`](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/backend/knowledge_base/objects_va_nghe_thuat.md)):

| Object Label (Canonical) | Tên hiển thị | DonCaTaiTu | HatXoan | NhaNhacCungDinhHue | CongChiengTayNguyen | QuanHoBacNinh | CaTru |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `trangphuc_aobaba` | Áo bà ba | **1.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `guitar` | Guitar phím lõm | **1.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `dan_sen` | Đàn sến | **1.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `dan_tranh` | Đàn tranh | **0.8** | 0.0 | **0.5** | 0.0 | **0.4** | 0.0 |
| `dan_ty_ba` *(+ `ti_ba`)* | Đàn tỳ bà | **0.7** | 0.0 | **0.8** | 0.0 | 0.0 | 0.0 |
| `dan_nguyet` | Đàn nguyệt / kìm | **0.7** | 0.0 | **0.6** | 0.0 | **0.5** | 0.0 |
| `dan_co` *(+ `dan_nhi`)* | Đàn cò / nhị | **0.7** | 0.0 | **0.6** | 0.0 | **0.4** | 0.0 |
| `dan_bau` | Đàn bầu | **0.7** | 0.0 | 0.0 | 0.0 | **0.5** | 0.0 |
| `sao` | Sáo trúc | **0.5** | 0.0 | **0.5** | 0.0 | **0.5** | 0.0 |
| `ao_dai` | Áo dài | **0.5** | **0.5** | 0.0 | 0.0 | **0.4** | **0.5** |
| `trangphuc_cungdinh_nam` | Trang phục cung đình nam | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 |
| `trangphuc_cungdinh_nam_2` | Trang phục cung đình | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 |
| `trangphuc_cungdinh_vucong` | Trang phục vũ công cung đình | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 |
| `trangphuc_cungdinh_vucong_2` | Trang phục vũ công cung đình | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 |
| `den_long` | Đèn lồng | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 |
| `ken` | Kèn bóp / kèn bầu | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 |
| `sinh_tien` | Sinh tiền | **0.4** | 0.0 | **0.8** | 0.0 | 0.0 | 0.0 |
| `fan` | Quạt giấy | 0.0 | **0.5** | **0.7** | 0.0 | **0.7** | 0.0 |
| `trangphuc_quanho_nu` | Trang phục quan họ (Nữ) | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 |
| `trangphuc_quanho_nam` | Trang phục quan họ (Nam) | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 |
| `non_quai_thau` | Nón quai thao | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 |
| `ao_tu_than` | Áo tứ thân | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 |
| `ao_ngu_than` | Áo ngũ thân | 0.0 | 0.0 | 0.0 | 0.0 | **0.8** | **0.6** |
| `cong_chieng` | Cồng chiêng | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 |
| `trangphuc_taynguyen` | Trang phục thổ cẩm Tây Nguyên | 0.0 | 0.0 | 0.0 | **1.0** | 0.0 | 0.0 |
| `trangphuc_namhatxoan` *(+ `trangphuc_namhatxoan2`)* | Trang phục nam hát Xoan | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 | 0.0 |
| `trangphuc_nuhatxoan` *(+ `ttrangphuc_nuhatxoan`)* | Trang phục nữ hát Xoan | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 | 0.0 |
| `trong_quan` | Trống quân | 0.0 | **1.0** | 0.0 | 0.0 | 0.0 | 0.0 |
| `trong` | Trống | 0.0 | **0.6** | **0.6** | **0.5** | 0.0 | **0.6** |
| `dan_day` | Đàn đáy | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **1.0** |
| `phach` | Phách | 0.0 | **0.5** | 0.0 | 0.0 | 0.0 | **0.9** |

#### Công thức tính điểm (trong `scoring_service.py`)
1. **Candidate Union**:
   - `audio_candidates`: Top-`k_audio` (mặc định `2`) từ `audio.result` (sau khi normalize label).
   - `visual_candidates`: Top-`k_visual` (mặc định `2`) từ `visual_classifier.mean_preds`.
   - `candidate_union = unique(audio_candidates ∪ visual_candidates)`.
2. **Audio Score**:
   - `audio_score(c)` = xác suất của class `c` từ `audio.result` (trong `[0.0, 1.0]`).
3. **Visual Evidence Score (`visual_score(c)`)**:
   - **Concept score**: Với tập `positive_concepts = concepts.positive_prediction`:
     - Lấy trọng số `w_vc = CONCEPT_SCORE_MATRIX[c].get(cid, 0.0)`.
     - Nếu có `positive_concepts`: `concept_score(c) = min(1.0, sum(w_vc) / max(1.0, min(len(positive_concepts), 2)))` (hoặc chuẩn hóa theo số positive concept để đạt `1.0` khi có từ 2 concept đặc trưng khớp hoặc 1 concept khớp 100% khi chỉ có 1 positive concept).
     - Nếu `positive_concepts` rỗng: `concept_score(c) = 0.0`.
   - **Object score**: Với tập `detected_objects` (`counts[obj] > 0`, đã normalize alias và gộp count):
     - Lấy trọng số `w_obj = OBJECT_SCORE_MATRIX[c].get(obj, 0.0)`.
     - Kết hợp presence với mức độ xuất hiện nhẹ: `presence_factor = min(1.0, count / max(1, frames_analyzed * 0.2))` (nếu xuất hiện ít nhất ~20% số frame thì đạt factor 1.0, hoặc đơn giản `1.0` nếu `count > 0`).
     - `object_score(c) = min(1.0, sum(w_obj * presence_factor) / max(1.0, min(len(detected_objects), 2)))`.
   - **Tổng hợp `visual_score(c)`**:
     - Nếu có cả positive concept và detected object: `visual_score(c) = 0.5 * concept_score(c) + 0.5 * object_score(c)`.
     - Nếu chỉ có concept (không detect được object): `visual_score(c) = concept_score(c)`.
     - Nếu chỉ có object (không có positive concept): `visual_score(c) = object_score(c)`.
     - Nếu cả hai đều rỗng: `visual_score(c) = 0.0`.
4. **Weighted Fusion & Ranking**:
   - `final_score(c) = w_audio * audio_score(c) + w_visual * visual_score(c)` (với `w_audio = 0.5`, `w_visual = 0.5`).
   - Sắp xếp giảm dần theo `final_score(c)` (tie-break theo `audio_score(c)`). Nhãn đứng đầu là `final_label`.
5. **Evidence Trace & Filtering**:
   - `supported_concepts`: chỉ giữ các `cid` trong `positive_prediction` có `CONCEPT_SCORE_MATRIX[final_label].get(cid, 0.0) > 0`.
   - `supported_objects`: chỉ giữ các `obj` trong `detected_objects` có `OBJECT_SCORE_MATRIX[final_label].get(obj, 0.0) > 0`.
   - Ghi lại `filtered_out_concepts` và `filtered_out_objects` để dễ kiểm chứng (auditability) tại sao các tín hiệu nhiễu bị loại.

---

### 3. Tích hợp Pipeline & Persisted `rag_metadata.json`
#### [MODIFY] [ai_pipeline.py](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/backend/app/services/ai_pipeline.py)
- Trong `VideoInferencePipeline.analyze()`:
  - Sau khi ghi `metadata.json` raw, gọi `build_and_save_rag_metadata(metadata, output_dir=base_dir / safe_vid)` để tạo và lưu `rag_metadata.json` song song với `metadata.json`.
  - Không thay đổi cấu trúc `metadata.json` và `PipelineAnalysisResult` trả về để đảm bảo tương thích ngược với frontend hiện tại.

#### [MODIFY] [video.py](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/backend/app/routes/video.py)
- Trong `POST /api/videos/{video_id}/analyze` khi hit cache (`cached=True`): nếu `rag_metadata.json` chưa tồn tại, tự động sinh và lưu `rag_metadata.json` từ `metadata.json`.
- Thêm endpoint `GET /api/videos/{video_id}/processed/rag-metadata` (tùy chọn tiện ích kiểm tra/debug `rag_metadata.json`).

#### [MODIFY] [video_service.py](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/backend/app/services/video_service.py)
- Thêm helper `load_rag_metadata(video_id: str) -> tuple[Path, RAGMetadata]`: đọc `backend/processed/<video_id>/rag_metadata.json`; nếu chưa tồn tại (ví dụ video phân tích trước khi nâng cấp), tự động đọc `metadata.json`, gọi `build_and_save_rag_metadata(...)` để tạo `rag_metadata.json` rồi trả về.

#### [MODIFY] [chat.py](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/backend/app/routes/chat.py)
- Trong `/api/videos/{video_id}/insight` và `/api/videos/{video_id}/chat`: gọi `load_rag_metadata(video_id)` để lấy `rag_metadata` mới và truyền trực tiếp vào `rag_service.generate_video_insight(...)` / `rag_service.chat_about_video(...)`.
- Lưu cache `cultural_insight` vào `rag_metadata.json` (hoặc đồng bộ đọc từ `rag_metadata.json`) để không ghi đè `metadata.json` raw.

---

### 4. Cập nhật RAG Service sử dụng `rag_metadata.json`
#### [MODIFY] [rag_service.py](file:///c:/Users/lenovoo/Documents/APP/NienLuanAPP/backend/app/services/rag_service.py)
- Cập nhật `SYSTEM_INSTRUCTION`:
  - Bỏ câu lưu ý "chưa áp dụng bước bỏ phiếu hợp nhất cuối cùng"; thay bằng chỉ dẫn bám sát **Nhãn thể loại đã hợp nhất (`final_label`)** và **chỉ sử dụng các bằng chứng đã được kiểm chứng (`supported_concepts`, `supported_objects`)**.
- Cập nhật `summarize_video_evidence(rag_metadata: RAGMetadata)`:
  - Chuyển sang nhận `RAGMetadata` làm đầu vào chính (hỗ trợ fallback nếu test/caller truyền `PersistedVideoMetadata` cũ bằng cách tự gọi `score_and_filter_metadata` trong bộ nhớ).
  - Dựng `[NGỮ CẢNH VIDEO]` và `retrieval_seed` chỉ từ `final_label`, `final_score`, `audio_score`, `visual_score`, `supported_concepts`, `supported_objects`.
  - Các `filtered_out_concepts` và `filtered_out_objects` **không được đưa vào prompt hoặc retrieval query**, triệt tiêu nguồn gây hallucination.
- Trong `generate_video_insight` và `chat_about_video`: nhận `rag_metadata: RAGMetadata`, dùng `format_art_name(final_label)` cho `retrieval_query = f"{question} ({final_display})"`.

---

## Verification Plan

### Automated Tests
1. Thêm unit tests mới trong `backend/tests/test_scoring_service.py`:
   - Kiểm tra chuẩn hóa nhãn Audio (`CongChienTayNguyen` → `CongChiengTayNguyen`, `HatXoanPhuTho` → `HatXoan`) và Object alias (`ttrangphuc_nuhatxoan`, `ti_ba`, `dan_co`).
   - Kiểm tra trường hợp **Audio & Visual bất đồng** nhưng positive concept + object ủng hộ đúng class → `visual_score` giúp đảo/khẳng định đúng `final_label` với trọng số `0.5 / 0.5`.
   - Kiểm tra **lọc nhiễu (Anti-hallucination)**: Video *Nhã nhạc cung đình Huế* có lẫn concept `VC08` (Quan họ) và object `dan_day` (Ca trù) → `supported_concepts` & `supported_objects` trong `rag_metadata.json` phải loại bỏ `VC08` và `dan_day`, đồng thời ghi nhận chúng vào `filtered_out_*`.
   - Kiểm tra trường hợp video không có object hoặc không có positive concept.
2. Cập nhật / bổ sung test trong `backend/tests/test_rag_service.py`:
   - Kiểm tra `summarize_video_evidence` với `rag_metadata` không chứa concept/object bị lọc trong `summary_text` và `retrieval_seed`.
3. Chạy toàn bộ test suite backend bằng pytest:
   ```powershell
   backend\venv\Scripts\python.exe -m pytest backend\tests -v
   ```

### Manual Verification
1. Kiểm tra trên các `metadata.json` có sẵn trong `backend/processed/` (ví dụ `0a6f0c6f-739d-42a3-bfdf-c35661dc3bad`) để đối chiếu `rag_metadata.json` sinh ra có đúng `final_label` và bằng chứng sạch hay không.
2. Gọi API `POST /api/videos/{video_id}/chat` và `POST /api/videos/{video_id}/insight` trên một video có tín hiệu nhiễu để xác nhận câu trả lời RAG không nhắc tới concept/object không thuộc về video.
