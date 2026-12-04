"use client";

import React, { useState, useEffect, useCallback, useMemo } from "react";
import {
    Maximize2,
    X,
    ChevronLeft,
    ChevronRight,
    Sparkles,
    Tag,
    Layers,
    Info,
    Shirt,
    Music,
    Volume2,
} from "lucide-react";
import { VideoAnalysisResult, FrameItem, DetectionItem, getProcessedImageUrl } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

interface EvidenceGalleryProps {
    analysis: VideoAnalysisResult;
    videoId?: string;
}

// Thống kê từng đối tượng nhận diện
interface DetectedClassStats {
    className: string;
    displayName: string;
    type: "clothing" | "objects" | "mixed";
    frameCount: number; // Số frame chứa đối tượng này
    frameIndices: Set<number>; // Tập hợp index của frame chứa đối tượng
    totalOccurrences: number; // Tổng số lượt xuất hiện
    maxConfidence: number;
}

// Từ điển hiển thị tên tiếng Việt thân thiện cho các nhãn nhận diện Roboflow
const LABEL_NAME_MAP: Record<string, string> = {
    // Đạo cụ & Phụ kiện
    den_long: "Đèn lồng",
    fan: "Quạt giấy",
    non_quai_thau: "Nón quai thao",
    // Trang phục
    trangphuc_aobaba: "Áo bà ba",
    trangphuc_cungdinh_nam: "Trang phục cung đình (Nam)",
    trangphuc_cungdinh_nam_2: "Trang phục cung đình (Nam 2)",
    trangphuc_cungdinh_vucong: "Trang phục vũ công cung đình",
    trangphuc_cungdinh_vucong_2: "Trang phục vũ công cung đình 2",
    trangphuc_namhatxoan: "Trang phục nam hát xoan",
    trangphuc_quanho_nu: "Trang phục quan họ (Nữ)",
    trangphuc_quanho_nam: "Trang phục quan họ (Nam)",
    trangphuc_taynguyen: "Trang phục Tây Nguyên",
    ao_tu_than: "Áo tứ thân",
    ao_dai: "Áo dài",
    ao_ngu_than: "Áo ngũ thân",
    // Nhạc cụ
    cong_chieng: "Cồng chiêng",
    dan_bau: "Đàn bầu",
    dan_co: "Đàn cò (nhị)",
    dan_nhi: "Đàn nhị",
    dan_day: "Đàn đáy",
    dan_nguyet: "Đàn nguyệt",
    dan_sen: "Đàn sến",
    dan_tranh: "Đàn tranh",
    dan_ty_ba: "Đàn tỳ bà",
    ti_ba: "Đàn tỳ bà",
    guitar: "Đàn Guitar",
    trong: "Trống",
    trong_quan: "Trống quân",
    ken: "Kèn",
    sao: "Sáo",
    phach: "Phách",
    sinh_tien: "Sinh tiền",
};

// Từ điển tên tiếng Việt cho các thể loại âm thanh
const AUDIO_LABEL_MAP: Record<string, string> = {
    CongChiengTayNguyen: "Cồng chiêng Tây Nguyên",
    NhaNhacCungDinhHue: "Nhã nhạc cung đình Huế",
    QuanHoBacNinh: "Quan họ Bắc Ninh",
    QuanHo: "Quan họ Bắc Ninh",
    DonCaTaiTu: "Đờn ca tài tử",
    HatXoanPhuTho: "Hát Xoan Phú Thọ",
    HatXoan: "Hát Xoan",
    CaTru: "Ca trù",
};

// Từ điển 14 khái niệm nghệ thuật (DINOv2 Concept Vocabulary)
interface ConceptVocabItem {
    concept_id: string;
    concept_name: string;
    visual_description: string;
    target_art: string;
}

const CONCEPT_VOCAB_MAP: Record<string, ConceptVocabItem> = {
    VC01: {
        concept_id: "VC01",
        concept_name: "Bối cảnh hoàng tộc Huế",
        visual_description:
            "Kiến trúc hoàng gia (cột son thếp vàng, ngói lưu ly, thềm điện Đại Nội, tường gạch đỏ/vàng cổ kính).",
        target_art: "Nhã nhạc cung đình Huế",
    },
    VC02: {
        concept_id: "VC02",
        concept_name: "Bên ngoài Đền thờ, Sân Đình",
        visual_description:
            "Sân đình làng lát gạch đỏ, bậc thềm gian điện đền miếu, cổng chùa làm hậu cảnh.",
        target_art: "Hát Xoan hoặc Quan Họ",
    },
    VC03: {
        concept_id: "VC03",
        concept_name: "Nhà gian",
        visual_description:
            "Không gian kiến trúc buôn làng với cột gỗ lớn, sàn gỗ mộc mạc hoặc mái tranh/lá cao vút đặc trưng.",
        target_art: "Cồng chiêng Tây Nguyên",
    },
    VC04: {
        concept_id: "VC04",
        concept_name: "Không gian âm nhạc nhỏ",
        visual_description:
            "Không gian trong nhà hẹp, nội thất gỗ mộc mạc (sập gụ, bàn trà), khoảng cách người diễn và khán giả rất gần.",
        target_art: "Ca trù",
    },
    VC05: {
        concept_id: "VC05",
        concept_name: "Sân khấu đờn ca tài tử",
        visual_description:
            "Nghệ sĩ đứng hát trên sân khấu nhỏ, ánh sáng hoặc phông nền biểu diễn có tổ chức.",
        target_art: "Đờn ca tài tử",
    },
    VC06: {
        concept_id: "VC06",
        concept_name: "Dàn nhạc công",
        visual_description:
            "Nhóm nhạc công từ 5 người trở lên, trang phục đồng bộ, ngồi hàng ngang thẳng tắp hướng mặt theo quy chuẩn.",
        target_art: "Nhã nhạc cung đình Huế",
    },
    VC07: {
        concept_id: "VC07",
        concept_name: "Lễ hội cồng chiêng",
        visual_description:
            "Nhóm người biểu diễn âm nhạc hoặc múa tập thể, sử dụng cồng hoặc chiêng quanh sân buôn làng hoặc đống lửa.",
        target_art: "Cồng chiêng Tây Nguyên",
    },
    VC08: {
        concept_id: "VC08",
        concept_name: "Cặp liền anh - liền chị",
        visual_description: "Nhiều cặp đôi nam - nữ đứng cạnh nhau, nam có thể cầm ô che cho nữ.",
        target_art: "Quan họ Bắc Ninh",
    },
    VC09: {
        concept_id: "VC09",
        concept_name: "Nhóm hát Ca Trù",
        visual_description:
            "Nhóm nhỏ 3 người ngồi trên thảm tre (nữ ở giữa, 2 người hỗ trợ hai bên), có đàn đáy và phách.",
        target_art: "Ca trù",
    },
    VC10: {
        concept_id: "VC10",
        concept_name: "Nhóm nghệ sĩ đờn ca tài tử",
        visual_description:
            "Nhóm nghệ sĩ đứng hoặc ngồi cạnh nhau trong không gian sân vườn, nhà chồi sông nước, chơi nhạc cụ.",
        target_art: "Đờn ca tài tử",
    },
    VC11: {
        concept_id: "VC11",
        concept_name: "Múa hát xoan",
        visual_description:
            "Nhóm người nữ mặc áo dài tối màu, đeo khăn màu đen đứng theo hàng ngũ biểu diễn.",
        target_art: "Hát Xoan",
    },
    VC12: {
        concept_id: "VC12",
        concept_name: "Dàn vũ công cung đình",
        visual_description:
            "Nhóm vũ công đứng trước múa theo đội hình, trang phục cung đình lộng lẫy, tay cầm quạt hoặc đèn lồng.",
        target_art: "Nhã nhạc cung đình Huế",
    },
    VC13: {
        concept_id: "VC13",
        concept_name: "Biểu diễn trên thuyền rồng",
        visual_description:
            "Nhóm nam - nữ đứng trên thuyền rồng biểu diễn giữa hồ hoặc dòng sông quan họ.",
        target_art: "Quan họ Bắc Ninh",
    },
    VC14: {
        concept_id: "VC14",
        concept_name: "Trong Đền thờ",
        visual_description:
            "Khung cảnh bên trong đền thờ, đình cổ đặc trưng bởi các trụ cột tròn lớn trang nghiêm.",
        target_art: "Hát Xoan",
    },
};

export interface DisplayConcept {
    id: string;
    rawId: string;
    name: string;
    targetArt?: string;
    visualDescription?: string;
    confidence: number;
    isPositive: boolean;
}

function formatClassName(rawName: string): string {
    if (LABEL_NAME_MAP[rawName]) {
        return LABEL_NAME_MAP[rawName];
    }
    return rawName
        .split("_")
        .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
        .join(" ");
}

export function EvidenceGallery({ analysis, videoId: propVideoId }: EvidenceGalleryProps) {
    const videoId =
        propVideoId ||
        analysis?.video_id ||
        (analysis?.results as { video_id?: string })?.video_id ||
        "";

    // 1. TRÍCH XUẤT THÔNG TIN ÂM THANH (AUDIO CLASSIFICATION)
    const audioInfo = useMemo(() => {
        const res = (analysis?.results || {}) as Record<string, unknown>;
        const audio = res.audio as
            | {
                  predicted_class_name?: string;
                  confidence?: number;
                  predicted_class_index?: number;
              }
            | undefined;

        if (!audio?.predicted_class_name) return null;

        const rawName = audio.predicted_class_name;
        const displayName = AUDIO_LABEL_MAP[rawName] || formatClassName(rawName);
        const confidence = typeof audio.confidence === "number" ? audio.confidence : 0;

        return {
            rawName,
            displayName,
            confidence,
        };
    }, [analysis]);

    const visualInfo = useMemo(() => {
        const res = (analysis?.results || {}) as Record<string, unknown>;
        const visual = res.visual_classifier as
            | {
                  pred_label?: string;
                  confidence?: number;
              }
            | undefined;

        if (!visual?.pred_label) return null;

        return {
            displayName: AUDIO_LABEL_MAP[visual.pred_label] || formatClassName(visual.pred_label),
            confidence: typeof visual.confidence === "number" ? visual.confidence : 0,
        };
    }, [analysis]);

    // 2. TRÍCH XUẤT CÁC KHÁI NIỆM NGHỆ THUẬT (DINOv2 CONCEPTS)
    // Hỗ trợ cấu trúc backend mới: { positive_prediction: [...], topk_mean_score: [...], mean_score: [...] }
    // và fallback cấu trúc cũ: { predictions: [{ concept, confidence }] }
    const conceptPredictions = useMemo<DisplayConcept[]>(() => {
        const res = (analysis?.results || {}) as Record<string, unknown>;
        const conceptsRes = res.concepts as
            | {
                  positive_prediction?: string[];
                  topk_mean_score?: { concept_id: string; prob: number }[];
                  mean_score?: { concept_id: string; prob: number }[];
                  predictions?: { concept: string; confidence: number }[];
              }
            | undefined;

        if (!conceptsRes) return [];

        // Hỗ trợ cấu trúc backend mới: positive_prediction & topk_mean_score
        if (
            Array.isArray(conceptsRes.positive_prediction) ||
            Array.isArray(conceptsRes.topk_mean_score) ||
            Array.isArray(conceptsRes.mean_score)
        ) {
            const positiveSet = new Set<string>(conceptsRes.positive_prediction || []);
            const scoreMap = new Map<string, number>();

            (conceptsRes.topk_mean_score || conceptsRes.mean_score || []).forEach((item) => {
                if (item?.concept_id) {
                    scoreMap.set(item.concept_id, typeof item.prob === "number" ? item.prob : 0);
                }
            });

            // Nếu có positive_prediction, hiển thị các concept đạt ngưỡng này
            if (positiveSet.size > 0) {
                const list: DisplayConcept[] = [];
                positiveSet.forEach((cid) => {
                    const vocab = CONCEPT_VOCAB_MAP[cid];
                    const prob = scoreMap.get(cid) ?? 0.8;
                    list.push({
                        id: cid,
                        rawId: cid,
                        name: vocab?.concept_name || cid,
                        targetArt: vocab?.target_art,
                        visualDescription: vocab?.visual_description,
                        confidence: prob,
                        isPositive: true,
                    });
                });
                return list.sort((a, b) => b.confidence - a.confidence);
            }

            // Nếu positive_prediction rỗng (chưa vượt ngưỡng cao), hiển thị top concept có điểm số cao nhất
            if (
                Array.isArray(conceptsRes.topk_mean_score) &&
                conceptsRes.topk_mean_score.length > 0
            ) {
                const sorted = [...conceptsRes.topk_mean_score]
                    .filter((item) => item.prob >= 0.1)
                    .sort((a, b) => b.prob - a.prob)
                    .slice(0, 4);

                return sorted.map((item) => {
                    const vocab = CONCEPT_VOCAB_MAP[item.concept_id];
                    return {
                        id: item.concept_id,
                        rawId: item.concept_id,
                        name: vocab?.concept_name || item.concept_id,
                        targetArt: vocab?.target_art,
                        visualDescription: vocab?.visual_description,
                        confidence: item.prob,
                        isPositive: false,
                    };
                });
            }
        }

        // Fallback cấu trúc cũ
        if (Array.isArray(conceptsRes.predictions)) {
            return conceptsRes.predictions.map((p, idx) => {
                const raw = p.concept || "";
                const match = raw.match(/VC\d+/i);
                const cid = match ? match[0].toUpperCase() : "";
                const vocab = cid ? CONCEPT_VOCAB_MAP[cid] : undefined;

                return {
                    id: cid || `concept-${idx}`,
                    rawId: cid || raw,
                    name: vocab?.concept_name || raw,
                    targetArt: vocab?.target_art,
                    visualDescription: vocab?.visual_description,
                    confidence: p.confidence || 0,
                    isPositive: true,
                };
            });
        }

        return [];
    }, [analysis]);

    // 3. LẤY DANH SÁCH FRAME TỪ KẾT QUẢ PROCESSED (OBJECTS & CLOTHING)
    // Hỗ trợ cả res.objects và res.object (từ metadata.json lưu trữ)
    const frames = useMemo<FrameItem[]>(() => {
        const res = (analysis?.results || {}) as Record<string, unknown>;
        const objects = (res.objects || res.object) as
            | { frames?: FrameItem[]; frames_analyzed?: number }
            | undefined;

        if (Array.isArray(objects?.frames) && objects.frames.length > 0) {
            return objects.frames;
        }

        // Fallback nếu objects chỉ trả frames_analyzed
        if (typeof objects?.frames_analyzed === "number" && objects.frames_analyzed > 0) {
            return Array.from({ length: objects.frames_analyzed }, (_, index) => ({
                frame_index: index,
                image: `frames/frame_${String(index).padStart(6, "0")}.jpg`,
            }));
        }

        return [];
    }, [analysis]);

    // 4. THỐNG KÊ CÁC ĐỐI TƯỢNG PHÁT HIỆN ĐƯỢC VÀ SỐ FRAME CHỨA TỪNG ĐỐI TƯỢNG
    const detectedClassesStats = useMemo<DetectedClassStats[]>(() => {
        const statsMap = new Map<string, DetectedClassStats>();

        frames.forEach((frame) => {
            const frameIdx = frame.frame_index;

            // Trang phục (Clothing)
            frame.detections?.clothing?.forEach((det) => {
                const cls = det.class;
                if (!cls) return;

                if (!statsMap.has(cls)) {
                    statsMap.set(cls, {
                        className: cls,
                        displayName: formatClassName(cls),
                        type: "clothing",
                        frameCount: 0,
                        frameIndices: new Set<number>(),
                        totalOccurrences: 0,
                        maxConfidence: 0,
                    });
                }
                const item = statsMap.get(cls)!;
                item.frameIndices.add(frameIdx);
                item.totalOccurrences += 1;
                item.maxConfidence = Math.max(item.maxConfidence, det.confidence || 0);
            });

            // Nhạc cụ / Đạo cụ (Objects)
            frame.detections?.objects?.forEach((det) => {
                const cls = det.class;
                if (!cls) return;

                if (!statsMap.has(cls)) {
                    statsMap.set(cls, {
                        className: cls,
                        displayName: formatClassName(cls),
                        type: "objects",
                        frameCount: 0,
                        frameIndices: new Set<number>(),
                        totalOccurrences: 0,
                        maxConfidence: 0,
                    });
                } else if (statsMap.get(cls)!.type === "clothing") {
                    statsMap.get(cls)!.type = "mixed";
                }
                const item = statsMap.get(cls)!;
                item.frameIndices.add(frameIdx);
                item.totalOccurrences += 1;
                item.maxConfidence = Math.max(item.maxConfidence, det.confidence || 0);
            });
        });

        const list: DetectedClassStats[] = [];
        statsMap.forEach((val) => {
            val.frameCount = val.frameIndices.size;
            list.push(val);
        });

        // Sắp xếp: đối tượng xuất hiện ở nhiều frame nhất lên đầu
        return list.sort(
            (a, b) => b.frameCount - a.frameCount || b.totalOccurrences - a.totalOccurrences,
        );
    }, [frames]);

    // State bộ lọc và Modal
    const [selectedClassFilter, setSelectedClassFilter] = useState<string | null>(null);
    const [filterOnlyDetections, setFilterOnlyDetections] = useState(false);
    const [selectedFrameIndex, setSelectedFrameIndex] = useState<number | null>(null);

    // Tính số lượng detections cho từng frame
    const getFrameDetectionCount = useCallback((frame: FrameItem): number => {
        const clothing = frame.detections?.clothing?.length || 0;
        const objects = frame.detections?.objects?.length || 0;
        return clothing + objects;
    }, []);

    // Kiểm tra xem frame có chứa class đang lọc hay không
    const frameContainsClass = useCallback((frame: FrameItem, targetClass: string): boolean => {
        const hasCloth = frame.detections?.clothing?.some((d) => d.class === targetClass);
        const hasObj = frame.detections?.objects?.some((d) => d.class === targetClass);
        return Boolean(hasCloth || hasObj);
    }, []);

    // Danh sách frame hiển thị theo bộ lọc
    const displayedFrames = useMemo(() => {
        if (selectedClassFilter) {
            return frames.filter((f) => frameContainsClass(f, selectedClassFilter));
        }
        if (filterOnlyDetections) {
            return frames.filter((f) => getFrameDetectionCount(f) > 0);
        }
        return frames;
    }, [
        frames,
        selectedClassFilter,
        filterOnlyDetections,
        frameContainsClass,
        getFrameDetectionCount,
    ]);

    // Frame đang được phóng to trong Lightbox
    const activeFrame = useMemo(() => {
        if (selectedFrameIndex === null) return null;
        return displayedFrames[selectedFrameIndex] || null;
    }, [displayedFrames, selectedFrameIndex]);

    // Điều hướng Next / Prev trong Modal
    const handlePrev = useCallback(() => {
        if (selectedFrameIndex === null || displayedFrames.length === 0) return;
        setSelectedFrameIndex((prev) =>
            prev === null ? 0 : (prev - 1 + displayedFrames.length) % displayedFrames.length,
        );
    }, [selectedFrameIndex, displayedFrames.length]);

    const handleNext = useCallback(() => {
        if (selectedFrameIndex === null || displayedFrames.length === 0) return;
        setSelectedFrameIndex((prev) => (prev === null ? 0 : (prev + 1) % displayedFrames.length));
    }, [selectedFrameIndex, displayedFrames.length]);

    // Đóng khi ấn ESC và hỗ trợ phím mũi tên
    useEffect(() => {
        if (selectedFrameIndex === null) return;

        const handleKeyDown = (e: KeyboardEvent) => {
            if (e.key === "Escape") {
                setSelectedFrameIndex(null);
            } else if (e.key === "ArrowLeft") {
                handlePrev();
            } else if (e.key === "ArrowRight") {
                handleNext();
            }
        };

        window.addEventListener("keydown", handleKeyDown);
        return () => window.removeEventListener("keydown", handleKeyDown);
    }, [selectedFrameIndex, handlePrev, handleNext]);

    // Kiểm tra tính hợp lệ: nếu không có bất kỳ kết quả nào từ 3 mô hình thì ẩn
    const hasAnyResults = Boolean(
        audioInfo || visualInfo || conceptPredictions.length > 0 || frames.length > 0,
    );
    if (!hasAnyResults) {
        return null;
    }

    const framesWithDetectionsCount = frames.filter((f) => getFrameDetectionCount(f) > 0).length;

    return (
        <div className="space-y-3.5">
            {/* 1. THẺ ÂM THANH NHẬN DIỆN (AUDIO RECOGNITION SUMMARY) */}
            {audioInfo && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-primary/5 border border-primary/20 px-3 py-2 text-xs">
                    <div className="flex items-center gap-2 text-foreground font-medium">
                        <Volume2 className="h-4 w-4 text-primary shrink-0" />
                        <span>Âm thanh nhận diện:</span>
                        <span className="font-semibold text-primary">{audioInfo.displayName}</span>
                    </div>
                    <Badge variant="secondary" className="font-mono text-[11px] px-2 py-0.5">
                        Độ tin cậy: {Math.round(audioInfo.confidence * 100)}%
                    </Badge>
                </div>
            )}

            {visualInfo && (
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-amber-500/5 border border-amber-500/20 px-3 py-2 text-xs">
                    <div className="flex items-center gap-2 text-foreground font-medium">
                        <Sparkles className="h-4 w-4 text-amber-500 shrink-0" />
                        <span>Thể loại qua hình ảnh:</span>
                        <span className="font-semibold text-amber-600 dark:text-amber-400">
                            {visualInfo.displayName}
                        </span>
                    </div>
                    <Badge variant="secondary" className="font-mono text-[11px] px-2 py-0.5">
                        Độ tin cậy: {Math.round(visualInfo.confidence * 100)}%
                    </Badge>
                </div>
            )}

            {/* 2. KHU VỰC THỐNG KÊ CÁC ĐỐI TƯỢNG PHÁT HIỆN ĐƯỢC & SỐ FRAME CHỨA ĐỐI TƯỢNG */}
            <div className="rounded-xl bg-card border border-border/80 p-3 shadow-2xs space-y-2.5">
                <div className="flex items-center justify-between gap-2 border-b border-border/40 pb-2">
                    <div className="flex items-center gap-1.5 text-xs font-semibold text-foreground">
                        <Layers className="h-4 w-4 text-primary" />
                        <span>Đối tượng nhận diện được ({detectedClassesStats.length}):</span>
                    </div>

                    <span className="text-[11px] text-muted-foreground">
                        Bấm vào đối tượng để lọc danh sách frame
                    </span>
                </div>

                {detectedClassesStats.length > 0 ? (
                    <div className="flex flex-wrap gap-2">
                        {detectedClassesStats.map((stat) => {
                            const isSelected = selectedClassFilter === stat.className;
                            const isClothing = stat.type === "clothing";

                            return (
                                <button
                                    key={stat.className}
                                    type="button"
                                    onClick={() => {
                                        if (isSelected) {
                                            setSelectedClassFilter(null);
                                        } else {
                                            setSelectedClassFilter(stat.className);
                                            setFilterOnlyDetections(false);
                                        }
                                        setSelectedFrameIndex(null);
                                    }}
                                    className={`group flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-xs font-medium border transition-all text-left cursor-pointer ${
                                        isSelected
                                            ? "bg-primary text-primary-foreground border-primary shadow-xs ring-2 ring-primary/30"
                                            : isClothing
                                              ? "bg-emerald-50/70 text-emerald-900 border-emerald-200 hover:bg-emerald-100 hover:border-emerald-300 dark:bg-emerald-950/30 dark:text-emerald-300 dark:border-emerald-800"
                                              : "bg-rose-50/70 text-rose-900 border-rose-200 hover:bg-rose-100 hover:border-rose-300 dark:bg-rose-950/30 dark:text-rose-300 dark:border-rose-800"
                                    }`}
                                    title={`Lọc xem ${stat.frameCount} frame chứa "${stat.displayName}"`}
                                >
                                    <div className="flex items-center gap-1">
                                        {isClothing ? (
                                            <Shirt className="h-3.5 w-3.5 shrink-0 opacity-80" />
                                        ) : (
                                            <Music className="h-3.5 w-3.5 shrink-0 opacity-80" />
                                        )}
                                        <span className="font-semibold">{stat.displayName}</span>
                                    </div>

                                    {/* Số frame chứa đối tượng */}
                                    <span
                                        className={`inline-flex items-center px-1.5 py-0.5 rounded-md text-[11px] font-mono font-bold ${
                                            isSelected
                                                ? "bg-white/20 text-white"
                                                : isClothing
                                                  ? "bg-emerald-200/60 text-emerald-950 dark:bg-emerald-800 dark:text-emerald-100"
                                                  : "bg-rose-200/60 text-rose-950 dark:bg-rose-800 dark:text-rose-100"
                                        }`}
                                    >
                                        {stat.frameCount}/{frames.length} frames
                                    </span>
                                </button>
                            );
                        })}
                    </div>
                ) : (
                    <p className="text-xs text-muted-foreground italic">
                        Không phát hiện nhãn trang phục hoặc nhạc cụ cụ thể nào trên các frame.
                    </p>
                )}
            </div>

            {/* 3. DỰ ĐOÁN KHÁI NIỆM NGHỆ THUẬT BIỂU DIỄN (DINOv2 CONCEPT CLASSIFIER) */}
            <div className="rounded-xl bg-muted/40 p-2.5 border border-border/60 space-y-2">
                <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 text-xs font-semibold text-foreground">
                        <Sparkles className="h-3.5 w-3.5 text-amber-500 shrink-0" />
                        <span>
                            Khái niệm nghệ thuật biểu diễn liên quan ({conceptPredictions.length}):
                        </span>
                    </div>
                </div>

                {conceptPredictions.length > 0 ? (
                    <div className="flex flex-col gap-2">
                        {conceptPredictions.map((p) => (
                            <div
                                key={p.id}
                                className="flex flex-col gap-1 rounded-lg bg-background border border-border/80 p-2 text-xs text-foreground shadow-2xs hover:border-primary/50 transition-colors"
                            >
                                <div className="flex items-center justify-between gap-1.5">
                                    <div className="flex items-center gap-1.5 min-w-0">
                                        <Tag className="h-3.5 w-3.5 text-primary shrink-0" />
                                        <span className="font-semibold truncate" title={p.name}>
                                            {p.name}
                                        </span>
                                        <span className="text-[10px] text-muted-foreground font-mono">
                                            ({p.rawId})
                                        </span>
                                    </div>
                                    <span className="font-mono text-[11px] font-bold text-primary shrink-0">
                                        {Math.round(p.confidence * 100)}%
                                    </span>
                                </div>

                                {p.targetArt && (
                                    <div className="flex items-center gap-1 text-[11px] text-muted-foreground">
                                        <span className="text-foreground/70 font-medium">
                                            Nghệ thuật:
                                        </span>
                                        <span className="text-primary font-medium">
                                            {p.targetArt}
                                        </span>
                                    </div>
                                )}

                                {p.visualDescription && (
                                    <p className="text-[11px] text-muted-foreground/80 line-clamp-2 leading-relaxed">
                                        {p.visualDescription}
                                    </p>
                                )}
                            </div>
                        ))}
                    </div>
                ) : (
                    <p className="text-xs text-muted-foreground italic">
                        Chưa phát hiện khái niệm bối cảnh nghệ thuật đặc thù vượt ngưỡng tin cậy.
                    </p>
                )}
            </div>

            {/* 4. DẢI ẢNH PROCESSED (GALLERY MINI) */}
            <div className="space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground px-0.5">
                    <div className="flex items-center gap-2">
                        <span className="font-medium text-foreground">
                            {selectedClassFilter ? (
                                <>
                                    Đang lọc theo:{" "}
                                    <span className="text-primary font-semibold">
                                        {formatClassName(selectedClassFilter)}
                                    </span>{" "}
                                    ({displayedFrames.length} frames)
                                </>
                            ) : filterOnlyDetections ? (
                                <>Chỉ ảnh có đối tượng ({displayedFrames.length} frames)</>
                            ) : (
                                <>Tất cả ảnh processed ({displayedFrames.length} frames)</>
                            )}
                        </span>

                        {(selectedClassFilter || filterOnlyDetections) && (
                            <Button
                                variant="ghost"
                                size="sm"
                                className="h-5 px-1.5 text-[11px] text-muted-foreground hover:text-foreground"
                                onClick={() => {
                                    setSelectedClassFilter(null);
                                    setFilterOnlyDetections(false);
                                    setSelectedFrameIndex(null);
                                }}
                            >
                                <X className="h-3 w-3 mr-0.5" />
                                Xóa lọc
                            </Button>
                        )}
                    </div>

                    <div className="flex items-center gap-1">
                        <Button
                            variant={
                                !selectedClassFilter && !filterOnlyDetections
                                    ? "secondary"
                                    : "ghost"
                            }
                            size="sm"
                            className="h-6 px-2 text-[11px]"
                            onClick={() => {
                                setSelectedClassFilter(null);
                                setFilterOnlyDetections(false);
                                setSelectedFrameIndex(null);
                            }}
                        >
                            Tất cả ({frames.length})
                        </Button>
                        <Button
                            variant={filterOnlyDetections ? "secondary" : "ghost"}
                            size="sm"
                            className="h-6 px-2 text-[11px]"
                            onClick={() => {
                                setSelectedClassFilter(null);
                                setFilterOnlyDetections(true);
                                setSelectedFrameIndex(null);
                            }}
                        >
                            Có đối tượng ({framesWithDetectionsCount})
                        </Button>
                    </div>
                </div>

                {/* Thanh cuộn ngang các khung hình */}
                {displayedFrames.length > 0 ? (
                    <div className="flex gap-2.5 overflow-x-auto pb-2 pt-1 scrollbar-thin">
                        {displayedFrames.map((frame, index) => {
                            const count = getFrameDetectionCount(frame);
                            const imageUrl = getProcessedImageUrl(videoId, frame.image);
                            const matchesFilter = selectedClassFilter
                                ? frameContainsClass(frame, selectedClassFilter)
                                : count > 0;

                            return (
                                <button
                                    key={frame.frame_index ?? index}
                                    type="button"
                                    onClick={() => setSelectedFrameIndex(index)}
                                    className={`group relative shrink-0 w-36 aspect-video rounded-lg overflow-hidden border bg-black/5 transition-all text-left cursor-pointer shadow-2xs hover:shadow-md focus:outline-hidden focus:ring-2 focus:ring-primary/40 ${
                                        matchesFilter && selectedClassFilter
                                            ? "border-primary ring-1 ring-primary/40"
                                            : "border-border hover:border-primary/80"
                                    }`}
                                    title={`Khung hình #${frame.frame_index} - Bấm để phóng to`}
                                >
                                    <img
                                        src={imageUrl}
                                        alt={`Processed frame ${frame.frame_index}`}
                                        className="w-full h-full object-cover transition-transform duration-200 group-hover:scale-105"
                                        loading="lazy"
                                    />

                                    {/* Badge góc trên trái: Frame Index */}
                                    <div className="absolute top-1 left-1 bg-black/70 backdrop-blur-xs text-white text-[10px] font-mono px-1.5 py-0.5 rounded">
                                        #{frame.frame_index}
                                    </div>

                                    {/* Badge góc dưới phải: Số lượng phát hiện nếu có */}
                                    {count > 0 && (
                                        <div className="absolute bottom-1 right-1 bg-emerald-600/90 text-white text-[10px] font-medium px-1.5 py-0.5 rounded shadow-xs flex items-center gap-0.5">
                                            <span>{count} vật thể</span>
                                        </div>
                                    )}

                                    {/* Hover overlay với icon zoom */}
                                    <div className="absolute inset-0 bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center text-white gap-1 text-xs font-medium">
                                        <Maximize2 className="h-4 w-4 drop-shadow-md" />
                                    </div>
                                </button>
                            );
                        })}
                    </div>
                ) : (
                    <div className="rounded-lg border border-dashed border-border p-4 text-center text-xs text-muted-foreground">
                        Không có khung hình nào khớp với bộ lọc hiện tại.
                    </div>
                )}
            </div>

            {/* 5. MODAL PHÓNG TO ẢNH EVIDENCE (LIGHTBOX) */}
            {activeFrame && selectedFrameIndex !== null && (
                <div
                    className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 backdrop-blur-sm p-4 animate-in fade-in duration-200"
                    onClick={() => setSelectedFrameIndex(null)}
                >
                    <div
                        className="relative max-w-4xl w-full max-h-[90vh] flex flex-col bg-card rounded-2xl overflow-hidden border border-border shadow-2xl text-card-foreground animate-in zoom-in-95 duration-200"
                        onClick={(e) => e.stopPropagation()}
                    >
                        {/* Header Modal */}
                        <div className="flex items-center justify-between px-4 py-3 border-b bg-muted/40">
                            <div className="flex items-center gap-2">
                                <span className="font-semibold text-sm">
                                    Ảnh Evidence: Khung hình #{activeFrame.frame_index}
                                </span>
                                <span className="text-xs text-muted-foreground">
                                    ({selectedFrameIndex + 1} / {displayedFrames.length})
                                </span>
                            </div>

                            <div className="flex items-center gap-1.5">
                                <Button
                                    variant="ghost"
                                    size="icon"
                                    className="h-8 w-8 rounded-full"
                                    onClick={() => setSelectedFrameIndex(null)}
                                    title="Đóng (Esc)"
                                >
                                    <X className="h-4 w-4" />
                                </Button>
                            </div>
                        </div>

                        {/* Thân Modal: Ảnh phóng to */}
                        <div className="relative flex-1 min-h-[300px] max-h-[62vh] bg-black/95 flex items-center justify-center overflow-hidden">
                            <img
                                src={getProcessedImageUrl(videoId, activeFrame.image)}
                                alt={`Evidence frame #${activeFrame.frame_index}`}
                                className="max-w-full max-h-[62vh] object-contain select-none"
                            />

                            {/* Nút Prev */}
                            {displayedFrames.length > 1 && (
                                <button
                                    type="button"
                                    onClick={(e) => {
                                        e.stopPropagation();
                                        handlePrev();
                                    }}
                                    className="absolute left-3 top-1/2 -translate-y-1/2 flex h-9 w-9 items-center justify-center rounded-full bg-black/60 text-white hover:bg-black/90 transition-all border border-white/20 focus:outline-hidden"
                                    title="Ảnh trước (Mũi tên trái)"
                                >
                                    <ChevronLeft className="h-5 w-5" />
                                </button>
                            )}

                            {/* Nút Next */}
                            {displayedFrames.length > 1 && (
                                <button
                                    type="button"
                                    onClick={(e) => {
                                        e.stopPropagation();
                                        handleNext();
                                    }}
                                    className="absolute right-3 top-1/2 -translate-y-1/2 flex h-9 w-9 items-center justify-center rounded-full bg-black/60 text-white hover:bg-black/90 transition-all border border-white/20 focus:outline-hidden"
                                    title="Ảnh sau (Mũi tên phải)"
                                >
                                    <ChevronRight className="h-5 w-5" />
                                </button>
                            )}
                        </div>

                        {/* Footer Modal: Chi tiết các vật thể/trang phục phát hiện trên frame */}
                        <div className="p-3.5 bg-background border-t space-y-2 max-h-48 overflow-y-auto">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="text-xs font-medium text-muted-foreground flex items-center gap-1">
                                    <Info className="h-3.5 w-3.5 text-primary" />
                                    Chi tiết đối tượng nhận diện trên frame này:
                                </span>
                                <span className="text-xs text-muted-foreground font-mono">
                                    {activeFrame.image}
                                </span>
                            </div>

                            {/* Detections pills */}
                            <div className="flex flex-wrap gap-1.5">
                                {activeFrame.detections?.clothing?.map(
                                    (det: DetectionItem, idx: number) => {
                                        const isHighlighted = selectedClassFilter === det.class;
                                        return (
                                            <span
                                                key={`cloth-${idx}`}
                                                className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs transition-all ${
                                                    isHighlighted
                                                        ? "bg-emerald-600 text-white font-semibold ring-2 ring-emerald-400"
                                                        : "bg-emerald-50 border border-emerald-200 text-emerald-800 dark:bg-emerald-950/40 dark:border-emerald-800 dark:text-emerald-300"
                                                }`}
                                            >
                                                <Shirt className="h-3 w-3" />
                                                <span>{formatClassName(det.class)}</span>
                                                <span className="font-mono text-[11px] opacity-75">
                                                    {Math.round(det.confidence * 100)}%
                                                </span>
                                            </span>
                                        );
                                    },
                                )}

                                {activeFrame.detections?.objects?.map(
                                    (det: DetectionItem, idx: number) => {
                                        const isHighlighted = selectedClassFilter === det.class;
                                        return (
                                            <span
                                                key={`obj-${idx}`}
                                                className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs transition-all ${
                                                    isHighlighted
                                                        ? "bg-rose-600 text-white font-semibold ring-2 ring-rose-400"
                                                        : "bg-rose-50 border border-rose-200 text-rose-800 dark:bg-rose-950/40 dark:border-rose-800 dark:text-rose-300"
                                                }`}
                                            >
                                                <Music className="h-3 w-3" />
                                                <span>{formatClassName(det.class)}</span>
                                                <span className="font-mono text-[11px] opacity-75">
                                                    {Math.round(det.confidence * 100)}%
                                                </span>
                                                {det.has_mask && (
                                                    <span className="text-[10px] bg-rose-200/60 dark:bg-rose-900 px-1 rounded">
                                                        mask
                                                    </span>
                                                )}
                                            </span>
                                        );
                                    },
                                )}

                                {(!activeFrame.detections?.clothing ||
                                    activeFrame.detections.clothing.length === 0) &&
                                    (!activeFrame.detections?.objects ||
                                        activeFrame.detections.objects.length === 0) && (
                                        <span className="text-xs text-muted-foreground italic">
                                            Khung hình này không có nhãn phát hiện trực tiếp.
                                        </span>
                                    )}
                            </div>
                        </div>
                    </div>
                </div>
            )}
        </div>
    );
}
