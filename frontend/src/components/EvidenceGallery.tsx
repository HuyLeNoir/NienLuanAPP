"use client";

import React, { useState, useEffect, useCallback, useMemo } from "react";
import {
    Maximize2,
    X,
    ChevronLeft,
    ChevronRight,
    Sparkles,
    Tag,
    Eye,
    Layers,
    Info,
    Shirt,
    Music,
} from "lucide-react";
import {
    VideoAnalysisResult,
    FrameItem,
    ConceptPrediction,
    DetectionItem,
    getProcessedImageUrl,
} from "@/lib/api";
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

// Từ điển hiển thị tên tiếng Việt thân thiện cho các nhãn phổ biến
const LABEL_NAME_MAP: Record<string, string> = {
    trangphuc_cungdinh_nam: "Trang phục cung đình (Nam)",
    trangphuc_cungdinh_nu: "Trang phục cung đình (Nữ)",
    trangphuc_quanho_nam: "Trang phục quan họ (Nam)",
    trangphuc_quanho_nu: "Trang phục quan họ (Nữ)",
    trangphuc_taynguyen: "Trang phục Tây Nguyên",
    ao_tu_than: "Áo tứ thân",
    ao_dai: "Áo dài",
    ao_ngu_than: "Áo ngũ thân",
    dan_sen: "Đàn sến",
    dan_tranh: "Đàn tranh",
    dan_nhi: "Đàn nhị",
    dan_nguyet: "Đàn nguyệt",
    dan_day: "Đàn đáy",
    dan_bau: "Đàn bầu",
    ti_ba: "Đàn tỳ bà",
    guitar: "Đàn Guitar",
    trong: "Trống",
    ken: "Kèn",
    sao: "Sáo",
    phach: "Phách",
    sinh_tien: "Sinh tiền",
    cong_chieng: "Cồng chiêng",
};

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
        analysis.video_id ||
        (analysis.results as { video_id?: string })?.video_id ||
        "";

    // 1. LẤY CHÍNH XÁC MẢNG PREDICTIONS CỦA CONCEPTS (DINOv2)
    // Tuyệt đối không lấy nhầm từ detections/counts của objects hay roboflow
    const conceptPredictions = useMemo<ConceptPrediction[]>(() => {
        const res = analysis.results as Record<string, unknown> | undefined;
        if (!res) return [];

        const conceptsRes = res.concepts as { predictions?: ConceptPrediction[] } | undefined;
        if (Array.isArray(conceptsRes?.predictions)) {
            return conceptsRes.predictions;
        }

        return [];
    }, [analysis]);

    // 2. Lấy danh sách frame từ kết quả processed (Roboflow Object & Clothing)
    const frames = useMemo<FrameItem[]>(() => {
        const res = analysis.results as Record<string, unknown> | undefined;
        const objects = res?.objects as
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

    // 3. Thống kê các đối tượng phát hiện được và số frame chứa từng đối tượng
    const detectedClassesStats = useMemo<DetectedClassStats[]>(() => {
        const statsMap = new Map<string, DetectedClassStats>();

        // Duyệt qua tất cả frame để gom nhóm theo class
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

        // Bổ sung frameCount dựa vào số lượng index duy nhất
        const list: DetectedClassStats[] = [];
        statsMap.forEach((val) => {
            val.frameCount = val.frameIndices.size;
            list.push(val);
        });

        // Sắp xếp: đối tượng xuất hiện ở nhiều frame nhất lên đầu
        return list.sort((a, b) => b.frameCount - a.frameCount || b.totalOccurrences - a.totalOccurrences);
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
    }, [frames, selectedClassFilter, filterOnlyDetections, frameContainsClass, getFrameDetectionCount]);

    // Frame đang được phóng to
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
        setSelectedFrameIndex((prev) =>
            prev === null ? 0 : (prev + 1) % displayedFrames.length,
        );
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

    // YÊU CẦU: Chỉ hiện gallery khi mảng prediction của concepts không rỗng
    if (!conceptPredictions || conceptPredictions.length === 0) {
        return null;
    }

    // Nếu không có frame nào từ processed
    if (!frames || frames.length === 0) {
        return (
            <div className="rounded-xl border border-dashed border-border p-3 text-center text-xs text-muted-foreground">
                Đã có dự đoán mô hình ({conceptPredictions.length} concepts) nhưng chưa tải được danh sách ảnh processed.
            </div>
        );
    }

    const framesWithDetectionsCount = frames.filter((f) => getFrameDetectionCount(f) > 0).length;

    return (
        <div className="space-y-3.5">
            {/* 1. KHU VỰC THỐNG KÊ CÁC ĐỐI TƯỢNG PHÁT HIỆN ĐƯỢC & SỐ FRAME CHỨA ĐỐI TƯỢNG */}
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
                                    className={`group flex items-center gap-2 rounded-lg px-2.5 py-1.5 text-xs font-medium border transition-all text-left cursor-pointer ${isSelected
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
                                        className={`inline-flex items-center px-1.5 py-0.5 rounded-md text-[11px] font-mono font-bold ${isSelected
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

            {/* 2. DỰ ĐOÁN CONCEPT VĂN HÓA NGHỆ THUẬT (Mô hình DINOv2 Concept Classifier) */}
            <div className="rounded-xl bg-muted/40 p-2.5 border border-border/60">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-foreground mb-1.5">
                    <Sparkles className="h-3.5 w-3.5 text-amber-500 shrink-0" />
                    <span>Khái niệm nghệ thuật biểu diễn liên quan ({conceptPredictions.length}):</span>
                </div>

                <div className="flex flex-wrap gap-1.5">
                    {conceptPredictions.map((p, idx) => (
                        <span
                            key={idx}
                            className="inline-flex items-center w-full gap-1 rounded-lg bg-background border px-2 py-0.5 text-xs font-medium text-foreground shadow-2xs"
                        >
                            <Tag className="h-3 w-3 aspect-square text-primary" />
                            <span className="font-semibold w-full">{p.concept}</span>
                            <span className="text-[11px] text-muted-foreground">
                                ({Math.round(p.confidence * 100)}%)
                            </span>
                        </span>
                    ))}
                </div>
            </div>

            {/* 3. DẢI ẢNH PROCESSED (GALLERY MINI) */}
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
                            variant={!selectedClassFilter && !filterOnlyDetections ? "secondary" : "ghost"}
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
                                    className={`group relative shrink-0 w-36 aspect-video rounded-lg overflow-hidden border bg-black/5 transition-all text-left cursor-pointer shadow-2xs hover:shadow-md focus:outline-hidden focus:ring-2 focus:ring-primary/40 ${matchesFilter && selectedClassFilter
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

            {/* 4. MODAL PHÓNG TO ẢNH EVIDENCE (LIGHTBOX) */}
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
                                {activeFrame.detections?.clothing?.map((det: DetectionItem, idx: number) => {
                                    const isHighlighted = selectedClassFilter === det.class;
                                    return (
                                        <span
                                            key={`cloth-${idx}`}
                                            className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs transition-all ${isHighlighted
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
                                })}

                                {activeFrame.detections?.objects?.map((det: DetectionItem, idx: number) => {
                                    const isHighlighted = selectedClassFilter === det.class;
                                    return (
                                        <span
                                            key={`obj-${idx}`}
                                            className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs transition-all ${isHighlighted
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
                                })}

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
