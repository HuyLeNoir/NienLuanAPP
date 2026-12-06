"use client";

import { useState, useEffect, useCallback, useMemo } from "react";
import Image from "next/image";
import { Maximize2, X } from "lucide-react";
import { VideoAnalysisResult, FrameItem, getProcessedImageUrl } from "@/lib/api";
import { Button } from "@/components/ui/button";
import {
    AUDIO_LABEL_MAP,
    CONCEPT_VOCAB_MAP,
    type DetectedClassStats,
    type DisplayConcept,
    formatClassName,
} from "@/lib/cultural-labels";
import { EvidenceSummaryCards } from "@/components/evidence/EvidenceSummaryCards";
import { FrameLightboxModal } from "@/components/evidence/FrameLightboxModal";

interface EvidenceGalleryProps {
    analysis: VideoAnalysisResult;
    videoId?: string;
}

export function EvidenceGallery({ analysis, videoId: propVideoId }: EvidenceGalleryProps) {
    const videoId = propVideoId || analysis?.video_id || analysis?.results.video_id || "";

    const audioInfo = useMemo(() => {
        const audio = analysis?.results.audio;
        if (!audio?.predicted_class_name) return null;
        const rawName = audio.predicted_class_name;
        return {
            rawName,
            displayName: AUDIO_LABEL_MAP[rawName] || formatClassName(rawName),
            confidence: typeof audio.confidence === "number" ? audio.confidence : 0,
        };
    }, [analysis]);

    const visualInfo = useMemo(() => {
        const visual = analysis?.results.visual_classifier;
        if (!visual?.pred_label) return null;
        return {
            displayName: AUDIO_LABEL_MAP[visual.pred_label] || formatClassName(visual.pred_label),
            confidence: typeof visual.confidence === "number" ? visual.confidence : 0,
        };
    }, [analysis]);

    const conceptPredictions = useMemo<DisplayConcept[]>(() => {
        const conceptsRes = analysis?.results.concepts;
        if (!conceptsRes) return [];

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

            if (positiveSet.size > 0) {
                return Array.from(positiveSet)
                    .map((cid) => {
                        const vocab = CONCEPT_VOCAB_MAP[cid];
                        return {
                            id: cid,
                            rawId: cid,
                            name: vocab?.concept_name || cid,
                            targetArt: vocab?.target_art,
                            visualDescription: vocab?.visual_description,
                            confidence: scoreMap.get(cid) ?? 0.8,
                            isPositive: true,
                        };
                    })
                    .sort((a, b) => b.confidence - a.confidence);
            }

            if (
                Array.isArray(conceptsRes.topk_mean_score) &&
                conceptsRes.topk_mean_score.length > 0
            ) {
                return [...conceptsRes.topk_mean_score]
                    .filter((item) => item.prob >= 0.1)
                    .sort((a, b) => b.prob - a.prob)
                    .slice(0, 4)
                    .map((item) => {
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

    const frames = useMemo<FrameItem[]>(() => {
        const objects = analysis?.results.objects || analysis?.results.object;
        if (Array.isArray(objects?.frames) && objects.frames.length > 0) {
            return objects.frames;
        }
        if (typeof objects?.frames_analyzed === "number" && objects.frames_analyzed > 0) {
            return Array.from({ length: objects.frames_analyzed }, (_, index) => ({
                frame_index: index,
                image: `frames/frame_${String(index).padStart(6, "0")}.jpg`,
            }));
        }
        return [];
    }, [analysis]);

    const detectedClassesStats = useMemo<DetectedClassStats[]>(() => {
        const statsMap = new Map<string, DetectedClassStats>();

        const recordDetection = (
            cls: string,
            confidence: number,
            frameIdx: number,
            kind: "clothing" | "objects",
        ) => {
            if (!cls) return;
            const existing = statsMap.get(cls);
            if (!existing) {
                statsMap.set(cls, {
                    className: cls,
                    displayName: formatClassName(cls),
                    type: kind,
                    frameCount: 0,
                    frameIndices: new Set<number>([frameIdx]),
                    totalOccurrences: 1,
                    maxConfidence: confidence,
                });
                return;
            }
            if (existing.type !== kind) {
                existing.type = "mixed";
            }
            existing.frameIndices.add(frameIdx);
            existing.totalOccurrences += 1;
            existing.maxConfidence = Math.max(existing.maxConfidence, confidence);
        };

        frames.forEach((frame) => {
            frame.detections?.clothing?.forEach((det) =>
                recordDetection(det.class, det.confidence || 0, frame.frame_index, "clothing"),
            );
            frame.detections?.objects?.forEach((det) =>
                recordDetection(det.class, det.confidence || 0, frame.frame_index, "objects"),
            );
        });

        return Array.from(statsMap.values())
            .map((val) => ({ ...val, frameCount: val.frameIndices.size }))
            .sort((a, b) => b.frameCount - a.frameCount || b.totalOccurrences - a.totalOccurrences);
    }, [frames]);

    const [selectedClassFilter, setSelectedClassFilter] = useState<string | null>(null);
    const [filterOnlyDetections, setFilterOnlyDetections] = useState(false);
    const [selectedFrameIndex, setSelectedFrameIndex] = useState<number | null>(null);

    const getFrameDetectionCount = useCallback((frame: FrameItem): number => {
        return (frame.detections?.clothing?.length || 0) + (frame.detections?.objects?.length || 0);
    }, []);

    const frameContainsClass = useCallback((frame: FrameItem, targetClass: string): boolean => {
        const hasCloth = frame.detections?.clothing?.some((d) => d.class === targetClass);
        const hasObj = frame.detections?.objects?.some((d) => d.class === targetClass);
        return Boolean(hasCloth || hasObj);
    }, []);

    const displayedFrames = useMemo(() => {
        if (selectedClassFilter) {
            return frames.filter((f) => frameContainsClass(f, selectedClassFilter));
        }
        if (filterOnlyDetections) {
            return frames.filter((f) => getFrameDetectionCount(f) > 0);
        }
        return frames;
    }, [frames, selectedClassFilter, filterOnlyDetections, frameContainsClass, getFrameDetectionCount]);

    const activeFrame = useMemo(() => {
        if (selectedFrameIndex === null) return null;
        return displayedFrames[selectedFrameIndex] || null;
    }, [displayedFrames, selectedFrameIndex]);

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

    useEffect(() => {
        if (selectedFrameIndex === null) return;
        const handleKeyDown = (e: KeyboardEvent) => {
            if (e.key === "Escape") setSelectedFrameIndex(null);
            else if (e.key === "ArrowLeft") handlePrev();
            else if (e.key === "ArrowRight") handleNext();
        };
        window.addEventListener("keydown", handleKeyDown);
        return () => window.removeEventListener("keydown", handleKeyDown);
    }, [selectedFrameIndex, handlePrev, handleNext]);

    const hasAnyResults = Boolean(
        audioInfo || visualInfo || conceptPredictions.length > 0 || frames.length > 0,
    );
    if (!hasAnyResults) {
        return null;
    }

    const framesWithDetectionsCount = frames.filter((f) => getFrameDetectionCount(f) > 0).length;

    return (
        <div className="space-y-3.5">
            <EvidenceSummaryCards
                audioInfo={audioInfo}
                visualInfo={visualInfo}
                detectedClassesStats={detectedClassesStats}
                totalFrames={frames.length}
                selectedClassFilter={selectedClassFilter}
                onToggleClassFilter={(cls) => {
                    if (selectedClassFilter === cls) {
                        setSelectedClassFilter(null);
                    } else {
                        setSelectedClassFilter(cls);
                        setFilterOnlyDetections(false);
                    }
                    setSelectedFrameIndex(null);
                }}
                conceptPredictions={conceptPredictions}
            />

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
                                    <Image
                                        src={imageUrl}
                                        alt={`Processed frame ${frame.frame_index}`}
                                        width={800}
                                        height={600}
                                        className="w-full h-full object-cover transition-transform duration-200 group-hover:scale-105"
                                        loading="lazy"
                                    />
                                    <div className="absolute top-1 left-1 bg-black/70 backdrop-blur-xs text-white text-[10px] font-mono px-1.5 py-0.5 rounded">
                                        #{frame.frame_index}
                                    </div>
                                    {count > 0 && (
                                        <div className="absolute bottom-1 right-1 bg-emerald-600/90 text-white text-[10px] font-medium px-1.5 py-0.5 rounded shadow-xs flex items-center gap-0.5">
                                            <span>{count} vật thể</span>
                                        </div>
                                    )}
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

            <FrameLightboxModal
                videoId={videoId}
                activeFrame={activeFrame}
                selectedFrameIndex={selectedFrameIndex}
                totalFrames={displayedFrames.length}
                selectedClassFilter={selectedClassFilter}
                onClose={() => setSelectedFrameIndex(null)}
                onPrev={handlePrev}
                onNext={handleNext}
            />
        </div>
    );
}
