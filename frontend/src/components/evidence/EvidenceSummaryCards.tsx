"use client";

import { Layers, Music, Shirt, Sparkles, Tag, Volume2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import type { DetectedClassStats, DisplayConcept } from "@/lib/cultural-labels";

interface ModalitySummary {
    displayName: string;
    confidence: number;
}

interface EvidenceSummaryCardsProps {
    audioInfo: ModalitySummary | null;
    visualInfo: ModalitySummary | null;
    detectedClassesStats: DetectedClassStats[];
    totalFrames: number;
    selectedClassFilter: string | null;
    onToggleClassFilter: (className: string) => void;
    conceptPredictions: DisplayConcept[];
}

export function EvidenceSummaryCards({
    audioInfo,
    visualInfo,
    detectedClassesStats,
    totalFrames,
    selectedClassFilter,
    onToggleClassFilter,
    conceptPredictions,
}: EvidenceSummaryCardsProps) {
    return (
        <>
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
                                    onClick={() => onToggleClassFilter(stat.className)}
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
                                    <span
                                        className={`inline-flex items-center px-1.5 py-0.5 rounded-md text-[11px] font-mono font-bold ${
                                            isSelected
                                                ? "bg-white/20 text-white"
                                                : isClothing
                                                  ? "bg-emerald-200/60 text-emerald-950 dark:bg-emerald-800 dark:text-emerald-100"
                                                  : "bg-rose-200/60 text-rose-950 dark:bg-rose-800 dark:text-rose-100"
                                        }`}
                                    >
                                        {stat.frameCount}/{totalFrames} frames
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

            <div className="rounded-xl bg-muted/40 p-2.5 border border-border/60 space-y-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-foreground">
                    <Sparkles className="h-3.5 w-3.5 text-amber-500 shrink-0" />
                    <span>
                        Khái niệm nghệ thuật biểu diễn liên quan ({conceptPredictions.length}):
                    </span>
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
                                        <span className="text-primary font-medium">{p.targetArt}</span>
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
        </>
    );
}
