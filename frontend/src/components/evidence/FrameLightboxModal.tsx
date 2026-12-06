"use client";

import Image from "next/image";
import { ChevronLeft, ChevronRight, Info, Music, Shirt } from "lucide-react";
import {
    Dialog,
    DialogContent,
    DialogDescription,
    DialogHeader,
    DialogTitle,
} from "@/components/ui/dialog";
import { DetectionItem, FrameItem, getProcessedImageUrl } from "@/lib/api";
import { formatClassName } from "@/lib/cultural-labels";

interface FrameLightboxModalProps {
    videoId: string;
    activeFrame: FrameItem | null;
    selectedFrameIndex: number | null;
    totalFrames: number;
    selectedClassFilter: string | null;
    onClose: () => void;
    onPrev: () => void;
    onNext: () => void;
}

export function FrameLightboxModal({
    videoId,
    activeFrame,
    selectedFrameIndex,
    totalFrames,
    selectedClassFilter,
    onClose,
    onPrev,
    onNext,
}: FrameLightboxModalProps) {
    if (!activeFrame || selectedFrameIndex === null) return null;

    return (
        <Dialog
            open={true}
            onOpenChange={(open) => {
                if (!open) onClose();
            }}
        >
            <DialogContent className="max-w-4xl sm:max-w-4xl w-full max-h-[90vh] p-0 gap-0 overflow-hidden flex flex-col bg-card text-card-foreground">
                <DialogHeader className="px-4 py-3 border-b bg-muted/40 text-left space-y-0">
                    <DialogTitle className="flex items-center gap-2 text-sm font-semibold pr-8">
                        <span>Ảnh Evidence: Khung hình #{activeFrame.frame_index}</span>
                        <span className="text-xs font-normal text-muted-foreground">
                            ({selectedFrameIndex + 1} / {totalFrames})
                        </span>
                    </DialogTitle>
                    <DialogDescription className="sr-only">
                        Xem chi tiết khung hình bằng chứng và các đối tượng được nhận diện
                    </DialogDescription>
                </DialogHeader>

                <div className="relative flex-1 min-h-[300px] max-h-[62vh] bg-black/95 flex items-center justify-center overflow-hidden">
                    <Image
                        src={getProcessedImageUrl(videoId, activeFrame.image)}
                        width={800}
                        height={600}
                        unoptimized
                        alt={`Evidence frame #${activeFrame.frame_index}`}
                        className="max-w-full max-h-[62vh] object-contain select-none"
                    />

                    {totalFrames > 1 && (
                        <>
                            <button
                                type="button"
                                onClick={onPrev}
                                className="absolute left-3 top-1/2 -translate-y-1/2 flex h-9 w-9 items-center justify-center rounded-full bg-black/60 text-white hover:bg-black/90 transition-all border border-white/20 focus:outline-hidden"
                                title="Ảnh trước (Mũi tên trái)"
                            >
                                <ChevronLeft className="h-5 w-5" />
                            </button>
                            <button
                                type="button"
                                onClick={onNext}
                                className="absolute right-3 top-1/2 -translate-y-1/2 flex h-9 w-9 items-center justify-center rounded-full bg-black/60 text-white hover:bg-black/90 transition-all border border-white/20 focus:outline-hidden"
                                title="Ảnh sau (Mũi tên phải)"
                            >
                                <ChevronRight className="h-5 w-5" />
                            </button>
                        </>
                    )}
                </div>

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

                    <div className="flex flex-wrap gap-1.5">
                        {activeFrame.detections?.clothing?.map((det: DetectionItem, idx: number) => {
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
                        })}

                        {activeFrame.detections?.objects?.map((det: DetectionItem, idx: number) => {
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
            </DialogContent>
        </Dialog>
    );
}
