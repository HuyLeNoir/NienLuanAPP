"use client";

import React, { useState } from "react";
import {
    BookOpen,
    ChevronDown,
    ChevronUp,
    Landmark,
    Loader2,
    RefreshCw,
    Volume2,
    Eye,
} from "lucide-react";
import type { CulturalInsight, RagCitation } from "@/lib/interface";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

function renderInlineMarkdown(text: string): React.ReactNode[] {
    const tokens = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\[Nguồn:[^\]]+\])/g);
    return tokens.map((token, idx) => {
        if (token.startsWith("**") && token.endsWith("**") && token.length > 4) {
            return (
                <strong key={idx} className="font-semibold text-foreground">
                    {token.slice(2, -2)}
                </strong>
            );
        }
        if (token.startsWith("`") && token.endsWith("`") && token.length > 2) {
            return (
                <code
                    key={idx}
                    className="rounded bg-muted px-1 py-0.5 text-[11px] font-mono text-primary"
                >
                    {token.slice(1, -1)}
                </code>
            );
        }
        if (token.startsWith("[Nguồn:") && token.endsWith("]")) {
            return (
                <span
                    key={idx}
                    className="mx-0.5 inline-flex items-center rounded-md bg-amber-500/10 px-1.5 py-0.5 text-[11px] font-medium text-amber-800 dark:text-amber-300"
                >
                    {token}
                </span>
            );
        }
        return <React.Fragment key={idx}>{token}</React.Fragment>;
    });
}

export function FormattedHeritageText({ content }: { content: string }) {
    const lines = content.split(/\r?\n/);
    return (
        <div className="space-y-1.5 text-sm leading-relaxed text-foreground/90">
            {lines.map((rawLine, idx) => {
                const line = rawLine.trim();
                if (!line) {
                    return <div key={idx} className="h-1" />;
                }
                if (line.startsWith("### ") || line.startsWith("## ")) {
                    const heading = line.replace(/^#{2,3}\s+/, "");
                    return (
                        <h4
                            key={idx}
                            className="pt-1 text-xs font-semibold uppercase tracking-wide text-primary"
                        >
                            {renderInlineMarkdown(heading)}
                        </h4>
                    );
                }
                if (line.startsWith("- ") || line.startsWith("* ")) {
                    return (
                        <div key={idx} className="flex gap-2 pl-1">
                            <span className="text-primary">•</span>
                            <span className="flex-1">{renderInlineMarkdown(line.slice(2))}</span>
                        </div>
                    );
                }
                return <p key={idx}>{renderInlineMarkdown(line)}</p>;
            })}
        </div>
    );
}

export function CitationList({ citations }: { citations: RagCitation[] }) {
    const [expanded, setExpanded] = useState(false);
    if (!citations || citations.length === 0) return null;

    return (
        <div className="mt-2 rounded-xl border border-border/80 bg-muted/30 p-2.5">
            <button
                type="button"
                onClick={() => setExpanded((prev) => !prev)}
                className="flex w-full items-center justify-between text-left text-xs font-medium text-muted-foreground hover:text-foreground"
            >
                <span className="flex items-center gap-1.5">
                    <BookOpen className="size-3.5 text-amber-600 dark:text-amber-400" />
                    Nguồn tri thức tham khảo từ VectorDB ({citations.length})
                </span>
                {expanded ? (
                    <ChevronUp className="size-3.5" />
                ) : (
                    <ChevronDown className="size-3.5" />
                )}
            </button>

            {expanded && (
                <div className="mt-2.5 flex flex-col gap-2">
                    {citations.map((cite) => (
                        <div
                            key={cite.chunk_id}
                            className="rounded-lg border border-border/70 bg-background/80 p-2.5 text-xs"
                        >
                            <div className="mb-1 flex flex-wrap items-center justify-between gap-1.5">
                                <span className="font-semibold text-foreground">
                                    {cite.source_title} — {cite.section}
                                </span>
                                <Badge variant="secondary" className="text-[10px]">
                                    Độ khớp: {Math.round(cite.score * 100)}%
                                </Badge>
                            </div>
                            <p className="text-muted-foreground leading-relaxed">{cite.excerpt}</p>
                        </div>
                    ))}
                </div>
            )}
        </div>
    );
}

interface CulturalInsightCardProps {
    insight?: CulturalInsight;
    isLoading?: boolean;
    error?: string;
    onRegenerate?: () => void;
}

export function CulturalInsightCard({
    insight,
    isLoading,
    error,
    onRegenerate,
}: CulturalInsightCardProps) {
    if (isLoading) {
        return (
            <div className="flex items-center gap-2.5 rounded-xl border border-amber-500/30 bg-amber-500/5 px-4 py-3 text-xs text-muted-foreground">
                <Loader2 className="size-4 animate-spin text-amber-600 dark:text-amber-400" />
                <span>
                    Đang truy xuất VectorDB và tổng hợp thuyết minh bảo tồn di sản với Gemini...
                </span>
            </div>
        );
    }

    if (error) {
        return (
            <div className="flex items-center justify-between gap-3 rounded-xl border border-destructive/30 bg-destructive/5 px-4 py-3 text-xs text-destructive">
                <span>Không thể tải thuyết minh RAG: {error}</span>
                {onRegenerate && (
                    <Button
                        variant="outline"
                        size="sm"
                        className="h-7 text-xs"
                        onClick={onRegenerate}
                    >
                        Thử lại
                    </Button>
                )}
            </div>
        );
    }

    if (!insight) return null;

    const signals = insight.signals_summary;

    return (
        <div className="rounded-xl border border-amber-500/30 bg-linear-to-br from-amber-500/5 via-background to-background p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-border/60 pb-2.5">
                <div className="flex items-center gap-2">
                    <div className="flex size-7 items-center justify-center rounded-lg bg-amber-500/15 text-amber-700 dark:text-amber-300">
                        <Landmark className="size-4" />
                    </div>
                    <div>
                        <h3 className="text-sm font-semibold leading-tight text-foreground">
                            Thuyết minh Bảo tồn Di sản (RAG)
                        </h3>
                        <p className="text-[11px] text-muted-foreground">
                            {insight.used_fallback
                                ? "Chế độ trích xuất tri thức cục bộ"
                                : `Tổng hợp bởi ${insight.model || "Gemini"} từ VectorDB`}
                        </p>
                    </div>
                </div>

                {onRegenerate && (
                    <Button
                        variant="ghost"
                        size="sm"
                        className="h-7 px-2 text-xs text-muted-foreground hover:text-foreground"
                        onClick={onRegenerate}
                        title="Tạo lại thuyết minh từ RAG"
                    >
                        <RefreshCw className="mr-1 size-3" />
                        Làm mới
                    </Button>
                )}
            </div>

            {signals && (signals.audio_display || signals.visual_display) && (
                <div className="mb-3 flex flex-wrap gap-2">
                    {signals.audio_display && (
                        <Badge
                            variant="outline"
                            className="gap-1 bg-background/70 text-[11px] font-normal"
                        >
                            <Volume2 className="size-3 text-primary" />
                            Audio: <strong>{signals.audio_display}</strong>
                            {typeof signals.audio_confidence === "number" && (
                                <span className="text-muted-foreground">
                                    ({Math.round(signals.audio_confidence * 100)}%)
                                </span>
                            )}
                        </Badge>
                    )}
                    {signals.visual_display && (
                        <Badge
                            variant="outline"
                            className="gap-1 bg-background/70 text-[11px] font-normal"
                        >
                            <Eye className="size-3 text-emerald-600" />
                            Visual: <strong>{signals.visual_display}</strong>
                            {typeof signals.visual_confidence === "number" && (
                                <span className="text-muted-foreground">
                                    ({Math.round(signals.visual_confidence * 100)}%)
                                </span>
                            )}
                        </Badge>
                    )}
                </div>
            )}

            <FormattedHeritageText content={insight.summary} />

            <CitationList citations={insight.citations} />
        </div>
    );
}
