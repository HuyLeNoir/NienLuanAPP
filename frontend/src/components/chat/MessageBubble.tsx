import {
    AlertCircle,
    Bot,
    CheckCircle,
    Film,
    RotateCcw,
    Sparkles,
    User,
} from "lucide-react";
import {
    CulturalInsight,
    ConversationMessageDto,
    VideoMetadata,
    getStreamUrl,
} from "@/lib/api";
import { cn, formatBytes, formatSeconds } from "@/lib/utils";
import { EvidenceGallery } from "@/components/EvidenceGallery";
import {
    CitationList,
    CulturalInsightCard,
    FormattedHeritageText,
} from "@/components/CulturalInsightCard";
import { Button } from "@/components/ui/button";
import {
    Card,
    CardContent,
    CardDescription,
    CardHeader,
    CardTitle,
} from "@/components/ui/card";
import { Bubble, BubbleContent } from "@/components/ui/bubble";
import {
    Message,
    MessageAvatar,
    MessageContent,
    MessageFooter,
} from "@/components/ui/message";
import { Marker, MarkerContent, MarkerIcon } from "@/components/ui/marker";
import { Spinner } from "@/components/ui/spinner";
import {
    Attachment,
    AttachmentContent,
    AttachmentDescription,
    AttachmentMedia,
    AttachmentTitle,
} from "@/components/ui/attachment";

interface MessageBubbleProps {
    message: ConversationMessageDto;
    onRetry: (videoId: string) => void;
    isAnalyzing: (videoId: string) => boolean;
    raw_json: boolean;
    insight?: CulturalInsight;
    isInsightLoading?: boolean;
    insightError?: string;
    onRegenerateInsight?: (videoId: string) => void;
}

function VideoCard({ video }: { video: VideoMetadata }) {
    return (
        <div className="overflow-hidden rounded-xl border border-border bg-card shadow-2xs">
            <video
                controls
                className="w-full max-h-72 object-contain bg-black"
                src={getStreamUrl(video.id)}
            />
            <div className="flex items-center gap-3 p-3 border-t border-border bg-muted/30">
                <Film className="size-4 text-primary shrink-0" />
                <div className="min-w-0 flex-1">
                    <p className="text-sm font-medium truncate">{video.original_name}</p>
                    <p className="text-xs text-muted-foreground">
                        {video.file_size_human}
                        {video.duration_seconds > 0 && (
                            <> · {formatSeconds(video.duration_seconds)}</>
                        )}
                        {video.width > 0 && (
                            <>
                                {" "}
                                · {video.width}×{video.height} @ {Math.round(video.fps)}fps
                            </>
                        )}
                    </p>
                </div>
            </div>
        </div>
    );
}

export function MessageBubble({
    message,
    onRetry,
    isAnalyzing,
    raw_json,
    insight,
    isInsightLoading,
    insightError,
    onRegenerateInsight,
}: MessageBubbleProps) {
    const isUser = message.role === "user";
    const isFailure =
        message.type === "result" &&
        Boolean(message.text?.includes("thất bại") || message.text?.includes("Lỗi"));

    return (
        <Message align={isUser ? "end" : "start"}>
            <MessageAvatar>
                <div
                    className={cn(
                        "flex size-8 items-center justify-center rounded-full text-white",
                        isUser ? "bg-primary" : "bg-muted border border-border text-foreground",
                    )}
                >
                    {isUser ? (
                        <User />
                    ) : (
                        <Bot className="text-foreground" />
                    )}
                </div>
            </MessageAvatar>

            <MessageContent className={cn("min-w-0", isUser && "items-end")}>
                {message.type === "text" && (
                    <>
                        {isUser && message.attachment && (
                            <Attachment state="done" size="sm">
                                <AttachmentMedia>
                                    <Film />
                                </AttachmentMedia>
                                <AttachmentContent>
                                    <AttachmentTitle>
                                        {message.attachment.name}
                                    </AttachmentTitle>
                                    <AttachmentDescription>
                                        {formatBytes(message.attachment.sizeBytes)}
                                    </AttachmentDescription>
                                </AttachmentContent>
                            </Attachment>
                        )}
                        <Bubble
                            align={isUser ? "end" : "start"}
                            variant={isUser ? "default" : "ghost"}
                        >
                            <BubbleContent>
                                {isUser ? (
                                    message.text
                                ) : (
                                    <div className="flex flex-col gap-2">
                                        <FormattedHeritageText content={message.text || ""} />
                                        {message.citations && message.citations.length > 0 && (
                                            <CitationList citations={message.citations} />
                                        )}
                                    </div>
                                )}
                            </BubbleContent>
                        </Bubble>
                    </>
                )}

                {message.type === "video" && <VideoCard video={message.video} />}

                {message.type === "processing" && (
                    <Marker role="status" className="rounded-xl bg-muted px-3 py-2">
                        <MarkerIcon>
                            <Spinner />
                        </MarkerIcon>
                        <MarkerContent>{message.text}</MarkerContent>
                    </Marker>
                )}

                {message.type === "result" && message.text && (
                    <Marker
                        role="status"
                        className={cn(
                            "rounded-xl px-3 py-2",
                            isFailure
                                ? "bg-destructive/10 text-destructive"
                                : "bg-emerald-50 text-emerald-800 border border-emerald-200 dark:bg-emerald-950/40 dark:border-emerald-800 dark:text-emerald-300",
                        )}
                    >
                        <MarkerIcon>
                            {isFailure ? <AlertCircle /> : <CheckCircle />}
                        </MarkerIcon>
                        <MarkerContent>{message.text}</MarkerContent>
                    </Marker>
                )}

                {message.type === "result" &&
                    message.text?.startsWith("Phân tích thất bại") &&
                    message.videoId && (
                        <MessageFooter>
                            <Button
                                variant="outline"
                                size="sm"
                                className="h-8"
                                disabled={isAnalyzing(message.videoId)}
                                onClick={() => onRetry(message.videoId!)}
                            >
                                {isAnalyzing(message.videoId) ? (
                                    <Spinner />
                                ) : (
                                    <RotateCcw data-icon="inline-start" />
                                )}
                                Thử lại
                            </Button>
                        </MessageFooter>
                    )}

                {message.type === "result" && message.analysis && (
                    <Card className="w-full max-w-2xl overflow-hidden rounded-2xl border-border bg-card shadow-2xs">
                        <CardHeader className="flex-row items-center gap-3 border-b-0 pb-2">
                            <div className="flex size-9 items-center justify-center rounded-xl bg-primary/10 text-primary">
                                <Sparkles className="size-4" />
                            </div>
                            <div>
                                <CardTitle className="text-sm normal-case tracking-normal">
                                    Kết quả phân tích thô video_id: {message.videoId}
                                </CardTitle>
                                <CardDescription>
                                    Ba mô hình đã tổng hợp kết quả từ video
                                </CardDescription>
                            </div>
                        </CardHeader>
                        <CardContent className="flex flex-col gap-4 pt-2">
                            <CulturalInsightCard
                                insight={insight}
                                isLoading={isInsightLoading}
                                error={insightError}
                                onRegenerate={
                                    message.videoId && onRegenerateInsight
                                        ? () => onRegenerateInsight(message.videoId!)
                                        : undefined
                                }
                            />
                            <EvidenceGallery
                                analysis={message.analysis}
                                videoId={message.videoId}
                            />
                            {raw_json && (
                                <div>
                                    <p className="mb-1 text-xs font-medium text-muted-foreground">
                                        Dữ liệu JSON thô:
                                    </p>
                                    <pre className="max-h-72 overflow-auto rounded-xl bg-muted/60 p-4 text-xs leading-relaxed font-mono">
                                        {JSON.stringify(message.analysis.results, null, 2)}
                                    </pre>
                                </div>
                            )}
                        </CardContent>
                    </Card>
                )}

                {message.type === "upload-zone" && (
                    <Bubble variant="muted">
                        <BubbleContent>{message.text}</BubbleContent>
                    </Bubble>
                )}
            </MessageContent>
        </Message>
    );
}
