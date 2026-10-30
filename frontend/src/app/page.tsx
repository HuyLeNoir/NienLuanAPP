"use client";

import React, { useState, useEffect, useRef } from "react";
import {
    Bot,
    User,
    Video,
    Send,
    Paperclip,
    CheckCircle,
    AlertCircle,
    Loader2,
    Film,
    Sparkles,
    RotateCcw,
} from "lucide-react";
import { VideoUploadZone } from "@/components/VideoUploadZone";
import { VideoMetadata, VideoAnalysisResult, analyzeVideoApi, getStreamUrl } from "@/lib/api";
import { formatSeconds } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";
import {
    Field,
    FieldLabel,
    FieldDescription,
    FieldError,
    FieldGroup,
    FieldLegend,
    FieldSeparator,
    FieldSet,
    FieldContent,
    FieldTitle,
} from "@/components/ui/field";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";

// =====================================================================
// Types
// =====================================================================
type MessageRole = "user" | "assistant" | "system";

interface Message {
    id: string;
    role: MessageRole;
    type: "text" | "video" | "upload-zone" | "processing" | "result";
    text?: string;
    video?: VideoMetadata;
    analysis?: VideoAnalysisResult;
    videoId?: string;
}
interface Options {
    threshold: number;
    frame_count: number;
}

// =====================================================================
// Sub-components
// =====================================================================

function VideoCard({ video }: { video: VideoMetadata }) {
    return (
        <div className="overflow-hidden rounded-xl border bg-card shadow-sm">
            <video
                controls
                className="w-full max-h-72 object-contain bg-black"
                src={getStreamUrl(video.id)}
            />
            <div className="flex items-center gap-3 p-3 border-t bg-muted/30">
                <Film className="h-4 w-4 text-primary shrink-0" />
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

function MessageBubble({
    message,
    onRetry,
    isAnalyzing,
}: {
    message: Message;
    onRetry: (videoId: string) => void;
    isAnalyzing: (videoId: string) => boolean;
}) {
    const isUser = message.role === "user";

    return (
        <div className={`flex gap-3 ${isUser ? "flex-row-reverse" : "flex-row"}`}>
            {/* Avatar */}
            <div
                className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-white ${
                    isUser ? "bg-primary" : "bg-muted border border-border"
                }`}
            >
                {isUser ? <User className="h-4 w-4" /> : <Bot className="h-4 w-4 text-black" />}
            </div>

            {/* Content */}
            <div
                className={`max-w-[80%] space-y-2 ${
                    message.type === "upload-zone" ? "w-full max-w-lg" : ""
                }`}
            >
                {message.type === "text" && (
                    <div
                        className={`rounded-2xl px-4 py-2.5 text-sm ${
                            isUser
                                ? "rounded-tr-sm bg-primary text-primary-foreground"
                                : "rounded-tl-sm bg-muted text-foreground"
                        }`}
                    >
                        {message.text}
                    </div>
                )}

                {message.type === "video" && message.video && <VideoCard video={message.video} />}

                {message.type === "processing" && (
                    <div className="flex items-center gap-2 rounded-2xl rounded-tl-sm bg-muted px-4 py-2.5 text-sm text-muted-foreground">
                        <Loader2 className="h-4 w-4 animate-spin text-primary" />
                        <span>{message.text}</span>
                    </div>
                )}

                {message.type === "result" && message.text && (
                    <div
                        className={`flex items-start gap-2 rounded-2xl rounded-tl-sm px-4 py-2.5 text-sm ${
                            message.text?.includes("thất bại") || message.text?.includes("Lỗi")
                                ? "bg-destructive/10 text-destructive"
                                : "bg-green-50 text-green-700 border border-green-200"
                        }`}
                    >
                        {message.text?.includes("thất bại") || message.text?.includes("Lỗi") ? (
                            <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                        ) : (
                            <CheckCircle className="h-4 w-4 shrink-0 mt-0.5 text-green-600" />
                        )}
                        <span>{message.text}</span>
                        {message.text.startsWith("Phân tích thất bại") && message.videoId && (
                            <Button
                                variant="outline"
                                size="sm"
                                className="ml-2 h-8 shrink-0"
                                disabled={isAnalyzing(message.videoId)}
                                onClick={() => onRetry(message.videoId!)}
                            >
                                {isAnalyzing(message.videoId) ? (
                                    <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                                ) : (
                                    <RotateCcw className="mr-2 h-4 w-4" />
                                )}
                                Thử lại
                            </Button>
                        )}
                    </div>
                )}

                {message.type === "result" && message.analysis && (
                    <Card className="w-full max-w-2xl overflow-hidden rounded-2xl border-border/70 bg-card shadow-sm">
                        <CardHeader className="flex-row items-center gap-3 space-y-0 border-b-0 pb-2">
                            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-primary/10 text-primary">
                                <Sparkles className="h-4 w-4" />
                            </div>
                            <div>
                                <CardTitle className="text-sm normal-case tracking-normal">
                                    Kết quả phân tích thô
                                </CardTitle>
                                <CardDescription>
                                    Ba mô hình đã tổng hợp kết quả từ video
                                </CardDescription>
                            </div>
                        </CardHeader>
                        <CardContent className="pt-2">
                            <pre className="max-h-96 overflow-auto rounded-xl bg-muted/60 p-4 text-xs leading-relaxed">
                                {JSON.stringify(message.analysis.results, null, 2)}
                            </pre>
                        </CardContent>
                    </Card>
                )}

                {message.type === "upload-zone" && (
                    <div className="rounded-2xl rounded-tl-sm bg-muted p-4">
                        {message.text && (
                            <p className="mb-3 text-sm text-foreground">{message.text}</p>
                        )}
                    </div>
                )}
            </div>
        </div>
    );
}

// =====================================================================
// Main Page
// =====================================================================
export default function HomePage() {
    const [messages, setMessages] = useState<Message[]>([
        {
            id: "welcome",
            role: "assistant",
            type: "text",
            text: "Xin chào! Tôi là trợ lý phân tích video AI. Hãy gửi video để bắt đầu phân tích.",
        },
    ]);
    const [showUploadZone, setShowUploadZone] = useState(false);
    const [isUploading, setIsUploading] = useState(false);
    const [analyzingVideoIds, setAnalyzingVideoIds] = useState<string[]>([]);
    const [options, setOptions] = useState<Options>({
        frame_count: 20,
        threshold: 0.7,
    });
    const messagesEndRef = useRef<HTMLDivElement>(null);

    // Scroll to bottom when messages change
    useEffect(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }, [messages]);

    const addMessage = (msg: Omit<Message, "id">) => {
        setMessages((prev) => [...prev, { ...msg, id: Date.now().toString() + Math.random() }]);
    };
    const runAnalysis = async (video: VideoMetadata, options: Options) => {
        setAnalyzingVideoIds((current) => [...new Set([...current, video.id])]);
        const processingId = `processing-${video.id}`;
        setMessages((current) => [
            ...current.filter(
                (message) => message.id !== `error-${video.id}` && message.id !== processingId,
            ),
            {
                id: processingId,
                role: "assistant",
                type: "processing",
                text: "Đang chạy ba mô hình để phân tích video. Quá trình này có thể mất vài phút...",
                videoId: video.id,
            },
        ]);
        try {
            const analysis = await analyzeVideoApi(video.id, options);
            setMessages((current) => [
                ...current.filter(
                    (message) => message.id !== processingId && message.id !== `error-${video.id}`,
                ),
                {
                    id: `analysis-${video.id}`,
                    role: "assistant",
                    type: "result",
                    analysis,
                    videoId: video.id,
                },
            ]);
        } catch (error) {
            setMessages((current) => [
                ...current.filter(
                    (message) => message.id !== processingId && message.id !== `error-${video.id}`,
                ),
                {
                    id: `error-${video.id}`,
                    role: "assistant",
                    type: "result",
                    videoId: video.id,
                    text:
                        error instanceof Error
                            ? `Phân tích thất bại: ${error.message}`
                            : "Phân tích thất bại.",
                },
            ]);
        } finally {
            setAnalyzingVideoIds((current) => current.filter((id) => id !== video.id));
        }
    };
    const handleVideoUploaded = async (video: VideoMetadata) => {
        setIsUploading(false);
        setShowUploadZone(false);

        // Add user message: video sent
        addMessage({ role: "user", type: "video", video });

        // Assistant acknowledges
        addMessage({
            role: "assistant",
            type: "text",
            text: `Video "${video.original_name}" đã được tải lên thành công! (${video.file_size_human}${video.duration_seconds > 0 ? `, ${formatSeconds(video.duration_seconds)}` : ""})`,
        });
        await runAnalysis(video, options);
    };

    const handleSendVideoClick = () => {
        setShowUploadZone(true);
        addMessage({
            role: "assistant",
            type: "text",
            text: "Hãy chọn hoặc kéo thả file video bên dưới:",
        });
    };

    return (
        <div className="flex h-full flex-col bg-background">
            {/* Header */}
            <header className="border-b bg-white px-4 py-3 shadow-sm">
                <div className="mx-auto flex max-w-3xl items-center gap-3">
                    <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-primary text-primary-foreground shadow-sm">
                        <Video className="h-5 w-5 text-primary-foreground" />
                    </div>
                    <div>
                        <h1 className="text-sm font-semibold tracking-tight">Video AI Assistant</h1>
                        <p className="text-xs text-muted-foreground">Phân tích video bằng AI</p>
                    </div>
                    <div className="ml-auto flex items-center gap-2 rounded-full border bg-background px-3 py-1.5">
                        <span className="h-2 w-2 rounded-full bg-emerald-500" />
                        <span className="text-xs font-medium text-muted-foreground">Online</span>
                    </div>
                </div>
            </header>

            {/* Messages area */}
            {/* 1. Bọc ngoài bằng flex để chia cấu trúc trái (chat) - phải (options) */}
            <div className="flex h-screen w-full overflow-hidden bg-background text-foreground">
                {/* PHẦN CHAT BÊN TRÁI */}
                <main className="flex flex-1 flex-col overflow-hidden">
                    {/* Vùng chứa tin nhắn cuộn được */}
                    <div className="flex-1 overflow-y-auto">
                        <div className="mx-auto max-w-3xl space-y-6 px-4 py-6">
                            {messages.map((msg) => (
                                <MessageBubble
                                    key={msg.id}
                                    message={msg}
                                    isAnalyzing={(videoId) => analyzingVideoIds.includes(videoId)}
                                    onRetry={(videoId) => {
                                        const videoMessage = messages.find(
                                            (candidate) =>
                                                candidate.type === "video" &&
                                                candidate.video?.id === videoId,
                                        );
                                        if (videoMessage?.video)
                                            void runAnalysis(videoMessage.video, options);
                                    }}
                                />
                            ))}

                            {/* Upload zone shown inline after user clicks send video */}
                            {showUploadZone && (
                                <div className="ml-11">
                                    <VideoUploadZone
                                        onVideoUploaded={handleVideoUploaded}
                                        disabled={isUploading}
                                    />
                                </div>
                            )}

                            <div ref={messagesEndRef} />
                        </div>
                        <div></div>
                    </div>
                </main>

                {/* PHẦN OPTIONS BÊN PHẢI (Cố định chiều rộng, ví dụ w-80 hoặc w-96) */}
                <aside className="w-80 shrink-0 border-l border-border p-4 overflow-y-auto">
                    <h3 className="font-semibold text-lg mb-4">Cài đặt Phân tích</h3>

                    {/* Đặt các component hoặc input chỉnh options của bạn ở đây */}
                    <div className="space-y-4">
                        <div>
                            <Label className="text-sm font-medium mb-0.5">
                                Frame Count: {options.frame_count}
                            </Label>
                            <Slider
                                value={[options.frame_count]}
                                onValueChange={(value) =>
                                    setOptions((prev) => ({
                                        ...prev,
                                        frame_count: typeof value === "number" ? value : value[0],
                                    }))
                                }
                                min={5}
                                max={50}
                                step={5}
                                className="w-full"
                            />
                        </div>
                        <div>
                            <Label className="text-sm font-medium mb-0.5">
                                Threshold: {options.threshold}
                            </Label>
                            <Slider
                                value={[options.threshold]}
                                onValueChange={(value) =>
                                    setOptions((prev) => ({
                                        ...prev,
                                        threshold: typeof value === "number" ? value : value[0],
                                    }))
                                }
                                min={0}
                                max={1}
                                step={0.1}
                                className="w-full"
                            />
                        </div>
                    </div>
                </aside>
            </div>

            {/* Input bar at bottom */}
            <footer className="border-t bg-white px-4 py-3">
                <div className="mx-auto max-w-3xl">
                    <div className="flex items-center gap-2 rounded-xl border bg-background px-3 py-2">
                        <Button
                            variant="ghost"
                            size="icon"
                            className="h-8 w-8 shrink-0 text-muted-foreground hover:text-primary"
                            onClick={handleSendVideoClick}
                            disabled={showUploadZone || isUploading}
                            title="Gửi video"
                        >
                            <Paperclip className="h-4 w-4" />
                        </Button>

                        <input
                            placeholder="Gửi video để phân tích..."
                            className="outline-none border-none flex-1 text-sm text-muted-foreground select-none"
                        ></input>

                        <Button
                            size="sm"
                            className="h-8 shrink-0"
                            onClick={handleSendVideoClick}
                            disabled={showUploadZone || isUploading}
                        >
                            <Send className="h-4 w-4 mr-1.5" />
                            Gửi
                        </Button>
                    </div>
                    <p className="mt-2 text-center text-xs text-muted-foreground">
                        VisionAI Studio · Niên luận ngành KHMT · B2308360
                    </p>
                </div>
            </footer>
        </div>
    );
}
