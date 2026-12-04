"use client";

import React, { useState, useEffect, useRef, useMemo } from "react";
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
    History,
    Plus,
    Search,
    X,
} from "lucide-react";
import { VideoUploadZone } from "@/components/VideoUploadZone";
import { EvidenceGallery } from "@/components/EvidenceGallery";
import {
    VideoMetadata,
    VideoAnalysisResult,
    analyzeVideoApi,
    fetchProcessedMetadataApi,
    getStreamUrl,
    fetchVideosApi,
    API_BASE_URL,
} from "@/lib/api";
import { cn, formatSeconds } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import {
    SidebarProvider,
    Sidebar,
    SidebarHeader,
    SidebarContent,
    SidebarFooter,
    SidebarGroup,
    SidebarGroupLabel,
    SidebarGroupContent,
    SidebarMenu,
    SidebarMenuItem,
    SidebarMenuButton,
    SidebarTrigger,
} from "@/components/ui/sidebar";
import { Switch } from "@/components/ui/switch";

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
    raw_json: boolean;
}

// =====================================================================
// Sub-components
// =====================================================================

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

function MessageBubble({
    message,
    onRetry,
    isAnalyzing,
    raw_json,
}: {
    message: Message;
    onRetry: (videoId: string) => void;
    isAnalyzing: (videoId: string) => boolean;
    raw_json: boolean;
}) {
    const isUser = message.role === "user";

    return (
        <div className={cn("flex gap-3", isUser ? "flex-row-reverse" : "flex-row")}>
            {/* Avatar */}
            <div
                className={cn(
                    "flex size-8 shrink-0 items-center justify-center rounded-full text-white",
                    isUser ? "bg-primary" : "bg-muted border border-border text-foreground",
                )}
            >
                {isUser ? <User className="size-4" /> : <Bot className="size-4 text-foreground" />}
            </div>

            {/* Content */}
            <div
                className={cn(
                    "max-w-[80%] flex flex-col gap-2",
                    message.type === "upload-zone" ? "w-full max-w-lg" : "",
                )}
            >
                {message.type === "text" && (
                    <div
                        className={cn(
                            "rounded-2xl px-4 py-2.5 text-sm",
                            isUser
                                ? "rounded-tr-xs bg-primary text-primary-foreground"
                                : "rounded-tl-xs bg-muted text-foreground",
                        )}
                    >
                        {message.text}
                    </div>
                )}

                {message.type === "video" && message.video && <VideoCard video={message.video} />}

                {message.type === "processing" && (
                    <div className="flex items-center gap-2 rounded-2xl rounded-tl-xs bg-muted px-4 py-2.5 text-sm text-muted-foreground">
                        <Loader2 className="size-4 animate-spin text-primary" />
                        <span>{message.text}</span>
                    </div>
                )}

                {message.type === "result" && message.text && (
                    <div
                        className={cn(
                            "flex items-start gap-2 rounded-2xl rounded-tl-xs px-4 py-2.5 text-sm",
                            message.text?.includes("thất bại") || message.text?.includes("Lỗi")
                                ? "bg-destructive/10 text-destructive"
                                : "bg-emerald-50 text-emerald-800 border border-emerald-200 dark:bg-emerald-950/40 dark:border-emerald-800 dark:text-emerald-300",
                        )}
                    >
                        {message.text?.includes("thất bại") || message.text?.includes("Lỗi") ? (
                            <AlertCircle className="size-4 shrink-0 mt-0.5" />
                        ) : (
                            <CheckCircle className="size-4 shrink-0 mt-0.5 text-emerald-600" />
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
                                    <Loader2 className="mr-2 size-4 animate-spin" />
                                ) : (
                                    <RotateCcw data-icon="inline-start" />
                                )}
                                Thử lại
                            </Button>
                        )}
                    </div>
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
                            {/* Evidence Mini Gallery */}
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
                    <div className="rounded-2xl rounded-tl-xs bg-muted p-4">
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
        frame_count: 10,
        threshold: 0.7,
        raw_json: false,
    });

    // Lịch sử video
    const [videoHistory, setVideoHistory] = useState<VideoMetadata[]>([]);
    const [isLoadingHistory, setIsLoadingHistory] = useState(false);
    const [searchQuery, setSearchQuery] = useState("");
    const [activeVideoId, setActiveVideoId] = useState<string | null>(null);

    const messagesEndRef = useRef<HTMLDivElement>(null);

    // Scroll to bottom when messages change
    useEffect(() => {
        messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }, [messages]);

    // Tải danh sách lịch sử video khi khởi chạy
    const loadVideoHistory = async () => {
        setIsLoadingHistory(true);
        try {
            const list = await fetchVideosApi();
            setVideoHistory(list);
        } catch (err) {
            console.error("Lỗi khi tải danh sách video:", err);
        } finally {
            setIsLoadingHistory(false);
        }
    };

    useEffect(() => {
        loadVideoHistory();
    }, []);

    // Danh sách video lọc theo từ khóa tìm kiếm
    const filteredHistory = useMemo(() => {
        if (!searchQuery.trim()) return videoHistory;
        const q = searchQuery.toLowerCase();
        return videoHistory.filter((v) => v.original_name.toLowerCase().includes(q));
    }, [videoHistory, searchQuery]);

    const addMessage = (msg: Omit<Message, "id">) => {
        setMessages((prev) => [...prev, { ...msg, id: Date.now().toString() + Math.random() }]);
    };

    const runAnalysis = async (video: VideoMetadata, currentOptions: Options) => {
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
            const analysis = await analyzeVideoApi(video.id, currentOptions);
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
            // Cập nhật lại lịch sử
            loadVideoHistory();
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
        setActiveVideoId(video.id);

        // Add user message: video sent
        addMessage({ role: "user", type: "video", video });

        // Assistant acknowledges
        addMessage({
            role: "assistant",
            type: "text",
            text: `Video "${video.original_name}" đã được tải lên thành công! (${video.file_size_human}${video.duration_seconds > 0 ? `, ${formatSeconds(video.duration_seconds)}` : ""})`,
        });

        // Tải lại sidebar để hiển thị video mới
        loadVideoHistory();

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

    // Bắt đầu phiên trò chuyện mới
    const handleNewChat = () => {
        setActiveVideoId(null);
        setMessages([
            {
                id: "welcome",
                role: "assistant",
                type: "text",
                text: "Xin chào! Tôi là trợ lý phân tích video AI. Hãy gửi video để bắt đầu phân tích.",
            },
        ]);
        setShowUploadZone(true);
    };

    // Chọn xem lại video từ lịch sử sidebar: tải metadata đã lưu, không chạy lại pipeline
    const handleSelectVideoFromHistory = async (video: VideoMetadata) => {
        setActiveVideoId(video.id);
        setShowUploadZone(false);

        // Reset chat về video đã chọn
        setMessages([
            {
                id: `video-${video.id}`,
                role: "user",
                type: "video",
                video,
            },
        ]);

        // Thêm tin nhắn loading
        const loadingId = `loading-history-${video.id}`;
        setMessages((prev) => [
            ...prev,
            {
                id: loadingId,
                role: "assistant",
                type: "processing",
                text: "Đang tải kết quả phân tích đã lưu...",
                videoId: video.id,
            },
        ]);

        try {
            const meta = (await fetchProcessedMetadataApi(video.id)) as {
                video_id?: string;
                object?: {
                    frames_analyzed?: number;
                    counts?: Record<string, number>;
                    frames?: unknown[];
                };
                audio?: Record<string, unknown>;
                visual_classifier?: Record<string, unknown>;
                concepts?: Record<string, unknown>;
            };

            const analysis: VideoAnalysisResult = {
                video_id: video.id,
                results: {
                    audio: meta.audio ?? {},
                    visual_classifier: meta.visual_classifier ?? {},
                    objects: meta.object ?? {},
                    object: meta.object ?? {},
                    concepts: meta.concepts ?? {},
                },
            };

            setMessages((prev) =>
                prev
                    .filter((m) => m.id !== loadingId)
                    .concat({
                        id: `analysis-${video.id}`,
                        role: "assistant",
                        type: "result",
                        analysis,
                        videoId: video.id,
                    }),
            );
        } catch (error) {
            const isNotAnalyzed = error instanceof Error && error.message === "NOT_ANALYZED";
            setMessages((prev) =>
                prev
                    .filter((m) => m.id !== loadingId)
                    .concat({
                        id: `history-msg-${video.id}`,
                        role: "assistant",
                        type: "text",
                        text: isNotAnalyzed
                            ? `Video "${video.original_name}" chưa được phân tích. Nhấn nút phân tích bên dưới để bắt đầu.`
                            : `Không thể tải kết quả: ${error instanceof Error ? error.message : "Lỗi không xác định"}`,
                    }),
            );

            if (isNotAnalyzed) {
                // Cho người dùng lựa chọn chạy phân tích mới
                setMessages((prev) => [
                    ...prev,
                    {
                        id: `analyze-prompt-${video.id}`,
                        role: "assistant",
                        type: "upload-zone",
                        videoId: video.id,
                    },
                ]);
            }
        }
    };

    return (
        <SidebarProvider defaultOpen={true}>
            <div className="flex h-screen w-full flex-col bg-background overflow-hidden text-foreground">
                {/* Header */}
                <header className="border-b border-border bg-card px-4 py-2.5 shadow-2xs shrink-0 z-10">
                    <div className="flex items-center justify-between gap-3">
                        <div className="flex items-center gap-2.5">
                            {/* Nút Toggle Sidebar của Shadcn */}
                            <SidebarTrigger />

                            <div className="flex size-8 items-center justify-center rounded-lg bg-primary text-primary-foreground shadow-2xs">
                                <Video className="size-4.5 text-primary-foreground" />
                            </div>
                            <div>
                                <h1 className="text-sm font-semibold tracking-tight leading-none">
                                    Video AI Assistant
                                </h1>
                                <p className="text-[11px] text-muted-foreground mt-0.5">
                                    Phân tích nghệ thuật biểu diễn đa phương thức
                                </p>
                            </div>
                        </div>

                        <div className="flex items-center gap-2">
                            <div className="flex items-center gap-1.5 rounded-full border border-border bg-background px-2.5 py-1">
                                <span className="size-2 rounded-full bg-emerald-500" />
                                <span className="text-xs font-medium text-muted-foreground">
                                    Online
                                </span>
                            </div>
                        </div>
                    </div>
                </header>

                {/* Khung nội dung chính: 3 cột (Shadcn Sidebar | Chat Center | Right Options) */}
                <div className="flex flex-1 w-full min-h-0 overflow-hidden bg-background">
                    {/* 1. THANH SIDEBAR BÊN TRÁI: DÙNG COMPONENT SHADCN SIDEBAR (<aside>) */}
                    <Sidebar side="left" collapsible="offcanvas">
                        <SidebarHeader>
                            <div className="flex items-center justify-between gap-2">
                                <div className="flex items-center gap-2">
                                    <History className="size-4 text-primary" />
                                    <span className="text-sm font-semibold text-foreground">
                                        Lịch sử phân tích
                                    </span>
                                    <Badge variant="secondary" className="text-[10px] px-1.5 py-0">
                                        {filteredHistory.length}
                                    </Badge>
                                </div>
                                <SidebarTrigger />
                            </div>

                            {/* Nút cuộc trò chuyện mới */}
                            <Button
                                variant="outline"
                                size="sm"
                                className="w-full justify-start gap-2 shadow-2xs font-medium mt-1"
                                onClick={handleNewChat}
                            >
                                <Plus data-icon="inline-start" />
                                Cuộc trò chuyện mới
                            </Button>
                        </SidebarHeader>

                        <SidebarContent>
                            {/* Thanh tìm kiếm video trong lịch sử */}
                            <div className="p-2 pb-0">
                                <div className="relative">
                                    <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 size-3.5 text-muted-foreground pointer-events-none" />
                                    <Input
                                        placeholder="Tìm video đã phân tích..."
                                        value={searchQuery}
                                        onChange={(e) => setSearchQuery(e.target.value)}
                                        className="pl-8 pr-7 text-xs"
                                    />
                                    {searchQuery && (
                                        <button
                                            type="button"
                                            onClick={() => setSearchQuery("")}
                                            className="absolute right-2 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground cursor-pointer"
                                        >
                                            <X className="size-3" />
                                        </button>
                                    )}
                                </div>
                            </div>

                            <SidebarGroup>
                                <SidebarGroupLabel>Video đã tải lên</SidebarGroupLabel>
                                <SidebarGroupContent>
                                    <SidebarMenu>
                                        {isLoadingHistory ? (
                                            <div className="flex items-center justify-center p-6 text-xs text-muted-foreground gap-2">
                                                <Loader2 className="size-4 animate-spin text-primary" />
                                                <span>Đang tải lịch sử...</span>
                                            </div>
                                        ) : filteredHistory.length === 0 ? (
                                            <div className="flex flex-col items-center justify-center p-6 text-center text-xs text-muted-foreground gap-2">
                                                <Film className="size-8 text-muted-foreground/40" />
                                                <span>
                                                    {searchQuery
                                                        ? "Không tìm thấy video phù hợp."
                                                        : "Chưa có video nào trong lịch sử."}
                                                </span>
                                            </div>
                                        ) : (
                                            filteredHistory.map((video) => {
                                                const isActive = activeVideoId === video.id;
                                                return (
                                                    <SidebarMenuItem key={video.id}>
                                                        <SidebarMenuButton
                                                            isActive={isActive}
                                                            onClick={() =>
                                                                handleSelectVideoFromHistory(video)
                                                            }
                                                            className="flex-col items-start gap-1 p-2 h-auto"
                                                        >
                                                            <div className="flex items-center gap-2 w-full">
                                                                <Film
                                                                    className={cn(
                                                                        "size-3.5 shrink-0",
                                                                        isActive
                                                                            ? "text-primary"
                                                                            : "text-muted-foreground",
                                                                    )}
                                                                />
                                                                <span className="font-medium truncate flex-1">
                                                                    {video.original_name}
                                                                </span>
                                                            </div>
                                                            <div className="flex items-center justify-between w-full text-[11px] text-muted-foreground pl-5.5">
                                                                <span>{video.file_size_human}</span>
                                                                {video.duration_seconds > 0 && (
                                                                    <span>
                                                                        {formatSeconds(
                                                                            video.duration_seconds,
                                                                        )}
                                                                    </span>
                                                                )}
                                                            </div>
                                                        </SidebarMenuButton>
                                                    </SidebarMenuItem>
                                                );
                                            })
                                        )}
                                    </SidebarMenu>
                                </SidebarGroupContent>
                            </SidebarGroup>
                        </SidebarContent>

                        <SidebarFooter>
                            <div className="flex items-center justify-between text-[11px] text-muted-foreground">
                                <span>{videoHistory.length} video đã lưu</span>
                                <Button
                                    variant="ghost"
                                    size="sm"
                                    className="h-6 px-1.5 text-[11px]"
                                    onClick={loadVideoHistory}
                                    title="Tải lại danh sách"
                                >
                                    <RotateCcw data-icon="inline-start" />
                                    Làm mới
                                </Button>
                            </div>
                        </SidebarFooter>
                    </Sidebar>

                    {/* 2. KHUNG CHAT Ở GIỮA */}
                    <main className="flex flex-1 flex-col overflow-hidden h-full">
                        {/* Vùng chứa tin nhắn cuộn được */}
                        <div className="flex-1 overflow-y-auto">
                            <div className="mx-auto max-w-3xl flex flex-col gap-6 px-4 py-6">
                                {messages.map((msg) => (
                                    <MessageBubble
                                        key={msg.id}
                                        raw_json={options.raw_json}
                                        message={msg}
                                        isAnalyzing={(videoId) =>
                                            analyzingVideoIds.includes(videoId)
                                        }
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
                        </div>

                        {/* Input bar ở cuối khung chat */}
                        <footer className="border-t border-border bg-card px-4 py-3 shrink-0">
                            <div className="mx-auto max-w-3xl">
                                <div className="flex items-center gap-2 rounded-xl border border-border bg-background px-3 py-2">
                                    <Button
                                        variant="ghost"
                                        size="icon"
                                        className="size-8 shrink-0 text-muted-foreground hover:text-primary"
                                        onClick={handleSendVideoClick}
                                        disabled={showUploadZone || isUploading}
                                        title="Gửi video"
                                    >
                                        <Paperclip data-icon="inline-start" />
                                    </Button>

                                    <input
                                        placeholder="Gửi video để phân tích..."
                                        className="outline-none border-none flex-1 text-sm text-foreground placeholder:text-muted-foreground bg-transparent"
                                    />

                                    <Button
                                        size="sm"
                                        className="h-8 shrink-0"
                                        onClick={handleSendVideoClick}
                                        disabled={showUploadZone || isUploading}
                                    >
                                        <Send data-icon="inline-start" />
                                        Gửi
                                    </Button>
                                </div>
                                <p className="mt-2 text-center text-xs text-muted-foreground">
                                    VisionAI Studio · Niên luận ngành KHMT · B2308360
                                </p>
                            </div>
                        </footer>
                    </main>

                    {/* 3. PHẦN OPTIONS BÊN PHẢI (Cố định chiều rộng w-80) */}
                    <aside className="w-80 shrink-0 border-l border-border p-4 overflow-y-auto bg-card/40">
                        <h3 className="font-semibold text-lg mb-4 text-foreground">
                            Cài đặt Phân tích
                        </h3>

                        <div className="flex flex-col gap-4">
                            <div>
                                <Label className="text-sm font-medium mb-1 block">
                                    Frame Count: {options.frame_count}
                                </Label>
                                <Slider
                                    value={[options.frame_count]}
                                    onValueChange={(value) =>
                                        setOptions((prev) => ({
                                            ...prev,
                                            frame_count:
                                                typeof value === "number" ? value : value[0],
                                        }))
                                    }
                                    min={5}
                                    max={50}
                                    step={5}
                                    className="w-full"
                                />
                            </div>
                            <div>
                                <Label className="text-sm font-medium mb-1 block">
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
                            <div>
                                <Switch
                                    id="raw-json"
                                    checked={Boolean(options.raw_json)}
                                    onCheckedChange={(checked) =>
                                        setOptions((prev) => ({ ...prev, raw_json: checked }))
                                    }
                                />
                                <Label htmlFor="raw-json">Hiển thị raw JSON</Label>
                            </div>
                        </div>
                    </aside>
                </div>
            </div>
        </SidebarProvider>
    );
}
