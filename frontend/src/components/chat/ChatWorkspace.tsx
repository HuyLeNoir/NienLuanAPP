"use client";

import { useState, useEffect, useRef, useMemo, useCallback, type ChangeEvent } from "react";
import { useRouter } from "next/navigation";
import {
    Video,
    Send,
    Paperclip,
    Loader2,
    Film,
    RotateCcw,
    History,
    Plus,
    Search,
    X,
} from "lucide-react";
import { MessageBubble } from "@/components/chat/MessageBubble";
import {
    VideoMetadata,
    VideoAnalysisResult,
    CulturalInsight,
    RagCitation,
    ChatTurn,
    ChatHistoryMessageDto,
    ChatHistoryStorageDto,
    ConversationMessageDto,
    VideoAttachmentDto,
    VideoAnalysisOptionsDto,
    analyzeVideoApi,
    fetchProcessedMetadataApi,
    fetchVideoInsightApi,
    chatWithVideoApi,
    fetchVideosApi,
    uploadVideoApi,
} from "@/lib/api";
import { cn, formatBytes, formatSeconds } from "@/lib/utils";
import { getVideoFileValidationError } from "@/lib/video-file";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import {
    InputGroup,
    InputGroupAddon,
    InputGroupButton,
    InputGroupTextarea,
} from "@/components/ui/input-group";
import {
    Attachment,
    AttachmentAction,
    AttachmentActions,
    AttachmentContent,
    AttachmentDescription,
    AttachmentMedia,
    AttachmentTitle,
} from "@/components/ui/attachment";
import { Alert, AlertDescription } from "@/components/ui/alert";
import {
    MessageScroller,
    MessageScrollerButton,
    MessageScrollerContent,
    MessageScrollerItem,
    MessageScrollerProvider,
    MessageScrollerViewport,
} from "@/components/ui/message-scroller";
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
import { Spinner } from "@/components/ui/spinner";

// =====================================================================
// Types
// =====================================================================
type Message = ConversationMessageDto;
type StoredChatMessage = ChatHistoryMessageDto;

type Options = VideoAnalysisOptionsDto & {
    raw_json: boolean;
};

const CHAT_HISTORY_STORAGE_KEY = "visionai-chat-history-v1";
const MAX_STORED_CHAT_MESSAGES = 100;

function isRagCitation(value: unknown): value is RagCitation {
    if (typeof value !== "object" || value === null) return false;
    const citation = value as Record<string, unknown>;
    return (
        typeof citation.chunk_id === "string" &&
        typeof citation.art_type === "string" &&
        typeof citation.source_title === "string" &&
        typeof citation.section === "string" &&
        typeof citation.score === "number" &&
        typeof citation.excerpt === "string"
    );
}

function isVideoAttachment(value: unknown): value is VideoAttachmentDto {
    if (typeof value !== "object" || value === null) return false;
    const attachment = value as Record<string, unknown>;
    return typeof attachment.name === "string" && typeof attachment.sizeBytes === "number";
}

function isStoredChatMessage(value: unknown): value is StoredChatMessage {
    if (typeof value !== "object" || value === null) return false;
    const message = value as Record<string, unknown>;
    const isChatMessageId =
        typeof message.id === "string" &&
        /^chat-(user|ans|err)-/.test(message.id);

    return (
        isChatMessageId &&
        (message.role === "user" || message.role === "assistant") &&
        message.type === "text" &&
        typeof message.text === "string" &&
        typeof message.videoId === "string" &&
        (message.attachment === undefined || isVideoAttachment(message.attachment)) &&
        (message.citations === undefined ||
            (Array.isArray(message.citations) && message.citations.every(isRagCitation)))
    );
}

function readStoredChatHistories(): ChatHistoryStorageDto {
    try {
        const serialized = window.localStorage.getItem(CHAT_HISTORY_STORAGE_KEY);
        if (!serialized) return {};

        const parsed: unknown = JSON.parse(serialized);
        if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
            throw new Error("Dữ liệu lịch sử chat trong localStorage không hợp lệ.");
        }

        const histories: ChatHistoryStorageDto = {};
        for (const [videoId, messages] of Object.entries(parsed as Record<string, unknown>)) {
            histories[videoId] = Array.isArray(messages)
                ? messages.filter(isStoredChatMessage).slice(-MAX_STORED_CHAT_MESSAGES)
                : [];
        }
        return histories;
    } catch (error) {
        console.error("Không thể đọc lịch sử chat đã lưu:", error);
        return {};
    }
}

function readStoredChatHistory(videoId: string): StoredChatMessage[] {
    return readStoredChatHistories()[videoId] ?? [];
}

function persistChatMessage(videoId: string, message: StoredChatMessage) {
    try {
        const histories = readStoredChatHistories();
        histories[videoId] = [...(histories[videoId] ?? []), message].slice(
            -MAX_STORED_CHAT_MESSAGES,
        );
        window.localStorage.setItem(CHAT_HISTORY_STORAGE_KEY, JSON.stringify(histories));
    } catch (error) {
        console.error("Không thể lưu lịch sử chat:", error);
    }
}

// =====================================================================
// Main Page
// =====================================================================
interface ChatWorkspaceProps {
    initialVideoId?: string;
}

export default function ChatWorkspace({ initialVideoId }: ChatWorkspaceProps) {
    const router = useRouter();
    const [messages, setMessages] = useState<Message[]>([
        {
            id: "welcome",
            role: "assistant",
            type: "text",
            text: "Xin chào! Tôi là trợ lý phân tích video AI. Hãy đính kèm video và đặt câu hỏi để bắt đầu.",
        },
    ]);
    const [isUploadingVideo, setIsUploadingVideo] = useState(false);
    const [uploadProgress, setUploadProgress] = useState(0);
    const [selectedVideoFile, setSelectedVideoFile] = useState<File | null>(null);
    const [attachmentError, setAttachmentError] = useState<string | null>(null);
    const fileInputRef = useRef<HTMLInputElement>(null);
    const [analyzingVideoIds, setAnalyzingVideoIds] = useState<string[]>([]);
    const [options, setOptions] = useState<Options>({
        frame_count: 10,
        threshold: 0.7,
        raw_json: false,
    });

    // Lịch sử video
    const [videoHistory, setVideoHistory] = useState<VideoMetadata[]>([]);
    const [isLoadingHistory, setIsLoadingHistory] = useState(false);
    const [hasLoadedVideoHistory, setHasLoadedVideoHistory] = useState(false);
    const [searchQuery, setSearchQuery] = useState("");
    const [activeVideoId, setActiveVideoId] = useState<string | null>(null);
    const activeVideoIdRef = useRef<string | null>(null);
    const initializedVideoIdRef = useRef<string | null>(null);
    const [chatMessagesByVideoId, setChatMessagesByVideoId] = useState<
        Record<string, StoredChatMessage[]>
    >({});

    // RAG Cultural Insight & Chat state
    const [insightsByVideoId, setInsightsByVideoId] = useState<Record<string, CulturalInsight>>({});
    const [insightLoadingIds, setInsightLoadingIds] = useState<string[]>([]);
    const [insightErrors, setInsightErrors] = useState<Record<string, string>>({});
    const [chatInput, setChatInput] = useState("");
    const [isSendingChat, setIsSendingChat] = useState(false);

    const visibleMessages = useMemo(() => {
        if (!activeVideoId) return messages;

        const isChatLoadingMessage = (message: Message) =>
            message.type === "processing" && message.id.startsWith("chat-loading-");
        const conversationMessages = chatMessagesByVideoId[activeVideoId] ?? [];
        const chatLoadingMessages = messages.filter(
            (message) =>
                isChatLoadingMessage(message) && message.videoId === activeVideoId,
        );
        const nonChatMessages = messages.filter((message) => !isChatLoadingMessage(message));
        const videoMessages = nonChatMessages.filter((message) => message.type === "video");
        const analysisMessages = nonChatMessages.filter(
            (message) => message.type === "result" && message.analysis,
        );
        const otherMessages = nonChatMessages.filter(
            (message) => message.type !== "video" && !(message.type === "result" && message.analysis),
        );
        const firstUserMessage = conversationMessages.find(
            (message) => message.role === "user",
        );
        const remainingConversationMessages = conversationMessages.filter(
            (message) => message.id !== firstUserMessage?.id,
        );

        return [
            ...videoMessages,
            ...(firstUserMessage ? [firstUserMessage] : []),
            ...otherMessages,
            ...analysisMessages,
            ...remainingConversationMessages,
            ...chatLoadingMessages,
        ];
    }, [activeVideoId, chatMessagesByVideoId, messages]);

    // Tải danh sách lịch sử video khi khởi chạy
    const loadVideoHistory = useCallback(async () => {
        setIsLoadingHistory(true);
        try {
            const list = await fetchVideosApi();
            setVideoHistory(list);
        } catch (err) {
            console.error("Lỗi khi tải danh sách video:", err);
        } finally {
            setIsLoadingHistory(false);
            setHasLoadedVideoHistory(true);
        }
    }, []);

    useEffect(() => {
        void loadVideoHistory();
    }, [loadVideoHistory]);

    // Danh sách video lọc theo từ khóa tìm kiếm
    const filteredHistory = useMemo(() => {
        if (!searchQuery.trim()) return videoHistory;
        const q = searchQuery.toLowerCase();
        return videoHistory.filter((v) => v.original_name.toLowerCase().includes(q));
    }, [videoHistory, searchQuery]);

    const appendChatMessage = (videoId: string, message: StoredChatMessage) => {
        persistChatMessage(videoId, message);
        setChatMessagesByVideoId((prev) => ({
            ...prev,
            [videoId]: [...(prev[videoId] ?? []), message].slice(
                -MAX_STORED_CHAT_MESSAGES,
            ),
        }));
    };

    const loadVideoInsight = useCallback(async (videoId: string, force = false) => {
        setInsightLoadingIds((prev) => [...new Set([...prev, videoId])]);
        setInsightErrors((prev) => {
            const next = { ...prev };
            delete next[videoId];
            return next;
        });
        try {
            const insight = await fetchVideoInsightApi(videoId, force);
            setInsightsByVideoId((prev) => ({ ...prev, [videoId]: insight }));
        } catch (err) {
            setInsightErrors((prev) => ({
                ...prev,
                [videoId]: err instanceof Error ? err.message : "Lỗi không xác định",
            }));
        } finally {
            setInsightLoadingIds((prev) => prev.filter((id) => id !== videoId));
        }
    }, []);

    const handleSendChat = async (overrideText?: string) => {
        const question = (overrideText ?? chatInput).trim();
        const attachedFile = selectedVideoFile;
        if (
            !question ||
            (!activeVideoId && !attachedFile) ||
            isSendingChat
        ) {
            return;
        }

        let videoId = activeVideoId;
        let uploadedVideo: VideoMetadata | null = null;
        let analysisSucceeded = false;
        setIsSendingChat(true);

        try {
            if (attachedFile) {
                setIsUploadingVideo(true);
                setAttachmentError(null);
                setUploadProgress(0);
                const uploaded = await uploadVideoApi(attachedFile, setUploadProgress);
                uploadedVideo = uploaded;
                videoId = uploaded.id;
                setSelectedVideoFile(null);
                activeVideoIdRef.current = uploaded.id;
                setActiveVideoId(uploaded.id);
                setVideoHistory((previous) => [
                    uploaded,
                    ...previous.filter((video) => video.id !== uploaded.id),
                ]);
                const savedMessages = readStoredChatHistory(uploaded.id);
                setChatMessagesByVideoId((previous) => ({
                    ...previous,
                    [uploaded.id]: previous[uploaded.id] ?? savedMessages,
                }));
                setMessages([
                    {
                        id: `video-${uploaded.id}`,
                        role: "user",
                        type: "video",
                        video: uploaded,
                        videoId: uploaded.id,
                    },
                ]);
                void loadVideoHistory();
            }

            if (!videoId) return;
            const conversationVideoId = videoId;

            const previousMessages =
                chatMessagesByVideoId[conversationVideoId] ??
                (uploadedVideo ? readStoredChatHistory(conversationVideoId) : []);
            const history: ChatTurn[] = previousMessages.slice(-8).map((message) => ({
                role: message.role === "user" ? "user" : "model",
                content: message.text,
            }));
            const userMessage: StoredChatMessage = {
                id: `chat-user-${Date.now()}`,
                role: "user",
                type: "text",
                text: question,
                videoId: conversationVideoId,
                ...(attachedFile
                    ? {
                          attachment: {
                              name: attachedFile.name,
                              sizeBytes: attachedFile.size,
                          },
                      }
                    : {}),
            };
            appendChatMessage(conversationVideoId, userMessage);
            if (!overrideText) setChatInput("");

            if (uploadedVideo) {
                analysisSucceeded = await runAnalysis(uploadedVideo, options);
                if (!analysisSucceeded) return;
            }

            const pendingMsgId = `chat-loading-${Date.now()}`;
            setMessages((previous) => [
                ...previous,
                {
                    id: pendingMsgId,
                    role: "assistant",
                    type: "processing",
                    text: "Đang truy vấn VectorDB và tổng hợp câu trả lời...",
                    videoId: conversationVideoId,
                },
            ]);

            try {
                const response = await chatWithVideoApi(
                    conversationVideoId,
                    question,
                    history,
                );
                appendChatMessage(conversationVideoId, {
                    id: `chat-ans-${Date.now()}`,
                    role: "assistant",
                    type: "text",
                    text: response.answer,
                    citations: response.citations,
                    videoId: conversationVideoId,
                });
            } catch (error: unknown) {
                appendChatMessage(conversationVideoId, {
                    id: `chat-err-${Date.now()}`,
                    role: "assistant",
                    type: "text",
                    text: `Xin lỗi, không thể xử lý câu hỏi: ${error instanceof Error ? error.message : "Lỗi không xác định"}`,
                    videoId: conversationVideoId,
                });
            } finally {
                setMessages((previous) =>
                    previous.filter((message) => message.id !== pendingMsgId),
                );
            }
        } catch (error: unknown) {
            if (attachedFile && !uploadedVideo) {
                setAttachmentError(
                    error instanceof Error ? error.message : "Không thể tải video lên.",
                );
            } else if (videoId) {
                appendChatMessage(videoId, {
                    id: `chat-err-${Date.now()}`,
                    role: "assistant",
                    type: "text",
                    text: `Xin lỗi, không thể xử lý câu hỏi: ${error instanceof Error ? error.message : "Lỗi không xác định"}`,
                    videoId,
                });
            }
        } finally {
            setIsSendingChat(false);
            setIsUploadingVideo(false);
            setUploadProgress(0);
            if (
                uploadedVideo &&
                analysisSucceeded &&
                activeVideoIdRef.current === uploadedVideo.id
            ) {
                router.push(`/${encodeURIComponent(uploadedVideo.id)}`);
            }
        }
    };

    const runAnalysis = async (video: VideoMetadata, currentOptions: Options) => {
        setAnalyzingVideoIds((current) => [...new Set([...current, video.id])]);
        const processingId = `processing-${video.id}`;
        if (activeVideoIdRef.current === video.id) {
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
        }
        try {
            const analysis = await analyzeVideoApi(video.id, currentOptions);
            if (activeVideoIdRef.current === video.id) {
                setMessages((current) => [
                    ...current.filter(
                        (message) =>
                            message.id !== processingId && message.id !== `error-${video.id}`,
                    ),
                    {
                        id: `analysis-${video.id}`,
                        role: "assistant",
                        type: "result",
                        analysis,
                        videoId: video.id,
                    },
                ]);
            }
            // Cập nhật lại lịch sử & tự động sinh thuyết minh RAG
            loadVideoHistory();
            void loadVideoInsight(video.id);
            return true;
        } catch (error) {
            if (activeVideoIdRef.current === video.id) {
                setMessages((current) => [
                    ...current.filter(
                        (message) =>
                            message.id !== processingId && message.id !== `error-${video.id}`,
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
            }
            return false;
        } finally {
            setAnalyzingVideoIds((current) => current.filter((id) => id !== video.id));
        }
    };

    const handleVideoFileChange = (event: ChangeEvent<HTMLInputElement>) => {
        const file = event.target.files?.[0];
        event.target.value = "";
        if (!file) return;

        const validationError = getVideoFileValidationError(file);
        if (validationError) {
            setSelectedVideoFile(null);
            setAttachmentError(validationError);
            return;
        }

        setSelectedVideoFile(file);
        setAttachmentError(null);
    };

    // Bắt đầu phiên trò chuyện mới
    const handleNewChat = () => {
        router.push("/");
        activeVideoIdRef.current = null;
        setActiveVideoId(null);
        setChatInput("");
        setSelectedVideoFile(null);
        setAttachmentError(null);
        setMessages([
            {
                id: "welcome",
                role: "assistant",
                type: "text",
                text: "Xin chào! Tôi là trợ lý phân tích video AI. Hãy đính kèm video và đặt câu hỏi để bắt đầu.",
            },
        ]);
    };

    // Chọn xem lại video từ lịch sử sidebar: tải metadata đã lưu, không chạy lại pipeline
    const handleSelectVideoFromHistory = useCallback(async (video: VideoMetadata) => {
        activeVideoIdRef.current = video.id;
        setActiveVideoId(video.id);
        setSelectedVideoFile(null);
        setAttachmentError(null);
        const savedChatMessages = readStoredChatHistory(video.id);
        setChatMessagesByVideoId((prev) => ({
            ...prev,
            [video.id]: savedChatMessages,
        }));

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
            const meta = await fetchProcessedMetadataApi(video.id);

            if (activeVideoIdRef.current !== video.id) return;

            if (meta.cultural_insight && meta.cultural_insight.summary) {
                setInsightsByVideoId((prev) => ({
                    ...prev,
                    [video.id]: meta.cultural_insight!,
                }));
            } else {
                void loadVideoInsight(video.id);
            }

            const analysis: VideoAnalysisResult = {
                video_id: video.id,
                results: {
                    audio: meta.audio ?? {},
                    visual_classifier: meta.visual_classifier ?? {},
                    objects: meta.object ?? meta.objects ?? {},
                    object: meta.object ?? meta.objects ?? {},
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
            if (activeVideoIdRef.current !== video.id) return;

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
    }, [loadVideoInsight]);

    useEffect(() => {
        if (
            !initialVideoId ||
            !hasLoadedVideoHistory ||
            initializedVideoIdRef.current === initialVideoId
        ) {
            return;
        }

        initializedVideoIdRef.current = initialVideoId;
        const video = videoHistory.find((item) => item.id === initialVideoId);
        if (video) {
            void handleSelectVideoFromHistory(video);
            return;
        }

        activeVideoIdRef.current = initialVideoId;
        setActiveVideoId(initialVideoId);
        setMessages([
            {
                id: `missing-video-${initialVideoId}`,
                role: "assistant",
                type: "text",
                text: "Không tìm thấy video trong lịch sử.",
            },
        ]);
    }, [
        handleSelectVideoFromHistory,
        hasLoadedVideoHistory,
        initialVideoId,
        videoHistory,
    ]);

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
                                disabled={isSendingChat}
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
                                                                router.push(
                                                                    `/${encodeURIComponent(video.id)}`,
                                                                )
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
                        <MessageScrollerProvider
                            key={activeVideoId ?? "new-chat"}
                            autoScroll
                            defaultScrollPosition="last-anchor"
                        >
                            <MessageScroller className="flex-1">
                                <MessageScrollerViewport>
                                    <MessageScrollerContent className="mx-auto w-full max-w-3xl gap-6 px-4 py-6">
                                        {visibleMessages.map((msg) => (
                                            <MessageScrollerItem
                                                key={msg.id}
                                                messageId={msg.id}
                                                scrollAnchor={msg.role === "user"}
                                            >
                                                <MessageBubble
                                                    raw_json={options.raw_json}
                                                    message={msg}
                                                    insight={
                                                        msg.videoId
                                                            ? insightsByVideoId[msg.videoId]
                                                            : undefined
                                                    }
                                                    isInsightLoading={
                                                        msg.videoId
                                                            ? insightLoadingIds.includes(msg.videoId)
                                                            : false
                                                    }
                                                    insightError={
                                                        msg.videoId
                                                            ? insightErrors[msg.videoId]
                                                            : undefined
                                                    }
                                                    onRegenerateInsight={(videoId) =>
                                                        void loadVideoInsight(videoId, true)
                                                    }
                                                    isAnalyzing={(videoId) =>
                                                        analyzingVideoIds.includes(videoId)
                                                    }
                                                    onRetry={(videoId) => {
                                                        const videoMessage = messages.find(
                                                            (
                                                                candidate,
                                                            ): candidate is Extract<
                                                                Message,
                                                                { type: "video" }
                                                            > =>
                                                                candidate.type === "video" &&
                                                                candidate.video.id === videoId,
                                                        );
                                                        if (videoMessage) {
                                                            void runAnalysis(
                                                                videoMessage.video,
                                                                options,
                                                            );
                                                        }
                                                    }}
                                                />
                                            </MessageScrollerItem>
                                        ))}

                                    </MessageScrollerContent>
                                </MessageScrollerViewport>
                                <MessageScrollerButton />
                            </MessageScroller>
                        </MessageScrollerProvider>

                        {/* Input bar ở cuối khung chat */}
                        <footer className="border-t border-border bg-card px-4 py-3 shrink-0">
                            <div className="mx-auto max-w-3xl">
                                {activeVideoId && !analyzingVideoIds.includes(activeVideoId) && (
                                    <div className="mb-2 flex flex-wrap gap-2">
                                        {[
                                            "Tổng quan và lịch sử hình thành thể loại này?",
                                            "Ý nghĩa các nhạc cụ và trang phục xuất hiện trong video?",
                                            "Đặc trưng âm nhạc và giá trị bảo tồn di sản?",
                                        ].map((prompt) => (
                                            <Button
                                                key={prompt}
                                                variant="outline"
                                                size="sm"
                                                className="shrink-0 rounded-full text-[11px]"
                                                disabled={isSendingChat}
                                                onClick={() => void handleSendChat(prompt)}
                                            >
                                                {prompt}
                                            </Button>
                                        ))}
                                    </div>
                                )}

                                <form
                                    onSubmit={(event) => {
                                        event.preventDefault();
                                        void handleSendChat();
                                    }}
                                >
                                    {attachmentError && (
                                        <Alert variant="destructive" className="mb-2">
                                            <AlertDescription>{attachmentError}</AlertDescription>
                                        </Alert>
                                    )}
                                    <input
                                        ref={fileInputRef}
                                        type="file"
                                        accept="video/mp4,video/x-m4v,video/*"
                                        className="hidden"
                                        disabled={isSendingChat}
                                        onChange={handleVideoFileChange}
                                    />
                                    <InputGroup>
                                        <InputGroupTextarea
                                            value={chatInput}
                                            onChange={(event) => setChatInput(event.target.value)}
                                            onKeyDown={(event) => {
                                                if (event.key === "Enter" && !event.shiftKey) {
                                                    event.preventDefault();
                                                    event.currentTarget.form?.requestSubmit();
                                                }
                                            }}
                                            disabled={isSendingChat}
                                            placeholder={
                                                activeVideoId
                                                    ? "Đặt câu hỏi về di sản, âm nhạc, nhạc cụ hoặc trang phục trong video..."
                                                    : "Đính kèm video và nhập câu hỏi..."
                                            }
                                            className="min-h-12 max-h-36 p-3"
                                        />
                                        {selectedVideoFile && (
                                            <InputGroupAddon
                                                align="block-start"
                                                className="justify-start"
                                            >
                                                <Attachment
                                                    state={
                                                        isUploadingVideo
                                                            ? "uploading"
                                                            : attachmentError
                                                              ? "error"
                                                              : "idle"
                                                    }
                                                    size="sm"
                                                >
                                                    <AttachmentMedia>
                                                        <Film />
                                                    </AttachmentMedia>
                                                    <AttachmentContent>
                                                        <AttachmentTitle>
                                                            {selectedVideoFile.name}
                                                        </AttachmentTitle>
                                                        <AttachmentDescription>
                                                            {isUploadingVideo
                                                                ? `Đang tải lên ${uploadProgress}%`
                                                                : `${formatBytes(selectedVideoFile.size)} · sẽ tải lên khi gửi`}
                                                        </AttachmentDescription>
                                                    </AttachmentContent>
                                                    <AttachmentActions>
                                                        <AttachmentAction
                                                            aria-label="Xóa video đính kèm"
                                                            disabled={isSendingChat}
                                                            onClick={() => {
                                                                setSelectedVideoFile(null);
                                                                setAttachmentError(null);
                                                            }}
                                                        >
                                                            <X />
                                                        </AttachmentAction>
                                                    </AttachmentActions>
                                                </Attachment>
                                            </InputGroupAddon>
                                        )}
                                        <InputGroupAddon align="block-end">
                                            <InputGroupButton
                                                variant="ghost"
                                                size="icon-sm"
                                                className="shrink-0 text-muted-foreground hover:text-primary"
                                                onClick={() => fileInputRef.current?.click()}
                                                disabled={isSendingChat}
                                                title="Đính kèm video"
                                                aria-label="Đính kèm video"
                                            >
                                                <Paperclip data-icon="inline-start" />
                                            </InputGroupButton>
                                            <InputGroupButton
                                                type="submit"
                                                variant="default"
                                                size="sm"
                                                className="ml-auto"
                                                disabled={
                                                    isSendingChat ||
                                                    !chatInput.trim() ||
                                                    (!activeVideoId && !selectedVideoFile)
                                                }
                                            >
                                                {isSendingChat ? (
                                                    <Spinner />
                                                ) : (
                                                    <Send data-icon="inline-start" />
                                                )}
                                                Gửi
                                            </InputGroupButton>
                                        </InputGroupAddon>
                                    </InputGroup>
                                </form>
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
