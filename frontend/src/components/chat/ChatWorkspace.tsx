"use client";

import { useState, useEffect, useRef, useMemo, useCallback, type ChangeEvent } from "react";
import { useRouter } from "next/navigation";
import { Video } from "lucide-react";
import { MessageBubble } from "@/components/chat/MessageBubble";
import { ChatSidebar } from "@/components/chat/ChatSidebar";
import { ChatComposer } from "@/components/chat/ChatComposer";
import {
    AnalysisOptionsPanel,
    type AnalysisOptions,
} from "@/components/chat/AnalysisOptionsPanel";
import { useVideoHistory } from "@/hooks/useVideoHistory";
import {
    MAX_STORED_CHAT_MESSAGES,
    persistChatMessage,
    readStoredChatHistory,
} from "@/lib/chat-storage";
import {
    VideoMetadata,
    VideoAnalysisResult,
    CulturalInsight,
    ChatTurn,
    ChatHistoryMessageDto,
    ConversationMessageDto,
    analyzeVideoApi,
    fetchProcessedMetadataApi,
    fetchVideoInsightApi,
    chatWithVideoApi,
    uploadVideoApi,
} from "@/lib/api";
import { getVideoFileValidationError } from "@/lib/video-file";
import {
    MessageScroller,
    MessageScrollerButton,
    MessageScrollerContent,
    MessageScrollerItem,
    MessageScrollerProvider,
    MessageScrollerViewport,
} from "@/components/ui/message-scroller";
import { SidebarProvider, SidebarTrigger } from "@/components/ui/sidebar";

type Message = ConversationMessageDto;
type StoredChatMessage = ChatHistoryMessageDto;

const WELCOME_MESSAGE: Message = {
    id: "welcome",
    role: "assistant",
    type: "text",
    text: "Xin chào! Tôi là trợ lý phân tích video AI. Hãy đính kèm video và đặt câu hỏi để bắt đầu.",
};

interface ChatWorkspaceProps {
    initialVideoId?: string;
}

export default function ChatWorkspace({ initialVideoId }: ChatWorkspaceProps) {
    const router = useRouter();
    const {
        videoHistory,
        filteredHistory,
        isLoadingHistory,
        hasLoadedVideoHistory,
        searchQuery,
        setSearchQuery,
        loadVideoHistory,
        upsertVideoHistory,
    } = useVideoHistory();

    const [messages, setMessages] = useState<Message[]>([WELCOME_MESSAGE]);
    const [isUploadingVideo, setIsUploadingVideo] = useState(false);
    const [uploadProgress, setUploadProgress] = useState(0);
    const [selectedVideoFile, setSelectedVideoFile] = useState<File | null>(null);
    const [attachmentError, setAttachmentError] = useState<string | null>(null);
    const fileInputRef = useRef<HTMLInputElement>(null);

    const [analyzingVideoIds, setAnalyzingVideoIds] = useState<string[]>([]);
    const [options, setOptions] = useState<AnalysisOptions>({
        frame_count: 10,
        threshold: 0.7,
        raw_json: false,
    });

    const [activeVideoId, setActiveVideoId] = useState<string | null>(null);
    const activeVideoIdRef = useRef<string | null>(null);
    const initializedVideoIdRef = useRef<string | null>(null);
    const metadataAbortRef = useRef<AbortController | null>(null);

    const [chatMessagesByVideoId, setChatMessagesByVideoId] = useState<
        Record<string, StoredChatMessage[]>
    >({});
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
            (message) => isChatLoadingMessage(message) && message.videoId === activeVideoId,
        );
        const nonChatMessages = messages.filter((message) => !isChatLoadingMessage(message));
        const videoMessages = nonChatMessages.filter((message) => message.type === "video");
        const analysisMessages = nonChatMessages.filter(
            (message) => message.type === "result" && message.analysis,
        );
        const otherMessages = nonChatMessages.filter(
            (message) => message.type !== "video" && !(message.type === "result" && message.analysis),
        );
        const firstUserMessage = conversationMessages.find((message) => message.role === "user");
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

    const appendChatMessage = useCallback((videoId: string, message: StoredChatMessage) => {
        persistChatMessage(videoId, message);
        setChatMessagesByVideoId((prev) => ({
            ...prev,
            [videoId]: [...(prev[videoId] ?? []), message].slice(-MAX_STORED_CHAT_MESSAGES),
        }));
    }, []);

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

    const runAnalysis = useCallback(
        async (video: VideoMetadata, currentOptions: AnalysisOptions) => {
            setAnalyzingVideoIds((current) => [...new Set([...current, video.id])]);
            const processingId = `processing-${video.id}`;
            if (activeVideoIdRef.current === video.id) {
                setMessages((current) => [
                    ...current.filter(
                        (message) =>
                            message.id !== `error-${video.id}` && message.id !== processingId,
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
                void loadVideoHistory();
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
        },
        [loadVideoHistory, loadVideoInsight],
    );

    const handleSendChat = async (overrideText?: string) => {
        const question = (overrideText ?? chatInput).trim();
        const attachedFile = selectedVideoFile;
        if (!question || (!activeVideoId && !attachedFile) || isSendingChat) {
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
                upsertVideoHistory(uploaded);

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
                const response = await chatWithVideoApi(conversationVideoId, question, history);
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

    const handleNewChat = () => {
        metadataAbortRef.current?.abort();
        router.push("/");
        activeVideoIdRef.current = null;
        setActiveVideoId(null);
        setChatInput("");
        setSelectedVideoFile(null);
        setAttachmentError(null);
        setMessages([WELCOME_MESSAGE]);
    };

    const handleSelectVideoFromHistory = useCallback(
        async (video: VideoMetadata) => {
            metadataAbortRef.current?.abort();
            const controller = new AbortController();
            metadataAbortRef.current = controller;

            activeVideoIdRef.current = video.id;
            setActiveVideoId(video.id);
            setSelectedVideoFile(null);
            setAttachmentError(null);

            const savedChatMessages = readStoredChatHistory(video.id);
            setChatMessagesByVideoId((prev) => ({
                ...prev,
                [video.id]: savedChatMessages,
            }));

            const loadingId = `loading-history-${video.id}`;
            setMessages([
                {
                    id: `video-${video.id}`,
                    role: "user",
                    type: "video",
                    video,
                },
                {
                    id: loadingId,
                    role: "assistant",
                    type: "processing",
                    text: "Đang tải kết quả phân tích đã lưu...",
                    videoId: video.id,
                },
            ]);

            try {
                const meta = await fetchProcessedMetadataApi(video.id, controller.signal);
                if (activeVideoIdRef.current !== video.id) return;

                if (meta.cultural_insight && meta.cultural_insight.summary) {
                    setInsightsByVideoId((prev) => ({
                        ...prev,
                        [video.id]: meta.cultural_insight!,
                    }));
                } else {
                    void loadVideoInsight(video.id);
                }

                const objectsPayload = meta.objects ?? meta.object ?? {};
                const analysis: VideoAnalysisResult = {
                    video_id: video.id,
                    results: {
                        audio: meta.audio ?? {},
                        visual_classifier: meta.visual_classifier ?? {},
                        objects: objectsPayload,
                        object: objectsPayload,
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
                if (error instanceof DOMException && error.name === "AbortError") return;
                if (activeVideoIdRef.current !== video.id) return;

                const isNotAnalyzed = error instanceof Error && error.message === "NOT_ANALYZED";
                setMessages((prev) => {
                    const base = prev
                        .filter((m) => m.id !== loadingId)
                        .concat({
                            id: `history-msg-${video.id}`,
                            role: "assistant",
                            type: "text",
                            text: isNotAnalyzed
                                ? `Video "${video.original_name}" chưa được phân tích. Nhấn nút phân tích bên dưới để bắt đầu.`
                                : `Không thể tải kết quả: ${error instanceof Error ? error.message : "Lỗi không xác định"}`,
                        });
                    if (!isNotAnalyzed) return base;
                    return base.concat({
                        id: `analyze-prompt-${video.id}`,
                        role: "assistant",
                        type: "upload-zone",
                        videoId: video.id,
                    });
                });
            }
        },
        [loadVideoInsight],
    );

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
    }, [handleSelectVideoFromHistory, hasLoadedVideoHistory, initialVideoId, videoHistory]);

    return (
        <SidebarProvider defaultOpen={true}>
            <div className="flex h-screen w-full flex-col bg-background overflow-hidden text-foreground">
                <header className="border-b border-border bg-card px-4 py-2.5 shadow-2xs shrink-0 z-10">
                    <div className="flex items-center justify-between gap-3">
                        <div className="flex items-center gap-2.5">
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

                        <div className="flex items-center gap-1.5 rounded-full border border-border bg-background px-2.5 py-1">
                            <span className="size-2 rounded-full bg-emerald-500" />
                            <span className="text-xs font-medium text-muted-foreground">Online</span>
                        </div>
                    </div>
                </header>

                <div className="flex flex-1 w-full min-h-0 overflow-hidden bg-background">
                    <ChatSidebar
                        videoHistory={videoHistory}
                        filteredHistory={filteredHistory}
                        isLoadingHistory={isLoadingHistory}
                        searchQuery={searchQuery}
                        onSearchChange={setSearchQuery}
                        activeVideoId={activeVideoId}
                        isSendingChat={isSendingChat}
                        onNewChat={handleNewChat}
                        onSelectVideo={(id) => router.push(`/${encodeURIComponent(id)}`)}
                        onRefresh={() => void loadVideoHistory()}
                    />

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

                        <ChatComposer
                            activeVideoId={activeVideoId}
                            isAnalyzingActive={Boolean(
                                activeVideoId && analyzingVideoIds.includes(activeVideoId),
                            )}
                            chatInput={chatInput}
                            onChatInputChange={setChatInput}
                            selectedVideoFile={selectedVideoFile}
                            isUploadingVideo={isUploadingVideo}
                            uploadProgress={uploadProgress}
                            attachmentError={attachmentError}
                            isSendingChat={isSendingChat}
                            fileInputRef={fileInputRef}
                            onFileChange={handleVideoFileChange}
                            onClearAttachment={() => {
                                setSelectedVideoFile(null);
                                setAttachmentError(null);
                            }}
                            onSubmit={(overrideText) => void handleSendChat(overrideText)}
                        />
                    </main>

                    <AnalysisOptionsPanel options={options} setOptions={setOptions} />
                </div>
            </div>
        </SidebarProvider>
    );
}
