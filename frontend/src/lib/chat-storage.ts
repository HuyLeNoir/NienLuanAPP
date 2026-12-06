import type {
    ChatHistoryMessageDto,
    ChatHistoryStorageDto,
    RagCitation,
    VideoAttachmentDto,
} from "@/lib/interface";

const CHAT_HISTORY_STORAGE_KEY = "visionai-chat-history-v1";
export const MAX_STORED_CHAT_MESSAGES = 100;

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

function isStoredChatMessage(value: unknown): value is ChatHistoryMessageDto {
    if (typeof value !== "object" || value === null) return false;
    const message = value as Record<string, unknown>;
    const isChatMessageId =
        typeof message.id === "string" && /^chat-(user|ans|err)-/.test(message.id);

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

export function readStoredChatHistories(): ChatHistoryStorageDto {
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

export function readStoredChatHistory(videoId: string): ChatHistoryMessageDto[] {
    return readStoredChatHistories()[videoId] ?? [];
}

export function persistChatMessage(videoId: string, message: ChatHistoryMessageDto) {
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
