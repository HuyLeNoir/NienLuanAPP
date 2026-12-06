export * from "./interface";
import type {
    ChatResponse,
    CulturalInsight,
    ProcessedVideoMetadataDto,
    VideoAnalysisOptionsDto,
    VideoAnalysisResult,
    VideoChatRequestDto,
    VideoMetadataDto,
} from "./interface";

export const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function analyzeVideoApi(
    videoId: string,
    options: VideoAnalysisOptionsDto,
): Promise<VideoAnalysisResult> {
    const params = new URLSearchParams({
        frame_count: options.frame_count.toString(),
        threshold: options.threshold.toString(),
    });
    const response = await fetch(
        `${API_BASE_URL}/api/videos/${videoId}/analyze?${params.toString()}`,
        {
            method: "POST",
        },
    );
    if (!response.ok) {
        const error = await response.json().catch(() => ({}));
        throw new Error(error.detail || "Không thể phân tích video");
    }
    return response.json();
}

export async function uploadVideoApi(
    file: File,
    onProgress?: (pct: number) => void,
): Promise<VideoMetadataDto> {
    return new Promise((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        const formData = new FormData();
        formData.append("file", file);

        xhr.open("POST", `${API_BASE_URL}/api/videos/upload`);

        if (xhr.upload && onProgress) {
            xhr.upload.onprogress = (event) => {
                if (event.lengthComputable) {
                    onProgress(Math.round((event.loaded / event.total) * 100));
                }
            };
        }

        xhr.onload = () => {
            if (xhr.status >= 200 && xhr.status < 300) {
                try {
                    resolve(JSON.parse(xhr.responseText));
                } catch {
                    reject(new Error("Lỗi đọc phản hồi từ server"));
                }
            } else {
                try {
                    const err = JSON.parse(xhr.responseText);
                    reject(new Error(err.detail || "Upload thất bại"));
                } catch {
                    reject(new Error(`Upload thất bại (${xhr.status})`));
                }
            }
        };

        xhr.onerror = () => {
            reject(
                new Error(
                    "Không thể kết nối đến backend. Hãy chắc chắn backend đang chạy tại port 8000.",
                ),
            );
        };

        xhr.send(formData);
    });
}

export async function fetchVideosApi(): Promise<VideoMetadataDto[]> {
    const res = await fetch(`${API_BASE_URL}/api/videos`);
    if (!res.ok) throw new Error("Không thể tải danh sách video");
    return res.json();
}

export function getStreamUrl(videoId: string): string {
    return `${API_BASE_URL}/api/videos/${videoId}/stream`;
}

export async function fetchProcessedMetadataApi(
    videoId: string,
    signal?: AbortSignal,
): Promise<ProcessedVideoMetadataDto> {
    const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/processed/metadata`, {
        signal,
    });
    if (!res.ok) {
        if (res.status === 404) {
            throw new Error("NOT_ANALYZED");
        }
        const err = await res.json().catch(() => ({}));
        throw new Error((err as { detail?: string }).detail || "Không thể tải metadata");
    }
    return res.json();
}

export function getProcessedImageUrl(videoId: string, imagePath: string): string {
    if (!imagePath) return "";
    if (imagePath.startsWith("http://") || imagePath.startsWith("https://")) {
        return imagePath;
    }
    let clean = imagePath.replace(/^\/+/, "");
    if (clean.startsWith("processed/")) {
        clean = clean.replace(/^processed\//, "");
    }
    if (clean.startsWith(`${videoId}/`)) {
        return `${API_BASE_URL}/processed/${clean}`;
    }
    return `${API_BASE_URL}/processed/${videoId}/${clean}`;
}

export async function fetchVideoInsightApi(
    videoId: string,
    force = false,
): Promise<CulturalInsight> {
    const params = new URLSearchParams({ force: String(force) });
    const res = await fetch(
        `${API_BASE_URL}/api/videos/${videoId}/insight?${params.toString()}`,
        { method: "POST" },
    );
    if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error((err as { detail?: string }).detail || "Không thể tạo thuyết minh văn hóa");
    }
    return res.json();
}

export async function chatWithVideoApi(
    videoId: string,
    message: string,
    history: VideoChatRequestDto["history"],
): Promise<ChatResponse> {
    const request: VideoChatRequestDto = { message, history };
    const res = await fetch(`${API_BASE_URL}/api/videos/${videoId}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
    });
    if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error((err as { detail?: string }).detail || "Không thể gửi câu hỏi tới RAG Chatbot");
    }
    return res.json();
}
