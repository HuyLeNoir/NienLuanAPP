const SUPPORTED_VIDEO_EXTENSIONS = new Set(["mp4", "avi", "mov", "webm", "mkv"]);
const MAX_VIDEO_SIZE_BYTES = 500 * 1024 * 1024;

export function getVideoFileValidationError(file: File): string | null {
    const extension = file.name.split(".").pop()?.toLowerCase() ?? "";
    if (!SUPPORTED_VIDEO_EXTENSIONS.has(extension)) {
        return `Định dạng không hỗ trợ (.${extension}). Dùng: MP4, AVI, MOV, WEBM hoặc MKV.`;
    }
    if (file.size > MAX_VIDEO_SIZE_BYTES) {
        return "Dung lượng vượt giới hạn 500MB.";
    }
    return null;
}
