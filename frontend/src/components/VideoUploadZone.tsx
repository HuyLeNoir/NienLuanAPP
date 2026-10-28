"use client";

import React, { useRef, useState } from "react";
import { UploadCloud, Loader2, AlertCircle, X } from "lucide-react";
import { uploadVideoApi, VideoMetadata } from "@/lib/api";
import { Progress } from "./ui/progress";
import { Alert, AlertDescription } from "./ui/alert";

interface VideoUploadZoneProps {
  onVideoUploaded: (video: VideoMetadata) => void;
  disabled?: boolean;
}

export const VideoUploadZone: React.FC<VideoUploadZoneProps> = ({
  onVideoUploaded,
  disabled,
}) => {
  const [isDragging, setIsDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFile = async (file: File) => {
    const validExt = [".mp4", ".avi", ".mov", ".webm", ".mkv"];
    const ext = "." + (file.name.split(".").pop() ?? "").toLowerCase();
    if (!validExt.includes(ext)) {
      setError(`Định dạng không hỗ trợ (${ext}). Dùng: MP4, AVI, MOV, WEBM.`);
      return;
    }
    if (file.size > 500 * 1024 * 1024) {
      setError("Dung lượng vượt giới hạn 500MB.");
      return;
    }
    setError(null);
    setUploading(true);
    setUploadProgress(0);
    try {
      const meta = await uploadVideoApi(file, setUploadProgress);
      onVideoUploaded(meta);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Lỗi upload video.");
    } finally {
      setUploading(false);
    }
  };

  return (
    <div className="space-y-2">
      <div
        onDragOver={(e) => { e.preventDefault(); setIsDragging(true); }}
        onDragLeave={(e) => { e.preventDefault(); setIsDragging(false); }}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
        }}
        onClick={() => !uploading && !disabled && fileInputRef.current?.click()}
        className={[
          "flex flex-col items-center justify-center gap-3 rounded-2xl border-2 border-dashed bg-card p-10 text-center shadow-sm transition-colors cursor-pointer",
          isDragging ? "border-primary bg-primary/5" : "border-border hover:border-primary/50 hover:bg-muted/50",
          disabled ? "pointer-events-none opacity-50" : "",
        ].join(" ")}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="video/mp4,video/x-m4v,video/*"
          className="hidden"
          onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
        />

        {uploading ? (
          <div className="w-full max-w-xs space-y-2">
            <Loader2 className="mx-auto h-8 w-8 animate-spin text-primary" />
            <p className="text-sm font-medium">Đang tải lên... {uploadProgress}%</p>
            <Progress value={uploadProgress} className="h-1.5" />
          </div>
        ) : (
          <>
            <div className="flex h-12 w-12 items-center justify-center rounded-full bg-primary/10">
              <UploadCloud className="h-6 w-6 text-primary" />
            </div>
            <div>
              <p className="text-sm font-medium">
                Kéo thả video vào đây hoặc{" "}
                <span className="text-primary underline underline-offset-2">chọn file</span>
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                MP4, WEBM, MOV, AVI — tối đa 500MB
              </p>
            </div>
          </>
        )}
      </div>

      {error && (
        <Alert variant="destructive" className="flex items-center">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <AlertDescription>{error}</AlertDescription>
          <button onClick={() => setError(null)} className="ml-auto">
            <X className="h-4 w-4" />
          </button>
        </Alert>
      )}
    </div>
  );
};
