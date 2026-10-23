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
} from "lucide-react";
import { VideoUploadZone } from "@/components/VideoUploadZone";
import {
  VideoMetadata,
  fetchVideosApi,
  getStreamUrl,
} from "@/lib/api";
import { formatSeconds } from "@/lib/utils";
import { Button } from "@/components/ui/button";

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
              <> · {video.width}×{video.height} @ {Math.round(video.fps)}fps</>
            )}
          </p>
        </div>
      </div>
    </div>
  );
}

function MessageBubble({ message }: { message: Message }) {
  const isUser = message.role === "user";

  return (
    <div className={`flex gap-3 ${isUser ? "flex-row-reverse" : "flex-row"}`}>
      {/* Avatar */}
      <div
        className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-white ${
          isUser ? "bg-primary" : "bg-muted border border-border"
        }`}
      >
        {isUser ? (
          <User className="h-4 w-4" />
        ) : (
          <Bot className="h-4 w-4 text-primary" />
        )}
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

        {message.type === "video" && message.video && (
          <VideoCard video={message.video} />
        )}

        {message.type === "processing" && (
          <div className="flex items-center gap-2 rounded-2xl rounded-tl-sm bg-muted px-4 py-2.5 text-sm text-muted-foreground">
            <Loader2 className="h-4 w-4 animate-spin text-primary" />
            <span>{message.text}</span>
          </div>
        )}

        {message.type === "result" && (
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
          </div>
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
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // Scroll to bottom when messages change
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Load previously uploaded videos on mount
  useEffect(() => {
    fetchVideosApi()
      .then((videos) => {
        if (videos.length > 0) {
          const recent = videos[0];
          addMessage({
            role: "assistant",
            type: "text",
            text: `Tôi thấy bạn đã có video trước đó: "${recent.original_name}". Bạn có thể gửi video mới hoặc dùng video này.`,
          });
          addMessage({
            role: "assistant",
            type: "video",
            video: recent,
          });
        }
      })
      .catch(() => {
        // Backend not ready yet — silently ignore
      });
  }, []);

  const addMessage = (msg: Omit<Message, "id">) => {
    setMessages((prev) => [
      ...prev,
      { ...msg, id: Date.now().toString() + Math.random() },
    ]);
  };

  const handleVideoUploaded = (video: VideoMetadata) => {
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
  };

  const handleSendVideoClick = () => {
    setShowUploadZone(true);
    addMessage({
      role: "user",
      type: "text",
      text: "Gửi video",
    });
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
          <div className="flex h-9 w-9 items-center justify-center rounded-full bg-primary">
            <Video className="h-5 w-5 text-primary-foreground" />
          </div>
          <div>
            <h1 className="text-sm font-semibold">Video AI Assistant</h1>
            <p className="text-xs text-muted-foreground">Phân tích video bằng AI</p>
          </div>
          <div className="ml-auto flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-green-500" />
            <span className="text-xs text-muted-foreground">Online</span>
          </div>
        </div>
      </header>

      {/* Messages area */}
      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl space-y-6 px-4 py-6">
          {messages.map((msg) => (
            <MessageBubble key={msg.id} message={msg} />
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
      </main>

      {/* Input bar at bottom */}
      <footer className="border-t bg-white px-4 py-3">
        <div className="mx-auto max-w-3xl">
          <div className="flex items-center gap-2 rounded-xl border bg-background px-3 py-2 focus-within:ring-2 focus-within:ring-ring focus-within:ring-offset-1">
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

            <div className="flex-1 text-sm text-muted-foreground select-none">
              Nhấn 📎 để gửi video phân tích...
            </div>

            <Button
              size="sm"
              className="h-8 shrink-0"
              onClick={handleSendVideoClick}
              disabled={showUploadZone || isUploading}
            >
              <Send className="h-4 w-4 mr-1.5" />
              Gửi video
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
