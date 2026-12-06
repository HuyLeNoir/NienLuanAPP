"use client";

import type { ChangeEvent, RefObject } from "react";
import { Film, Paperclip, Send, X } from "lucide-react";
import { formatBytes } from "@/lib/utils";
import { Alert, AlertDescription } from "@/components/ui/alert";
import {
    Attachment,
    AttachmentAction,
    AttachmentActions,
    AttachmentContent,
    AttachmentDescription,
    AttachmentMedia,
    AttachmentTitle,
} from "@/components/ui/attachment";
import { Button } from "@/components/ui/button";
import {
    InputGroup,
    InputGroupAddon,
    InputGroupButton,
    InputGroupTextarea,
} from "@/components/ui/input-group";
import { Spinner } from "@/components/ui/spinner";

const SUGGESTED_PROMPTS = [
    "Tổng quan và lịch sử hình thành thể loại này?",
    "Ý nghĩa các nhạc cụ và trang phục xuất hiện trong video?",
    "Đặc trưng âm nhạc và giá trị bảo tồn di sản?",
];

interface ChatComposerProps {
    activeVideoId: string | null;
    isAnalyzingActive: boolean;
    chatInput: string;
    onChatInputChange: (val: string) => void;
    selectedVideoFile: File | null;
    isUploadingVideo: boolean;
    uploadProgress: number;
    attachmentError: string | null;
    isSendingChat: boolean;
    fileInputRef: RefObject<HTMLInputElement | null>;
    onFileChange: (event: ChangeEvent<HTMLInputElement>) => void;
    onClearAttachment: () => void;
    onSubmit: (overrideText?: string) => void;
}

export function ChatComposer({
    activeVideoId,
    isAnalyzingActive,
    chatInput,
    onChatInputChange,
    selectedVideoFile,
    isUploadingVideo,
    uploadProgress,
    attachmentError,
    isSendingChat,
    fileInputRef,
    onFileChange,
    onClearAttachment,
    onSubmit,
}: ChatComposerProps) {
    return (
        <footer className="border-t border-border bg-card px-4 py-3 shrink-0">
            <div className="mx-auto max-w-3xl">
                {activeVideoId && !isAnalyzingActive && (
                    <div className="mb-2 flex flex-wrap gap-2">
                        {SUGGESTED_PROMPTS.map((prompt) => (
                            <Button
                                key={prompt}
                                variant="outline"
                                size="sm"
                                className="shrink-0 rounded-full text-[11px]"
                                disabled={isSendingChat}
                                onClick={() => onSubmit(prompt)}
                            >
                                {prompt}
                            </Button>
                        ))}
                    </div>
                )}

                <form
                    onSubmit={(event) => {
                        event.preventDefault();
                        onSubmit();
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
                        onChange={onFileChange}
                    />
                    <InputGroup>
                        <InputGroupTextarea
                            value={chatInput}
                            onChange={(event) => onChatInputChange(event.target.value)}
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
                            <InputGroupAddon align="block-start" className="justify-start">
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
                                        <AttachmentTitle>{selectedVideoFile.name}</AttachmentTitle>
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
                                            onClick={onClearAttachment}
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
    );
}
