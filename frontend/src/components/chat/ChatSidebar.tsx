"use client";

import { Film, History, Loader2, Plus, RotateCcw, Search, X } from "lucide-react";
import type { VideoMetadata } from "@/lib/interface";
import { cn, formatSeconds } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
    Sidebar,
    SidebarContent,
    SidebarFooter,
    SidebarGroup,
    SidebarGroupContent,
    SidebarGroupLabel,
    SidebarHeader,
    SidebarMenu,
    SidebarMenuButton,
    SidebarMenuItem,
    SidebarTrigger,
} from "@/components/ui/sidebar";

interface ChatSidebarProps {
    videoHistory: VideoMetadata[];
    filteredHistory: VideoMetadata[];
    isLoadingHistory: boolean;
    searchQuery: string;
    onSearchChange: (q: string) => void;
    activeVideoId: string | null;
    isSendingChat: boolean;
    onNewChat: () => void;
    onSelectVideo: (videoId: string) => void;
    onRefresh: () => void;
}

export function ChatSidebar({
    videoHistory,
    filteredHistory,
    isLoadingHistory,
    searchQuery,
    onSearchChange,
    activeVideoId,
    isSendingChat,
    onNewChat,
    onSelectVideo,
    onRefresh,
}: ChatSidebarProps) {
    return (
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

                <Button
                    variant="outline"
                    size="sm"
                    className="w-full justify-start gap-2 shadow-2xs font-medium mt-1"
                    disabled={isSendingChat}
                    onClick={onNewChat}
                >
                    <Plus data-icon="inline-start" />
                    Cuộc trò chuyện mới
                </Button>
            </SidebarHeader>

            <SidebarContent>
                <div className="p-2 pb-0">
                    <div className="relative">
                        <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 size-3.5 text-muted-foreground pointer-events-none" />
                        <Input
                            placeholder="Tìm video đã phân tích..."
                            value={searchQuery}
                            onChange={(e) => onSearchChange(e.target.value)}
                            className="pl-8 pr-7 text-xs"
                        />
                        {searchQuery && (
                            <button
                                type="button"
                                onClick={() => onSearchChange("")}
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
                                                onClick={() => onSelectVideo(video.id)}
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
                                                        <span>{formatSeconds(video.duration_seconds)}</span>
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
                        onClick={onRefresh}
                        title="Tải lại danh sách"
                    >
                        <RotateCcw data-icon="inline-start" />
                        Làm mới
                    </Button>
                </div>
            </SidebarFooter>
        </Sidebar>
    );
}
