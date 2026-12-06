"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { fetchVideosApi } from "@/lib/api";
import type { VideoMetadata } from "@/lib/interface";

export function useVideoHistory() {
    const [videoHistory, setVideoHistory] = useState<VideoMetadata[]>([]);
    const [isLoadingHistory, setIsLoadingHistory] = useState(true);
    const [hasLoadedVideoHistory, setHasLoadedVideoHistory] = useState(false);
    const [searchQuery, setSearchQuery] = useState("");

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
        let cancelled = false;
        fetchVideosApi()
            .then((list) => {
                if (!cancelled) setVideoHistory(list);
            })
            .catch((err) => {
                console.error("Lỗi khi tải danh sách video:", err);
            })
            .finally(() => {
                if (!cancelled) {
                    setIsLoadingHistory(false);
                    setHasLoadedVideoHistory(true);
                }
            });
        return () => {
            cancelled = true;
        };
    }, []);

    const filteredHistory = useMemo(() => {
        if (!searchQuery.trim()) return videoHistory;
        const q = searchQuery.toLowerCase();
        return videoHistory.filter((v) => v.original_name.toLowerCase().includes(q));
    }, [videoHistory, searchQuery]);

    const upsertVideoHistory = useCallback((video: VideoMetadata) => {
        setVideoHistory((prev) => [video, ...prev.filter((v) => v.id !== video.id)]);
    }, []);

    return {
        videoHistory,
        filteredHistory,
        isLoadingHistory,
        hasLoadedVideoHistory,
        searchQuery,
        setSearchQuery,
        loadVideoHistory,
        upsertVideoHistory,
    };
}
