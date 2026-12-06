import ChatWorkspace from "@/components/chat/ChatWorkspace";

interface VideoPageProps {
    params: Promise<{ video_id: string }>;
}

export default async function VideoPage({ params }: VideoPageProps) {
    const { video_id: videoId } = await params;
    return <ChatWorkspace key={videoId} initialVideoId={videoId} />;
}
