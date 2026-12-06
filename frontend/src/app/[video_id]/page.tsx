import ChatWorkspace from "@/components/chat/ChatWorkspace";
import { SidebarProvider } from "@/components/ui/sidebar";
import { WebHeader } from "@/components/WebHeader";

interface VideoPageProps {
    params: Promise<{ video_id: string }>;
}

export default async function VideoPage({ params }: VideoPageProps) {
    const { video_id: videoId } = await params;
    return (
        <SidebarProvider defaultOpen={true}>
            <div className="flex h-screen w-full flex-col bg-background overflow-hidden text-foreground">
                <WebHeader />
                <ChatWorkspace key={videoId} initialVideoId={videoId} />;
            </div>
        </SidebarProvider>
    );
}
