import { Video } from "lucide-react";
import { SidebarTrigger } from "./ui/sidebar";

export function WebHeader() {
    return (
        <header className="border-b border-border bg-card px-4 py-2.5 shadow-2xs shrink-0 z-10">
            <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-2.5">
                    {/* Nút Toggle Sidebar của Shadcn */}
                    <SidebarTrigger />

                    <div className="flex size-8 items-center justify-center rounded-lg bg-primary text-primary-foreground shadow-2xs">
                        <Video className="size-4.5 text-primary-foreground" />
                    </div>
                    <div>
                        <h1 className="text-sm font-semibold tracking-tight leading-none">
                            Video AI Assistant
                        </h1>
                        <p className="text-[11px] text-muted-foreground mt-0.5">
                            Phân tích nghệ thuật biểu diễn đa phương thức
                        </p>
                    </div>
                </div>

                <div className="flex items-center gap-2">
                    <div className="flex items-center gap-1.5 rounded-full border border-border bg-background px-2.5 py-1">
                        <span className="size-2 rounded-full bg-emerald-500" />
                        <span className="text-xs font-medium text-muted-foreground">Online</span>
                    </div>
                </div>
            </div>
        </header>
    );
}
