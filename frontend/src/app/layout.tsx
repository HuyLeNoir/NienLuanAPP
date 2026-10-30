import type { Metadata } from "next";
import "./globals.css";
import { Inter } from "next/font/google";
import { cn } from "@/lib/utils";

const inter = Inter({subsets:['latin'],variable:'--font-sans'});

export const metadata: Metadata = {
    title: "Video AI - Phân tích Video",
    description: "Gửi video để phân tích bằng AI",
};

export default function RootLayout({
    children,
}: Readonly<{
    children: React.ReactNode;
}>) {
    return (
        <html lang="vi" className={cn("h-full", "font-sans", inter.variable)}>
            <body className=" h-full bg-background text-foreground antialiased">{children}</body>
        </html>
    );
}
