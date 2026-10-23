import type { Metadata } from "next";
import "./globals.css";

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
    <html lang="vi" className="h-full">
      <body className="h-full bg-background text-foreground antialiased">
        {children}
      </body>
    </html>
  );
}
