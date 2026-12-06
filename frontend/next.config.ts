import type { NextConfig } from "next";
import path from "path";

const nextConfig: NextConfig = {
    turbopack: {
        root: path.resolve(__dirname),
    },
    images: {
        dangerouslyAllowLocalIP: true, // Cho phép tải ảnh từ localhost / 127.0.0.1
        remotePatterns: [
            {
                protocol: "http",
                hostname: "localhost",
                port: "8000",
                pathname: "/processed/**",
            },
        ],
    },
};

export default nextConfig;
