import sys
import os
import torch
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import uvicorn

if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Khởi động AI Video Processing Platform Backend (FastAPI)")
    print("📍 Swagger API Docs: http://localhost:8000/docs")
    print("📍 Alternative ReDoc: http://localhost:8000/redoc")
    print("=" * 60)
    print("Running on device" + (" GPU" if torch.cuda.is_available() else " CPU"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
