#!/usr/bin/env python3
"""
Web server startup script for Daylily AI Avatar.
Run this instead of src/app/server.py directly to avoid import issues.
"""

import sys
import os
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Now we can run the server module
if __name__ == "__main__":
    import uvicorn
    
    # Configuration from environment
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    workers = int(os.getenv("WORKERS", "1"))

    print(f"🌸 Starting Daylily AI Avatar Web Server...")
    print(f"   Server: http://localhost:{port}")
    print(f"   API Docs: http://localhost:{port}/docs")
    print(f"   Health: http://localhost:{port}/health")
    print("")

    # Run server
    uvicorn.run(
        "src.app.server:app",
        host=host,
        port=port,
        workers=workers,
        log_level="info",
        access_log=True,
        reload=False  # Set to True for development
    )
