#!/usr/bin/env python3
"""
Local runner script for Daylily AI Avatar.

Starts the FastAPI server locally for development and testing.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def check_environment():
    """Check if the environment is properly set up."""
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__} found")
        
        if torch.cuda.is_available():
            print(f"✓ CUDA {torch.version.cuda} available")
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠ CUDA not available, using CPU")
        
        # Check if we can import our modules
        sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
        from src.app.server import app
        print("✓ Daylily modules loaded successfully")
        
        return True
        
    except ImportError as e:
        print(f"✗ Missing dependency: {e}")
        print("Please run setup.sh (Linux/macOS) or setup_windows.ps1 (Windows) first")
        return False
    except Exception as e:
        print(f"✗ Environment check failed: {e}")
        return False


def run_server(host="127.0.0.1", port=8000, reload=True, workers=1):
    """Run the FastAPI server."""
    
    # Set environment variables
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).parent.parent)
    env["HOST"] = host
    env["PORT"] = str(port)
    env["LOG_LEVEL"] = "INFO"
    
    # Build uvicorn command
    cmd = [
        sys.executable, "-m", "uvicorn",
        "src.app.server:app",
        "--host", host,
        "--port", str(port),
    ]
    
    if reload:
        cmd.append("--reload")
    
    if workers > 1:
        cmd.extend(["--workers", str(workers)])
    
    print(f"🌸 Starting Daylily AI Avatar server...")
    print(f"📍 Server will be available at: http://{host}:{port}")
    print(f"📊 Health check: http://{host}:{port}/health")
    print(f"📖 API docs: http://{host}:{port}/docs")
    print()
    print("Press Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        subprocess.run(cmd, env=env, check=True)
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except subprocess.CalledProcessError as e:
        print(f"✗ Server failed to start: {e}")
        sys.exit(1)


def run_demo():
    """Run the local demo."""
    demo_script = Path(__file__).parent.parent / "src" / "cli" / "demo_cli.py"
    
    if not demo_script.exists():
        print("✗ Demo script not found")
        sys.exit(1)
    
    print("🎭 Running local demo...")
    
    try:
        subprocess.run([sys.executable, str(demo_script)], check=True)
    except subprocess.CalledProcessError as e:
        print(f"✗ Demo failed: {e}")
        sys.exit(1)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Daylily AI Avatar Local Runner")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--no-reload", action="store_true", help="Disable auto-reload")
    parser.add_argument("--workers", type=int, default=1, help="Number of worker processes")
    parser.add_argument("--demo", action="store_true", help="Run demo instead of server")
    parser.add_argument("--check", action="store_true", help="Only check environment")
    
    args = parser.parse_args()
    
    # Check environment first
    if not check_environment():
        sys.exit(1)
    
    if args.check:
        print("✓ Environment check passed")
        return
    
    if args.demo:
        run_demo()
    else:
        run_server(
            host=args.host,
            port=args.port,
            reload=not args.no_reload,
            workers=args.workers
        )


if __name__ == "__main__":
    main()
