#!/usr/bin/env python3
"""
Patch management system for Daylily AI Avatar.

Handles patch validation, application, and release management.
"""

import argparse
import json
import subprocess
import sys
import hashlib
import tempfile
import shutil
from pathlib import Path
from typing import Dict, List, Optional
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PatchMetadata:
    """Metadata for a patch."""
    
    def __init__(self, version: str, description: str, author: str, checksum: str, signature: str = ""):
        self.version = version
        self.description = description
        self.author = author
        self.checksum = checksum
        self.signature = signature
        self.timestamp = ""
        self.applied = False
    
    def to_dict(self) -> Dict:
        return {
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "checksum": self.checksum,
            "signature": self.signature,
            "timestamp": self.timestamp,
            "applied": self.applied
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'PatchMetadata':
        metadata = cls(
            version=data["version"],
            description=data["description"],
            author=data["author"],
            checksum=data["checksum"],
            signature=data.get("signature", "")
        )
        metadata.timestamp = data.get("timestamp", "")
        metadata.applied = data.get("applied", False)
        return metadata


class PatchManager:
    """Manages patch application and validation."""
    
    def __init__(self, repo_root: Path):
        self.repo_root = Path(repo_root).resolve()
        self.patches_dir = self.repo_root / "patches"
        self.metadata_file = self.patches_dir / "patches.json"
        self.keys_dir = self.repo_root / "deploy" / "keys"
        
        # Ensure directories exist
        self.patches_dir.mkdir(exist_ok=True)
        self.keys_dir.mkdir(parents=True, exist_ok=True)
        
        # Load existing metadata
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict[str, PatchMetadata]:
        """Load patch metadata from JSON file."""
        if not self.metadata_file.exists():
            return {}
        
        try:
            with open(self.metadata_file, 'r') as f:
                data = json.load(f)
            
            metadata = {}
            for patch_name, patch_data in data.items():
                metadata[patch_name] = PatchMetadata.from_dict(patch_data)
            
            return metadata
        except Exception as e:
            logger.error(f"Failed to load metadata: {e}")
            return {}
    
    def _save_metadata(self):
        """Save patch metadata to JSON file."""
        data = {}
        for patch_name, metadata in self.metadata.items():
            data[patch_name] = metadata.to_dict()
        
        with open(self.metadata_file, 'w') as f:
            json.dump(data, f, indent=2)
    
    def _compute_checksum(self, file_path: Path) -> str:
        """Compute SHA256 checksum of a file."""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()
    
    def _validate_checksum(self, patch_path: Path, expected_checksum: str) -> bool:
        """Validate patch file checksum."""
        actual_checksum = self._compute_checksum(patch_path)
        return actual_checksum == expected_checksum
    
    def _validate_signature(self, patch_path: Path, signature: str) -> bool:
        """Validate patch file signature (simplified - in production use GPG)."""
        if not signature:
            logger.warning("No signature provided - skipping signature validation")
            return True
        
        # In a real implementation, this would verify against a public key
        # For now, we'll just check if signature is not empty
        return len(signature) > 0
    
    def _run_git_command(self, cmd: List[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
        """Run a git command."""
        if cwd is None:
            cwd = self.repo_root
        
        try:
            result = subprocess.run(
                ["git"] + cmd,
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True
            )
            return result
        except subprocess.CalledProcessError as e:
            logger.error(f"Git command failed: {' '.join(cmd)}")
            logger.error(f"Stdout: {e.stdout}")
            logger.error(f"Stderr: {e.stderr}")
            raise
    
    def _run_tests(self) -> bool:
        """Run the test suite."""
        logger.info("Running test suite...")
        
        try:
            # Change to repo root
            import os
            old_cwd = os.getcwd()
            os.chdir(self.repo_root)
            
            # Run pytest
            result = subprocess.run([
                sys.executable, "-m", "pytest",
                "tests/unit/",
                "-v",
                "--tb=short"
            ], capture_output=True, text=True)
            
            # Restore working directory
            os.chdir(old_cwd)
            
            if result.returncode == 0:
                logger.info("All tests passed!")
                return True
            else:
                logger.error("Tests failed!")
                logger.error(f"Test output: {result.stdout}")
                logger.error(f"Test errors: {result.stderr}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to run tests: {e}")
            return False
    
    def list_patches(self) -> List[PatchMetadata]:
        """List all available patches."""
        patches = []
        
        for patch_file in self.patches_dir.glob("*.patch"):
            patch_name = patch_file.stem
            if patch_name in self.metadata:
                patches.append(self.metadata[patch_name])
            else:
                # Create metadata for patch without metadata
                checksum = self._compute_checksum(patch_file)
                metadata = PatchMetadata(
                    version="unknown",
                    description=f"Patch from {patch_file.name}",
                    author="unknown",
                    checksum=checksum
                )
                patches.append(metadata)
        
        return sorted(patches, key=lambda x: x.version)
    
    def validate_patch(self, patch_path: Path) -> bool:
        """Validate a patch file."""
        if not patch_path.exists():
            logger.error(f"Patch file not found: {patch_path}")
            return False
        
        patch_name = patch_path.stem
        
        # Check if we have metadata for this patch
        if patch_name in self.metadata:
            metadata = self.metadata[patch_name]
            
            # Validate checksum
            if not self._validate_checksum(patch_path, metadata.checksum):
                logger.error(f"Checksum validation failed for {patch_path}")
                return False
            
            # Validate signature
            if not self._validate_signature(patch_path, metadata.signature):
                logger.error(f"Signature validation failed for {patch_path}")
                return False
            
            logger.info(f"Patch validation passed for {patch_path}")
            return True
        else:
            logger.warning(f"No metadata found for patch {patch_name}")
            return True  # Allow patches without metadata for development
    
    def apply_patch(self, patch_path: Path, dry_run: bool = False) -> bool:
        """Apply a patch to the repository."""
        patch_path = Path(patch_path).resolve()
        
        logger.info(f"Applying patch: {patch_path}")
        
        # Validate patch first
        if not self.validate_patch(patch_path):
            logger.error("Patch validation failed")
            return False
        
        # Check if patch has already been applied
        patch_name = patch_path.stem
        if patch_name in self.metadata and self.metadata[patch_name].applied:
            logger.warning(f"Patch {patch_name} has already been applied")
            return True
        
        # Create backup branch
        try:
            current_branch = self._run_git_command(["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip()
            backup_branch = f"backup-before-{patch_name}"
            
            logger.info(f"Creating backup branch: {backup_branch}")
            self._run_git_command(["checkout", "-b", backup_branch])
            self._run_git_command(["checkout", current_branch])
            
        except Exception as e:
            logger.error(f"Failed to create backup branch: {e}")
            return False
        
        # Apply the patch
        try:
            if dry_run:
                logger.info("Dry run - checking if patch can be applied...")
                result = self._run_git_command(["apply", "--check", str(patch_path)])
                logger.info("Patch can be applied successfully (dry run)")
                return True
            else:
                logger.info("Applying patch...")
                self._run_git_command(["apply", str(patch_path)])
                
                # Stage the changes
                self._run_git_command(["add", "."])
                
                # Commit the changes
                commit_message = f"Apply patch: {patch_name}"
                if patch_name in self.metadata:
                    metadata = self.metadata[patch_name]
                    commit_message = f"Apply patch {metadata.version}: {metadata.description}"
                
                self._run_git_command(["commit", "-m", commit_message])
                
                logger.info("Patch applied successfully")
                
        except Exception as e:
            logger.error(f"Failed to apply patch: {e}")
            
            # Restore from backup
            try:
                logger.info("Restoring from backup...")
                self._run_git_command(["reset", "--hard", "HEAD"])
                self._run_git_command(["clean", "-fd"])
            except:
                logger.error("Failed to restore from backup")
            
            return False
        
        # Run tests
        if not dry_run:
            if not self._run_tests():
                logger.error("Tests failed after applying patch")
                
                # Restore from backup
                try:
                    logger.info("Restoring from backup due to test failures...")
                    self._run_git_command(["reset", "--hard", "HEAD~1"])
                except:
                    logger.error("Failed to restore from backup")
                
                return False
        
        # Update metadata
        if patch_name in self.metadata:
            self.metadata[patch_name].applied = True
        else:
            # Create new metadata entry
            checksum = self._compute_checksum(patch_path)
            self.metadata[patch_name] = PatchMetadata(
                version=patch_name,
                description=f"Applied patch {patch_name}",
                author="system",
                checksum=checksum
            )
            self.metadata[patch_name].applied = True
        
        self._save_metadata()
        
        logger.info(f"Patch {patch_name} applied successfully!")
        return True
    
    def create_release_branch(self, version: str) -> bool:
        """Create a release branch with version updates."""
        release_branch = f"release/{version}"
        
        try:
            logger.info(f"Creating release branch: {release_branch}")
            self._run_git_command(["checkout", "-b", release_branch])
            
            # Update version files (if they exist)
            version_files = [
                self.repo_root / "src" / "app" / "__init__.py",
                self.repo_root / "setup.py",
                self.repo_root / "pyproject.toml"
            ]
            
            for version_file in version_files:
                if version_file.exists():
                    logger.info(f"Updating version in {version_file}")
                    # This is a simplified version update - in practice you'd parse and update properly
                    with open(version_file, 'r') as f:
                        content = f.read()
                    
                    # Replace version strings (simplified)
                    content = content.replace('__version__ = "', f'__version__ = "{version}"')
                    content = content.replace('version="', f'version="{version}"')
                    
                    with open(version_file, 'w') as f:
                        f.write(content)
            
            # Commit version updates
            self._run_git_command(["add", "."])
            self._run_git_command(["commit", "-m", f"Release {version}"])
            
            # Create tag
            self._run_git_command(["tag", "-a", version, "-m", f"Release {version}"])
            
            logger.info(f"Release branch {release_branch} created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create release branch: {e}")
            return False


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Daylily AI Avatar Patch Manager")
    parser.add_argument("--repo-root", default=".", help="Repository root directory")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # List patches command
    list_parser = subparsers.add_parser("list", help="List available patches")
    
    # Validate patch command
    validate_parser = subparsers.add_parser("validate", help="Validate a patch")
    validate_parser.add_argument("patch", help="Path to patch file")
    
    # Apply patch command
    apply_parser = subparsers.add_parser("apply", help="Apply a patch")
    apply_parser.add_argument("patch", help="Path to patch file")
    apply_parser.add_argument("--dry-run", action="store_true", help="Check if patch can be applied without applying")
    
    # Create release command
    release_parser = subparsers.add_parser("release", help="Create a release branch")
    release_parser.add_argument("version", help="Release version (e.g., v1.0.0)")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize patch manager
    patch_manager = PatchManager(args.repo_root)
    
    if args.command == "list":
        patches = patch_manager.list_patches()
        print(f"Found {len(patches)} patches:")
        print()
        for patch in patches:
            status = "✅ Applied" if patch.applied else "⏳ Not applied"
            print(f"  {patch.version}: {patch.description} ({status})")
            print(f"    Author: {patch.author}")
            print(f"    Checksum: {patch.checksum[:16]}...")
            print()
    
    elif args.command == "validate":
        patch_path = Path(args.patch)
        if patch_manager.validate_patch(patch_path):
            print(f"✅ Patch {patch_path} is valid")
        else:
            print(f"❌ Patch {patch_path} is invalid")
            sys.exit(1)
    
    elif args.command == "apply":
        patch_path = Path(args.patch)
        if patch_manager.apply_patch(patch_path, dry_run=args.dry_run):
            if args.dry_run:
                print(f"✅ Patch {patch_path} can be applied (dry run)")
            else:
                print(f"✅ Patch {patch_path} applied successfully")
        else:
            print(f"❌ Failed to apply patch {patch_path}")
            sys.exit(1)
    
    elif args.command == "release":
        if patch_manager.create_release_branch(args.version):
            print(f"✅ Release {args.version} created successfully")
        else:
            print(f"❌ Failed to create release {args.version}")
            sys.exit(1)


if __name__ == "__main__":
    main()
