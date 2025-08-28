# Patch management for Daylily AI Avatar

This directory contains versioned patches for the project. Each patch includes:

- Patch file: `vX.Y.Z__description.patch`
- Metadata: `patches.json` with signatures and checksums
- Public keys: Referenced from `deploy/keys/` for validation

## Usage

Apply a patch using the patch manager:

```bash
python scripts/apply_patch.py patches/v0.0.1__fix-demo.patch
```

The script will:
1. Validate patch signature
2. Apply changes via `git apply`
3. Run test suite
4. Create release branch if successful

## Patch Format

Patches should be created using `git format-patch` and include:
- Clear description of changes
- Test coverage for modifications
- Version bump in appropriate files
- Updated changelog entries
