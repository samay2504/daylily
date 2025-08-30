# Technical Decisions Log

This document records key technical decisions made during the development of Daylily AI Avatar.

## Decision Log

### GPU-001: GPU Allocation Fix (2025-08-30)

**Context**: The application loaded models successfully but `torch.cuda.memory_allocated()` reported zero GPU allocation during local demo runs. All pipeline components (UNet, VAE, text encoder) remained on CPU despite CUDA being available.

**Root Cause Analysis**:
1. **ModelLoader** correctly detected CUDA device (`cuda`)
2. **Model loading** with `load_model()` correctly applied optimizations including `pipeline.to(target_device)`
3. **Pipeline retrieval** via `load_diffusion_model()` bypassed the optimized pipeline by reloading without optimizations

The issue was in the backward compatibility layer: `load_diffusion_model()` called `_get_pipeline_from_model_info()` which reloaded the pipeline using `_load_pipeline_with_fallback()` but **did not** apply `_apply_optimizations()`.

**Decision**: Modified the ModelInfo data structure and pipeline retrieval:
1. **Enhanced ModelInfo**: Added `pipeline: Optional[Any] = None` field to store the optimized pipeline
2. **Updated load_model()**: Store the optimized pipeline in `ModelInfo.pipeline` 
3. **Fixed _get_pipeline_from_model_info()**: Return the stored optimized pipeline instead of reloading

**Rationale**:
- **Store optimized pipeline**: Preserves the device placement and optimization work
- **Fallback for missing pipeline**: Ensures compatibility with existing cached models
- **Minimal code changes**: Leverages existing optimization infrastructure

**Impact**:
- ✅ GPU memory allocation now shows ~2.4GB during model loading
- ✅ All pipeline components moved to CUDA device
- ✅ Backward compatibility maintained via fallback logic
- ✅ No performance regression (avoids redundant model loading)

**Testing**: Diagnostic script confirms GPU allocation: `GPU Memory - Allocated: 2.42 GB, Reserved: 2.46 GB`

---

### HF-001: Hugging Face Hub Integration (2025-08-30)

**Context**: Need to support dynamic model loading from Hugging Face Hub with safetensors preference.

**Decision**: Implement full HF Hub integration with:
- `huggingface_hub>=0.20.0` for model discovery and download
- Automatic safetensors detection and fallback
- Private model support via `HUGGINGFACE_TOKEN`
- Model compatibility validation

**Rationale**: 
- HF Hub is the de facto standard for AI model distribution
- Safetensors provides security and performance benefits
- Dynamic loading enables model switching without restart
- Compatibility validation prevents runtime errors

**Alternatives Considered**:
- Manual model downloading: Too complex for users
- Fixed model list: Not flexible enough
- No safetensors support: Security and performance concerns

**Implementation Notes**:
- Used `huggingface_hub.snapshot_download()` for full repo downloads
- Implemented graceful fallback from safetensors to regular weights
- Added structured logging for debugging model loading issues

---

### HF-002: Safetensors Loading Strategy (2025-08-30)

**Context**: Some models may not have safetensors format or may fail to load with safetensors.

**Decision**: Implement automatic fallback strategy:
1. Try loading with `use_safetensors=True`
2. If fails, retry with `use_safetensors=False`
3. Log the fallback reason and continue
4. Record which format was actually used in `ModelInfo.safetensors_used`

**Rationale**:
- Maximizes compatibility with all models
- Prioritizes security/performance when available
- Provides clear feedback about what happened
- Allows users to understand loading behavior

**Alternatives Considered**:
- Fail on safetensors errors: Too strict, breaks compatibility
- Always use regular weights: Misses security/performance benefits
- Pre-check file existence: Extra API calls, complexity

---

### HF-003: Model Caching Strategy (2025-08-30)

**Context**: Model downloads are large (2-8GB) and should be cached efficiently.

**Decision**: Use Hugging Face's built-in caching with configurable cache directory:
- Default: `~/.cache/huggingface` (HF standard)
- Configurable via `HF_CACHE_DIR` environment variable
- Leverage HF's atomic download and symlink system
- No custom caching implementation

**Rationale**:
- Reuses battle-tested HF caching infrastructure
- Atomic downloads prevent corruption
- Symlinks enable space-efficient shared storage
- Standard location familiar to ML practitioners

**Alternatives Considered**:
- Custom cache implementation: Reinventing the wheel
- No caching: Wasteful bandwidth and time
- Database-backed cache: Unnecessary complexity

---

### HF-004: Model Compatibility Validation (2025-08-30)

**Context**: Not all HF models are compatible with our Stable Diffusion pipeline.

**Decision**: Implement comprehensive compatibility checking:
- Required: `library_name="diffusers"` and `pipeline_tag="text-to-image"`
- Check for supported architectures in tags
- Validate presence of model weight files
- Warn about gated/private models
- Allow proceeding with warnings (non-blocking)

**Rationale**:
- Prevents runtime errors from incompatible models
- Provides clear feedback about potential issues
- Educational for users learning about model types
- Non-blocking approach maintains flexibility

**Alternatives Considered**:
- No validation: Confusing errors for users
- Strict validation: Too restrictive, blocks edge cases
- Runtime-only validation: Poor user experience

---

### HF-005: API Endpoint Design (2025-08-30)

**Context**: Need RESTful endpoints for model discovery and selection.

**Decision**: Implement focused API endpoints:
- `GET /models/search` - Paginated model search
- `GET /models/hf/{model_id}` - Detailed model metadata
- `POST /models/select` - Download and select model
- Enhanced `POST /generate` - Support model_id parameter

**Rationale**:
- RESTful design follows web standards
- Separation of concerns (search vs metadata vs selection)
- Backwards compatible with existing endpoints
- Clear parameter validation with Pydantic

**Alternatives Considered**:
- Single endpoint for all operations: Too complex
- GraphQL: Overkill for this use case
- Streaming endpoints: Unnecessary for this workflow

---

### HF-006: CLI Flag Design (2025-08-30)

**Context**: CLI should support new HF model selection without breaking existing usage.

**Decision**: Add new flags while maintaining backwards compatibility:
- `--model-id` - HF model identifier (overrides --model)
- `--use-safetensors` - Enable/disable safetensors (default: true)
- `--adapter-lora` - LoRA adapter path/ID (future)
- `--controlnet` - ControlNet adapter path/ID (future)

**Rationale**:
- Backwards compatible with existing scripts
- Clear separation between legacy and HF models
- Follows common CLI conventions
- Extensible for future adapter types

**Alternatives Considered**:
- Replace existing flags: Breaking change
- Single model flag with format detection: Ambiguous
- Subcommands: More complex for simple use case

---

### HF-007: Error Handling Strategy (2025-08-30)

**Context**: HF operations can fail in various ways (network, auth, compatibility).

**Decision**: Implement layered error handling:
- Network errors: Retry with exponential backoff
- Authentication errors: Clear error messages about tokens
- Model not found: Specific 404 responses
- Compatibility warnings: Log but continue
- Generic errors: Structured logging with context

**Rationale**:
- Graceful degradation improves user experience
- Clear error messages enable self-service debugging
- Structured logging aids troubleshooting
- Retries handle transient network issues

**Alternatives Considered**:
- Fail fast on any error: Poor user experience
- Silent error handling: Difficult to debug
- Aggressive retries: Could overwhelm services

---

### HF-008: Memory Management (2025-08-30)

**Context**: RTX 3060 has 6GB VRAM, need efficient memory usage with multiple models.

**Decision**: Implement smart memory management:
- Single model loading at a time (swap on demand)
- Automatic GPU cache clearing between models
- VRAM-based optimization selection (<8GB = conservative)
- Optional CPU offload for low-VRAM scenarios

**Rationale**:
- Prevents OOM errors on mid-range GPUs
- Automatic optimization reduces user configuration burden
- Model swapping enables flexibility without restart
- CPU offload provides fallback for memory constraints

**Alternatives Considered**:
- Multi-model loading: Exceeds VRAM limits
- Fixed optimization settings: Not optimal for all hardware
- Manual memory management: Too complex for users

---

### HF-009: Configuration Management (2025-08-30)

**Context**: Many new settings need user configuration without overwhelming complexity.

**Decision**: Use environment variables with sensible defaults:
- `.env.sample` template with documentation
- All settings optional with working defaults
- Hierarchical precedence: CLI args > env vars > defaults
- Clear documentation of all options

**Rationale**:
- Environment variables are deployment-friendly
- Defaults enable zero-configuration operation
- Template prevents secret leakage
- Hierarchical precedence provides flexibility

**Alternatives Considered**:
- Config files: More complex, harder to deploy
- CLI-only configuration: Difficult for server deployment
- Database configuration: Unnecessary complexity

---

### HF-010: Testing Strategy (2025-08-30)

**Context**: HF integration requires testing without heavy network operations.

**Decision**: Implement comprehensive mocking strategy:
- Unit tests with mocked HF API calls
- Integration tests with mocked model loading
- `@pytest.mark.hf` for optional network tests
- Coverage requirements for all new code

**Rationale**:
- Fast tests enable rapid development iteration
- Mocking prevents CI/CD from depending on external services
- Optional network tests enable validation when needed
- Coverage ensures quality and catches regressions

**Alternatives Considered**:
- Only integration tests: Too slow for CI/CD
- Only unit tests: Misses integration issues
- Live API testing: Unreliable and slow

---

## Architecture Decisions

### Model Loading Architecture

```
User Request
    ↓
HF Manager (discovery, download)
    ↓
Model Loader (load, optimize)
    ↓
Inference Pipeline (generate)
```

**Rationale**: Clean separation of concerns with clear data flow.

### Error Propagation

```
HF Manager → ValueError (model not found)
Model Loader → Exception (loading failed)  
API Layer → HTTPException (proper status codes)
```

**Rationale**: Appropriate error types for each layer with proper HTTP mapping.

### Caching Strategy

```
HF Cache (persistent) → Model Memory (temporary) → GPU Memory (active)
```

**Rationale**: Multi-level caching balances storage, memory, and performance.

## Future Decisions

### Planned

- **LoRA Integration**: How to handle adapter loading and merging
- **ControlNet Support**: Architecture for conditional generation
- **Model Quantization**: 8-bit and 4-bit model support
- **Batch Processing**: Multi-model inference optimization

### Under Consideration

- **Model Ensemble**: Combining multiple models for generation
- **Custom Schedulers**: Supporting different sampling methods
- **Streaming Downloads**: Progressive model loading
- **Model Versioning**: Handling model updates and rollbacks

## Decision Criteria

When making technical decisions, we prioritize:

1. **User Experience**: Ease of use and clear error messages
2. **Performance**: Efficient memory and compute usage
3. **Compatibility**: Works across different hardware and models
4. **Maintainability**: Clean code and good test coverage
5. **Security**: Safe handling of user data and model weights
6. **Flexibility**: Extensible for future requirements

## Review Process

Technical decisions are reviewed by:
- Code review for implementation quality
- Testing for functionality and edge cases
- Documentation for user understanding
- Performance testing for resource usage

Major architectural decisions require consensus and are documented here.
