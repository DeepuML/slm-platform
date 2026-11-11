# Architecture

## System boundaries

```text
Data sources -> ingestion/cleaning -> tokenized dataset -> training loop
                                                   |-> evaluation/benchmarks
                                                   |-> versioned checkpoints
checkpoint registry -> inference adapter -> FastAPI gateway -> clients
                                      |-> metrics/logging/traces
```

### Core components

1. **Data layer**: dataset adapters normalize source documents, apply quality and safety filters, deduplicate content, and emit deterministic shards.
2. **Model layer**: tokenizer and decoder-only Transformer implementations are isolated behind interfaces so research variants do not leak into serving.
3. **Training layer**: configuration-driven training owns distributed setup, mixed precision, checkpointing, resume, and experiment metadata.
4. **Evaluation layer**: offline loss/perplexity and task benchmarks produce immutable reports tied to model and dataset versions.
5. **Serving layer**: an API adapter loads a selected checkpoint, validates requests, batches work where appropriate, and exposes health/readiness endpoints.
6. **Operations layer**: CI validates quality; container images package the service; observability should export request latency, token throughput, errors, and GPU utilization.

## Runtime contracts

- Model artifacts are immutable and addressed by version, not by a mutable `latest` file.
- Dataset manifests contain source, filtering policy, tokenizer version, shard checksums, and license metadata.
- Generation requests have bounded input and output token limits.
- Training and serving use the same tokenizer artifact and model configuration schema.
- The API must remain stateless; checkpoint storage and request coordination are external concerns.

## Evolution path

The baseline implementation intentionally uses a deterministic placeholder generator. Replace it with a real tokenizer and Transformer in `models/`, then connect checkpoint loading through `ModelProvider`. For production, add a model registry, object storage, a queue for long generations, authentication/rate limiting, and OpenTelemetry metrics without changing the public API contract.
