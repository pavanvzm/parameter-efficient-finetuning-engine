"""FastAPI inference server for PEFT fine-tuned models.

Provides REST API endpoints for model inference with support for
batch requests, streaming responses, and model management.
"""

import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from omegaconf import DictConfig
from pydantic import BaseModel, Field

from src.api.model_serving import ModelServer
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------


class GenerateRequest(BaseModel):
    """Request model for text generation."""

    prompt: str = Field(..., description="Input prompt for generation")
    max_new_tokens: int = Field(256, ge=1, le=4096, description="Maximum tokens to generate")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")
    top_p: float = Field(0.9, ge=0.0, le=1.0, description="Top-p nucleus sampling")
    top_k: int = Field(50, ge=0, le=200, description="Top-k sampling")
    repetition_penalty: float = Field(1.1, ge=1.0, le=2.0, description="Repetition penalty")
    do_sample: bool = Field(True, description="Whether to use sampling")
    stream: bool = Field(False, description="Whether to stream the response")


class GenerateBatchRequest(BaseModel):
    """Request model for batch text generation."""

    prompts: List[str] = Field(..., min_length=1, max_length=32, description="List of prompts")
    max_new_tokens: int = Field(256, ge=1, le=4096)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, ge=0.0, le=1.0)
    repetition_penalty: float = Field(1.1, ge=1.0, le=2.0)
    do_sample: bool = Field(True)


class GenerateResponse(BaseModel):
    """Response model for text generation."""

    generated_text: str = Field(..., description="Generated completion")
    prompt: str = Field(..., description="Original prompt")
    tokens_generated: int = Field(..., description="Number of tokens generated")
    generation_time_ms: float = Field(..., description="Generation time in milliseconds")


class GenerateBatchResponse(BaseModel):
    """Response model for batch generation."""

    generations: List[GenerateResponse] = Field(..., description="List of generations")
    total_time_ms: float = Field(..., description="Total processing time")


class ModelInfoResponse(BaseModel):
    """Response model for model information."""

    model_id: str = Field(..., description="Model identifier")
    adapter_path: Optional[str] = Field(None, description="Adapter path")
    loaded: bool = Field(..., description="Whether model is loaded")
    device: str = Field(..., description="Compute device")
    gpu_available: bool = Field(..., description="Whether GPU is available")
    gpu_memory_allocated_gb: Optional[float] = Field(None, description="GPU memory allocated")


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str = Field("ok", description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    uptime_seconds: float = Field(..., description="Server uptime")
    gpu_available: bool = Field(..., description="GPU availability")


# ---------------------------------------------------------------------------
# Server State
# ---------------------------------------------------------------------------


class InferenceServer:
    """FastAPI-based inference server for PEFT models.

    Provides REST endpoints for single, batch, and streaming inference.
    """

    def __init__(self, config: Optional[DictConfig] = None) -> None:
        """Initialize the inference server.

        Args:
            config: Optional OmegaConf configuration.
        """
        self._config = config
        self._model_server: Optional[ModelServer] = None
        self._start_time: float = time.time()
        self._app: Optional[FastAPI] = None

    def create_app(self) -> FastAPI:
        """Create and configure the FastAPI application.

        Returns:
            Configured FastAPI app.
        """
        app = FastAPI(
            title="PEFT Model Inference API",
            description="Production REST API for parameter-efficient fine-tuned LLMs",
            version="0.1.0",
            docs_url="/docs",
            redoc_url="/redoc",
        )

        # CORS middleware
        cors_config = self._config.get("api", {}) if self._config else {}
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_config.get("cors_origins", ["*"]),
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        # Lifespan handler
        @asynccontextmanager
        async def lifespan(app_ctx: FastAPI):
            logger.info("Inference server starting...")
            yield
            logger.info("Inference server shutting down...")
            if self._model_server:
                self._model_server.unload()

        app.lifespan_context = lifespan

        # ------------------------------------------------------------------
        # Endpoints
        # ------------------------------------------------------------------

        @app.get("/health", response_model=HealthResponse)
        async def health_check():
            """Health check endpoint."""
            gpu_available = torch.cuda.is_available()
            return HealthResponse(
                status="ok",
                model_loaded=self._model_server is not None and self._model_server.is_loaded,
                uptime_seconds=round(time.time() - self._start_time, 2),
                gpu_available=gpu_available,
            )

        @app.get("/model/info", response_model=ModelInfoResponse)
        async def model_info():
            """Get model information."""
            if self._model_server is None:
                return ModelInfoResponse(
                    model_id="not_loaded",
                    loaded=False,
                    device="cpu",
                    gpu_available=torch.cuda.is_available(),
                )

            gpu_mem = None
            if torch.cuda.is_available():
                gpu_mem = round(torch.cuda.memory_allocated() / 1e9, 2)

            return ModelInfoResponse(
                model_id=self._model_server._model_id,
                adapter_path=self._model_server._adapter_path,
                loaded=self._model_server.is_loaded,
                device=str(self._model_server.model.device) if self._model_server.model else "cpu",
                gpu_available=torch.cuda.is_available(),
                gpu_memory_allocated_gb=gpu_mem,
            )

        @app.post("/generate", response_model=GenerateResponse)
        async def generate(request: GenerateRequest):
            """Generate text from a single prompt."""
            if self._model_server is None or not self._model_server.is_loaded:
                raise HTTPException(status_code=503, detail="Model not loaded")

            if request.stream:
                return StreamingResponse(
                    self._stream_generator(request),
                    media_type="text/event-stream",
                )

            start = time.time()
            try:
                result = self._model_server.generate(
                    request.prompt,
                    max_new_tokens=request.max_new_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    top_k=request.top_k,
                    repetition_penalty=request.repetition_penalty,
                    do_sample=request.do_sample,
                )
                elapsed = (time.time() - start) * 1000

                return GenerateResponse(
                    generated_text=result,
                    prompt=request.prompt,
                    tokens_generated=len(result.split()),
                    generation_time_ms=round(elapsed, 2),
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=500, detail=f"Generation failed: {str(exc)}"
                )

        @app.post("/generate/batch", response_model=GenerateBatchResponse)
        async def generate_batch(request: GenerateBatchRequest):
            """Generate text from multiple prompts."""
            if self._model_server is None or not self._model_server.is_loaded:
                raise HTTPException(status_code=503, detail="Model not loaded")

            start = time.time()
            try:
                results = self._model_server.generate(
                    request.prompts,
                    max_new_tokens=request.max_new_tokens,
                    temperature=request.temperature,
                    top_p=request.top_p,
                    repetition_penalty=request.repetition_penalty,
                    do_sample=request.do_sample,
                )

                generations = []
                for prompt, text in zip(request.prompts, results):
                    generations.append(GenerateResponse(
                        generated_text=text,
                        prompt=prompt,
                        tokens_generated=len(text.split()),
                        generation_time_ms=round((time.time() - start) * 1000 / len(request.prompts), 2),
                    ))

                elapsed = (time.time() - start) * 1000
                return GenerateBatchResponse(
                    generations=generations,
                    total_time_ms=round(elapsed, 2),
                )
            except Exception as exc:
                raise HTTPException(
                    status_code=500, detail=f"Batch generation failed: {str(exc)}"
                )

        @app.post("/model/load")
        async def load_model(
            model_id: str = Query(..., description="Hugging Face model ID"),
            adapter_path: Optional[str] = Query(None, description="Adapter path"),
        ):
            """Load a model into memory."""
            try:
                self._model_server = ModelServer(
                    model_id=model_id,
                    adapter_path=adapter_path,
                )
                self._model_server.load()
                if adapter_path:
                    self._model_server.load_adapter(adapter_path)
                return {"status": "ok", "model_id": model_id}
            except Exception as exc:
                raise HTTPException(
                    status_code=500, detail=f"Failed to load model: {str(exc)}"
                )

        @app.post("/model/unload")
        async def unload_model():
            """Unload model from memory."""
            if self._model_server:
                self._model_server.unload()
                self._model_server = None
            torch.cuda.empty_cache()
            return {"status": "ok"}

        self._app = app
        return app

    async def _stream_generator(self, request: GenerateRequest):
        """Generate streaming response."""
        if self._model_server is None:
            yield "data: Error: Model not loaded\n\n"
            return

        try:
            full_text = ""
            for token in self._model_server.generate_streaming(
                request.prompt,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
            ):
                full_text += token
                yield f"data: {token}\n\n"

            yield f"data: [DONE]\n\n"
        except Exception as exc:
            yield f"data: Error: {str(exc)}\n\n"

    def run(
        self,
        host: str = "0.0.0.0",
        port: int = 8000,
        workers: int = 1,
    ) -> None:
        """Run the inference server.

        Args:
            host: Host address.
            port: Port number.
            workers: Number of worker processes.
        """
        import uvicorn

        app = self.create_app()
        logger.info("Starting inference server on %s:%d", host, port)
        uvicorn.run(
            app,
            host=host,
            port=port,
            workers=workers,
            log_level="info",
        )

    def get_app(self) -> FastAPI:
        """Get the configured FastAPI application.

        Returns:
            FastAPI app instance.
        """
        if self._app is None:
            return self.create_app()
        return self._app


# Convenience factory
def create_inference_server(config: Optional[DictConfig] = None) -> FastAPI:
    """Create and return a configured FastAPI app.

    Args:
        config: Optional OmegaConf configuration.

    Returns:
        FastAPI application.
    """
    server = InferenceServer(config)
    return server.get_app()
