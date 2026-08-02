"""
Image Agent

Agent wrapper for image processing that provides a high-level interface
for analyzing images in the context of the message notification system.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from code.config import get_config
from code.media.image_processor import ImageProcessor
from code.media.models import ImageAnalysisResult, MediaAnalysisResult
from code.utils.logging import LogContext, get_logger, log_operation

logger = get_logger("image_agent")


class ImageAgent:
    """
    Agent for processing and analyzing images.

    Provides a high-level interface for image analysis including:
    - OCR text extraction
    - Content classification
    - Scam detection
    - Entity extraction
    - QR code detection
    """

    def __init__(
        self,
        image_processor: ImageProcessor | None = None,
        enable_cache: bool = True,
    ):
        """
        Initialize the Image Agent.

        Args:
            image_processor: Custom image processor (uses default if None)
            enable_cache: Whether to enable result caching
        """
        config = get_config()
        self._processor = image_processor or ImageProcessor(
            enable_cache=enable_cache
        )
        self._media_path = config.paths.media_images_dir
        logger.info(
            "Image Agent initialized",
            context=LogContext(
                "image_agent",
                "init",
                extra={"media_path": str(self._media_path)},
            ),
        )

    @property
    def media_path(self) -> Path:
        """Get the base path for image files."""
        return self._media_path

    def analyze(
        self,
        image_path: Path | str,
        image_id: str = "",
    ) -> ImageAnalysisResult:
        """
        Analyze an image file.

        Args:
            image_path: Path to the image file (absolute or relative to media_path)
            image_id: Optional identifier for the image

        Returns:
            ImageAnalysisResult with complete analysis
        """
        with log_operation(logger, "image_agent", "analyze"):
            # Resolve path
            path = self._resolve_path(image_path)

            if not path.exists():
                logger.error(f"Image file not found: {path}")
                return ImageAnalysisResult(
                    image_id=image_id or path.stem,
                    file_path=str(path),
                    summary=f"Error: Image file not found at {path}",
                )

            # Process the image
            result = self._processor.process(path, image_id)

            logger.debug(
                f"Image analysis complete: {result.image_id}",
                context=LogContext(
                    "image_agent",
                    "analyze",
                    extra={
                        "has_text": result.ocr_result.has_text,
                        "content_type": result.content_classification.primary_type.value,
                        "scam_score": result.scam_score,
                        "from_cache": result.from_cache,
                    },
                ),
            )

            return result

    def analyze_by_filename(
        self,
        filename: str,
        image_id: str = "",
    ) -> ImageAnalysisResult:
        """
        Analyze an image by its filename in the media/images directory.

        Args:
            filename: Name of the image file (e.g., "img_001.jpg")
            image_id: Optional identifier for the image

        Returns:
            ImageAnalysisResult with complete analysis
        """
        path = self._media_path / filename
        return self.analyze(path, image_id or filename)

    def get_unified_result(
        self,
        image_path: Path | str,
        image_id: str = "",
    ) -> MediaAnalysisResult:
        """
        Get a unified MediaAnalysisResult for an image.

        This provides a consistent interface compatible with the MediaAgent.

        Args:
            image_path: Path to the image file
            image_id: Optional identifier for the image

        Returns:
            MediaAnalysisResult with unified format
        """
        image_result = self.analyze(image_path, image_id)
        return MediaAnalysisResult.from_image_result(image_result)

    def batch_analyze(
        self,
        image_paths: list[Path | str],
    ) -> list[ImageAnalysisResult]:
        """
        Analyze multiple images.

        Args:
            image_paths: List of paths to image files

        Returns:
            List of ImageAnalysisResult objects
        """
        results = []
        for path in image_paths:
            try:
                result = self.analyze(path)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to analyze image {path}: {e}")
                results.append(
                    ImageAnalysisResult(
                        image_id=str(path),
                        file_path=str(path),
                        summary=f"Error: {e}",
                    )
                )
        return results

    def is_suspicious(self, image_path: Path | str) -> bool:
        """
        Quick check if an image appears suspicious.

        Args:
            image_path: Path to the image file

        Returns:
            True if the image has suspicious indicators
        """
        result = self.analyze(image_path)
        return result.is_suspicious

    def extract_text(self, image_path: Path | str) -> str:
        """
        Extract text from an image.

        Args:
            image_path: Path to the image file

        Returns:
            Extracted and cleaned text
        """
        result = self.analyze(image_path)
        return result.extracted_text

    def _resolve_path(self, image_path: Path | str) -> Path:
        """Resolve image path to absolute path."""
        path = Path(image_path) if isinstance(image_path, str) else image_path

        if path.is_absolute():
            return path

        # Try relative to media path
        full_path = self._media_path / path
        if full_path.exists():
            return full_path

        # Return as-is if neither works
        return path

    def clear_cache(self) -> None:
        """Clear the processor cache."""
        self._processor.clear_cache()
        logger.info("Image agent cache cleared")


# Module-level singleton
_default_agent: Optional[ImageAgent] = None


def get_image_agent() -> ImageAgent:
    """Get the default ImageAgent singleton."""
    global _default_agent
    if _default_agent is None:
        _default_agent = ImageAgent()
    return _default_agent


def analyze_image(image_path: Path | str, image_id: str = "") -> ImageAnalysisResult:
    """
    Convenience function to analyze an image.

    Args:
        image_path: Path to the image file
        image_id: Optional identifier

    Returns:
        ImageAnalysisResult
    """
    return get_image_agent().analyze(image_path, image_id)
