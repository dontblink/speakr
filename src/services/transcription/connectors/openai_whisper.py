"""
OpenAI Whisper API connector (whisper-1 model and OpenAI-compatible endpoints).

This connector supports:
- OpenAI's official Whisper API (whisper-1 model)
- OpenAI-compatible endpoints like CrispASR, whisper.cpp server, whisperx-asr-service
- Speaker timestamps via verbose_json response format
- Model routing for llama-swap hot-swapping
"""

import logging
import httpx
from typing import Dict, Any, Set, List, Optional

from ..base import (
    BaseTranscriptionConnector,
    TranscriptionCapability,
    TranscriptionRequest,
    TranscriptionResponse,
    TranscriptionSegment,
    ConnectorSpecifications,
)
from ..exceptions import TranscriptionError, ConfigurationError, ProviderError

logger = logging.getLogger(__name__)


class OpenAIWhisperConnector(BaseTranscriptionConnector):
    """Connector for OpenAI Whisper API and OpenAI-compatible ASR endpoints."""

    CAPABILITIES: Set[TranscriptionCapability] = {
        TranscriptionCapability.DIARIZATION,
        TranscriptionCapability.TIMESTAMPS,
        TranscriptionCapability.LANGUAGE_DETECTION,
        TranscriptionCapability.HOTWORDS,
        TranscriptionCapability.INITIAL_PROMPT,
        TranscriptionCapability.SPEAKER_EMBEDDINGS,
    }
    PROVIDER_NAME = "openai_whisper"

    SPECIFICATIONS = ConnectorSpecifications(
        max_file_size_bytes=25 * 1024 * 1024,
        handles_chunking_internally=False,
        recommended_chunk_seconds=600,
        unsupported_codecs=frozenset({'opus'}),
    )

    DEFAULT_BASE_URL = "https://api.openai.com/v1"

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the Whisper connector.

        Args:
            config: Configuration dict with keys:
                - api_key: OpenAI API key (required for OpenAI, optional for self-hosted)
                - base_url: API base URL (optional, default: OpenAI official)
                - model: Model name (default: whisper-1)
                - response_format: Override response format (optional, default: verbose_json)
        """
        self.api_key = config.get('api_key', '')
        self.base_url = (config.get('base_url') or self.DEFAULT_BASE_URL).rstrip('/')
        self.model = config.get('model', 'whisper-1')
        self._response_format_override = config.get('response_format')

        super().__init__(config)

        app_headers = {
            "HTTP-Referer": "https://github.com/murtaza-nasir/speakr",
            "X-Title": "Speakr - AI Audio Transcription",
            "User-Agent": "Speakr/1.0 (https://github.com/murtaza-nasir/speakr)",
        }
        if self.api_key:
            app_headers["Authorization"] = f"Bearer {self.api_key}"

        self.client = httpx.Client(
            base_url=self.base_url,
            headers=app_headers,
            timeout=httpx.Timeout(
                connect=60.0,
                read=1800.0,
                write=300.0,
                pool=None
            ),
            verify=True,
        )

    def _validate_config(self) -> None:
        """Validate required configuration."""
        is_openai_official = self.base_url.rstrip('/') == self.DEFAULT_BASE_URL.rstrip('/')
        if is_openai_official and not self.api_key:
            raise ConfigurationError("api_key is required for OpenAI Whisper connector")

    def _build_full_url(self, endpoint: str) -> str:
        """
        Build full URL avoiding httpx path joining issues with leading slashes.
        
        httpx treats paths with leading '/' as absolute (replacing base path),
        so we manually join paths for consistency.
        """
        base = self.base_url.rstrip('/')
        endpoint = endpoint.lstrip('/')
        return f"{base}/{endpoint}"

    def transcribe(self, request: TranscriptionRequest) -> TranscriptionResponse:
        """
        Transcribe audio using OpenAI Whisper-compatible API.

        Args:
            request: Standardized transcription request

        Returns:
            TranscriptionResponse with text, segments, and timestamps
        """
        try:
            effective_model = self._effective_model(request) or self.model

            data = {
                'model': effective_model,
            }

            if self._response_format_override:
                data['response_format'] = self._response_format_override
                logger.info(f"Using response_format override: {self._response_format_override}")
            else:
                data['response_format'] = 'verbose_json'

            if request.language:
                data['language'] = request.language
                logger.info(f"Using transcription language: {request.language}")

            prompt_parts = []
            if request.prompt:
                prompt_parts.append(request.prompt)
            if request.hotwords:
                prompt_parts.append(request.hotwords)
            if prompt_parts:
                data['prompt'] = ". ".join(prompt_parts)

            if request.temperature is not None:
                data['temperature'] = str(request.temperature)

            content_type = request.mime_type or 'application/octet-stream'
            
            files = {
                'file': (request.filename, request.audio_file, content_type)
            }

            url = self._build_full_url('audio/transcriptions')
            logger.info(f"Sending request to Whisper API at {url} with model: {effective_model}")

            response = self.client.post(
                url,
                data=data,
                files=files
            )

            if response.status_code != 200:
                error_detail = response.text
                try:
                    error_json = response.json()
                    if 'error' in error_json:
                        error_detail = error_json['error'].get('message', error_detail)
                except Exception:
                    pass
                logger.error(f"Whisper API error: {response.status_code} - {error_detail}")
                raise ProviderError(
                    f"Whisper API error: {error_detail}",
                    provider=self.PROVIDER_NAME,
                    status_code=response.status_code,
                )

            result = response.json()
            logger.info(f"Whisper API response keys: {list(result.keys())}")

            return self._parse_response(result, effective_model)

        except ProviderError:
            raise
        except httpx.TimeoutException as e:
            logger.error(f"Whisper API request timed out: {e}")
            raise TranscriptionError(f"Whisper API request timed out: {e}") from e
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Whisper transcription failed: {error_msg}")
            raise TranscriptionError(f"Whisper transcription failed: {error_msg}") from e

    def _parse_response(self, response: Dict[str, Any], model_used: Optional[str] = None) -> TranscriptionResponse:
        """
        Parse verbose_json response into standardized format.

        Handles response formats from:
        - OpenAI official API (verbose_json)
        - whisper.cpp server
        - CrispASR server
        - whisperx-asr-service OpenAI endpoint

        Expected format:
        {
            "text": "full transcription text",
            "language": "en",
            "duration": 10.5,
            "segments": [
                {"text": "...", "start": 0.0, "end": 2.5, "speaker": "SPEAKER_00"},
                ...
            ]
        }
        """
        text = response.get('text', '')

        raw_segments = response.get('segments', [])
        segments = []
        speakers = set()
        last_speaker = None

        if raw_segments:
            logger.info(f"Number of segments in response: {len(raw_segments)}")
            if raw_segments and isinstance(raw_segments[0], dict):
                logger.info(f"First segment sample keys: {list(raw_segments[0].keys())}")

            for seg in raw_segments:
                if not isinstance(seg, dict):
                    continue

                speaker = seg.get('speaker') or seg.get('speaker_id')

                if speaker is None:
                    if last_speaker is not None:
                        speaker = last_speaker
                else:
                    last_speaker = speaker
                    speakers.add(speaker)

                segment = TranscriptionSegment(
                    text=seg.get('text', ''),
                    speaker=speaker,
                    start_time=seg.get('start'),
                    end_time=seg.get('end'),
                    confidence=seg.get('avg_logprob') or seg.get('score') or seg.get('confidence'),
                )
                segments.append(segment)

        speakers_list = sorted(list(speakers)) if speakers else None

        speaker_embeddings = response.get('speaker_embeddings')

        return TranscriptionResponse(
            text=text,
            segments=segments if segments else None,
            speakers=speakers_list,
            speaker_embeddings=speaker_embeddings,
            language=response.get('language'),
            duration=response.get('duration'),
            provider=self.PROVIDER_NAME,
            model=model_used or self.model,
            raw_response=response
        )

    def list_models(self):
        """Return audio-relevant models from /v1/models.

        Filters for whisper/audio-related models on OpenAI.
        Returns all models for self-hosted endpoints (CrispASR, etc).
        """
        try:
            url = self._build_full_url('models')
            resp = self.client.get(url)
            if resp.status_code != 200:
                return []
            data = resp.json().get('data', [])

            is_openai_official = self.base_url.rstrip('/') == self.DEFAULT_BASE_URL.rstrip('/')

            audio = []
            for m in data:
                mid = m.get('id', '')
                if mid:
                    if is_openai_official:
                        if 'whisper' in mid.lower():
                            audio.append({
                                'id': mid,
                                'label': mid,
                                'owned_by': m.get('owned_by', 'openai'),
                            })
                    else:
                        audio.append({
                            'id': mid,
                            'label': mid,
                            'owned_by': m.get('owned_by', 'self-hosted'),
                        })
            return audio
        except Exception as e:
            logger.warning(f"openai_whisper /v1/models probe failed: {e}")
            return []

    def health_check(self) -> bool:
        """Check if the connector is properly configured."""
        is_openai_official = self.base_url.rstrip('/') == self.DEFAULT_BASE_URL.rstrip('/')
        if is_openai_official:
            return bool(self.api_key)
        else:
            try:
                url = self._build_full_url('models')
                response = self.client.get(url)
                return response.status_code < 500
            except Exception:
                try:
                    url = self._build_full_url('health')
                    response = self.client.get(url)
                    return response.status_code < 500
                except Exception:
                    return False

    @classmethod
    def get_config_schema(cls) -> Dict[str, Any]:
        """Return JSON schema for configuration."""
        return {
            "type": "object",
            "required": [],
            "properties": {
                "api_key": {
                    "type": "string",
                    "description": "OpenAI API key (required for official API, optional for self-hosted)"
                },
                "base_url": {
                    "type": "string",
                    "description": "API base URL for OpenAI-compatible endpoints (e.g., http://crispasr:8080/v1)"
                },
                "model": {
                    "type": "string",
                    "default": "whisper-1",
                    "description": "Model name to use (passed to API for routing)"
                },
                "response_format": {
                    "type": "string",
                    "enum": ["json", "text", "verbose_json", "srt", "vtt"],
                    "description": "Override response format (default: verbose_json for timestamps)"
                }
            }
        }
