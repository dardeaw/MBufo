"""Backend client layer — the ONLY module that talks HTTP to mbufo.

Isolates transport concerns (base URL, auth header, timeouts, error
translation) from organ logic. Swapping httpx for another client, or
pointing at a remote instance, touches only this file.
"""
from __future__ import annotations

import json
from typing import Any

import httpx

from .errors import BackendError


class MbufoBackend:
    """Thin HTTP client for mbufo's main port. Stateless, safe to share."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        *,
        client: httpx.AsyncClient | None = None,
        default_timeout: float | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client = client
        self._default_timeout = default_timeout

    # -- low level ---------------------------------------------------------
    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        files: Any = None,
        data: Any = None,
        timeout: float = 120.0,
        expect: str = "json",
    ) -> Any:
        url = f"{self.base_url}{path}"
        headers = {"Accept": "application/json, audio/wav, */*"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if self._default_timeout is not None and timeout >= 60.0:
            timeout = float(self._default_timeout)
        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=timeout)
        try:
            resp = await client.request(
                method, url, json=json_body, files=files, data=data,
                headers=headers, timeout=timeout,
            )
        except httpx.TimeoutException as exc:
            raise BackendError(
                f"backend timed out after {timeout:.0f}s calling {method} {path}",
                hint=f"check mbufo is running at {self.base_url}",
            ) from exc
        except httpx.HTTPError as exc:
            raise BackendError(
                f"cannot reach mbufo at {self.base_url} ({exc})",
                hint="check that `serve llm --multi-model` is running",
            ) from exc
        finally:
            if owns_client:
                await client.aclose()

        if resp.status_code >= 400:
            raise self._error_from_response(resp, method, path)
        if expect == "bytes":
            return resp.content
        if expect == "text":
            return resp.text
        try:
            return resp.json()
        except ValueError:
            return {"raw": resp.text}

    @staticmethod
    def _error_from_response(resp: httpx.Response, method: str, path: str) -> BackendError:
        detail = ""
        try:
            payload = resp.json()
            if isinstance(payload, dict):
                err = payload.get("error") if isinstance(payload.get("error"), dict) else {}
                detail = str(err.get("message") or payload.get("message") or resp.text[:300])
        except ValueError:
            detail = resp.text[:300]
        return BackendError(
            f"mbufo {method} {path} -> HTTP {resp.status_code}: {detail or resp.reason_phrase}",
            status=resp.status_code,
        )

    # -- typed endpoints (keep organ handlers free of URL strings) ---------
    async def list_models(self, timeout: float = 10.0) -> dict[str, Any]:
        return await self._request("GET", "/v1/models", timeout=timeout)

    async def admin_models(self, timeout: float = 10.0) -> dict[str, Any]:
        return await self._request("GET", "/admin/models", timeout=timeout)

    async def admin_catalog(self, timeout: float = 10.0) -> dict[str, Any]:
        return await self._request("GET", "/admin/catalog", timeout=timeout)

    async def admin_settings(self, timeout: float = 10.0) -> dict[str, Any]:
        return await self._request("GET", "/admin/settings", timeout=timeout)

    async def images_generations(self, body: dict[str, Any], timeout: float = 660.0) -> dict[str, Any]:
        return await self._request("POST", "/v1/images/generations", json_body=body, timeout=timeout)

    async def images_edits(self, files: Any, data: Any, timeout: float = 660.0) -> dict[str, Any]:
        return await self._request("POST", "/v1/images/edits", files=files, data=data, timeout=timeout)

    async def transcriptions(self, files: Any, data: Any, timeout: float = 180.0) -> Any:
        return await self._request("POST", "/v1/audio/transcriptions", files=files, data=data, timeout=timeout)

    async def speech(self, body: dict[str, Any], timeout: float = 300.0) -> bytes:
        return await self._request("POST", "/v1/audio/speech", json_body=body, timeout=timeout, expect="bytes")

    async def voices(self, timeout: float = 30.0) -> Any:
        return await self._request("GET", "/v1/audio/voices", timeout=timeout)

    async def embeddings(self, body: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
        return await self._request("POST", "/v1/embeddings", json_body=body, timeout=timeout)

    async def reranking(self, body: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
        return await self._request("POST", "/v1/reranking", json_body=body, timeout=timeout)

    async def ocr(self, body: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
        return await self._request("POST", "/v1/ocr", json_body=body, timeout=timeout)

    async def vision(self, body: dict[str, Any], timeout: float = 180.0) -> dict[str, Any]:
        return await self._request("POST", "/v1/vision", json_body=body, timeout=timeout)

    async def systemone(self, body: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
        return await self._request("POST", "/v1/systemone", json_body=body, timeout=timeout)

    async def create_video(self, body: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
        return await self._request("POST", "/v1/videos", json_body=body, timeout=timeout)

    async def get_video(self, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
        return await self._request("GET", f"/v1/videos/{job_id}", timeout=timeout)

    async def video_content(self, job_id: str, timeout: float = 300.0) -> bytes:
        return await self._request("GET", f"/v1/videos/{job_id}/content", timeout=timeout, expect="bytes")


def parse_error_hint(status: int | None) -> str:
    if status in (404, 503):
        return "model may have been unloaded; confirm with mbufo_status"
    if status == 400:
        return "check arguments against the tool schema"
    return "check mbufo health in admin"
