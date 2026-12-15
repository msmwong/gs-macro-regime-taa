"""Lightweight OAuth2 REST client for Goldman Sachs Marquee API."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import requests

LOGGER = logging.getLogger(__name__)

TOKEN_URL = "https://idfs.gs.com/as/token.oauth2"
API_BASE = "https://api.gs.com"
DEFAULT_SCOPES = "read_product_data read_financial_data read_content"


class MarqueeAPIError(RuntimeError):
    """Raised when a Goldman Sachs Marquee API call fails."""


class MarqueeClient:
    """Zero-bloat REST client for GS Marquee Data & Assets APIs.

    Authenticates with OAuth2 client credentials from GS_MARQUEE_CLIENT_ID/SECRET
    (or GS_CLIENT_ID/SECRET as fallback). Never logs credentials or access tokens.
    """

    def __init__(
        self,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        scopes: str = DEFAULT_SCOPES,
        timeout: int = 45,
    ) -> None:
        self._client_id = (
            client_id
            or os.environ.get("GS_MARQUEE_CLIENT_ID")
            or os.environ.get("GS_CLIENT_ID")
            or ""
        ).strip()
        self._client_secret = (
            client_secret
            or os.environ.get("GS_MARQUEE_CLIENT_SECRET")
            or os.environ.get("GS_CLIENT_SECRET")
            or ""
        ).strip()
        self._scopes = scopes
        self._timeout = timeout
        self._session = requests.Session()
        self._token: Optional[str] = None
        self._token_expiry: float = 0.0

    @property
    def has_credentials(self) -> bool:
        return bool(self._client_id and self._client_secret)

    def _ensure_token(self) -> str:
        if self._token and time.time() < self._token_expiry - 60:
            return self._token
        if not self.has_credentials:
            raise MarqueeAPIError(
                "Missing GS Marquee credentials. Set GS_MARQUEE_CLIENT_ID and GS_MARQUEE_CLIENT_SECRET."
            )
        resp = self._session.post(
            TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
                "scope": self._scopes,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=self._timeout,
        )
        if resp.status_code != 200:
            raise MarqueeAPIError(f"Marquee OAuth token request failed: HTTP {resp.status_code}")
        payload = resp.json()
        self._token = payload["access_token"]
        self._token_expiry = time.time() + float(payload.get("expires_in", 3600))
        return self._token

    def request(
        self,
        method: str,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        retries: int = 3,
    ) -> Dict[str, Any]:
        url = f"{API_BASE}{path}"
        last_exc: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                token = self._ensure_token()
                headers = {
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                }
                if json_body is not None:
                    headers["Content-Type"] = "application/json"
                resp = self._session.request(
                    method=method,
                    url=url,
                    json=json_body,
                    params=params,
                    headers=headers,
                    timeout=self._timeout,
                )
                if resp.status_code == 401 and attempt < retries:
                    self._token = None
                    continue
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(1.5 * attempt)
                    continue
                if resp.status_code >= 400:
                    raise MarqueeAPIError(
                        f"Marquee {method} {path} failed (HTTP {resp.status_code}): {resp.text[:200]}"
                    )
                return resp.json()
            except (requests.RequestException, MarqueeAPIError) as exc:
                last_exc = exc
                if attempt < retries and not isinstance(exc, MarqueeAPIError):
                    time.sleep(1.5 * attempt)
                    continue
                if isinstance(exc, MarqueeAPIError):
                    raise
        raise MarqueeAPIError(f"Marquee request failed after {retries} attempts: {last_exc}")

    def query_dataset(
        self,
        dataset_id: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        where: Optional[Dict[str, Any]] = None,
        fields: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        body: Dict[str, Any] = {}
        if start_date:
            body["startDate"] = start_date
        if end_date:
            body["endDate"] = end_date
        if where:
            body["where"] = where
        if fields:
            body["fields"] = fields
        res = self.request("POST", f"/v1/data/{dataset_id}/query", json_body=body)
        return list(res.get("data", []))

    def query_dataset_chunked(
        self,
        dataset_id: str,
        start_year: int,
        end_year: int,
        chunk_years: int = 5,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Query a dataset across multi-year windows to stay well under API payload limits."""
        all_rows: List[Dict[str, Any]] = []
        y = start_year
        while y <= end_year:
            y_end = min(y + chunk_years - 1, end_year)
            s_date = f"{y:04d}-01-01"
            e_date = f"{y_end:04d}-12-31"
            LOGGER.info("Querying Marquee %s (%s .. %s)", dataset_id, s_date, e_date)
            rows = self.query_dataset(dataset_id, start_date=s_date, end_date=e_date, where=where)
            all_rows.extend(rows)
            y = y_end + 1
        return all_rows

    def query_last(self, dataset_id: str, where: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        body: Dict[str, Any] = {}
        if where:
            body["where"] = where
        res = self.request("POST", f"/v1/data/{dataset_id}/last/query", json_body=body)
        return list(res.get("data", []))

    def resolve_assets(self, asset_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        if not asset_ids:
            return {}
        res = self.request(
            "POST",
            "/v1/assets/data/query",
            json_body={
                "where": {"id": sorted(set(asset_ids))},
                "fields": ["id", "name", "bbid", "ticker", "type"],
            },
        )
        out: Dict[str, Dict[str, Any]] = {}
        for item in res.get("results", []):
            aid = item.get("id")
            if aid:
                out[aid] = item
        return out
