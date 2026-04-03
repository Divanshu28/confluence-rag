"""
Fetches pages from Confluence Cloud REST API.
Supports two modes:
  - crawl from a root page ID (recursive sub-pages)
  - crawl all pages in given space keys
"""
import requests
from bs4 import BeautifulSoup
from requests.auth import HTTPBasicAuth
from typing import Generator

import config


class ConfluenceLoader:
    def __init__(self):
        if not config.CONFLUENCE_URL:
            raise ValueError("CONFLUENCE_URL is not set in .env")
        if not config.CONFLUENCE_API_TOKEN:
            raise ValueError("CONFLUENCE_API_TOKEN is not set in .env")

        self.base_url = config.CONFLUENCE_URL.rstrip("/")
        self.auth = HTTPBasicAuth(config.CONFLUENCE_USERNAME, config.CONFLUENCE_API_TOKEN)
        self.headers = {"Accept": "application/json"}

    def _get(self, path: str, params: dict = None) -> dict:
        url = f"{self.base_url}/wiki/rest/api{path}"
        resp = requests.get(url, auth=self.auth, headers=self.headers, params=params)
        resp.raise_for_status()
        return resp.json()

    def _html_to_text(self, html: str) -> str:
        soup = BeautifulSoup(html, "lxml")
        return soup.get_text(separator=" ", strip=True)

    def _fetch_page(self, page_id: str) -> dict | None:
        """Fetch a single page with body content."""
        try:
            data = self._get(f"/content/{page_id}", params={"expand": "body.storage,title"})
            title = data.get("title", "")
            html = data.get("body", {}).get("storage", {}).get("value", "")
            text = self._html_to_text(html)
            if text.strip():
                return {"id": page_id, "title": title, "text": text}
        except requests.HTTPError as e:
            print(f"  [warn] Could not fetch page {page_id}: {e}")
        return None

    def _get_child_page_ids(self, page_id: str) -> list[str]:
        """Return direct child page IDs."""
        ids = []
        start = 0
        limit = 50
        while True:
            data = self._get(
                f"/content/{page_id}/child/page",
                params={"start": start, "limit": limit}
            )
            results = data.get("results", [])
            ids.extend(r["id"] for r in results)
            if len(results) < limit:
                break
            start += limit
        return ids

    def crawl_from_root(self, root_page_id: str) -> Generator[dict, None, None]:
        """Recursively yield all pages starting from root_page_id."""
        stack = [root_page_id]
        visited = set()

        while stack:
            page_id = stack.pop()
            if page_id in visited:
                continue
            visited.add(page_id)

            page = self._fetch_page(page_id)
            if page:
                print(f"  [fetch] {page['title']} (id={page_id})")
                yield page

            children = self._get_child_page_ids(page_id)
            stack.extend(children)

    def crawl_spaces(self, space_keys: list[str]) -> Generator[dict, None, None]:
        """Yield all pages across given Confluence space keys."""
        for space_key in space_keys:
            print(f"\n[space] Crawling space: {space_key}")
            start = 0
            limit = 50
            while True:
                data = self._get(
                    "/content",
                    params={
                        "spaceKey": space_key,
                        "type": "page",
                        "expand": "body.storage,title",
                        "start": start,
                        "limit": limit,
                    },
                )
                results = data.get("results", [])
                for page_data in results:
                    title = page_data.get("title", "")
                    html = page_data.get("body", {}).get("storage", {}).get("value", "")
                    text = self._html_to_text(html)
                    if text.strip():
                        print(f"  [fetch] {title}")
                        yield {"id": page_data["id"], "title": title, "text": text}
                if len(results) < limit:
                    break
                start += limit

    def load(self) -> list[dict]:
        """Load pages using configured root page or space keys."""
        pages = []

        if config.CONFLUENCE_ROOT_PAGE_ID:
            print(f"[loader] Crawling from root page: {config.CONFLUENCE_ROOT_PAGE_ID}")
            pages = list(self.crawl_from_root(config.CONFLUENCE_ROOT_PAGE_ID))
        elif config.CONFLUENCE_SPACE_KEYS:
            print(f"[loader] Crawling spaces: {config.CONFLUENCE_SPACE_KEYS}")
            pages = list(self.crawl_spaces(config.CONFLUENCE_SPACE_KEYS))
        else:
            raise ValueError(
                "Set CONFLUENCE_ROOT_PAGE_ID or CONFLUENCE_SPACE_KEYS in your .env"
            )

        print(f"\n[loader] Loaded {len(pages)} pages total.")
        return pages
