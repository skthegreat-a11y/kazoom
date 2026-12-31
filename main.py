
import os
import logging
import sqlite3
import secrets
import hashlib
import hmac
import re
import time
import threading
import io
import json
import zipfile
from pathlib import Path
from urllib.parse import urlparse
from typing import Optional
from pydantic import BaseModel, Field

import httpx
from ddgs import DDGS
from fastapi import FastAPI, HTTPException, Query, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from dotenv import load_dotenv


# --------------------------------------------------
# KAZOOM! SEARCH ENGINE
# --------------------------------------------------

APP_NAME = "KaZoOm!"
APP_VERSION = "1.6.2"

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "index.html"
ASSETS_DIR = BASE_DIR / "assets"

# Load secrets from the .env file beside main.py.
# The browser never receives these values; API requests go through FastAPI.
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

OMDB_API_KEY = os.getenv("OMDB_API_KEY", "").strip()
OMDB_URL = "https://www.omdbapi.com/"
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "").strip()
YOUTUBE_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"

DEFAULT_REGION = "in-en"
DEFAULT_RESULTS = 20
MAX_RESULTS = 50

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kazoom")

app = FastAPI(
    title="KaZoOm! Search API",
    description="The search engine backend powering KaZoOm!",
    version=APP_VERSION
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# COMMON FUNCTIONS
# --------------------------------------------------

def clean_query(query: str) -> str:
    query = query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Please enter something to search for."
        )

    if len(query) > 300:
        raise HTTPException(
            status_code=400,
            detail="Search query is too long."
        )

    return query


def limit_results(count: int) -> int:
    return max(1, min(count, MAX_RESULTS))


def is_http_url(value: object) -> bool:
    """Only return safe, browser-loadable HTTP(S) URLs."""
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = urlparse(value.strip())
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except ValueError:
        return False


def perform_ddgs_image_search(search_engine, query: str, count: int) -> list[dict]:
    """Try Bing Images first, then DuckDuckGo Images if Bing fails or is empty."""
    failures: list[str] = []

    for backend in ("bing",):
        try:
            raw_results = search_engine.images(
                query=query,
                max_results=count,
                region=DEFAULT_REGION,
                safesearch="moderate",
                backend=backend,
            )
            usable = []
            for item in list(raw_results or []):
                if not isinstance(item, dict):
                    continue
                image_url = item.get("image") or item.get("thumbnail")
                thumbnail = item.get("thumbnail") or item.get("image")
                if not is_http_url(image_url) and not is_http_url(thumbnail):
                    continue
                usable.append({
                    "title": item.get("title") or "Image result",
                    "image": image_url if is_http_url(image_url) else "",
                    "thumbnail": thumbnail if is_http_url(thumbnail) else "",
                    "url": item.get("url") or item.get("source") or "",
                    "source": item.get("source") or backend.title(),
                    "width": item.get("width"),
                    "height": item.get("height"),
                    "type": "image",
                })

            if usable:
                logger.info("Image search succeeded using %s for %r (%d results)", backend, query, len(usable))
                return usable[:count]
            logger.info("Image backend %s returned no usable results for %r; trying fallback", backend, query)
        except Exception as backend_error:
            failures.append(f"{backend}: {backend_error}")
            logger.warning("Image backend %s failed for query %r: %s", backend, query, backend_error)

    if failures:
        logger.error("All image providers failed for %r: %s", query, " | ".join(failures))
        raise HTTPException(
            status_code=502,
            detail="Bing and DuckDuckGo image search are temporarily unavailable. Please try again shortly.",
        )
    return []


# Small in-process cache: avoids repeating the same provider request.
# Cache is intentionally short-lived so search results stay reasonably fresh.
_SEARCH_CACHE: dict[tuple, tuple[float, list[dict]]] = {}
_SEARCH_CACHE_LOCK = threading.Lock()
_SEARCH_CACHE_TTL = 45
_SEARCH_CACHE_MAX = 512


def _search_cache_get(key: tuple):
    now = time.monotonic()
    with _SEARCH_CACHE_LOCK:
        entry = _SEARCH_CACHE.get(key)
        if not entry:
            return None
        expires_at, value = entry
        if expires_at <= now:
            _SEARCH_CACHE.pop(key, None)
            return None
        # Return fresh dictionaries so callers cannot mutate cached entries.
        return [dict(item) for item in value]


def _search_cache_put(key: tuple, value: list[dict]):
    now = time.monotonic()
    with _SEARCH_CACHE_LOCK:
        expired = [k for k, (expiry, _) in _SEARCH_CACHE.items() if expiry <= now]
        for old_key in expired:
            _SEARCH_CACHE.pop(old_key, None)
        if len(_SEARCH_CACHE) >= _SEARCH_CACHE_MAX:
            oldest_key = min(_SEARCH_CACHE, key=lambda k: _SEARCH_CACHE[k][0])
            _SEARCH_CACHE.pop(oldest_key, None)
        _SEARCH_CACHE[key] = (now + _SEARCH_CACHE_TTL, [dict(item) for item in value])


def perform_ddgs_search(
    search_type: str,
    query: str,
    count: int,
    timelimit: Optional[str] = None,
):
    """Use one bounded-time primary provider; cache repeated searches briefly."""
    cache_key = (search_type, query.casefold().strip(), count, timelimit)
    cached = _search_cache_get(cache_key)
    if cached is not None:
        logger.info("Search cache hit: %s %r", search_type, query)
        return cached

    # Sequential provider fallbacks were allowing 3-4 separate waits per
    # request (up to ~32 seconds). Keep the hot path to one provider.
    backend_map = {
        "text": ("bing",),
        "news": ("bing",),
        "videos": ("duckduckgo",),
    }

    started = time.monotonic()
    try:
        with DDGS(timeout=5) as search_engine:
            if search_type == "images":
                results = perform_ddgs_image_search(search_engine, query, count)
            else:
                search_method = getattr(search_engine, search_type)
                backend = backend_map.get(search_type, ("auto",))[0]
                kwargs = {
                    "query": query,
                    "max_results": count,
                    "backend": backend,
                }
                if search_type in {"text", "news"}:
                    kwargs["region"] = DEFAULT_REGION
                    kwargs["safesearch"] = "moderate"
                    kwargs["timelimit"] = timelimit
                elif search_type == "videos":
                    kwargs["region"] = DEFAULT_REGION
                    kwargs["safesearch"] = "moderate"

                results = list(search_method(**kwargs) or [])

        elapsed = time.monotonic() - started
        logger.info("%s search via primary provider completed in %.2fs (%d results)",
                    search_type, elapsed, len(results))
        _search_cache_put(cache_key, results)
        return results

    except Exception as error:
        elapsed = time.monotonic() - started
        logger.warning("%s search failed after %.2fs for %r: %s",
                       search_type, elapsed, query, error)
        raise HTTPException(
            status_code=502,
            detail=f"The {search_type} search provider is temporarily unavailable. Please try again.",
        ) from error


# --------------------------------------------------
# WEB SEARCH
# --------------------------------------------------

def format_web_result(item: dict) -> dict:
    return {
        "title": item.get("title", ""),
        "url": item.get("href", ""),
        "description": item.get("body", ""),
        "type": "web"
    }


@app.get("/api/web")
async def web_search(
    query: str = Query(..., min_length=1),
    count: int = Query(DEFAULT_RESULTS, ge=1, le=MAX_RESULTS)
):
    query = clean_query(query)

    results = await run_in_threadpool(
        perform_ddgs_search,
        "text",
        query,
        limit_results(count)
    )

    formatted = [
        format_web_result(item)
        for item in results
    ]

    return {
        "query": query,
        "type": "web",
        "total": len(formatted),
        "results": formatted
    }


# --------------------------------------------------
# IMAGE SEARCH
# --------------------------------------------------

def format_image_result(item: dict) -> dict:
    return {
        "title": item.get("title", ""),
        "image": item.get("image", "") if is_http_url(item.get("image")) else "",
        "thumbnail": item.get("thumbnail", "") if is_http_url(item.get("thumbnail")) else "",
        "url": item.get("url", ""),
        "source": item.get("source", ""),
        "width": item.get("width"),
        "height": item.get("height"),
        "type": "image",
    }


@app.get("/api/images")
async def image_search(
    query: str = Query(..., min_length=1),
    count: int = Query(DEFAULT_RESULTS, ge=1, le=MAX_RESULTS)
):
    query = clean_query(query)

    results = await run_in_threadpool(
        perform_ddgs_search,
        "images",
        query,
        limit_results(count)
    )

    formatted = [
        format_image_result(item)
        for item in results
        if item.get("image") or item.get("thumbnail")
    ][:limit_results(count)]

    return {
        "query": query,
        "type": "images",
        "total": len(formatted),
        "results": formatted,
        "provider": "Bing Images",
    }


# --------------------------------------------------
# VIDEO SEARCH - YOUTUBE DATA API v3
# --------------------------------------------------

@app.get("/api/videos")
async def video_search(
    query: str = Query(..., min_length=1),
    count: int = Query(DEFAULT_RESULTS, ge=1, le=MAX_RESULTS)
):
    query = clean_query(query)

    if not YOUTUBE_API_KEY:
        raise HTTPException(
            status_code=503,
            detail=(
                "Video search is not configured. "
                "Set the YOUTUBE_API_KEY environment variable."
            )
        )

    params = {
        "part": "snippet",
        "q": query,
        "type": "video",
        "maxResults": limit_results(count),
        "safeSearch": "moderate",
        "regionCode": "IN",
        "key": YOUTUBE_API_KEY,
    }

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=3.0)) as client:
            response = await client.get(YOUTUBE_SEARCH_URL, params=params)

        if response.status_code == 403:
            logger.warning("YouTube API rejected the request: %s", response.text[:1000])
            raise HTTPException(
                status_code=502,
                detail=(
                    "YouTube rejected the search request. Check that YouTube Data API v3 "
                    "is enabled, the API key is valid, and its quota has not been used up."
                )
            )

        response.raise_for_status()
        data = response.json()

    except HTTPException:
        raise
    except httpx.HTTPStatusError as error:
        logger.exception("YouTube API HTTP error")
        raise HTTPException(
            status_code=502,
            detail="YouTube video search returned an error. Please try again."
        ) from error
    except httpx.RequestError as error:
        logger.exception("YouTube API connection failed")
        raise HTTPException(
            status_code=502,
            detail="Could not connect to YouTube video search. Please try again."
        ) from error

    formatted = []
    for item in data.get("items", []):
        video_id = (item.get("id") or {}).get("videoId")
        snippet = item.get("snippet") or {}
        if not video_id:
            continue

        thumbnails = snippet.get("thumbnails") or {}
        thumbnail = (
            (thumbnails.get("high") or {}).get("url")
            or (thumbnails.get("medium") or {}).get("url")
            or (thumbnails.get("default") or {}).get("url")
            or ""
        )

        formatted.append({
            "id": video_id,
            "title": snippet.get("title", ""),
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "description": snippet.get("description", ""),
            "thumbnail": thumbnail,
            "provider": "YouTube",
            "publisher": snippet.get("channelTitle", ""),
            "uploader": snippet.get("channelTitle", ""),
            "published": snippet.get("publishedAt", ""),
            "type": "video",
        })

    return {
        "query": query,
        "type": "videos",
        "total": len(formatted),
        "results": formatted,
        "attribution": "Video results provided by YouTube",
    }


# --------------------------------------------------
# MOVIE SEARCH - OMDb
# --------------------------------------------------

@app.get("/api/movies")
async def movie_search(
    query: str = Query(..., min_length=1),
    count: int = Query(DEFAULT_RESULTS, ge=1, le=MAX_RESULTS),
    page: int = Query(1, ge=1, le=100)
):
    query = clean_query(query)

    if not OMDB_API_KEY:
        raise HTTPException(
            status_code=503,
            detail=(
                "Movie search is not configured. "
                "Set the OMDB_API_KEY environment variable."
            )
        )

    params = {
        "apikey": OMDB_API_KEY,
        "s": query,
        "type": "movie",
        "page": page
    }

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=3.0)) as client:
            response = await client.get(
                OMDB_URL,
                params=params
            )

            response.raise_for_status()
            data = response.json()

    except httpx.HTTPStatusError as error:
        logger.exception("OMDb HTTP error")

        raise HTTPException(
            status_code=502,
            detail="The movie search provider returned an error."
        ) from error

    except httpx.RequestError as error:
        logger.exception("OMDb connection failed")

        raise HTTPException(
            status_code=502,
            detail="Could not connect to the movie search provider."
        ) from error

    if data.get("Response") == "False":
        error_message = data.get("Error", "No movies found.")

        if "Invalid API key" in error_message:
            raise HTTPException(
                status_code=503,
                detail="The OMDb API key was rejected. Check your key."
            )

        if "limit" in error_message.lower():
            raise HTTPException(
                status_code=429,
                detail="The OMDb search limit has been reached."
            )

        return {
            "query": query,
            "type": "movies",
            "total": 0,
            "results": [],
            "message": error_message
        }

    movies = []

    for item in data.get("Search", [])[:limit_results(count)]:
        poster = item.get("Poster", "")

        movies.append({
            "id": item.get("imdbID", ""),
            "title": item.get("Title", ""),
            "year": item.get("Year", ""),
            "poster": (
                poster if poster and poster != "N/A" else None
            ),
            "imdb_id": item.get("imdbID", ""),
            "type": "movie"
        })

    return {
        "query": query,
        "type": "movies",
        "total": int(data.get("totalResults", len(movies))),
        "results": movies,
        "page": page,
        "attribution": "Movie data provided by OMDb"
    }


# --------------------------------------------------
# NEWS SEARCH - DAILY KAZOOM!
# --------------------------------------------------

def format_news_result(item: dict) -> dict:
    return {
        "title": item.get("title", ""),
        "url": item.get("url", ""),
        "description": item.get("body", ""),
        "image": item.get("image", ""),
        "source": item.get("source", ""),
        "published": item.get("date", ""),
        "type": "news"
    }


@app.get("/api/news")
async def news_search(
    query: str = Query("latest news India", min_length=1),
    count: int = Query(DEFAULT_RESULTS, ge=1, le=MAX_RESULTS),
    timelimit: Optional[str] = Query(
        None,
        pattern="^(d|w|m|y)$"
    )
):
    query = clean_query(query)

    results = await run_in_threadpool(
        perform_ddgs_search,
        "news",
        query,
        limit_results(count),
        timelimit
    )

    formatted = [
        format_news_result(item)
        for item in results
        if item.get("title")
    ]

    return {
        "query": query,
        "type": "news",
        "total": len(formatted),
        "results": formatted
    }


# --------------------------------------------------
# GENERAL SEARCH ROUTER
# --------------------------------------------------

@app.get("/api/search")
async def general_search(
    query: str = Query(..., min_length=1),
    type: str = Query("web"),
    count: int = Query(DEFAULT_RESULTS, ge=1, le=MAX_RESULTS)
):
    query = clean_query(query)
    search_type = type.lower().strip()

    if search_type not in {
        "web", "images", "videos", "movies", "news"
    }:
        raise HTTPException(
            status_code=400,
            detail="Invalid search type."
        )

    if search_type == "web":
        return await web_search(query, count)

    if search_type == "images":
        return await image_search(query, count)

    if search_type == "videos":
        return await video_search(query, count)

    if search_type == "movies":
        return await movie_search(query, count)

    if search_type == "news":
        return await news_search(query, count)



# --------------------------------------------------
# KMAIL - INTERNAL USER-TO-USER MESSAGING
# --------------------------------------------------
KMAIL_DB = Path(os.getenv("KMAIL_DB_PATH", str(BASE_DIR / "kmail.sqlite3")))
KMAIL_TOKEN_DAYS = 30
KMAIL_PASSWORD_ITERATIONS = 310_000

class DeveloperKeyCreateInput(BaseModel):
    purpose: str = Field(pattern="^(personal|website)$")
    acknowledged: bool = False
    engine_name: str = Field(default="My Search", min_length=1, max_length=48)
    design: str = Field(default="Modern", pattern="^(Modern|Retro 2000s|Aero Glass|Minimal)$")
    accent_colour: str = Field(default="#2864d7", pattern="^#[0-9a-fA-F]{6}$")
    result_count: int = Field(default=20, ge=1, le=30)
    tabs: list[str] = Field(default_factory=lambda: ["web", "images", "videos", "news", "movies"], min_length=1, max_length=5)

class KMailAuthInput(BaseModel):
    username: str = Field(min_length=3, max_length=24)
    password: str = Field(min_length=10, max_length=200)

class KMailSendInput(BaseModel):
    to: str = Field(min_length=3, max_length=24)
    subject: str = Field(default="", max_length=160)
    body: str = Field(min_length=1, max_length=10000)


def kmail_db():
    con = sqlite3.connect(KMAIL_DB, timeout=20)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con


def developer_db():
    path = Path(os.getenv("KAZOOM_DEVELOPER_DB_PATH", str(BASE_DIR / "kazoom_developer.sqlite3")))
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=20)
    con.row_factory = sqlite3.Row
    return con


def developer_init_db():
    with developer_db() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS developer_keys (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            label TEXT NOT NULL,
            key_prefix TEXT NOT NULL,
            key_hash TEXT NOT NULL UNIQUE,
            purpose TEXT NOT NULL CHECK(purpose IN ('personal','website')),
            created_at INTEGER NOT NULL,
            revoked_at INTEGER,
            request_count INTEGER NOT NULL DEFAULT 0
        )""")
        db.execute("CREATE INDEX IF NOT EXISTS idx_developer_keys_user ON developer_keys(user_id, id DESC)")


def kmail_init_db():
    KMAIL_DB.parent.mkdir(parents=True, exist_ok=True)
    with kmail_db() as db:
        db.execute("CREATE TABLE IF NOT EXISTS kmail_users(id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL UNIQUE COLLATE NOCASE, password_hash TEXT NOT NULL, password_salt TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))) ")
        db.execute("CREATE TABLE IF NOT EXISTS kmail_sessions(token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES kmail_users(id) ON DELETE CASCADE, expires_at INTEGER NOT NULL, created_at INTEGER NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS kmail_messages(id INTEGER PRIMARY KEY AUTOINCREMENT, sender_id INTEGER NOT NULL REFERENCES kmail_users(id), recipient_id INTEGER NOT NULL REFERENCES kmail_users(id), subject TEXT NOT NULL DEFAULT '', body TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), read_at TEXT)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_kmail_inbox ON kmail_messages(recipient_id,id DESC)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_kmail_sent ON kmail_messages(sender_id,id DESC)")

@app.on_event("startup")
async def startup_kmail_database():
    kmail_init_db()
    developer_init_db()


def kmail_normalize_username(value: str) -> str:
    address = value.strip().lower()
    if address.endswith("@kmail.com"):
        address = address[:-len("@kmail.com")]
    if "@" in address or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,23}", address):
        raise HTTPException(status_code=400, detail="Use a KMail address like name@kmail.com. The name must be 3–24 characters and use letters, numbers, dots, underscores or hyphens.")
    return address


def kmail_email(username: str) -> str:
    return f"{username}@kmail.com"


def kmail_password_hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, KMAIL_PASSWORD_ITERATIONS).hex()


def kmail_create_session(db, user_id: int) -> str:
    token = secrets.token_urlsafe(40)
    now = int(time.time())
    db.execute("INSERT INTO kmail_sessions(token_hash,user_id,expires_at,created_at) VALUES(?,?,?,?)", (hashlib.sha256(token.encode()).hexdigest(), user_id, now + KMAIL_TOKEN_DAYS * 86400, now))
    return token


def kmail_current_user(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Please sign in to KMail.")
    token = authorization[7:].strip()
    if not token or len(token) > 200:
        raise HTTPException(status_code=401, detail="Invalid KMail session.")
    token_hash = hashlib.sha256(token.encode()).hexdigest()
    with kmail_db() as db:
        row = db.execute("SELECT u.id,u.username FROM kmail_sessions s JOIN kmail_users u ON u.id=s.user_id WHERE s.token_hash=? AND s.expires_at>?", (token_hash, int(time.time()))).fetchone()
    if not row:
        raise HTTPException(status_code=401, detail="Your KMail session has expired. Please sign in again.")
    return {"id": row["id"], "username": row["username"], "token_hash": token_hash}

@app.post("/api/kmail/register")
async def kmail_register(payload: KMailAuthInput):
    username = kmail_normalize_username(payload.username)
    salt = secrets.token_bytes(16)
    try:
        with kmail_db() as db:
            cur = db.execute("INSERT INTO kmail_users(username,password_hash,password_salt) VALUES(?,?,?)", (username, kmail_password_hash(payload.password,salt), salt.hex()))
            token = kmail_create_session(db, cur.lastrowid)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="That KMail username is already taken.") from exc
    return {"token": token, "user": {"username": username, "email": kmail_email(username)}}

@app.post("/api/kmail/login")
async def kmail_login(payload: KMailAuthInput):
    username = kmail_normalize_username(payload.username)
    with kmail_db() as db:
        row = db.execute("SELECT id,username,password_hash,password_salt FROM kmail_users WHERE username=? COLLATE NOCASE", (username,)).fetchone()
        if not row or not hmac.compare_digest(row["password_hash"], kmail_password_hash(payload.password, bytes.fromhex(row["password_salt"]))):
            raise HTTPException(status_code=401, detail="Incorrect username or password.")
        token = kmail_create_session(db, row["id"])
    return {"token": token, "user": {"username": row["username"], "email": kmail_email(row["username"])}}

@app.get("/api/kmail/me")
async def kmail_me(user=Depends(kmail_current_user)):
    return {"user": {"username": user["username"], "email": kmail_email(user["username"])}}

@app.post("/api/kmail/logout")
async def kmail_logout(user=Depends(kmail_current_user)):
    with kmail_db() as db:
        db.execute("DELETE FROM kmail_sessions WHERE token_hash=?", (user["token_hash"],))
    return {"status": "signed_out"}


def kmail_message_dict(row):
    return {"id":row["id"],"sender":kmail_email(row["sender"]),"recipient":kmail_email(row["recipient"]),"subject":row["subject"],"preview":row["body"].replace("\\n"," ")[:110],"body":row["body"],"created_at":row["created_at"],"read":row["read_at"] is not None,"read_at":row["read_at"]}

@app.get("/api/kmail/inbox")
async def kmail_inbox(user=Depends(kmail_current_user)):
    with kmail_db() as db:
        rows=db.execute("SELECT m.id,s.username AS sender,r.username AS recipient,m.subject,m.body,m.created_at,m.read_at FROM kmail_messages m JOIN kmail_users s ON s.id=m.sender_id JOIN kmail_users r ON r.id=m.recipient_id WHERE m.recipient_id=? ORDER BY m.id DESC LIMIT 200",(user["id"],)).fetchall()
        unread=db.execute("SELECT COUNT(*) FROM kmail_messages WHERE recipient_id=? AND read_at IS NULL",(user["id"],)).fetchone()[0]
    return {"messages":[kmail_message_dict(r) for r in rows],"unread":unread}

@app.get("/api/kmail/sent")
async def kmail_sent(user=Depends(kmail_current_user)):
    with kmail_db() as db:
        rows=db.execute("SELECT m.id,s.username AS sender,r.username AS recipient,m.subject,m.body,m.created_at,m.read_at FROM kmail_messages m JOIN kmail_users s ON s.id=m.sender_id JOIN kmail_users r ON r.id=m.recipient_id WHERE m.sender_id=? ORDER BY m.id DESC LIMIT 200",(user["id"],)).fetchall()
    return {"messages":[kmail_message_dict(r) for r in rows],"unread":0}

@app.post("/api/kmail/send")
async def kmail_send(payload: KMailSendInput, user=Depends(kmail_current_user)):
    recipient=kmail_normalize_username(payload.to)
    body=payload.body.strip()
    if not body: raise HTTPException(status_code=400,detail="Please write a message before sending.")
    if recipient==user["username"].lower(): raise HTTPException(status_code=400,detail="You cannot send a message to yourself.")
    with kmail_db() as db:
        target=db.execute("SELECT id FROM kmail_users WHERE username=? COLLATE NOCASE",(recipient,)).fetchone()
        if not target: raise HTTPException(status_code=404,detail="That KMail user does not exist yet.")
        cur=db.execute("INSERT INTO kmail_messages(sender_id,recipient_id,subject,body) VALUES(?,?,?,?)",(user["id"],target["id"],payload.subject.strip(),body))
    return {"status":"sent","message_id":cur.lastrowid}

@app.get("/api/kmail/messages/{message_id}")
async def kmail_get_message(message_id:int,user=Depends(kmail_current_user)):
    query="SELECT m.id,m.sender_id,m.recipient_id,s.username AS sender,r.username AS recipient,m.subject,m.body,m.created_at,m.read_at FROM kmail_messages m JOIN kmail_users s ON s.id=m.sender_id JOIN kmail_users r ON r.id=m.recipient_id WHERE m.id=?"
    with kmail_db() as db:
        row=db.execute(query,(message_id,)).fetchone()
        if not row or user["id"] not in (row["sender_id"],row["recipient_id"]): raise HTTPException(status_code=404,detail="Message not found.")
        if row["recipient_id"]==user["id"] and row["read_at"] is None:
            db.execute("UPDATE kmail_messages SET read_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?",(message_id,))
            row=db.execute(query,(message_id,)).fetchone()
    return {"message":kmail_message_dict(row)}

# --------------------------------------------------
# DEVELOPER API KEYS
# --------------------------------------------------


def developer_key_hash(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def developer_current_key(x_api_key: Optional[str] = Header(default=None)):
    if not x_api_key or not x_api_key.startswith("kzo_live_") or len(x_api_key) > 160:
        raise HTTPException(status_code=401, detail="Provide a valid KaZoOm! API key in the X-API-Key header.")
    with developer_db() as db:
        row = db.execute("SELECT id,user_id,purpose,revoked_at FROM developer_keys WHERE key_hash=?", (developer_key_hash(x_api_key),)).fetchone()
        if not row or row["revoked_at"] is not None:
            raise HTTPException(status_code=401, detail="This API key is invalid or has been revoked.")
        db.execute("UPDATE developer_keys SET request_count=request_count+1 WHERE id=?", (row["id"],))
    return dict(row)


PROTOTYPE_ALLOWED_TABS = {"web", "images", "videos", "news", "movies"}


def build_prototype_zip(api_key: str, engine_name: str, design: str, accent_colour: str, result_count: int, tabs: list[str]) -> str:
    """Build a self-contained, customizable starter project and return base64 ZIP bytes."""
    safe_name = re.sub(r"[^A-Za-z0-9 ._!-]", "", engine_name).strip()[:48] or "My Search"
    selected_tabs = [tab for tab in tabs if tab in PROTOTYPE_ALLOWED_TABS]
    if not selected_tabs:
        raise HTTPException(status_code=400, detail="Select at least one supported search tab.")
    config = {"engine_name": safe_name, "design": design, "accent_colour": accent_colour, "result_count": result_count, "tabs": selected_tabs}

    prototype_index = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="theme-color" content="{accent_colour}"><title>{safe_name}</title>
<style>
:root{{--accent:{accent_colour};--ink:#253448;--line:#d9e2ec;--panel:#fff;}}
*{{box-sizing:border-box}}body{{margin:0;background:{'#eaf1f8' if design=='Aero Glass' else '#f5f7fa' if design=='Minimal' else '#f4f7fb' if design=='Modern' else '#fffdf5'};color:var(--ink);font:15px Arial,sans-serif}}
main{{width:min(1000px,94%);margin:8vh auto}}header{{text-align:center;margin-bottom:26px}}h1{{font: bold clamp(34px,6vw,58px) Georgia,serif;color:var(--accent);margin:0 0 8px}}header p{{color:#718096}}.search{{display:flex;gap:8px;max-width:650px;margin:0 auto}}input{{flex:1;min-width:0;padding:14px;border:1px solid #aab8c8;border-radius:6px;font-size:16px}}button{{padding:12px 18px;border:1px solid var(--accent);border-radius:6px;background:var(--accent);color:white;font-weight:bold;cursor:pointer}}.tabs{{display:flex;justify-content:center;flex-wrap:wrap;gap:8px;margin:18px 0}}.tabs button{{background:white;color:var(--accent);border-color:var(--accent);text-transform:capitalize}}.tabs button.active{{background:var(--accent);color:white}}#status{{text-align:center;color:#66768a;margin:20px 0}}#results{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:13px}}.card{{padding:15px;border:1px solid var(--line);border-radius:8px;background:var(--panel);overflow-wrap:anywhere}}.card img{{width:100%;max-height:190px;object-fit:contain;background:#eef2f6}}.card a{{color:var(--accent);font-weight:bold;text-decoration:none}}.card p{{color:#617080;line-height:1.5;font-size:13px}}footer{{margin-top:35px;text-align:center;color:#8793a1;font-size:11px}}@media(max-width:520px){{main{{margin:38px auto}}.search{{flex-direction:column}}}}
</style></head><body><main><header><h1>{safe_name}</h1><p>Search powered by KaZoOm!</p></header><form class="search" id="searchForm"><input id="query" maxlength="300" placeholder="Search the web..." required><button>Search</button></form><nav class="tabs" id="tabs"></nav><div id="status">Choose a search type and enter a query.</div><section id="results"></section><footer>Powered by KaZoOm! API · Test prototype</footer></main>
<script>
const TYPES={json.dumps(selected_tabs)},COUNT={int(result_count)};let active=TYPES[0],lastQuery='';const tabs=document.getElementById('tabs'),results=document.getElementById('results'),status=document.getElementById('status');
function renderTabs(){{tabs.replaceChildren();TYPES.forEach(type=>{{const b=document.createElement('button');b.type='button';b.textContent=type;b.className=type===active?'active':'';b.onclick=()=>{{active=type;renderTabs();if(lastQuery)search(lastQuery)}};tabs.appendChild(b)}})}}
function safeUrl(value){{try{{const u=new URL(value);return ['http:','https:'].includes(u.protocol)?u.href:''}}catch{{return ''}}}}
function makeCard(item){{const card=document.createElement('article');card.className='card';const title=item.title||item.name||'Untitled result';const image=safeUrl(item.image||item.thumbnail||item.poster);if(image){{const img=document.createElement('img');img.src=image;img.alt=title;img.loading='lazy';card.appendChild(img)}}const link=document.createElement('a');link.textContent=title;link.href=safeUrl(item.url)||'#';link.target='_blank';link.rel='noopener noreferrer';card.appendChild(link);const desc=document.createElement('p');desc.textContent=item.description||item.body||item.source||item.year||'';card.appendChild(desc);return card}}
async function search(query){{lastQuery=query;status.textContent='Searching '+active+'...';results.replaceChildren();try{{const response=await fetch('/api/search?'+new URLSearchParams({{query,type:active,count:COUNT}}));const data=await response.json();if(!response.ok)throw Error(data.detail||'Search failed');const list=data.results||[];if(!list.length){{status.textContent='No results found.';return}}list.forEach(item=>results.appendChild(makeCard(item)));status.textContent=list.length+' results'}}catch(error){{status.textContent=error.message}}}}
document.getElementById('searchForm').addEventListener('submit',e=>{{e.preventDefault();const q=document.getElementById('query').value.trim();if(q)search(q)}});renderTabs();
</script></body></html>"""

    prototype_main = """import os
from pathlib import Path
from urllib.parse import urlparse
from typing import Literal
import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
API_BASE_URL = os.getenv("KAZOOM_API_BASE_URL", "https://kazoom.onrender.com").rstrip("/")
API_KEY = os.getenv("KAZOOM_API_KEY", "").strip()
SearchType = Literal["web", "images", "videos", "news", "movies"]
app = FastAPI(title="KaZoOm! Search Engine Prototype")

@app.get("/")
async def home():
    return FileResponse(BASE_DIR / "index.html")

@app.get("/api/search")
async def search(query: str = Query(..., min_length=1, max_length=300), type: SearchType = Query("web"), count: int = Query(__COUNT__, ge=1, le=30)):
    if not API_KEY:
        raise HTTPException(status_code=503, detail="Set KAZOOM_API_KEY in your .env file.")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(45, connect=15)) as client:
            response = await client.get(f"{API_BASE_URL}/v1/search", params={"query": query.strip(), "type": type, "count": count}, headers={"X-API-Key": API_KEY, "Accept": "application/json"})
        try:
            data = response.json()
        except ValueError:
            data = {"detail": response.text[:2000]}
        if response.status_code >= 400:
            raise HTTPException(status_code=response.status_code, detail=data.get("detail", "KaZoOm API request failed."))
        return data
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="KaZoOm API timed out.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail="Could not connect to KaZoOm API.") from exc

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
"""
    prototype_main = prototype_main.replace("__COUNT__", str(result_count))
    requirements = "fastapi\nuvicorn[standard]\nhttpx\npython-dotenv\nddgs>=9.0.0\n"
    env_file = f"KAZOOM_API_KEY={api_key}\nKAZOOM_API_BASE_URL=https://kazoom.onrender.com\n"
    readme = f"""# {safe_name}\n\nA customizable search-engine prototype powered by the KaZoOm! API.\n\n## Run locally\n1. Install Python 3.10 or newer.\n2. Open a terminal in this folder.\n3. Run `py -m pip install -r requirements.txt`.\n4. Run `py main.py`.\n5. Open http://127.0.0.1:8000.\n\nYour API key is stored in `.env`. Keep that file private and do not commit it to GitHub. If the key is exposed, revoke it in KMail and generate another.\n\nDesign: {design}\nTabs: {', '.join(selected_tabs)}\nResults per search: {result_count}\n\nMade with the KaZoOm! API by IC Productions.\n"""
    config_json = json.dumps(config, indent=2)
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("index.html", prototype_index)
        archive.writestr("main.py", prototype_main)
        archive.writestr("requirements.txt", requirements)
        archive.writestr(".env", env_file)
        archive.writestr(".gitignore", ".env\n__pycache__/\n*.py[cod]\n.venv/\n")
        archive.writestr("README.md", readme)
        archive.writestr("config.json", config_json)
    import base64
    return base64.b64encode(memory.getvalue()).decode("ascii")


@app.post("/api/developer/keys")
async def developer_create_key(payload: DeveloperKeyCreateInput, user=Depends(kmail_current_user)):
    if not payload.acknowledged:
        raise HTTPException(status_code=400, detail="Confirm that you will keep the API key private.")
    engine_name = payload.engine_name.strip()
    if not engine_name:
        raise HTTPException(status_code=400, detail="Enter a name for your search engine.")
    if any(tab not in PROTOTYPE_ALLOWED_TABS for tab in payload.tabs) or len(set(payload.tabs)) != len(payload.tabs):
        raise HTTPException(status_code=400, detail="Choose valid, non-duplicate search tabs.")
    raw_key = "kzo_live_" + secrets.token_urlsafe(32)
    prefix = raw_key[:17]
    with developer_db() as db:
        cur = db.execute("INSERT INTO developer_keys(user_id,label,key_prefix,key_hash,purpose,created_at) VALUES(?,?,?,?,?,?)", (user["id"], engine_name, prefix, developer_key_hash(raw_key), payload.purpose, int(time.time())))
        key_id = cur.lastrowid
    prototype_zip = build_prototype_zip(raw_key, engine_name, payload.design, payload.accent_colour, payload.result_count, payload.tabs)
    # The raw key is returned only in this response and inside the user's downloaded private .env.
    return {"id": key_id, "api_key": raw_key, "purpose": payload.purpose, "prototype_filename": "prototype.zip", "prototype_zip_base64": prototype_zip, "warning": "Keep the API key and the .env file private."}


@app.get("/api/developer/keys")
async def developer_list_keys(user=Depends(kmail_current_user)):
    with developer_db() as db:
        rows = db.execute("SELECT id,label,key_prefix,purpose,created_at,revoked_at,request_count FROM developer_keys WHERE user_id=? ORDER BY id DESC", (user["id"],)).fetchall()
    return {"keys": [dict(row) for row in rows]}


@app.delete("/api/developer/keys/{key_id}")
async def developer_revoke_key(key_id: int, user=Depends(kmail_current_user)):
    with developer_db() as db:
        cur = db.execute("UPDATE developer_keys SET revoked_at=? WHERE id=? AND user_id=? AND revoked_at IS NULL", (int(time.time()), key_id, user["id"]))
        if not cur.rowcount:
            raise HTTPException(status_code=404, detail="Active API key not found.")
    return {"status": "revoked", "id": key_id}


@app.get("/v1/search")
async def developer_search(query: str = Query(..., min_length=1), type: str = Query("web"), count: int = Query(10, ge=1, le=50), key=Depends(developer_current_key)):
    """Authenticated developer endpoint. Send X-API-Key with each request."""
    query = clean_query(query)
    search_type = type.lower().strip()
    if search_type not in {"web", "images", "videos", "movies", "news"}:
        raise HTTPException(status_code=400, detail="Supported types: web, images, videos, movies, news.")
    if search_type == "web": return await web_search(query, count)
    if search_type == "images": return await image_search(query, count)
    if search_type == "videos": return await video_search(query, count)
    if search_type == "movies": return await movie_search(query, count)
    return await news_search(query, count)


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
async def health_check():
    return {
        "name": APP_NAME,
        "version": APP_VERSION,
        "status": "online",
        "services": {
            "web": "single_primary_provider_with_45s_cache",
            "images": "bing_primary_with_45s_cache",
            "videos": (
                "configured" if YOUTUBE_API_KEY
                else "needs_youtube_api_key"
            ),
            "news": "bing_primary_with_45s_cache",
            "movies": (
                "configured" if OMDB_API_KEY
                else "needs_omdb_api_key"
            )
        }
    }


# --------------------------------------------------
# HOMEPAGE AND STATIC FILES
# --------------------------------------------------

@app.get("/egg.html")
async def easter_egg():
    egg_file = BASE_DIR / "egg.html"

    if not egg_file.is_file():
        raise HTTPException(
            status_code=404,
            detail="egg.html was not found. Put egg.html beside main.py."
        )

    return FileResponse(
        egg_file,
        media_type="text/html"
    )


@app.get("/")
async def home():
    if not INDEX_FILE.is_file():
        raise HTTPException(
            status_code=404,
            detail="index.html was not found. Put index.html beside main.py."
        )

    return FileResponse(INDEX_FILE)


if ASSETS_DIR.is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=str(ASSETS_DIR)),
        name="assets"
    )
