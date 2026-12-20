
import os
import logging
import sqlite3
import secrets
import hashlib
import hmac
import re
import time
from pathlib import Path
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
APP_VERSION = "1.5.2"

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


def image_query_terms(query: str) -> list[str]:
    """Return meaningful query terms used to reject obviously unrelated images."""
    ignored = {
        "a", "an", "and", "are", "as", "at", "by", "for", "from", "how",
        "in", "is", "it", "of", "on", "or", "the", "to", "what", "when",
        "where", "who", "why", "with",
        "image", "images", "photo", "photos", "picture", "pictures",
        "pic", "pics", "wallpaper", "wallpapers", "background", "backgrounds",
        "hd", "4k", "高清"
    }
    terms = re.findall(r"[a-z0-9]+", query.lower())
    return [term for term in terms if term not in ignored]


def image_result_relevance(item: dict, query_terms: list[str]) -> int:
    """
    Score a result using its title and source metadata.
    A result with no meaningful query-term overlap is rejected.
    """
    searchable = " ".join(
        str(item.get(field) or "")
        for field in ("title", "source", "url", "image")
    ).lower()
    searchable_terms = set(re.findall(r"[a-z0-9]+", searchable))
    return sum(1 for term in query_terms if term in searchable_terms)


def perform_image_search(search_engine, query: str, count: int) -> list[dict]:
    """
    Query every supported DDGS image backend instead of trusting the first
    non-empty response. Keep only results whose metadata matches the query.
    """
    query_terms = image_query_terms(query)
    if not query_terms:
        query_terms = re.findall(r"[a-z0-9]+", query.lower())

    backends = ("bing", "duckduckgo", "auto")
    collected: dict[str, tuple[int, dict]] = {}

    def collect_for_query(search_query: str) -> None:
        for backend in backends:
            try:
                response = search_engine.images(
                    query=search_query,
                    max_results=min(max(count * 2, count), MAX_RESULTS),
                    region=DEFAULT_REGION,
                    safesearch="moderate",
                    backend=backend
                )
                for item in list(response or []):
                    if not isinstance(item, dict):
                        continue
                    image_url = item.get("image") or item.get("thumbnail")
                    if not image_url:
                        continue

                    score = image_result_relevance(item, query_terms)
                    # Require a majority of meaningful query terms. For a
                    # two-word name such as "Cristiano Ronaldo", both words
                    # must appear in the result metadata.
                    required = max(1, (len(query_terms) * 3 + 4) // 5)
                    if score < required:
                        continue

                    key = str(image_url)
                    previous = collected.get(key)
                    if previous is None or score > previous[0]:
                        collected[key] = (score, item)
            except Exception as backend_error:
                logger.warning(
                    "Image backend %s failed for query %r: %s",
                    backend, search_query, backend_error
                )

    # First try the user's original query against all providers.
    collect_for_query(query)

    # If providers returned only irrelevant results, try an exact-phrase
    # variant. This can improve named-person and named-place searches.
    if not collected and len(query.strip()) > 1:
        collect_for_query(f'"{query}"')

    ranked = sorted(
        collected.values(),
        key=lambda pair: pair[0],
        reverse=True
    )
    return [item for _, item in ranked[:count]]


def perform_ddgs_search(
    search_type: str,
    query: str,
    count: int,
    timelimit: Optional[str] = None
):
    try:
        with DDGS(timeout=20) as search_engine:
            search_method = getattr(search_engine, search_type)

            kwargs = {
                "query": query,
                "max_results": count
            }

            if search_type in {"text", "news"}:
                kwargs["region"] = DEFAULT_REGION
                kwargs["safesearch"] = "moderate"
                kwargs["timelimit"] = timelimit
                kwargs["backend"] = "auto"

            elif search_type == "images":
                return perform_image_search(search_engine, query, count)

            elif search_type == "videos":
                kwargs["region"] = DEFAULT_REGION
                kwargs["safesearch"] = "moderate"
                kwargs["backend"] = "auto"

            results = search_method(**kwargs)
            return list(results or [])

    except Exception as error:
        logger.exception("%s search failed", search_type)

        raise HTTPException(
            status_code=502,
            detail=(
                f"The {search_type} search provider is "
                "temporarily unavailable. Please try again."
            )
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
        "image": item.get("image", ""),
        "thumbnail": item.get("thumbnail", ""),
        "url": item.get("url", ""),
        "source": item.get("source", ""),
        "width": item.get("width"),
        "height": item.get("height"),
        "type": "image"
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

    # perform_image_search has already removed results that do not match the
    # requested terms, so unrelated provider responses are never displayed.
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
        "provider": "DDGS image search"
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
        async with httpx.AsyncClient(timeout=20) as client:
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
        async with httpx.AsyncClient(timeout=15) as client:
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


@app.post("/api/developer/keys")
async def developer_create_key(payload: DeveloperKeyCreateInput, user=Depends(kmail_current_user)):
    if not payload.acknowledged:
        raise HTTPException(status_code=400, detail="Confirm that you will keep the API key private.")
    raw_key = "kzo_live_" + secrets.token_urlsafe(32)
    prefix = raw_key[:17]
    with developer_db() as db:
        cur = db.execute("INSERT INTO developer_keys(user_id,label,key_prefix,key_hash,purpose,created_at) VALUES(?,?,?,?,?,?)", (user["id"], "KaZoOm! Search API", prefix, developer_key_hash(raw_key), payload.purpose, int(time.time())))
        key_id = cur.lastrowid
    # The raw secret is returned only once and is never stored in plaintext.
    return {"id": key_id, "api_key": raw_key, "purpose": payload.purpose, "warning": "Copy this key now. It cannot be shown again."}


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
            "web": "available",
            "images": "available",
            "videos": (
                "configured" if YOUTUBE_API_KEY
                else "needs_youtube_api_key"
            ),
            "news": "available",
            "movies": (
                "configured" if OMDB_API_KEY
                else "needs_omdb_api_key"
            )
        }
    }


# --------------------------------------------------
# HOMEPAGE AND STATIC FILES
# --------------------------------------------------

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
