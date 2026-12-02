# =====================================================================
# WHAT THIS FILE IS
# api/security.py: the lock for the /internal endpoints. It defines ONE function, require_admin_key, that FastAPI runs
# before an endpoint. If the request does not carry the right key, the endpoint is never reached.
#
# FLOW
#   client sends:  X-Admin-Key: <the key>
#        |
#        v
#   FastAPI calls require_admin_key(x_admin_key=<the header value, or None>)
#        |  reads ADMIN_API_KEY from the environment (.env)
#        |  compares the two
#        v
#   same key      -> the function returns None and the endpoint runs
#   anything else -> HTTP 401 "Invalid or missing admin API key"
#
# WHERE IT IS USED
#   routers/vector_store.py and routers/debug.py:  APIRouter(..., dependencies=[Depends(require_admin_key)])
#   That puts the check in front of EVERY endpoint of those two routers.
#
# HOW TO USE IT
#   1. put a long random value in .env:   ADMIN_API_KEY=<something long and random>
#      (for example make one with:  python -c "import secrets; print(secrets.token_urlsafe(32))")
#   2. send it with each request:   curl -H "X-Admin-Key: <the key>" ...    (on the /docs page, fill the x-admin-key box)
#
# THINGS TO KNOW
#   - If ADMIN_API_KEY is not set (or empty), nobody gets in. The check fails closed, which is the safe way.
#   - The key travels in a header, so use HTTPS when the API is not on your own computer. Over plain HTTP anyone on the network can read it.
#   - Ideas to make it stronger (examples, not used below):
#       import secrets
#       secrets.compare_digest(x_admin_key.encode(), expected_key.encode())   # compares in constant time, instead of !=
#       headers={"WWW-Authenticate": "ApiKey"} in the HTTPException           # tells the client how to log in (good manners for a 401)
#       from fastapi.security import APIKeyHeader
#       api_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)   # then the /docs page gets an "Authorize" button
#                                                                             # (use it as the default value:  x_admin_key = Security(api_key_header))
# =====================================================================

# os.environ reads environment variables (the ADMIN_API_KEY)
import os

# load_dotenv reads the .env file and puts each KEY=value line into the environment variables
from dotenv import load_dotenv
# Header = tells FastAPI to read a function argument from an HTTP header
# HTTPException = stops the request with an HTTP error; status = the named HTTP status codes (status.HTTP_401_UNAUTHORIZED = 401)
from fastapi import Header, HTTPException, status

# runs once, when this file is imported
load_dotenv()


# The check. FastAPI calls it for each request, and fills x_admin_key from the header "X-Admin-Key"
# (FastAPI turns the underscores of the argument name into hyphens, and ignores capital letters in header names).
# It returns None when the key is right. The endpoint then runs.
def require_admin_key(x_admin_key: str | None = Header(default=None)) -> None:
    # x_admin_key defaults to None (rather than being a required Header)
    # so a missing header falls through to this check and returns a clean
    # 401, instead of FastAPI's automatic 422 for a missing required field.
    # The key is read from the environment on each request. (It is set when the server starts, so after you change .env, restart the server.)
    expected_key = os.environ.get("ADMIN_API_KEY")
    # reject when: the server has no key, or the request has no key, or the two are different
    if not expected_key or not x_admin_key or x_admin_key != expected_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing admin API key",
        )