"""Bounded, process-local HTTP protections for the single-user API.

Not a substitute for authentication/authorization at a network gateway.
"""
from collections import deque
from hmac import compare_digest
from math import ceil
from threading import Lock
from time import monotonic

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse


class RateWindow:
    """Sliding window, fixed number of buckets, no client-controlled keys."""
    def __init__(self, limit, seconds=60, clock=monotonic):
        if type(limit) is not int or limit < 1 or seconds <= 0:
            raise ValueError('Rate limits must be positive.')
        self.limit, self.seconds, self.clock = limit, seconds, clock
        self.events = deque()
        self.lock = Lock()

    def take(self):
        with self.lock:
            now = self.clock()
            while self.events and self.events[0] <= now - self.seconds:
                self.events.popleft()
            if len(self.events) >= self.limit:
                return max(1, ceil(self.events[0] + self.seconds - now))
            self.events.append(now)
            return None


class SecurityMiddleware:
    def __init__(self, app, *, max_body_bytes=16384, authenticated_limit=120,
                 query_limit=30, invalid_limit=20, window_seconds=60):
        if type(max_body_bytes) is not int or max_body_bytes < 1:
            raise ValueError('Body limit must be positive.')
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.authenticated = RateWindow(authenticated_limit, window_seconds)
        self.queries = RateWindow(query_limit, window_seconds)
        self.invalid = RateWindow(invalid_limit, window_seconds)

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        path = scope.get('path', '')
        protected = path == '/v1' or path.startswith('/v1/')

        async def secure_send(message):
            if message['type'] == 'http.response.start':
                headers = MutableHeaders(scope=message)
                headers['X-Content-Type-Options'] = 'nosniff'
                headers['X-Frame-Options'] = 'DENY'
                headers['Referrer-Policy'] = 'no-referrer'
                if protected:
                    headers['Cache-Control'] = 'no-store'
            await send(message)

        if not protected:
            return await self.app(scope, receive, secure_send)

        async def reject(status, detail, retry=None):
            headers = {'Retry-After': str(retry)} if retry is not None else None
            await JSONResponse({'detail': detail}, status_code=status, headers=headers)(scope, receive, secure_send)

        headers = Headers(scope=scope)
        keys = headers.getlist('x-api-key')
        expected = getattr(scope['app'].state, 'api_key', '')
        valid = (bool(expected) and len(keys) == 1 and keys[0].isascii()
                 and compare_digest(keys[0], expected))
        if not valid:
            retry = self.invalid.take()
            if retry is not None:
                return await reject(429, 'Too many authentication failures. Try again later.', retry)
            return await reject(401, 'Missing or invalid API key.')
        retry = self.authenticated.take()
        if retry is None and scope['method'] == 'POST' and path == '/v1/query':
            retry = self.queries.take()
        if retry is not None:
            return await reject(429, 'Request rate limit exceeded. Try again later.', retry)

        if scope['method'] not in ('POST', 'PUT', 'PATCH', 'DELETE'):
            return await self.app(scope, receive, secure_send)

        # Authenticate and rate-limit before reading/parsing the request body.
        lengths = headers.getlist('content-length')
        if lengths:
            value = lengths[0]
            if len(lengths) != 1 or not value.isascii() or not value.isdecimal() or len(value) > 20:
                return await reject(400, 'Invalid Content-Length.')
            if int(value) > self.max_body_bytes:
                return await reject(413, 'Request body too large.')
        if headers.get('content-encoding', 'identity').lower().strip() != 'identity':
            return await reject(415, 'Unsupported content encoding.')
        if headers.get('content-type', '').split(';', 1)[0].strip().lower() != 'application/json':
            return await reject(415, 'Content-Type must be application/json.')
        body = bytearray()
        while True:
            message = await receive()
            if message['type'] == 'http.disconnect':
                return
            chunk = message.get('body', b'')
            if len(body) + len(chunk) > self.max_body_bytes:
                return await reject(413, 'Request body too large.')
            body.extend(chunk)
            if not message.get('more_body', False):
                break
        if lengths and int(lengths[0]) != len(body):
            return await reject(400, 'Content-Length mismatch.')
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {'type':'http.request', 'body':bytes(body), 'more_body':False}
            return await receive()

        await self.app(scope, replay, secure_send)
