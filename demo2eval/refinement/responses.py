import base64
import hashlib
import http.client
import json
import mimetypes
import os
import time
from urllib.parse import urlsplit


def provider_limit(error: str) -> str | None:
    if "credit exhausted" in error:
        return "quota"
    if "HTTP 429" in error:
        return "rate_limit"
    return None


def _error(status, payload):
    text = payload.lower()
    if any(
        k in text
        for k in (
            "insufficient_quota",
            "insufficient_balance",
            "quota_exceeded",
            "balance is insufficient",
            "insufficient balance",
            "credit balance is too low",
            "余额不足",
            "额度已用尽",
        )
    ):
        return RuntimeError(f"provider {status}: credit exhausted")
    if status == "error" and ("rate_limit_exceeded" in text or "too_many_requests" in text):
        return RuntimeError("provider HTTP 429: rate limited")
    return RuntimeError(f"provider {status}")


def connection_settings():
    endpoint = urlsplit(os.environ.get("DEMO2EVAL_RESPONSES_URL", ""))
    if (
        endpoint.scheme != "https"
        or not endpoint.hostname
        or endpoint.username is not None
        or endpoint.password is not None
        or endpoint.query
        or endpoint.fragment
    ):
        raise ValueError("expected an HTTPS provider base URL")
    key = os.environ.get("SUB2API_API_KEY")
    if not key:
        raise ValueError("SUB2API_API_KEY is not set")
    return endpoint, key


def _usage(raw):
    if not isinstance(raw, dict):
        return {}

    def counts(obj, fields):
        if not isinstance(obj, dict):
            return {}
        return {k: obj[k] for k in fields.split() if type(obj.get(k)) is int and obj[k] >= 0}

    usage = counts(
        raw,
        "input_tokens output_tokens total_tokens cached_tokens cache_write_tokens "
        "cache_read_tokens cache_creation_tokens "
        "cache_read_input_tokens cache_creation_input_tokens",
    )
    inputs = raw.get("input_tokens_details")
    details = counts(inputs, "cached_tokens cache_write_tokens")
    if isinstance(inputs, dict):
        ttl = counts(inputs.get("cache_write_tokens_details"), "ttl_30m_tokens ttl_12h_tokens")
        if ttl:
            details["cache_write_tokens_details"] = ttl
    if details:
        usage["input_tokens_details"] = details
    if output := counts(raw.get("output_tokens_details"), "reasoning_tokens"):
        usage["output_tokens_details"] = output
    return usage


def request(
    prompt,
    images,
    model,
    effort,
    *,
    timeout=300,
    schema=None,
    developer="",
    context=(),
    feedback="",
    new_images=0,
    telemetry=None,
):
    endpoint, key = connection_settings()
    content = []
    for p in images:
        mime = mimetypes.guess_type(p)[0]
        if mime not in {"image/png", "image/webp", "image/jpeg"}:
            raise ValueError("expected a local PNG, JPEG or WebP")
        data = base64.b64encode(p.read_bytes()).decode("ascii")
        content.append({"type": "input_image", "image_url": f"data:{mime};base64,{data}"})
    # A close-up extends the first turn. Keep its images and text byte-for-byte.
    if new_images:
        if not feedback or not 0 < new_images <= len(content):
            raise ValueError("new images must accompany observation feedback")
        content, extra = content[:-new_images], content[-new_images:]
        feedback = [*extra, {"type": "input_text", "text": feedback}]
    content.append({"type": "input_text", "text": prompt})
    prefix = json.dumps([model, effort, schema, developer], sort_keys=True).encode()
    messages = [{"role": "developer", "content": developer}] if developer else []
    if isinstance(context, str):
        context = (context,)
    messages.extend({"role": "user", "content": chunk} for chunk in context if chunk)
    prompt_cache_key = "demo2eval-" + hashlib.sha256(prefix).hexdigest()[:32]
    prefix_hashes = [hashlib.sha256(m["content"].encode()).hexdigest() for m in messages]
    messages.append({"role": "user", "content": content})
    if feedback:
        messages.append({"role": "user", "content": feedback})
    body = dict(
        model=model,
        store=False,
        stream=True,
        reasoning={"effort": effort},
        instructions="Review the supplied simulation evidence. Return only the requested JSON.",
        prompt_cache_key=prompt_cache_key,
        input=messages,
    )
    if schema:
        body["text"] = {
            "format": {"type": "json_schema", "name": "result", "schema": schema, "strict": True}
        }
    stats = telemetry if telemetry is not None else {}
    payload = json.dumps(body).encode()
    stats.update(
        first_event_s=None,
        first_output_s=None,
        events=0,
        request_bytes=len(payload),
        cache_prefix={
            "group": prompt_cache_key,
            "messages_sha256": prefix_hashes,
            "evidence_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        },
    )
    start = time.monotonic()
    conn = http.client.HTTPSConnection(endpoint.hostname, endpoint.port, timeout=timeout)
    try:
        conn.request(
            "POST",
            endpoint.path.rstrip("/") + "/responses",
            payload,
            {
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        resp = conn.getresponse()
        stats.update(
            http_status=resp.status,
            request_id=_identifier(resp.getheader("x-request-id"), key),
        )
        if resp.status != 200:
            delay = resp.getheader("Retry-After", "")
            status = f"HTTP {resp.status}" + (f", retry after {delay}s" if delay.isdigit() else "")
            raise _error(status, resp.read(8192).decode("utf-8", "replace"))
        for line in resp:
            if time.monotonic() - start > timeout:
                phase = "streaming output" if stats["first_output_s"] else "awaiting model output"
                raise TimeoutError(f"provider deadline exceeded {phase} ({stats['events']} events)")
            if not line.startswith(b"data:") or line.strip().endswith(b"[DONE]"):
                continue
            event = json.loads(line[5:])
            kind = event.get("type")
            stats["events"] += 1
            elapsed = round(time.monotonic() - start, 3)
            if stats["first_event_s"] is None:
                stats["first_event_s"] = elapsed
            if kind == "response.output_text.delta" and stats["first_output_s"] is None:
                stats["first_output_s"] = elapsed
            if usage := _usage((event.get("response") or {}).get("usage")):
                stats["usage"] = usage
            if kind in ("error", "response.failed", "response.incomplete"):
                raise _error(
                    kind,
                    json.dumps(
                        event.get("error") or event.get("response", {}).get("error") or {},
                        ensure_ascii=False,
                    ),
                )
            if kind == "response.completed":
                row = event["response"]
                reply = "".join(
                    c["text"]
                    for out in row["output"]
                    if out["type"] == "message"
                    for c in out["content"]
                    if c["type"] == "output_text"
                )
                returned_effort = (row.get("reasoning") or {}).get("effort")
                if row.get("model") != model or returned_effort != effort:
                    raise RuntimeError("provider did not attest the requested model and effort")
                if key in reply:
                    raise ValueError("invalid provider output")
                stats.update(
                    model=row["model"],
                    effort=returned_effort,
                    response_id=_identifier(row.get("id"), key),
                )
                return json.loads(reply), stats
        raise RuntimeError("provider stream closed without a completed response")
    finally:
        stats["elapsed_s"] = round(time.monotonic() - start, 3)
        conn.close()


def _identifier(value, key):
    if isinstance(value, str) and len(value) <= 160 and key not in value:
        if all(c.isascii() and (c.isalnum() or c in "-_.") for c in value):
            return value
    return None
