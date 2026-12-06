"""Commercial model routing for the C1 pilot's simulators and evaluators."""

import argparse
from dataclasses import dataclass
from http.client import HTTPException
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "commercial_api.json"


class CommercialAPIError(RuntimeError):
    """Configuration, transport, or incomplete response failure."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _read_windows_key(path: Path) -> str:
    import ctypes
    from ctypes import wintypes

    class DataBlob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]

    ciphertext = bytes.fromhex(path.read_text(encoding="ascii"))
    buffer = ctypes.create_string_buffer(ciphertext)
    encrypted = DataBlob(len(ciphertext), ctypes.cast(buffer, ctypes.c_void_p))
    plain = DataBlob()
    unprotect = ctypes.WinDLL("crypt32", use_last_error=True).CryptUnprotectData
    no_ui = 1  # CRYPTPROTECT_UI_FORBIDDEN
    if not unprotect(ctypes.byref(encrypted), None, None, None, None, no_ui, ctypes.byref(plain)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(plain.data, plain.size).decode("utf-16-le").strip()
    finally:
        ctypes.memset(plain.data, 0, plain.size)
        ctypes.WinDLL("kernel32").LocalFree(ctypes.c_void_p(plain.data))


@dataclass(frozen=True)
class Completion:
    text: str
    role: str
    provider: str
    requested_model: str
    response_model: str | None
    completion_id: str | None
    usage: dict | None


class CommercialAPI:
    def __init__(self, config_path: str | Path = DEFAULT_CONFIG):
        path = Path(config_path).resolve()
        with path.open(encoding="utf-8") as config_file:
            config = json.load(config_file)
        self._config_dir = path.parent
        self.roles = config["roles"]
        self.providers = config["providers"]
        self.timeout = config["timeout_seconds"]
        if not self.roles or set(self.roles.values()) - self.providers.keys():
            raise CommercialAPIError("Each role must point to a configured provider.")
        self._opener = build_opener(_NoRedirect())

    def _api_key(self, settings: dict) -> str:
        name = settings["api_key_env"]
        key = os.environ.get(name, "").strip()
        if key or os.name != "nt" or not settings.get("windows_key_file"):
            return key
        try:
            return _read_windows_key(self._config_dir / settings["windows_key_file"])
        except FileNotFoundError:
            return ""
        except (OSError, ValueError):
            raise CommercialAPIError(f"Cannot read the Windows-protected key for {name}.") from None

    def complete(
        self, role: str, messages: list[dict[str, str]], *, max_output_tokens: int | None = None
    ) -> Completion:
        if role not in self.roles:
            raise CommercialAPIError(f"Unknown API role: {role}.")

        provider = self.roles[role]
        settings = self.providers[provider]
        if max_output_tokens is None:
            max_output_tokens = settings.get("default_max_output_tokens", 512)
        if type(max_output_tokens) is not int or max_output_tokens < 1:
            raise CommercialAPIError("max_output_tokens must be a positive integer.")
        key_name = settings["api_key_env"]
        api_key = self._api_key(settings)
        if not api_key:
            raise CommercialAPIError(f"Missing {key_name} for {role}.")

        base_url_env = settings.get("base_url_env")
        override = os.environ.get(base_url_env, "").strip() if base_url_env else ""
        base_url = override or settings["base_url"]
        parsed = urlsplit(base_url)
        if (
            parsed.scheme != "https" or not parsed.hostname
            or parsed.username is not None or parsed.query or parsed.fragment
        ):
            raise CommercialAPIError(f"Invalid HTTPS API base URL for {provider}.")

        model = settings["model"]
        payload = {
            **settings["request_options"],
            "model": model,
            "messages": messages,
            "stream": False,
            settings["token_limit_field"]: max_output_tokens,
        }
        temperature = settings.get("temperature", 0)
        if temperature is not None:
            payload["temperature"] = temperature
        request = Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        context = f"{role} ({provider}/{model})"
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                result = json.load(response)
        except HTTPError as error:
            error.close()
            raise CommercialAPIError(f"{context}: API returned HTTP {error.code}.") from None
        except (OSError, HTTPException):
            raise CommercialAPIError(f"{context}: API connection failed or timed out.") from None
        except ValueError:
            raise CommercialAPIError(f"{context}: API response was not valid JSON.") from None

        try:
            choice = result["choices"][0]
            text = choice["message"]["content"]
            finish_reason = choice["finish_reason"]
        except (KeyError, IndexError, TypeError):
            raise CommercialAPIError(f"{context}: API response was missing completion fields.") from None
        if finish_reason != "stop" or not isinstance(text, str) or not text.strip():
            raise CommercialAPIError(f"{context}: empty or incomplete API completion.")

        return Completion(
            text=text,
            role=role,
            provider=provider,
            requested_model=model,
            response_model=result.get("model"),
            completion_id=result.get("id"),
            usage=result.get("usage"),
        )


def main() -> None:
    api = CommercialAPI()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", choices=api.roles, metavar="ROLE", help="Send one billable synthetic test request."
    )
    args = parser.parse_args()

    if not args.live:
        for role, provider in api.roles.items():
            settings = api.providers[provider]
            key = settings["api_key_env"]
            try:
                status = "present" if api._api_key(settings) else "missing"
            except CommercialAPIError:
                status = "unreadable"
            print(f"{role}: {provider}/{settings['model']} ({key} {status})")
        return

    settings = api.providers[api.roles[args.live]]
    try:
        result = api.complete(
            args.live,
            [{"role": "user", "content": "请仅回复 OK 两个英文字母。"}],
            max_output_tokens=settings.get("smoke_max_output_tokens", 16),
        )
    except CommercialAPIError as error:
        parser.exit(1, f"{error}\n")
    if result.text.strip() != "OK":
        parser.exit(1, "API returned a response, but the synthetic reply did not match OK.\n")
    print(json.dumps({
        "status": "ok",
        "role": result.role,
        "provider": result.provider,
        "requested_model": result.requested_model,
        "response_model": result.response_model,
        "completion_id": result.completion_id,
        "usage": result.usage,
    }))


if __name__ == "__main__":
    main()
