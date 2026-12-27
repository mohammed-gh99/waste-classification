"""SSRF-safe image downloader with bounded network and image resources."""

import http.client
import ipaddress
import io
import socket
import ssl
import warnings

from dataclasses import dataclass
from urllib.parse import quote, urljoin, urlsplit

from PIL import Image, UnidentifiedImageError


MAX_URL_LENGTH = 2048
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_WIDTH = 4096
MAX_IMAGE_HEIGHT = 4096
MAX_IMAGE_PIXELS = 16_000_000

REQUEST_TIMEOUT = 10
MAX_REDIRECTS = 3
CHUNK_SIZE = 64 * 1024

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
REDIRECT_STATUSES = {301, 302, 303, 307, 308}

INTERNAL_SUFFIXES = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".intranet",
    ".test",
    ".invalid",
    ".example",
    ".home",
    ".home.arpa",
    ".lan",
    ".corp",
    ".onion",
)


class InvalidImageRequest(ValueError):
    """An invalid, unsafe, or unsupported image request."""


class ImageSourceUnavailable(RuntimeError):
    """The external image source is temporarily unavailable."""


@dataclass(frozen=True)
class Target:
    scheme: str
    host: str
    port: int
    addresses: tuple
    host_header: str
    request_target: str


def _require_public_ip(value):
    try:
        address = ipaddress.ip_address(value)

        if isinstance(address, ipaddress.IPv6Address):
            if address.ipv4_mapped is not None:
                address = address.ipv4_mapped

        if (
            not address.is_global
            or address.is_private
            or address.is_loopback
            or address.is_link_local
            or address.is_multicast
            or address.is_reserved
            or address.is_unspecified
        ):
            raise InvalidImageRequest(
                "Private, local, and reserved IP addresses are not allowed."
            )

        return address

    except ValueError as exc:
        if isinstance(exc, InvalidImageRequest):
            raise
        raise InvalidImageRequest(
            "The image URL contains an invalid IP address."
        ) from exc


def _resolve_public_addresses(host, port):
    """Resolve once, reject mixed/private DNS results, and pin the IPs."""

    try:
        records = socket.getaddrinfo(
            host,
            port,
            type=socket.SOCK_STREAM
        )
    except OSError as exc:
        raise InvalidImageRequest(
            "The image hostname could not be resolved."
        ) from exc

    addresses = []

    for family, _, _, _, sockaddr in records:
        if family not in (socket.AF_INET, socket.AF_INET6):
            continue

        raw_address = sockaddr[0]

        if "%" in raw_address:
            raise InvalidImageRequest(
                "Scoped IP addresses are not allowed."
            )

        address = str(_require_public_ip(raw_address))

        if address not in addresses:
            addresses.append(address)

    if not addresses:
        raise InvalidImageRequest(
            "The image hostname has no usable public IP address."
        )

    return tuple(addresses)


def _parse_and_validate_url(url):
    """Validate URL syntax, hostname, port, DNS results, and destination."""

    if not isinstance(url, str) or not url:
        raise InvalidImageRequest("A valid image URL is required.")

    if len(url) > MAX_URL_LENGTH:
        raise InvalidImageRequest("The image URL is too long.")

    if (
        "\\" in url
        or any(ord(char) <= 32 or ord(char) == 127 for char in url)
    ):
        raise InvalidImageRequest(
            "The image URL contains invalid whitespace or characters."
        )

    try:
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        host = parsed.hostname
        explicit_port = parsed.port
    except ValueError as exc:
        raise InvalidImageRequest("The image URL is malformed.") from exc

    if scheme not in {"http", "https"}:
        raise InvalidImageRequest(
            "Only HTTP and HTTPS image URLs are allowed."
        )

    if not parsed.netloc or not host:
        raise InvalidImageRequest(
            "The image URL must contain a hostname."
        )

    if parsed.username is not None or parsed.password is not None:
        raise InvalidImageRequest(
            "URLs containing username or password credentials are not allowed."
        )

    if "@" in parsed.netloc:
        raise InvalidImageRequest(
            "URLs containing user information are not allowed."
        )

    if "%" in host:
        raise InvalidImageRequest(
            "Encoded or scoped hostnames are not allowed."
        )

    default_port = 443 if scheme == "https" else 80

    if explicit_port is not None and explicit_port != default_port:
        raise InvalidImageRequest(
            "Only standard HTTP port 80 and HTTPS port 443 are allowed."
        )

    port = default_port

    # IP literal: no DNS lookup is needed.
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        address = str(_require_public_ip(str(literal_ip)))
        addresses = (address,)

        if isinstance(literal_ip, ipaddress.IPv6Address):
            host_header = f"[{literal_ip.compressed}]"
        else:
            host_header = literal_ip.compressed

        connection_host = host

    else:
        try:
            connection_host = host.encode("idna").decode("ascii").lower()
        except UnicodeError as exc:
            raise InvalidImageRequest(
                "The image URL contains an invalid hostname."
            ) from exc

        connection_host = connection_host.rstrip(".")

        if not connection_host or len(connection_host) > 253:
            raise InvalidImageRequest("The hostname is invalid.")

        labels = connection_host.split(".")

        if len(labels) < 2:
            raise InvalidImageRequest(
                "A fully qualified public hostname is required."
            )

        if any(
            not label
            or len(label) > 63
            or label.startswith("-")
            or label.endswith("-")
            or not all(char.isalnum() or char == "-" for char in label)
            for label in labels
        ):
            raise InvalidImageRequest("The hostname is invalid.")

        if (
            connection_host == "localhost"
            or connection_host.endswith(INTERNAL_SUFFIXES)
        ):
            raise InvalidImageRequest(
                "Local and internal hostnames are not allowed."
            )

        addresses = _resolve_public_addresses(
            connection_host,
            port
        )
        host_header = connection_host

    path = quote(
        parsed.path or "/",
        safe="/%:@!$&'()*+,;=-._~"
    )

    if parsed.query:
        path += "?" + quote(
            parsed.query,
            safe="=&?/:;+,%@!$'()*-._~"
        )

    return Target(
        scheme=scheme,
        host=connection_host,
        port=port,
        addresses=addresses,
        host_header=host_header,
        request_target=path
    )


def _open_pinned_socket(addresses, port, timeout):
    """Connect only to the previously validated numeric IP addresses."""

    last_error = None

    for address in addresses:
        try:
            return socket.create_connection(
                (address, port),
                timeout=timeout
            )
        except OSError as exc:
            last_error = exc

    raise last_error or OSError("Could not connect to a verified IP address.")


class _PinnedHTTPConnection(http.client.HTTPConnection):

    def __init__(self, target):
        super().__init__(
            target.host,
            target.port,
            timeout=REQUEST_TIMEOUT
        )
        self.addresses = target.addresses

    def connect(self):
        self.sock = _open_pinned_socket(
            self.addresses,
            self.port,
            self.timeout
        )


class _PinnedHTTPSConnection(http.client.HTTPSConnection):

    def __init__(self, target):
        super().__init__(
            target.host,
            target.port,
            timeout=REQUEST_TIMEOUT,
            context=ssl.create_default_context()
        )
        self.addresses = target.addresses

    def connect(self):
        raw_socket = _open_pinned_socket(
            self.addresses,
            self.port,
            self.timeout
        )

        try:
            self.sock = self._context.wrap_socket(
                raw_socket,
                server_hostname=self.host
            )
        except Exception:
            raw_socket.close()
            raise


def _make_connection(target):
    if target.scheme == "https":
        return _PinnedHTTPSConnection(target)

    return _PinnedHTTPConnection(target)


def _read_limited_response(response):
    """Read at most MAX_IMAGE_BYTES, including chunked responses."""

    content_encoding = response.getheader("Content-Encoding")

    if content_encoding and content_encoding.lower() != "identity":
        raise InvalidImageRequest(
            "Compressed HTTP response bodies are not supported."
        )

    content_length = response.getheader("Content-Length")

    if content_length is not None:
        try:
            declared_length = int(content_length)
        except (TypeError, ValueError) as exc:
            raise InvalidImageRequest(
                "The image server returned an invalid Content-Length."
            ) from exc

        if declared_length < 0:
            raise InvalidImageRequest(
                "The image server returned an invalid Content-Length."
            )

        if declared_length > MAX_IMAGE_BYTES:
            raise InvalidImageRequest(
                "The image exceeds the maximum allowed size of 10 MB."
            )

    data = bytearray()

    while True:
        remaining = MAX_IMAGE_BYTES + 1 - len(data)
        chunk = response.read(min(CHUNK_SIZE, remaining))

        if not chunk:
            break

        data.extend(chunk)

        if len(data) > MAX_IMAGE_BYTES:
            raise InvalidImageRequest(
                "The image exceeds the maximum allowed size of 10 MB."
            )

    return bytes(data)


def _download_bytes(url):
    """Download without automatic redirects or unverified DNS connections."""

    current_url = url

    for redirect_number in range(MAX_REDIRECTS + 1):
        target = _parse_and_validate_url(current_url)
        connection = _make_connection(target)
        response = None

        try:
            connection.request(
                "GET",
                target.request_target,
                headers={
                    "Host": target.host_header,
                    "User-Agent": "WasteClassification/1.0",
                    "Accept": "image/jpeg,image/png,image/webp",
                    "Accept-Encoding": "identity",
                    "Connection": "close",
                }
            )

            response = connection.getresponse()

            if response.status in REDIRECT_STATUSES:
                if redirect_number >= MAX_REDIRECTS:
                    raise InvalidImageRequest(
                        "The image URL exceeded the redirect limit."
                    )

                location = response.getheader("Location")

                if not location:
                    raise InvalidImageRequest(
                        "The redirect has no destination."
                    )

                current_url = urljoin(current_url, location)
                continue

            if response.status == 429 or 500 <= response.status <= 599:
                raise ImageSourceUnavailable(
                    f"The image server is temporarily unavailable "
                    f"(HTTP {response.status})."
                )

            if response.status != 200:
                raise InvalidImageRequest(
                    f"The image server returned HTTP {response.status}."
                )

            return _read_limited_response(response)

        except ImageSourceUnavailable:
            raise

        except InvalidImageRequest:
            raise

        except (
            OSError,
            ssl.SSLError,
            http.client.HTTPException,
            TimeoutError,
            UnicodeError,
        ) as exc:
            raise InvalidImageRequest(
                "The image could not be retrieved safely from the supplied URL."
            ) from exc

        finally:
            if response is not None:
                response.close()

            connection.close()

    raise InvalidImageRequest(
        "The image URL exceeded the redirect limit."
    )


def _decode_image(data):
    """Validate the actual image format and dimensions before decoding."""

    try:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(io.BytesIO(data)) as image:
                if image.format not in ALLOWED_FORMATS:
                    raise InvalidImageRequest(
                        "Only JPEG, PNG, and WebP images are supported."
                    )

                width, height = image.size

                if (
                    width <= 0
                    or height <= 0
                    or width > MAX_IMAGE_WIDTH
                    or height > MAX_IMAGE_HEIGHT
                ):
                    raise InvalidImageRequest(
                        "Image dimensions must not exceed 4096x4096 pixels."
                    )

                if width * height > MAX_IMAGE_PIXELS:
                    raise InvalidImageRequest(
                        "The image contains too many pixels."
                    )

                if getattr(image, "n_frames", 1) > 1:
                    raise InvalidImageRequest(
                        "Animated images are not supported."
                    )

                image.verify()

            # Reopen after verify() and fully decode the image.
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                return image.convert("RGB")

    except InvalidImageRequest:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise InvalidImageRequest(
            "The downloaded content is not a valid supported image."
        ) from exc


def download_image(url):
    """Safely download, validate, and return an RGB PIL image."""

    data = _download_bytes(url)
    return _decode_image(data)
