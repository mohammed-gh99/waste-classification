import socket
import unittest

from unittest.mock import patch

import secure_download as sd


class FakeResponse:
    def __init__(self, status=200, headers=None, body=b""):
        self.status = status
        self.headers = headers or {}
        self.body = body
        self.position = 0

    def getheader(self, name):
        return self.headers.get(name)

    def read(self, size=-1):
        if size < 0:
            size = len(self.body) - self.position

        chunk = self.body[
            self.position:self.position + size
        ]

        self.position += len(chunk)
        return chunk

    def close(self):
        pass


class FakeConnection:
    def __init__(self, response):
        self.response = response
        self.request_args = None
        self.closed = False

    def request(self, *args, **kwargs):
        self.request_args = (args, kwargs)

    def getresponse(self):
        return self.response

    def close(self):
        self.closed = True


class SecureDownloadTests(unittest.TestCase):

    def test_only_http_and_https_are_allowed(self):
        for url in [
            "ftp://example.com/image.jpg",
            "file:///etc/passwd",
            "gopher://example.com/",
            "javascript:alert(1)",
            "data:image/png;base64,AAAA",
        ]:
            with self.subTest(url=url):
                with self.assertRaises(sd.InvalidImageRequest):
                    sd._parse_and_validate_url(url)

    def test_invalid_urls_are_rejected(self):
        for url in [
            "",
            None,
            "http:///image.jpg",
            "http://user:password@example.com/image.jpg",
            "http://example.com:8080/image.jpg",
            "https://example.com:8443/image.jpg",
            "http://example.com/a b.jpg",
        ]:
            with self.subTest(url=url):
                with self.assertRaises(sd.InvalidImageRequest):
                    sd._parse_and_validate_url(url)

    def test_private_and_local_ip_addresses_are_rejected(self):
        addresses = [
            "127.0.0.1",
            "10.0.0.1",
            "172.16.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "0.0.0.0",
            "::1",
            "fc00::1",
            "fe80::1",
            "::ffff:127.0.0.1",
        ]

        for address in addresses:
            with self.subTest(address=address):
                with self.assertRaises(sd.InvalidImageRequest):
                    sd._require_public_ip(address)

    def test_internal_hostnames_are_rejected(self):
        for host in [
            "localhost",
            "router.local",
            "service.internal",
            "machine.localdomain",
        ]:
            with self.subTest(host=host):
                with self.assertRaises(sd.InvalidImageRequest):
                    sd._parse_and_validate_url(
                        f"http://{host}/image.jpg"
                    )

    @patch("secure_download.socket.getaddrinfo")
    def test_dns_mixed_public_and_private_is_rejected(self, mock_dns):

        mock_dns.return_value = [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                ("93.184.216.34", 443),
            ),
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                ("10.0.0.5", 443),
            ),
        ]

        with self.assertRaises(sd.InvalidImageRequest):
            sd._parse_and_validate_url(
                "https://example.com/image.jpg"
            )

    @patch("secure_download._make_connection")
    def test_redirect_to_private_ip_is_rejected(self, mock_connection):

        mock_connection.return_value = FakeConnection(
            FakeResponse(
                status=302,
                headers={
                    "Location": "http://127.0.0.1/latest/meta-data/"
                },
            )
        )

        with self.assertRaises(sd.InvalidImageRequest):
            sd._download_bytes(
                "http://93.184.216.34/image.jpg"
            )

        # No connection was opened to the redirect destination.
        mock_connection.assert_called_once()

    @patch("secure_download._make_connection")
    def test_redirect_limit_is_enforced(self, mock_connection):

        mock_connection.return_value = FakeConnection(
            FakeResponse(
                status=302,
                headers={"Location": "/next.jpg"},
            )
        )

        with self.assertRaisesRegex(
            sd.InvalidImageRequest,
            "redirect limit"
        ):
            sd._download_bytes(
                "http://93.184.216.34/image.jpg"
            )

        self.assertEqual(
            mock_connection.call_count,
            sd.MAX_REDIRECTS + 1
        )

    @patch("secure_download._make_connection")
    def test_content_length_limit_is_enforced(self, mock_connection):

        mock_connection.return_value = FakeConnection(
            FakeResponse(
                status=200,
                headers={
                    "Content-Length": str(sd.MAX_IMAGE_BYTES + 1)
                },
            )
        )

        with self.assertRaisesRegex(
            sd.InvalidImageRequest,
            "maximum allowed size"
        ):
            sd._download_bytes(
                "http://93.184.216.34/image.jpg"
            )

    @patch("secure_download.MAX_IMAGE_BYTES", 4)
    @patch("secure_download._make_connection")
    def test_streaming_size_limit_is_enforced(self, mock_connection):

        mock_connection.return_value = FakeConnection(
            FakeResponse(
                status=200,
                body=b"12345"
            )
        )

        with self.assertRaisesRegex(
            sd.InvalidImageRequest,
            "maximum allowed size"
        ):
            sd._download_bytes(
                "http://93.184.216.34/image.jpg"
            )

    @patch("secure_download.MAX_IMAGE_WIDTH", 4)
    def test_image_dimension_limit_is_enforced(self):

        from PIL import Image
        import io

        buffer = io.BytesIO()
        Image.new("RGB", (5, 3)).save(buffer, format="PNG")

        with self.assertRaisesRegex(
            sd.InvalidImageRequest,
            "dimensions"
        ):
            sd._decode_image(buffer.getvalue())

    def test_unsupported_image_format_is_rejected(self):
        with self.assertRaisesRegex(
            sd.InvalidImageRequest,
            "valid supported image"
        ):
            sd._decode_image(b"not-an-image")

    def test_safe_public_literal_is_accepted(self):

        target = sd._parse_and_validate_url(
            "https://93.184.216.34/image.jpg"
        )

        self.assertEqual(target.scheme, "https")
        self.assertEqual(target.port, 443)
        self.assertIn("93.184.216.34", target.addresses)


    @patch("secure_download.socket.getaddrinfo")
    @patch("secure_download._make_connection")
    def test_redirect_to_private_dns_address_is_rejected(
        self, mock_connection, mock_dns
    ):
        mock_connection.return_value = FakeConnection(
            FakeResponse(
                status=302,
                headers={
                    "Location": "http://private-host.example.com/image.jpg"
                },
            )
        )

        mock_dns.return_value = [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                ("192.168.1.10", 80),
            )
        ]

        with self.assertRaises(sd.InvalidImageRequest):
            sd._download_bytes("http://93.184.216.34/start.jpg")

        mock_connection.assert_called_once()
        mock_dns.assert_called_once()

    @patch("secure_download.socket.create_connection")
    def test_http_connection_uses_pinned_ip(self, mock_connect):
        fake_socket = object()
        mock_connect.return_value = fake_socket

        target = sd.Target(
            scheme="http",
            host="example.com",
            port=80,
            addresses=("93.184.216.34",),
            host_header="example.com",
            request_target="/image.jpg",
        )

        connection = sd._PinnedHTTPConnection(target)
        connection.connect()

        mock_connect.assert_called_once_with(
            ("93.184.216.34", 80),
            timeout=sd.REQUEST_TIMEOUT
        )

        self.assertIs(connection.sock, fake_socket)

    @patch("secure_download.socket.create_connection")
    @patch("secure_download.ssl.create_default_context")
    def test_https_uses_pinned_ip_and_original_hostname_for_tls(
        self, mock_context_factory, mock_connect
    ):
        fake_socket = object()
        wrapped_socket = object()
        fake_context = mock_context_factory.return_value

        mock_connect.return_value = fake_socket
        fake_context.wrap_socket.return_value = wrapped_socket

        target = sd.Target(
            scheme="https",
            host="example.com",
            port=443,
            addresses=("93.184.216.34",),
            host_header="example.com",
            request_target="/image.jpg",
        )

        connection = sd._PinnedHTTPSConnection(target)
        connection.connect()

        mock_connect.assert_called_once_with(
            ("93.184.216.34", 443),
            timeout=sd.REQUEST_TIMEOUT
        )

        fake_context.wrap_socket.assert_called_once_with(
            fake_socket,
            server_hostname="example.com"
        )

        self.assertIs(connection.sock, wrapped_socket)

    @patch("secure_download.MAX_IMAGE_PIXELS", 4)
    def test_image_pixel_limit_is_enforced(self):
        from PIL import Image
        import io

        buffer = io.BytesIO()
        Image.new("RGB", (3, 2)).save(buffer, format="PNG")

        with self.assertRaisesRegex(
            sd.InvalidImageRequest,
            "too many pixels"
        ):
            sd._decode_image(buffer.getvalue())

    def test_rate_limit_and_server_errors_are_unavailable(self):
        for status in (429, 500, 502, 503, 504):
            with self.subTest(status=status):
                fake_connection = FakeConnection(
                    FakeResponse(status=status)
                )

                with patch(
                    "secure_download._make_connection",
                    return_value=fake_connection
                ):
                    with self.assertRaisesRegex(
                        sd.ImageSourceUnavailable,
                        f"HTTP {status}"
                    ):
                        sd._download_bytes(
                            "http://93.184.216.34/image.jpg"
                        )

    def test_not_found_remains_invalid_image_request(self):
        with patch(
            "secure_download._make_connection",
            return_value=FakeConnection(
                FakeResponse(status=404)
            )
        ):
            with self.assertRaisesRegex(
                sd.InvalidImageRequest,
                "HTTP 404"
            ):
                sd._download_bytes(
                    "http://93.184.216.34/image.jpg"
                )

    def test_compressed_http_response_is_rejected(self):
        response = FakeResponse(
            status=200,
            headers={"Content-Encoding": "gzip"},
        )

        with self.assertRaisesRegex(
            sd.InvalidImageRequest,
            "Compressed HTTP response"
        ):
            sd._read_limited_response(response)


if __name__ == "__main__":
    unittest.main(verbosity=2)
