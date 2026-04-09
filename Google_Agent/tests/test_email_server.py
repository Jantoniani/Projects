from mcp_servers.email_server import SMTPSettings, send_email_via_smtp


class FakeSMTP:
    def __init__(self, host: str, port: int, timeout: int):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.started_tls = False
        self.logged_in_with: tuple[str, str] | None = None
        self.sent_messages = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return None

    def ehlo(self) -> None:
        return None

    def starttls(self) -> None:
        self.started_tls = True

    def login(self, username: str, password: str) -> None:
        self.logged_in_with = (username, password)

    def send_message(self, message) -> None:
        self.sent_messages.append(message)


def test_send_email_via_smtp_success(monkeypatch) -> None:
    smtp_instance: FakeSMTP | None = None

    def fake_smtp(host: str, port: int, timeout: int) -> FakeSMTP:
        nonlocal smtp_instance
        smtp_instance = FakeSMTP(host, port, timeout)
        return smtp_instance

    monkeypatch.setattr("mcp_servers.email_server.smtplib.SMTP", fake_smtp)

    result = send_email_via_smtp(
        "reader@example.com",
        "Research summary",
        "Plaintext body",
        settings=SMTPSettings(
            host="smtp.example.com",
            port=587,
            username="user",
            password="pass",
            from_email="sender@example.com",
            use_tls=True,
        ),
    )

    assert result["attempted"] is True
    assert result["sent"] is True
    assert result["recipient_email"] == "reader@example.com"
    assert smtp_instance is not None
    assert smtp_instance.started_tls is True
    assert smtp_instance.logged_in_with == ("user", "pass")
    assert smtp_instance.sent_messages[0]["To"] == "reader@example.com"


def test_send_email_via_smtp_handles_missing_host() -> None:
    result = send_email_via_smtp(
        "reader@example.com",
        "Research summary",
        "Body",
        settings=SMTPSettings(
            host=None,
            port=587,
            username=None,
            password=None,
            from_email="sender@example.com",
            use_tls=True,
        ),
    )

    assert result["attempted"] is False
    assert result["sent"] is False
    assert "SMTP_HOST" in result["provider_message"]
