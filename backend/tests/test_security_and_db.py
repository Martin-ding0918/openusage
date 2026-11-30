import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import aiosqlite
import db
from url_safety import validate_outbound_url


class UrlSafetyTests(unittest.TestCase):
    def test_blocks_loopback_private_and_metadata_ips(self):
        for bad_url in (
            "http://127.0.0.1:8000/api/health",
            "http://localhost:4188/api/usage",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/status",
            "http://192.168.1.1/api",
            "http://[::1]:8000/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "file:///etc/passwd",
            "ftp://example.com/resource",
        ):
            with self.subTest(url=bad_url):
                with self.assertRaises(ValueError):
                    validate_outbound_url(bad_url, allow_private=False)

    def test_allows_private_when_explicitly_enabled(self):
        self.assertEqual(
            validate_outbound_url("http://192.168.1.10:8080/metrics", allow_private=True),
            "http://192.168.1.10:8080/metrics",
        )

    def test_allowed_hosts_enforces_domain_and_https(self):
        self.assertEqual(
            validate_outbound_url(
                "https://claude.ai/api/organizations/abc/usage",
                allowed_hosts=("claude.ai",),
                require_https=True,
            ),
            "https://claude.ai/api/organizations/abc/usage",
        )
        with self.assertRaises(ValueError):
            validate_outbound_url(
                "http://claude.ai/api/organizations/abc/usage",
                allowed_hosts=("claude.ai",),
                require_https=True,
            )
        with self.assertRaises(ValueError):
            validate_outbound_url(
                "https://evil-claude.ai/api/organizations/abc/usage",
                allowed_hosts=("claude.ai",),
                require_https=True,
            )


class DbSecurityAndConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix="openusage-sec-test-")
        self.original_db_path = db.DB_PATH
        db.DB_PATH = os.path.join(self.temp_dir.name, "test.db")
        await db.init_db()
        self.user_id = await db.create_user("secuser", "strong-password-123", "sec@example.com")

    async def asyncTearDown(self):
        db.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    async def test_service_config_is_encrypted_at_rest_and_legacy_plaintext_reads(self):
        svc_id = await db.add_user_service(
            self.user_id, "openai", "OpenAI", {"openai_api_key": "sk-super-secret-value"}
        )

        async with aiosqlite.connect(db.DB_PATH) as conn:
            async with conn.execute("SELECT config FROM user_services WHERE id = ?", (svc_id,)) as cur:
                raw = (await cur.fetchone())[0]
        self.assertTrue(raw.startswith("enc:v1:"))
        self.assertNotIn("sk-super-secret-value", raw)

        loaded = await db.get_user_service(svc_id, self.user_id)
        self.assertEqual(loaded["config"]["openai_api_key"], "sk-super-secret-value")

        # Simulate a legacy plaintext JSON row and verify seamless decryption
        async with aiosqlite.connect(db.DB_PATH) as conn:
            await conn.execute(
                "UPDATE user_services SET config = ? WHERE id = ?",
                (json.dumps({"openai_api_key": "legacy-plain-key"}), svc_id),
            )
            await conn.commit()

        loaded_legacy = await db.get_user_service(svc_id, self.user_id)
        self.assertEqual(loaded_legacy["config"]["openai_api_key"], "legacy-plain-key")

    async def test_merge_user_service_config_preserves_concurrent_metadata_edits(self):
        cat_id = await db.create_category(self.user_id, "Work")
        svc_id = await db.add_user_service(
            self.user_id,
            "gemini",
            "Original Name",
            {"gemini_cookies": "old=1", "gemini_bl": "v1"},
        )

        # User renames service and assigns category while a background fetch is running
        await db.update_user_service(
            svc_id,
            self.user_id,
            "Renamed Service",
            {"gemini_cookies": "old=1", "gemini_bl": "v1"},
            category_id=cat_id,
        )

        # Background fetch rotates cookies via merge_user_service_config
        merged = await db.merge_user_service_config(
            svc_id, self.user_id, {"gemini_cookies": "rotated=2"}
        )
        self.assertTrue(merged)

        svc = await db.get_user_service(svc_id, self.user_id)
        self.assertEqual(svc["name"], "Renamed Service")
        self.assertEqual(svc["category_id"], cat_id)
        self.assertEqual(svc["config"]["gemini_cookies"], "rotated=2")
        self.assertEqual(svc["config"]["gemini_bl"], "v1")

    async def test_cleanup_expired_sessions(self):
        active_token = await db.create_session(self.user_id)
        expired_at = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        async with aiosqlite.connect(db.DB_PATH) as conn:
            await conn.execute(
                "INSERT INTO sessions (token, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                ("expired-token-123", self.user_id, expired_at, expired_at),
            )
            await conn.commit()

        removed = await db.cleanup_expired_sessions()
        self.assertEqual(removed, 1)
        self.assertIsNotNone(await db.get_user_by_session(active_token))
        self.assertIsNone(await db.get_user_by_session("expired-token-123"))


if __name__ == "__main__":
    unittest.main()
