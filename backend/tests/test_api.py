"""Automated backend API, auth, validation, CORS, and health tests."""

import mongomock
import pytest

from app import create_app
from app.db import init_db, set_db
from app.utils.security import check_password, hash_password


@pytest.fixture()
def client():
    mock_client = mongomock.MongoClient()
    mock_db = mock_client["pcp_test"]
    set_db(mock_db)
    init_db(mock_db)
    app = create_app(init_database=False)
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client, mock_db


def _register_and_login(test_client, username="alice", email="alice@example.com", password="password123"):
    resp = test_client.post(
        "/register",
        json={"username": username, "email": email, "password": password},
    )
    return resp


def test_health_endpoint(client):
    test_client, _ = client
    resp = test_client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "healthy"
    assert data["database"] == "connected"


def test_password_hashing():
    raw = "SuperSecret123!"
    hashed = hash_password(raw)
    assert hashed != raw
    assert hashed.startswith("$2b$")
    assert check_password(raw, hashed) is True
    assert check_password("wrong", hashed) is False


def test_user_registration_and_validation(client):
    test_client, mock_db = client

    # Invalid email
    resp = test_client.post("/register", json={"username": "bob", "email": "not-an-email", "password": "password123"})
    assert resp.status_code == 400

    # Short password
    resp = test_client.post("/register", json={"username": "bob", "email": "bob@example.com", "password": "123"})
    assert resp.status_code == 400

    # Valid registration
    resp = _register_and_login(test_client, "bob", "bob@example.com", "password123")
    assert resp.status_code == 201
    data = resp.get_json()
    assert data["success"] is True
    assert "token" in data

    # Password stored hashed, not plaintext
    user_doc = mock_db.users.find_one({"email": "bob@example.com"})
    assert user_doc is not None
    assert user_doc["password_hash"] != "password123"

    # Duplicate email rejected
    resp2 = _register_and_login(test_client, "bob2", "bob@example.com", "password123")
    assert resp2.status_code == 400


def test_user_login_and_jwt_authorization(client):
    test_client, _ = client
    _register_and_login(test_client, "charlie", "charlie@example.com", "secret123")
    test_client.post("/logout")

    # Unauthenticated request rejected
    resp = test_client.get("/api/chats")
    assert resp.status_code == 401

    # Wrong password rejected
    resp = test_client.post("/login", json={"email": "charlie@example.com", "password": "wrong"})
    assert resp.status_code == 401

    # Valid login returns JWT
    resp = test_client.post("/login", json={"email": "charlie@example.com", "password": "secret123"})
    assert resp.status_code == 200
    token = resp.get_json()["token"]

    # Authenticated request with Bearer token succeeds
    resp = test_client.get("/api/chats", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 200
    assert resp.get_json() == []


def test_chat_crud_and_settings(client):
    test_client, _ = client
    reg = _register_and_login(test_client, "dana", "dana@example.com", "secret123")
    token = reg.get_json()["token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Create chat
    resp = test_client.post("/api/chat/new", json={"title": "Test Chat"}, headers=headers)
    assert resp.status_code == 201
    chat_id = resp.get_json()["id"]

    # Empty message rejected
    resp = test_client.post(f"/api/chat/{chat_id}/message", json={"content": "   "}, headers=headers)
    assert resp.status_code == 400

    # Rename chat
    resp = test_client.put(f"/api/chat/{chat_id}/rename", json={"title": "Renamed"}, headers=headers)
    assert resp.status_code == 200
    assert resp.get_json()["title"] == "Renamed"

    # Settings GET & PUT
    resp = test_client.get("/api/settings", headers=headers)
    assert resp.status_code == 200
    assert resp.get_json()["theme"] == "dark"

    resp = test_client.put("/api/settings", json={"theme": "light"}, headers=headers)
    assert resp.status_code == 200

    # Delete chat
    resp = test_client.delete(f"/api/chat/{chat_id}", headers=headers)
    assert resp.status_code == 200


def test_cors_restrictions(client):
    test_client, _ = client

    # Approved origin
    resp = test_client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert resp.headers.get("Access-Control-Allow-Origin") == "http://localhost:3000"

    # Unapproved origin
    resp = test_client.get("/health", headers={"Origin": "https://evil.example.com"})
    assert resp.headers.get("Access-Control-Allow-Origin") is None
