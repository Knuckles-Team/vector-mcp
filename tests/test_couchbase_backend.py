"""CouchbaseVectorDB: parameterized statements, typed refusals, verified TLS."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from vector_mcp.vectordb import couchbase as module
from vector_mcp.vectordb.couchbase import CouchbaseVectorDB


PASSPHRASE = "-".join(("fixture", "cluster", "credential"))


class _Embedder:
    def get_query_embedding(self, text: str) -> list[float]:
        return [3.0, 4.0]

    get_text_embedding = get_query_embedding

    def get_text_embedding_batch(
        self, texts: list[str], **_kwargs
    ) -> list[list[float]]:
        return [[3.0, 4.0] for _ in texts]


class _Response:
    def __init__(self, payload: dict[str, Any] | None = None, status: int = 200):
        self._payload = payload if payload is not None else {}
        self.status_code = status

    def json(self) -> dict[str, Any]:
        return self._payload


class _Session:
    """Records requests and replies from a queue."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.replies: list[_Response] = []
        self.auth = None
        self.trust_env = True

    def _reply(self) -> _Response:
        return self.replies.pop(0) if self.replies else _Response({"results": []})

    def post(self, url, **kwargs):
        self.calls.append({"method": "POST", "url": url, **kwargs})
        return self._reply()

    def request(self, method, url, **kwargs):
        self.calls.append({"method": method, "url": url, **kwargs})
        return self._reply()

    def close(self) -> None:
        return None


def _profile(*, verify: bool = True, proxy: str | None = None):
    return SimpleNamespace(
        verify_enabled=verify,
        proxy_url=proxy,
        configure_requests_session=lambda session: session,
    )


@pytest.fixture
def database(monkeypatch):
    session = _Session()
    monkeypatch.setattr(module.requests, "Session", lambda: session)
    db = CouchbaseVectorDB(
        host="10.1.2.3",
        dbname="vectors",
        username="user",
        password=PASSPHRASE,
        tls_profile=_profile(),
        allowed_private_hosts=["10.1.2.3"],
        embed_model=_Embedder(),
        sleep=lambda _seconds: None,
    )
    db.session = session
    return db


def test_values_travel_as_parameters_never_as_statement_text(database):
    hostile = "x'); DROP COLLECTION y; --"
    database.insert_documents(
        [{"id": hostile, "content": hostile, "metadata": {"k": hostile}}],
        collection_name="docs",
    )
    call = database.session.calls[0]
    assert hostile not in call["json"]["statement"]
    assert call["json"]["$id"] == hostile
    assert call["json"]["$doc"]["content"] == hostile
    assert call["url"].startswith("https://10.1.2.3:18093/")
    assert call["allow_redirects"] is False


def test_stored_vectors_are_unit_length(database):
    database.insert_documents([{"id": "1", "content": "text"}], collection_name="docs")
    assert database.session.calls[0]["json"]["$doc"]["embedding"] == [0.6, 0.8]


def test_a_bad_collection_name_is_refused_before_any_call(database):
    with pytest.raises(ValueError, match="collection_name_invalid"):
        database.get_documents_by_ids(ids=["1"], collection_name="x`; DROP")
    assert database.session.calls == []


def test_duplicate_key_is_a_typed_refusal(database):
    database.session.replies = [_Response({"errors": [{"code": 12009}]})]
    with pytest.raises(ValueError, match="document_exists"):
        database.insert_documents([{"id": "1", "content": "t"}], collection_name="docs")


def test_missing_keyspace_is_a_typed_refusal(database):
    database.session.replies = [_Response({"errors": [{"code": 12003}]})]
    with pytest.raises(ValueError, match="collection_not_found"):
        database.get_documents_by_ids(ids=["1"], collection_name="docs")


def test_unknown_query_errors_are_not_swallowed(database):
    database.session.replies = [_Response({"errors": [{"code": 5000}]})]
    with pytest.raises(ValueError, match="couchbase_query_failed_5000"):
        database.collection_stats("docs")


def test_rejected_credentials_are_a_typed_refusal(database):
    database.session.replies = [_Response(status=401)]
    with pytest.raises(ValueError, match="couchbase_authentication_failed"):
        database.collection_stats("docs")


def test_unbounded_read_is_refused(database):
    with pytest.raises(ValueError, match="document_ids_required"):
        database.get_documents_by_ids(collection_name="docs")


def test_new_collection_waits_for_the_query_service(database):
    database.session.replies = [
        _Response({"scopes": [{"name": "_default", "collections": []}]}),
        _Response(),
        _Response({"errors": [{"code": 12003}]}),
        _Response({"errors": [{"code": 12003}]}),
        _Response({"results": []}),
    ]
    database.create_collection("docs")
    assert len(database.session.calls) == 5


# The server's own answer to CREATE PRIMARY INDEX while the cluster rebalances.
_REBALANCING = {
    "code": 5000,
    "msg": "GSI CreatePrimaryIndex() - cause: Index creation for index #primary, "
    "bucket vectors, scope _default, collection docs cannot start. Reason: Create "
    "index or Alter replica cannot proceed due to rebalance in progress..",
}


@pytest.mark.spec("VECTOR-R001.8")
def test_new_collection_waits_for_the_end_of_a_rebalance(database):
    database.session.replies = [
        _Response({"scopes": [{"name": "_default", "collections": []}]}),
        _Response(),
        _Response({"errors": [{"code": 12003}]}),
        _Response({"errors": [_REBALANCING]}),
        _Response({"errors": [_REBALANCING]}),
        _Response({"results": []}),
    ]
    assert database.create_collection("docs") == "docs"
    assert len(database.session.calls) == 6


@pytest.mark.spec("VECTOR-R001.8")
def test_a_rebalance_that_outlasts_the_wait_is_a_typed_refusal(database):
    database.session.replies = [
        _Response({"scopes": [{"name": "_default", "collections": []}]}),
        _Response(),
    ] + [_Response({"errors": [_REBALANCING]})] * 30
    with pytest.raises(ValueError, match="collection_not_ready"):
        database.create_collection("docs")


@pytest.mark.spec("VECTOR-R001.8")
def test_another_index_service_error_is_not_waited_out(database):
    database.session.replies = [
        _Response({"scopes": [{"name": "_default", "collections": []}]}),
        _Response(),
        _Response({"errors": [{"code": 5000, "msg": "GSI: out of memory"}]}),
    ]
    with pytest.raises(ValueError, match="couchbase_query_failed_5000"):
        database.create_collection("docs")
    assert len(database.session.calls) == 3


def test_a_collection_that_never_appears_is_a_typed_refusal(database):
    database.session.replies = [
        _Response({"scopes": [{"name": "_default", "collections": []}]}),
        _Response(),
    ] + [_Response({"errors": [{"code": 12003}]})] * 30
    with pytest.raises(ValueError, match="collection_not_ready"):
        database.create_collection("docs")


@pytest.mark.parametrize(
    ("profile", "user", "code"),
    [
        (_profile(verify=False), "u", "couchbase_tls_profile_invalid"),
        (_profile(), "", "couchbase_credentials_required"),
        (
            _profile(proxy="http://proxy.example.invalid"),
            "u",
            "couchbase_proxy_unsupported",
        ),
    ],
)
def test_unsafe_configuration_is_refused(profile, user, code):
    with pytest.raises(ValueError, match=code):
        CouchbaseVectorDB(
            host="10.1.2.3",
            dbname="vectors",
            username=user,
            password="p",
            tls_profile=profile,
            allowed_private_hosts=["10.1.2.3"],
            embed_model=_Embedder(),
        )


def test_private_hosts_must_be_listed():
    with pytest.raises(Exception, match="private-network destination"):
        CouchbaseVectorDB(
            host="10.9.9.9",
            dbname="vectors",
            username="u",
            password="p",
            tls_profile=_profile(),
            embed_model=_Embedder(),
        )
