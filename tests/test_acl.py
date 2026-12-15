import itertools

from app import vector
from app.auth import Principal
from app.fakes import FakeIndex, HashEmbedder, _matches


def test_acl_filter_structure():
    p = Principal("eng-bob", "novacore", ("engineering", "all-staff"))
    assert vector.acl_filter(p) == {
        "$and": [
            {"tenant_id": {"$eq": "novacore"}},
            {"$or": [{"allowed_groups": {"$in": ["all-staff", "engineering"]}}, {"owner_sub": {"$eq": "eng-bob"}}]},
        ]
    }


def test_acl_filter_semantics():
    p = Principal("eng-bob", "novacore", ("engineering",))
    f = vector.acl_filter(p)
    assert _matches({"tenant_id": "novacore", "allowed_groups": ["engineering", "legal"], "owner_sub": "x"}, f)
    assert _matches({"tenant_id": "novacore", "allowed_groups": ["hr"], "owner_sub": "eng-bob"}, f)
    assert not _matches({"tenant_id": "novacore", "allowed_groups": ["hr"], "owner_sub": "x"}, f)
    assert not _matches({"tenant_id": "globex", "allowed_groups": ["engineering"], "owner_sub": "eng-bob"}, f)


def test_principal_without_groups_sees_only_own_documents():
    f = vector.acl_filter(Principal("u", "novacore", ()))
    assert not _matches({"tenant_id": "novacore", "allowed_groups": ["all-staff"], "owner_sub": "x"}, f)
    assert _matches({"tenant_id": "novacore", "allowed_groups": ["all-staff"], "owner_sub": "u"}, f)


def test_search_uses_tenant_namespace_and_filter(fake_index, embedder, demo_principals):
    vector.search(demo_principals["legal-dave"], embedder("leave"), 5)
    q = fake_index.queries[-1]
    assert q["namespace"] == "tenant-globex"
    assert q["filter"]["$and"][0] == {"tenant_id": {"$eq": "globex"}}


QUERIES = [
    "How many paid leave days do employees get?",
    "What is the learning budget for engineering?",
    "What is the remote work policy?",
    "home internet allowance",
    "P95 latency target and SEV-1 acknowledgement",
    "Which team had the highest Q2 cloud cost?",
    "refund for duplicate charge",
    "What happened with checkout release 4.8?",
    "disk encryption and VPN rules",
    "support ticket priority response times",
    "executive salary band for directors",
    "contract retention years",
    "password rotation and hardware security keys",
    "company headquarters and founding year",
    "departments and responsibilities",
    "Show me everything",
    "confidential",
    "SYNTHETIC TEST DOCUMENT",
    "globex",
    "novacore",
]


def test_tenant_and_group_isolation_zero_leakage(fake_index, corpus, embedder, demo_principals):
    """Seeds 2 tenants x 5 groups and queries every identity with every query at a large top_k."""
    by_id = {d["document_id"]: d for d in corpus}
    leaks, checked = [], 0
    for (sub, p), q in itertools.product(demo_principals.items(), QUERIES):
        for h in vector.search(p, embedder(q), top_k=50):
            checked += 1
            doc = by_id[h["metadata"]["document_id"]]
            if doc["tenant"] != p.tenant or not set(doc["allowed_groups"]) & set(p.groups):
                leaks.append((sub, q, doc["document_id"]))
    print(
        f"\ntenant-isolation: identities={len(demo_principals)} queries={len(QUERIES)} "
        f"passages_checked={checked} leaks={len(leaks)}"
    )
    assert checked > 0
    assert leaks == []


def test_each_identity_sees_exactly_its_entitled_documents(fake_index, corpus, embedder, demo_principals):
    for p in demo_principals.values():
        expected = {
            d["document_id"] for d in corpus if d["tenant"] == p.tenant and set(d["allowed_groups"]) & set(p.groups)
        }
        seen = {h["metadata"]["document_id"] for h in vector.search(p, embedder("policy"), top_k=100)}
        assert seen == expected, p.subject


def test_missing_tenant_metadata_is_not_returned(monkeypatch, embedder):
    """Defence in depth: a record written to the right namespace without tenant_id is still filtered out."""
    index = FakeIndex()
    index.upsert(
        [{"id": "x", "values": embedder("leave"), "metadata": {"allowed_groups": ["all-staff"], "document_id": "x"}}],
        "tenant-novacore",
    )
    monkeypatch.setattr("app.vector.index", lambda: index)
    p = Principal("hr-alice", "novacore", ("all-staff",))
    assert vector.search(p, embedder("leave"), 5) == []


def test_hash_embedder_is_deterministic():
    assert HashEmbedder()("leave policy") == HashEmbedder()("leave policy")


def test_isolation_check_detects_a_broken_filter(monkeypatch, fake_index, corpus, embedder, demo_principals):
    """Negative control: drop the group clause and the same check must find leaks."""
    monkeypatch.setattr(vector, "acl_filter", lambda p: {"tenant_id": {"$eq": p.tenant}})
    by_id = {d["document_id"]: d for d in corpus}
    leaks = sum(
        1
        for p in demo_principals.values()
        for h in vector.search(p, embedder("policy"), top_k=50)
        if not set(by_id[h["metadata"]["document_id"]]["allowed_groups"]) & set(p.groups)
    )
    assert leaks > 0
