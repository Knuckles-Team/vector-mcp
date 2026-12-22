# VECTOR — Implementation tasks

Governing spec: [spec.md](spec.md). Design: [plan.md](plan.md). Rows: [requirements.md](requirements.md).

Each task line reads `- [ ] T001 [P] [US1] <ID>-R012.4 description`. Tasks run producer first; a checked task has landed.

- [ ] T001 [US1] VECTOR-R001 Vector indexing and semantic search.
- [ ] T002 [US2] VECTOR-R001.1 Model.
- [ ] T003 [US3] VECTOR-R001.2 Behavior.
- [ ] T004 [US4] VECTOR-R001.3 Wiring.
- [ ] T005 [US5] VECTOR-R001.4 Refusal.
- [ ] T006 [US6] VECTOR-R001.5 Evidence.
- [ ] T007 [US7] VECTOR-R001.6 Hot-path proof.
- [ ] T008 [US8] VECTOR-R001.7 Store clients.
- [ ] T009 [US1] VECTOR-R001.8 Wait in `vector_mcp/vectordb/couchbase.py` until a new collection can be queried.
- [ ] T010 [US1] VECTOR-R001.9 Move the document library into an extra.
  - Files: `pyproject.toml`, new: `tests/test_base_install.py`.
  - Outcome: The test must install the wheel without extras, search a collection, and call a reader.
  - Refusal triggers: EXTRA_NOT_INSTALLED.
  - Accept: `pytest tests/test_base_install.py::test_the_base_install_serves_search_without_the_document_library -q`.
