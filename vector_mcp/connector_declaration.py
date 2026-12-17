"""What Vector provides to the core (SCION-CONNECTOR-CONTROL-R075.9).

Declared in typed code; the served ``connector://resources`` is derived from it.
"""

from __future__ import annotations

from scion_sdk.manifest.connector_declaration import (
    CapabilityClaim,
    ConnectorDeclaration,
)
from scion_sdk.manifest.connector_profile import (
    ConnectorProfile,
    ProfileExample,
    ProfilePurpose,
    ProfileSetting,
)

PROFILE = ConnectorProfile(
    sentence=(
        "Store documents in a vector database and search them by meaning, by exact words, "
        "or both together."
    ),
    asks=(
        "Create a collection called team-notes and add these three documents to it.",
        "Search my team-notes collection for what we decided about the release schedule.",
        "How many items are in the team-notes collection and which embedding model does it use?",
    ),
    example=ProfileExample(
        tool="vector_list_collections",
        arguments={},
        text="Lists the collections you own in the vector database; nothing is changed.",
    ),
    purposes=(
        ProfilePurpose(
            purpose="Collections",
            can_do="Create, list, inspect and delete collections of documents.",
            tools=(
                "vector_create_collection",
                "vector_list_collections",
                "vector_collection_stats",
                "vector_delete_collection",
            ),
        ),
        ProfilePurpose(
            purpose="Documents",
            can_do="Add documents to a collection and fetch one item by its id.",
            tools=("vector_add_documents", "vector_get_item"),
        ),
        ProfilePurpose(
            purpose="Search",
            can_do="Find documents by meaning, by indexed keywords, or by a fusion of both.",
            tools=("vector_semantic_search", "vector_lexical_search", "vector_search"),
        ),
    ),
    settings=(
        ProfileSetting(
            name="DATABASE_TYPE",
            required=False,
            meaning="Which vector database to use; defaults to the built-in medulla store.",
            example="medulla",
        ),
        ProfileSetting(
            name="DB_HOST",
            required=False,
            meaning="Address of the vector database server when you use an external provider.",
            example="https://example.com",
        ),
        ProfileSetting(
            name="DBNAME",
            required=False,
            meaning="Database name for providers that need one.",
            example="vectors",
        ),
        ProfileSetting(
            name="DOCUMENT_DIRECTORY",
            required=False,
            meaning="Folder that documents may be loaded from.",
            example="/path/to/documents",
        ),
        ProfileSetting(
            name="VECTOR_MCP_DATA_DIR",
            required=False,
            meaning="Folder where the local vector store keeps its data.",
            example="/path/to/data",
        ),
    ),
)

DECLARATION = ConnectorDeclaration(
    title="Vector",
    capabilities=(CapabilityClaim(id="memory", tool="vector_search"),),
    profile=PROFILE,
)
