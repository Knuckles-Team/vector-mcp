"""What Vector Search provides to the core (SCION-CONNECTOR-CONTROL-R075.9).

Declared in typed code; the served ``connector://resources`` is derived from it.
"""

from __future__ import annotations

from scion_sdk.manifest.connector_declaration import (
    CapabilityClaim,
    ConnectorDeclaration,
)

DECLARATION = ConnectorDeclaration(
    title="Vector Search",
    capabilities=(CapabilityClaim(id="memory", tool="vector_search"),),
)
