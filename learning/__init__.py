"""Self-learning plane — the governed loop that turns request trajectories
into better retrieval parameters.

Interfaces only until their phase lands (see `docs/self-learning.md` for
the layer/phase map). The one module here with real logic is
`learning.boundary`, because the learnable/immutable boundary must hold
from the first trajectory ever written, not from Phase 10.

Nothing in this package may import a controller, a retriever, or a model
adapter: learning observes the system and publishes versioned artifacts to
a registry — it never reaches into the request path itself.
"""
