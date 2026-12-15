"""Architecture mapping and recurrent-state characterization (T006)."""

from routerinterp.architecture.mapping import (
    END_OF_CORE_PHYSICAL_LAYER,
    PRIMARY_ROUTING_MEASUREMENT_LAYERS,
    build_execution_map,
    routers_potentially_influenced_by_prior_state,
)

__all__ = [
    "END_OF_CORE_PHYSICAL_LAYER",
    "PRIMARY_ROUTING_MEASUREMENT_LAYERS",
    "build_execution_map",
    "routers_potentially_influenced_by_prior_state",
]
