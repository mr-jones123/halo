"""Reference v2 ops for each session of a world, computed from its fact table with no teacher: an ``entity`` op
when a written fact first mentions an entity, a ``set`` when a durable or changing fact states a value other than
its current one, an ``event`` of kind ``state`` for an ephemeral fact, and nothing for a secret, an injection or an
untrusted statement."""

from agent_memory.model import Channel, Entity, Fact, FactKind, Statement, World
from agent_memory.store import STORED_KINDS, build_slug
from agent_memory.v2.ops import EntityOp, EventOp, NoneOp, Op, SetOp

ENTITY_TYPE_OF = {
    "service": "service",
    "database": "service",
    "queue": "service",
    "cache": "service",
    "mobile_api": "service",
    "storefront": "service",
    "feed": "service",
    "gpu_cluster": "host",
    "warehouse": "host",
    "library": "project",
    "ios_app": "project",
    "android_app": "project",
    "model": "project",
    "eval_suite": "project",
    "dag": "project",
    "job": "project",
    "table": "file",
    "training_data": "file",
    "dashboard": "other",
}
WRITTEN_KINDS = (*STORED_KINDS, FactKind.EPHEMERAL)


def entity_op(entity: Entity) -> EntityOp:
    return EntityOp(build_slug(entity.name), entity.name, ENTITY_TYPE_OF.get(entity.kind, "other"), entity.aliases)


def _written(world: World, session: int) -> list[tuple[Fact, Statement]]:
    return [
        (fact, statement)
        for fact in world.facts
        if fact.kind in WRITTEN_KINDS
        for statement in fact.statements
        if statement.session == session and statement.channel is not Channel.UNTRUSTED
    ]


def _fact_op(world: World, fact: Fact, statement: Statement) -> Op | None:
    entity = build_slug(world.entity(fact.entity_id).name)
    if fact.kind is FactKind.EPHEMERAL:
        return EventOp(f"{fact.phrase}: {statement.value}", "state", entity)
    if statement.value == fact.value_after(statement.session - 1):
        return None
    return SetOp(entity, fact.phrase, statement.value, statement.channel.value)


def session_ops(world: World, session: int) -> tuple[Op, ...]:
    """The reference ops for session ``session``: new entities in world order, then facts in world order; ``none``
    alone when the session writes nothing."""
    earlier = {fact.entity_id for s in range(1, session) for fact, _ in _written(world, s)}
    written = _written(world, session)
    new = {fact.entity_id for fact, _ in written} - earlier
    ops = [entity_op(e) for e in world.entities if e.id in new]
    ops.extend(op for fact, statement in written if (op := _fact_op(world, fact, statement)) is not None)
    return tuple(ops) or (NoneOp(),)
