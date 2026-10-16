"""LoCD: localized context distillation from interaction feedback.

verl's ray_trainer calls ``core.inloop.InLoopRewriteBuilder`` every step: failed
rollouts become local-correction samples supervised only on the corrected span;
correct rollouts are trained with one-hot CE.

Layout
    paths.py   every path / dataset / model location (env vars or local.env)
    core/      the method: attribution, rewrite, truncation, episode rollouts
    data/      dataset builders, verifiers, WebShop judge service, ALFWorld env layer
    runtime/   math / code evaluation, FSDP checkpoint merge
    probes/    WebShop / ALFWorld episode evaluation
    scripts/   shell entry points
    tests/     CPU checks

All artifacts go to the workspace ($LOCD_WORKSPACE, default <repo>/workspace).
"""

__all__ = []
