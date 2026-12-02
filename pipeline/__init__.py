"""LangGraph QA: Guardrails → NLU → Retrieve → Rerank → Reflect → Generate → Memory.

AgentState stores each turn's research state; PipelineTrace records execution.
NativeProviderClient connects semantic stages to the configured model provider.
"""
